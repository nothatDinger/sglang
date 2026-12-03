"""Request-owned device copies of HiSparse C4 index keys during prefill."""

from __future__ import annotations

from functools import cache
from itertools import accumulate
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import (
    copy_index_rows,
    index_key_views,
)
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

Buffers = tuple[torch.Tensor, ...]
Layer = tuple[int, int]  # (worker KV pool identity, model layer ID)


class PrefillIndexCache:
    def __init__(self):
        self.layers: dict[Layer, tuple[int, Buffers]] = {}
        # Keep every CSA layer alive through the request's final model forward.
        # These packed batch buffers are never used as a per-request prefix.
        self.final_layers: list[Buffers] = []

    def clear(self) -> None:
        self.layers.clear()
        self.final_layers.clear()

    def __reduce__(self):
        # Device allocations belong to this worker. A peer can restore a
        # matched prefix from its registered host index pool.
        return type(self), ()


def request_index_caches(
    reqs: list[Req], finals: list[bool]
) -> list[PrefillIndexCache]:
    caches = []
    for req, final in zip(reqs, finals, strict=True):
        owner = req.kv.prefill_index_cache
        if owner is None:
            owner = PrefillIndexCache()
        # The final forward takes ownership of the remaining device pages.
        req.kv.prefill_index_cache = None if final else owner
        caches.append(owner)
    return caches


@cache
def _backup_stream(device: torch.device):
    return torch.get_device_module(device).Stream(device=device)


def _record_stream(buffers: Buffers) -> None:
    device = buffers[0].device
    if device.type != "cpu":
        stream = torch.get_device_module(device).current_stream(device)
        for buf in buffers:
            buf.record_stream(stream)


def _allocate_pages(prototypes: Buffers, pages: int) -> Buffers:
    buffers = tuple(buf.new_empty((pages, *buf.shape[1:])) for buf in prototypes)
    for buf in buffers:
        buf[0].view(torch.uint8).zero_()  # dummy page for padded/empty scoring rows
    return buffers


class PrefillIndexBatch:
    """Compact scoring pages for this forward and their canonical host slots.

    Only the MQA kernel and index compressor use compact addresses. TopK
    remapping, attention, PD transfers and CPU decode use canonical addresses.
    """

    def __init__(
        self,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: list[int],
        extend_lens: list[int],
        page_size: int,
        physical_out_loc: torch.Tensor,
        max_pages: int,
        causal_seq_lens: torch.Tensor,
        query_index: torch.Tensor | slice | None,
        caches: list[PrefillIndexCache],
        finals: list[bool],
        compress_ratio: int = 4,
        per_request_table: bool = False,
    ):
        self.page_size = page_size
        self.caches = caches
        self.finals = finals
        self.active_layers: dict[Layer, Buffers] = {}
        self.backups = {}
        self.ends = [length // compress_ratio for length in seq_lens]
        prefixes = [
            end - extend for end, extend in zip(seq_lens, extend_lens, strict=True)
        ]
        self.prefixes = [prefix // compress_ratio for prefix in prefixes]
        self.has_new_keys = any(
            end > prefix for end, prefix in zip(self.ends, self.prefixes)
        )
        self.pages = [(end + page_size - 1) // page_size for end in self.ends]
        self.starts = list(accumulate(self.pages, initial=1))
        self.num_pages = self.starts[-1]
        self.host_out_loc = physical_out_loc.contiguous()
        full_page = page_size * compress_ratio
        self.host_pages = (
            req_to_token[
                req_pool_indices[: len(caches)].long(),
                : max_pages * full_page : full_page,
            ]
            // full_page
        )

        # The compressor writes global rows even under prefill CP. Only the
        # scoring table is reindexed to this rank's query rows.
        device = physical_out_loc.device
        padded_rows = causal_seq_lens.numel()
        starts, counts, row_counts = async_h2d(
            [
                self.starts[:-1] + [0],
                self.pages + [0],
                extend_lens + [padded_rows - sum(extend_lens)],
            ],
            dtype=torch.int64,
            device=device,
        ).unbind()
        owner = torch.repeat_interleave(
            torch.arange(len(row_counts), device=device),
            row_counts,
            output_size=padded_rows,
        )
        columns = torch.arange(max_pages, device=device)
        tables = torch.where(
            columns < counts[:, None], starts[:, None] + columns, 0
        ).int()
        self.page_table = (
            tables[:-1]
            if per_request_table
            else tables[owner if query_index is None else owner[query_index]]
        )

        write_rows = physical_out_loc.numel()
        write_owner = owner[:write_rows]
        position = causal_seq_lens[:write_rows] - 1
        self.out_loc = torch.where(
            (physical_out_loc > 0) & (write_owner < len(caches)),
            starts[write_owner] * page_size + position // compress_ratio,
            0,
        )

    def begin_layer(self, layer: Layer, host: Buffers) -> Buffers:
        """Reuse or grow the previous HBM copy before appending this chunk."""
        previous = [owner.layers.pop(layer, None) for owner in self.caches]
        single = len(previous) == 1
        reuse = previous[0] if single else None
        if reuse is not None and reuse[1][0].size(0) >= self.num_pages:
            buffers = reuse[1]
            _record_stream(buffers)
        else:
            capacity = self.num_pages
            if single and not self.finals[0]:
                # Amortize D2D growth for long, chunked prompts.
                capacity = 1 + (1 << (max(1, capacity - 1) - 1).bit_length())
            buffers = _allocate_pages(host, capacity)

        for i, (prior, prefix) in enumerate(zip(previous, self.prefixes)):
            if not prefix:
                continue
            n = (prefix + self.page_size - 1) // self.page_size
            start = self.starts[i]
            if prior is not None and prior[0] == prefix:
                if prior[1] is not buffers:
                    _record_stream(prior[1])
                    for dst, src in zip(buffers, prior[1]):
                        dst[start : start + n].view(torch.uint8).copy_(
                            src[1 : 1 + n].view(torch.uint8)
                        )
            else:
                # A cache hit or resumed request can start mid-prompt without
                # owning HBM pages. Restore the matched prefix once.
                pages = self.host_pages[i, :n].long()
                for dst, src in zip(buffers, host):
                    torch.index_select(
                        src.view(torch.uint8),
                        0,
                        pages,
                        out=dst[start : start + n].view(torch.uint8),
                    )
        self.active_layers[layer] = buffers
        return buffers

    def publish(
        self, layer: Layer, host: Buffers, *, fp4: bool, preshuffle: bool
    ) -> None:
        buffers = self.active_layers[layer]

        def views(buf):
            return index_key_views(
                buf[0].view(torch.uint8),
                buf[1] if len(buf) == 2 else None,
                self.page_size,
                fp4,
                preshuffle,
            )

        if self.has_new_keys:
            src, dst = views(buffers), views(host)
            device = self.out_loc.device
            if device.type == "cpu":
                copy_index_rows(
                    src, dst, self.out_loc, self.host_out_loc, self.page_size
                )
            else:
                module = torch.get_device_module(device)
                stream = _backup_stream(device)
                stream.wait_stream(module.current_stream(device))
                with module.stream(stream):
                    _record_stream((*buffers, self.out_loc, self.host_out_loc))
                    copy_index_rows(
                        src, dst, self.out_loc, self.host_out_loc, self.page_size
                    )
                    self.backups[layer] = stream.record_event()

        for i, (owner, final) in enumerate(zip(self.caches, self.finals)):
            if final:
                owner.final_layers.append(buffers)
                continue
            if len(self.caches) == 1:
                retained = buffers
            else:
                # Keep only this request's pages when its batch peers finish.
                n, start = self.pages[i], self.starts[i]
                retained = _allocate_pages(buffers, 1 + n)
                for dst, src in zip(retained, buffers):
                    dst[1:].view(torch.uint8).copy_(
                        src[start : start + n].view(torch.uint8)
                    )
            owner.layers[layer] = (self.ends[i], retained)

    def take_for_scoring(self, layer: Layer) -> Buffers:
        buffers = self.active_layers.pop(layer)
        # The compressor can run on an auxiliary stream joined by the model.
        _record_stream(buffers)
        return buffers

    def finish_layer(self, layer: Layer) -> None:
        # Enqueue the join *after* GPU TopK. The next forward, PD transfer or
        # recycling of a host slot sees a complete CPU copy. No host-side wait.
        done = self.backups.pop(layer, None)
        if done is not None:
            device = self.out_loc.device
            torch.get_device_module(device).current_stream(device).wait_event(done)
