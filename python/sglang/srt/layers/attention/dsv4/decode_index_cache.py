"""Double-buffered device views of the host-backed CSA index during decode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import (
    collect_index_pages,
    copy_packed_index_rows,
    load_index_pages,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

Buffers = tuple[torch.Tensor, ...]
NUM_INDEX_STAGING_SLOTS = 2


class DecodeIndexCache:
    def __init__(
        self,
        host_views: list[Buffers],
        page_size: int,
    ):
        # The registered host pages also have accelerator addresses. Keep their
        # physical page numbers in both slots so the native page table works.
        assert host_views
        self.host_views = host_views
        self.page_size = page_size
        self.slots = [
            tuple(
                torch.zeros_like(buf.view(torch.uint8)).view(buf.dtype) for buf in layer
            )
            for layer in host_views[:NUM_INDEX_STAGING_SLOTS]
        ]
        prototype = host_views[0][0]
        self.device = prototype.device
        self.module = torch.get_device_module(self.device)
        with torch.accelerator.device_index(self.device.index):
            self.stream = self.module.Stream()
        self.ready = [self.module.Event() for _ in self.slots]
        # Only the page IDs and count change across batches and graph replays.
        self.pages = prototype.new_empty((prototype.size(0),), dtype=torch.int32)
        self.seen = torch.empty_like(self.pages)
        self.count = self.pages.new_empty((1,))
        self.warm_pages = torch.zeros_like(self.pages, dtype=torch.uint8)
        self.missing_pages = torch.empty_like(self.pages)
        self.missing_count = torch.empty_like(self.count)
        self.track_step = self.warm_pages.new_zeros((1,))
        self.tail_prefetched = torch.zeros_like(self.track_step)
        self.previous_owners: frozenset[tuple[int, int]] | None = None
        # This is the first slot that can be overwritten at the end of a step.
        self.tail_layer = max(0, len(host_views) - 2)

    def prepare_forward(self, owners: frozenset[tuple[int, int]] | None) -> None:
        # On the real forward stream, before eager execution or graph replay.
        # Invalidate on an ownership change even if this forward skips the indexer.
        if owners != self.previous_owners:
            self.warm_pages.zero_()
        self.track_step.fill_(bool(owners))
        self.previous_owners = owners

    def buffers(self, layer: int) -> Buffers:
        return self.slots[layer % len(self.slots)]

    def _prefetch(self, pool: DeepSeekV4TokenToKVPool, layer: int) -> None:
        pool.wait_layer_transfer(pool.sources_by_ratio[4][layer])
        pages, count = (
            (self.missing_pages, self.missing_count)
            if layer == 0
            else (self.pages, self.count)
        )
        for src, dst in zip(self.host_views[layer], self.buffers(layer), strict=True):
            load_index_pages(src, dst, pages, count)
        self.ready[layer % len(self.slots)].record(self.stream)

    def start_step(
        self,
        pool: DeepSeekV4TokenToKVPool,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        lengths_in_full_tokens: bool = False,
    ) -> None:
        # The batch page table is a snapshot of req_to_token. Fork as soon as
        # it is ready so packing and the initial loads overlap attention planning.
        self.stream.wait_stream(self.module.current_stream(self.device))
        with self.module.stream(self.stream):
            collect_index_pages(
                page_table,
                lengths,
                self.page_size,
                self.seen,
                self.pages,
                self.count,
                length_divisor=4 if lengths_in_full_tokens else 1,
                warm_pages=self.warm_pages,
                track_step=self.track_step,
                missing_pages=self.missing_pages,
                missing_count=self.missing_count,
            )
            for layer in range(len(self.slots)):
                self._prefetch(pool, layer)
            # Only a newly completed tail may advertise pages to a later forward.
            self.warm_pages.zero_()
            self.tail_prefetched.zero_()

    def acquire(self, layer: int) -> Buffers:
        self.module.current_stream(self.device).wait_event(
            self.ready[layer % len(self.slots)]
        )
        return self.buffers(layer)

    def back_up(
        self, layer: int, loc: torch.Tensor, *, fp4: bool, preshuffle: bool
    ) -> None:
        # Only this step's new compressed rows need writing back. The producer
        # stream orders the append and backup before the consumer releases the slot.
        copy_packed_index_rows(
            self.buffers(layer),
            self.host_views[layer],
            loc,
            loc,
            self.page_size,
            fp4=fp4,
            preshuffle=preshuffle,
        )

    def release(self, pool: DeepSeekV4TokenToKVPool, layer: int) -> None:
        upcoming = layer + len(self.slots)
        # The last MQA read has been submitted. Top-K and attention can proceed
        # while the copy stream refills the released slot.
        self.stream.wait_stream(self.module.current_stream(self.device))
        with self.module.stream(self.stream):
            if upcoming < len(self.host_views):
                self._prefetch(pool, upcoming)
            elif layer == self.tail_layer and len(self.host_views) > len(self.slots):
                # Layer zero's append and host backup precede this release.
                # Its current pages have already passed the layer-transfer fence.
                self._copy_tail(
                    self.host_views[0], self.buffers(layer), self.track_step
                )
                self.tail_prefetched.copy_(self.track_step)
            if layer == len(self.host_views) - 1:
                warm_slot = self.buffers(self.tail_layer)
                # One- and two-layer stages retain layer zero in its scoring slot.
                prefetched = (
                    self.tail_prefetched
                    if len(self.host_views) > len(self.slots)
                    else self.track_step
                )
                if warm_slot is not self.slots[0]:
                    # An odd stage releases the fixed first scoring slot now.
                    self._copy_tail(warm_slot, self.slots[0], prefetched)
                torch.mul(self.seen, prefetched, out=self.warm_pages)
                self.track_step.zero_()

    def _copy_tail(self, source: Buffers, dest: Buffers, enabled: torch.Tensor) -> None:
        for src, dst in zip(source, dest, strict=True):
            load_index_pages(src, dst, self.pages, self.count, enabled=enabled)

    def finish_layer(self, layer: int) -> None:
        if layer == len(self.host_views) - 1:
            # Join after the final Top-K and KV swap. The forward (including a
            # captured graph) retires before the scheduler can recycle its pages.
            self.module.current_stream(self.device).wait_stream(self.stream)
