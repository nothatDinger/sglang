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

    def buffers(self, layer: int) -> Buffers:
        return self.slots[layer % len(self.slots)]

    def _prefetch(self, pool: DeepSeekV4TokenToKVPool, layer: int) -> None:
        pool.wait_layer_transfer(pool.sources_by_ratio[4][layer])
        for src, dst in zip(self.host_views[layer], self.buffers(layer), strict=True):
            load_index_pages(src, dst, self.pages, self.count)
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
            )
            for layer in range(len(self.slots)):
                self._prefetch(pool, layer)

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
        if upcoming < len(self.host_views):
            # The last MQA read has been submitted. Refill this slot while
            # TopK and attention still run, even before the next CSA layer starts.
            self.stream.wait_stream(self.module.current_stream(self.device))
            with self.module.stream(self.stream):
                self._prefetch(pool, upcoming)
