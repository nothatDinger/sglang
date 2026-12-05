"""Sparse copy-engine transfers for the host-backed decode index."""

from functools import cache

import numpy as np
import torch

from sglang.kernels.jit.utils import load_jit
from sglang.srt.layers.attention.dsv4.decode_index_cache import DecodeIndexCache
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)


@cache
def _dma_module():
    return load_jit(
        "dsv4_index_page_dma",
        cuda_files=["kvcacheio/index_page_dma.cuh"],
        cuda_wrappers=[("copy_index_page_ranges", "copy_index_page_ranges")],
    )


def _page_ranges(mask: np.ndarray) -> torch.Tensor:
    # Each pair bounds a contiguous run, including runs touching either end.
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return torch.from_numpy(edges.astype(np.int64, copy=False).reshape(-1, 2))


class DMADecodeIndexCache(DecodeIndexCache):
    needs_eager_transfers = True

    # A full graph would freeze memcpy addresses from the dummy capture batch.
    # Reissue the fork, waits and join on the live streams at each replay.
    start_step = eager_on_graph(DecodeIndexCache.start_step)
    release = eager_on_graph(DecodeIndexCache.release)
    _wait_ready = eager_on_graph(DecodeIndexCache._wait_ready)
    _join_transfer_stream = eager_on_graph(DecodeIndexCache._join_transfer_stream)

    def __init__(self, host_views, page_size, host_buffers):
        super().__init__(host_views, page_size)
        # NVIDIA packs keys and scales into a single allocation per layer.
        # cudaMemcpyHostToDevice takes its CPU address, including under UVA.
        assert len(host_buffers) == len(host_views)
        self.host_buffers = host_buffers
        host = dict(device="cpu", pin_memory=self.device.type == "cuda")
        self.host_seen = torch.empty_like(self.seen, **host)
        self.host_warm = torch.empty_like(self.warm_pages, **host)
        self.host_track = torch.empty_like(self.track_step, **host)
        self.copy_ranges = _dma_module().copy_index_page_ranges

    def _plan_pages(self, page_table, lengths, lengths_in_full_tokens):
        super()._plan_pages(page_table, lengths, lengths_in_full_tokens)
        self.host_seen.copy_(self.seen, non_blocking=True)
        self.host_warm.copy_(self.warm_pages, non_blocking=True)
        self.host_track.copy_(self.track_step, non_blocking=True)
        # Resolve the physical addresses once per step. All layers share the
        # plan, and their H2D submissions need no device-to-host synchronization.
        self.stream.synchronize()
        visible = self.host_seen.numpy() != 0
        self.track_tail = bool(self.host_track.item())
        self.ranges = _page_ranges(visible)
        self.missing_ranges = (
            _page_ranges(visible & (self.host_warm.numpy() == 0))
            if self.track_tail
            else self.ranges
        )

    def _load_host(self, layer, destination, *, missing=False, enabled=None):
        if enabled is not None and not self.track_tail:
            return
        ranges = self.missing_ranges if missing else self.ranges
        if ranges.numel():
            (dst,) = destination
            self.copy_ranges(self.host_buffers[layer], dst.view(torch.uint8), ranges)
