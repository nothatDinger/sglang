# SPDX-License-Identifier: Apache-2.0
"""Decode-only scratch for a single in-flight C4 prediction on one TP rank."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import torch

from sglang.kernels.jit.utils import load_jit, make_cpp_args

# Fixed budget, independent of context length and number of CSA layers.
_DEPTH = 16
_PAGE_TOKENS = 64
_PAGE_BYTES = 65 * 576  # 64 x (576 value + 8 scale), padded to 576 bytes


@cache
def _jit(block, k, hot, length_type, request_type):
    args = make_cpp_args(block, k, hot, _DEPTH, length_type, request_type)
    return load_jit(
        "c4_delta_swap",
        *args,
        cuda_files=["kvcacheio/hisparse.cuh", "kvcacheio/c4_delta.cuh"],
        cuda_wrappers=[
            ("prepare", f"c4_delta::run<{args}, true>"),
            ("commit", f"c4_delta::run<{args}, false>"),
        ],
    )


class C4DeltaWorkspace(NamedTuple):
    rows: torch.Tensor
    staged: torch.Tensor

    @classmethod
    def allocate(cls, capacity, k, hot, device):
        pages = (capacity * _DEPTH + _PAGE_TOKENS - 1) // _PAGE_TOKENS
        return cls(
            torch.empty((capacity, 4 + k + hot), dtype=torch.int32, device=device),
            torch.empty((pages, _PAGE_BYTES), dtype=torch.uint8, device=device),
        )


class C4DeltaPlan(NamedTuple):
    """Bound at capture. The next HCA forks only after this CSA's commit."""

    scratch: C4DeltaWorkspace
    history: torch.Tensor
    count: torch.Tensor
    start: int
    stats: torch.Tensor
    step_ctrl: torch.Tensor

    def run(
        self,
        *,
        prepare: bool,
        top_k_tokens,
        device_buffer_tokens,
        host_cache_locs,
        device_buffer_locs,
        host_cache,
        device_buffer,
        top_k_device_locs,
        req_pool_indices,
        seq_lens,
        lru_slots,
        item_size_bytes,
        num_top_k,
        hot_buffer_size,
        page_size,
        block_size,
        num_real_reqs,
        skip_io,
    ):
        if skip_io or page_size != 1 or item_size_bytes != 584:
            raise ValueError("C4 delta requires DSV4 paged KV and real swap IO")
        if seq_lens.dtype not in (
            torch.int32,
            torch.int64,
        ) or req_pool_indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("C4 lengths and request indices must be int32 or int64")
        ops = _jit(
            block_size,
            num_top_k,
            hot_buffer_size,
            seq_lens.dtype,
            req_pool_indices.dtype,
        )
        op = ops.prepare if prepare else ops.commit
        op(
            top_k_tokens,
            device_buffer_tokens,
            host_cache_locs,
            device_buffer_locs,
            host_cache,
            device_buffer,
            top_k_device_locs,
            req_pool_indices,
            seq_lens.view(-1),
            lru_slots,
            num_real_reqs,
            self.scratch.rows,
            self.history,
            self.scratch.staged,
            self.count,
            self.start,
            self.stats,
            self.step_ctrl,
        )
