# SPDX-License-Identifier: Apache-2.0
"""Host index-K cache offload, GPU prefill staging, and CPU block-sparse lookahead
decode indexing for MiniMax-M3.1-Flash under HiSparse."""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from itertools import accumulate
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    CPUDecodeIndexer,
    IndexPrediction,
    _cpu_kernel,
    _index_worker,
    _query_copy_stream,
    _relaxed_cuda_capture_mode,
    _resolve_worker_core_affinity,
    _shared_mailbox_worker,
    _value_table,
)
from sglang.srt.layers.attention.dsv4.cpu_numa import index_placement
from sglang.srt.layers.attention.dsv4.prefill_index_cache import (
    PrefillIndexCache,
    _backup_stream,
    _record_stream,
    request_index_caches,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import use_first_csa_gpu
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    break_graph,
    get_breakable_capture_recorder,
    get_current_stream,
)

if TYPE_CHECKING:
    from types import ModuleType

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_LOG2E = 1.4426950409

_MM_MAILBOX_LOCK = threading.Lock()
_MM_MAILBOX_WORKSPACES: dict[tuple[Any, ...], _MiniMaxMailboxWorkspace] = {}


def _next_target_ref(owner_attn: Any, fb: ForwardBatch):
    if owner_attn is None or not envs.SGLANG_INDEX_LAYER_AHEAD.get():
        return None
    target_ref = getattr(owner_attn, "next_index_attention", None)
    if target_ref is None or (
        getattr(owner_attn, "next_index_crosses_subbatch_split", False)
        and getattr(fb, "can_run_tbo", False)
    ):
        return None
    return target_ref


def _collect_minimax_chain(
    first_attn: Any,
    cache: MiniMaxIndexKeyCache,
    block_size: int,
    score_type: str,
    fp8_attn_gemm: bool,
) -> tuple[tuple[int, int, float, bool], ...]:
    """Collect ``(layer_id, block_size, scale_log2e, score_lse)`` for predicted layers."""
    score_lse = score_type == "lse"
    chain: list[tuple[int, int, float, bool]] = []
    seen: set[int] = set()
    ref = getattr(first_attn, "next_index_attention", None)
    while ref is not None:
        attn_mod = ref()
        if attn_mod is None:
            break
        if getattr(attn_mod, "next_index_crosses_subbatch_split", False):
            # Stop before TBO boundary if split is flagged on the producer.
            pass
        lid = int(attn_mod.layer_id)
        if lid in seen or lid not in cache.layer_id_to_slot or cache.is_gpu_layer(lid):
            break
        seen.add(lid)
        radix = attn_mod.attn
        q_scale = (radix.idx_q_scale_float or 1.0) if fp8_attn_gemm else 1.0
        k_scale = radix.idx_k_scale_float or 1.0
        scale_log2e = float((cache.head_dim**-0.5) * _LOG2E * q_scale * k_scale)
        chain.append((lid, int(block_size), scale_log2e, score_lse))
        if getattr(attn_mod, "next_index_crosses_subbatch_split", False):
            break
        ref = getattr(attn_mod, "next_index_attention", None)
    return tuple(chain)


def _slice_prediction_inputs(
    x: Any, positions: torch.Tensor | None, rows: slice, total_rows: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if positions is None or positions.ndim < 1 or positions.shape[-1] != total_rows:
        return None
    if isinstance(x, tuple):
        if (
            len(x) == 3
            and isinstance(x[2], torch.Tensor)
            and x[2].shape[0] == total_rows
        ):
            return x[2][rows], positions[..., rows]
        return None
    if isinstance(x, torch.Tensor) and x.ndim >= 1 and x.shape[0] == total_rows:
        return x[rows], positions[..., rows]
    return None


class MiniMaxPrefillIndexBatch:
    """Per-forward compact GPU HBM staging and async D2H host backup for prefill."""

    def __init__(
        self,
        fb: ForwardBatch,
        req_to_token: torch.Tensor,
        page_size: int,
        device: torch.device,
    ):
        extends = [int(v) for v in (fb.extend_seq_lens_cpu or [])]
        n = len(extends)
        finals_raw = getattr(fb, "extend_is_final_cpu", None)
        finals = list(finals_raw[:n]) if finals_raw is not None else [True] * n
        reqs = getattr(fb, "reqs", None)
        if (
            reqs is not None
            and len(reqs) >= n
            and all(hasattr(r, "kv") for r in reqs[:n])
        ):
            owners = request_index_caches(list(reqs[:n]), finals)
        else:
            owners = getattr(fb, "hisparse_prefill_caches", None)
            if owners is None or len(owners) < n:
                owners = [PrefillIndexCache() for _ in range(n)]
                fb.hisparse_prefill_caches = owners
            else:
                owners = list(owners[:n])

        seq_lens = [int(v) for v in fb.seq_lens_cpu[:n].tolist()]
        prefixes = [s - e for s, e in zip(seq_lens, extends)]

        self.n = n
        self.page_size = page_size
        self.device = device
        self.owners = owners
        self.finals = finals
        self.seq_lens = seq_lens
        self.extends = extends
        self.prefixes = prefixes
        self.req_to_token = req_to_token
        self.req_pool_indices = fb.req_pool_indices[:n]
        self.out_cache_loc = fb.out_cache_loc

        self.pages = [max(1, (s + page_size - 1) // page_size) for s in seq_lens]
        self.starts = list(accumulate(self.pages, initial=1))
        self.num_pages = self.starts[-1]
        self.actual_new_tokens = sum(extends)

        max_seq = max(seq_lens, default=1)
        self.idx_slot_ids = torch.arange(n, dtype=torch.int32, device=device)
        if n > 0:
            starts_dev = torch.tensor(
                self.starts[:-1], dtype=torch.int32, device=device
            )
            cols = torch.arange(max_seq, dtype=torch.int32, device=device)
            self.idx_req_to_token = starts_dev[:, None] * page_size + cols[None, :]
        else:
            self.idx_req_to_token = torch.zeros(
                (0, 1), dtype=torch.int32, device=device
            )

        total_out = int(fb.out_cache_loc.numel())
        compact_chunks: list[torch.Tensor] = []
        for i in range(n):
            e_len = extends[i]
            if e_len > 0:
                base_slot = self.starts[i] * page_size + prefixes[i]
                compact_chunks.append(
                    torch.arange(
                        base_slot,
                        base_slot + e_len,
                        dtype=torch.int64,
                        device=device,
                    )
                )
        if total_out > self.actual_new_tokens:
            compact_chunks.append(
                torch.zeros(
                    total_out - self.actual_new_tokens,
                    dtype=torch.int64,
                    device=device,
                )
            )
        self.compact_out_loc = (
            torch.cat(compact_chunks, dim=0)
            if compact_chunks
            else torch.zeros((0,), dtype=torch.int64, device=device)
        )
        self.active_staging: dict[int, torch.Tensor] = {}

    def begin_layer(
        self,
        cache_id: int,
        slot: int,
        dev_view: torch.Tensor,
        dtype: torch.dtype,
        head_dim: int,
    ) -> torch.Tensor:
        layer_key = (cache_id, slot)
        previous = [owner.layers.pop(layer_key, None) for owner in self.owners]
        single = len(previous) == 1
        reuse = previous[0] if single else None
        if reuse is not None and reuse[1][0].size(0) >= self.num_pages:
            staging = reuse[1][0]
            _record_stream((staging,))
        else:
            cap = self.num_pages
            if single and not self.finals[0]:
                cap = 1 + (1 << (max(1, cap - 1) - 1).bit_length())
            staging = torch.empty(
                (cap, self.page_size, 1, head_dim), dtype=dtype, device=self.device
            )
            staging[0].view(torch.uint8).zero_()

        staging_flat = staging.view(-1, 1, head_dim)
        for i, (prior, prefix) in enumerate(zip(previous, self.prefixes)):
            if prefix <= 0:
                continue
            n_pages = (prefix + self.page_size - 1) // self.page_size
            start_page = self.starts[i]
            if prior is not None and prior[0] == prefix:
                prior_buf = prior[1][0]
                if prior_buf is not staging:
                    _record_stream((prior_buf,))
                    staging[start_page : start_page + n_pages].view(torch.uint8).copy_(
                        prior_buf[1 : 1 + n_pages].view(torch.uint8)
                    )
            else:
                req_idx = int(self.req_pool_indices[i].item())
                prefix_locs = self.req_to_token[req_idx, :prefix].clamp_min(0).long()
                dst_begin = start_page * self.page_size
                staging_flat[dst_begin : dst_begin + prefix].view(torch.uint8).copy_(
                    dev_view.index_select(0, prefix_locs).view(torch.uint8)
                )

        self.active_staging[slot] = staging
        return staging_flat

    def store_new_keys(
        self,
        slot: int,
        loc: torch.Tensor,
        cache_idx_k: torch.Tensor,
        dev_view: torch.Tensor,
    ) -> torch.Event | None:
        staging = self.active_staging.get(slot)
        assert staging is not None, f"Missing active prefill staging for slot {slot}"
        staging_flat = staging.view(-1, 1, cache_idx_k.shape[-1])
        n_tok = min(self.actual_new_tokens, int(loc.numel()), int(cache_idx_k.shape[0]))
        if n_tok <= 0:
            return None
        compact_locs = self.compact_out_loc[:n_tok]
        src_k = cache_idx_k[:n_tok]
        staging_flat.view(torch.uint8).index_copy_(
            0, compact_locs, src_k.view(torch.uint8)
        )
        canonical_locs = loc[:n_tok].clamp_min(0).long()
        if self.device.type == "cpu":
            dev_view.view(torch.uint8).index_copy_(
                0, canonical_locs, src_k.view(torch.uint8)
            )
            return None

        dev_mod = torch.get_device_module(self.device)
        main_stream = dev_mod.current_stream(self.device)
        bstream = _backup_stream(self.device)
        bstream.wait_stream(main_stream)
        with dev_mod.stream(bstream):
            dev_view.view(torch.uint8).index_copy_(
                0,
                canonical_locs,
                staging_flat.index_select(0, compact_locs).view(torch.uint8),
            )
            ev = bstream.record_event()
        staging.record_stream(bstream)
        canonical_locs.record_stream(bstream)
        compact_locs.record_stream(bstream)
        return ev

    def end_layer(self, cache_id: int, slot: int) -> None:
        staging = self.active_staging.pop(slot, None)
        if staging is None:
            return
        _record_stream((staging,))
        layer_key = (cache_id, slot)
        single = self.n == 1
        for i in range(self.n):
            if self.finals[i]:
                continue
            seq_len = self.seq_lens[i]
            n_pages = self.pages[i]
            start_page = self.starts[i]
            if single:
                self.owners[i].layers[layer_key] = (seq_len, (staging,))
            else:
                req_buf = staging.new_empty((1 + n_pages, *staging.shape[1:]))
                req_buf[0].view(torch.uint8).zero_()
                req_buf[1 : 1 + n_pages].view(torch.uint8).copy_(
                    staging[start_page : start_page + n_pages].view(torch.uint8)
                )
                self.owners[i].layers[layer_key] = (seq_len, (req_buf,))


def _alloc_host_device_pair(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: str | torch.device,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    if dev.type == "cpu":
        buf = torch.zeros(shape, dtype=dtype, device="cpu")
        return buf, buf
    from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

    return alloc_mapped_host_buffer(shape, dtype, dev, **kwargs)


class _MiniMaxMailboxWorkspace:
    """Mapped host mailboxes and persistent C++ block-scorer plan for one batch bucket."""

    def __init__(
        self,
        *,
        device: torch.device,
        cache: MiniMaxIndexKeyCache,
        global_rows: int,
        local_rows: int,
        topk_blocks: int,
        chain: tuple[tuple[int, int, float, bool], ...],
        q_dtype: torch.dtype,
        kernel_mod: ModuleType,
        worker: Any,
    ):
        self.device = device
        self.cache_ref = weakref.ref(cache)
        self.kernel_mod = kernel_mod
        self.worker = worker
        self.num_layers = len(chain)
        self.global_rows = global_rows
        self.local_rows = local_rows
        self.topk = topk_blocks
        self.q_dtype = q_dtype
        self.chain = chain
        self.layer_ids = tuple(lid for lid, _, _, _ in chain)
        self.block_size = chain[0][1]
        self.prev_step_done_event: Any = None
        self._last_pin_cores: tuple[int, ...] | None = None

        self.step_ctrl_host, self.step_ctrl_dev = _alloc_host_device_pair(
            (8,), torch.int64, device
        )
        self.mailbox_sync_host, self.mailbox_sync_dev = _alloc_host_device_pair(
            (self.num_layers, 16), torch.int64, device
        )
        self.dirty_meta_host, self.dirty_meta_dev = _alloc_host_device_pair(
            (local_rows, 4), torch.int32, device
        )

        self.plan = kernel_mod.C4MailboxPlan(
            self.num_layers,
            local_rows,
            topk_blocks,
            1,  # heads == 1 per rank
            cache.page_size,
            False,
        )
        self.plan.bind_control(
            self.step_ctrl_host, self.mailbox_sync_host, self.dirty_meta_host
        )

        pin = device.type != "cpu"
        q_storage_dtype = torch.uint8 if q_dtype.itemsize == 1 else q_dtype
        need_lut = q_dtype.itemsize == 1 or cache.dtype.itemsize == 1
        fp8_for_lut = (
            cache.dtype
            if cache.dtype.itemsize == 1
            else (q_dtype if q_dtype.itemsize == 1 else None)
        )
        values = (
            _value_table(fp8_for_lut)
            if need_lut
            else torch.empty((0,), dtype=torch.float32, device="cpu")
        )

        self.in_q_host: list[torch.Tensor] = []
        self.hist_indices_host: list[torch.Tensor] = []
        self.hist_indices_dev: list[torch.Tensor] = []

        for slot_idx, (layer_id, block_size, scale_log2e, score_lse) in enumerate(
            chain
        ):
            host_keys = cache.host_buffers[cache.layer_id_to_slot[layer_id]]
            key_view = (
                host_keys.view(torch.uint8)
                if host_keys.element_size() == 1
                else host_keys
            )
            in_q = torch.empty(
                (local_rows, 1, cache.head_dim),
                dtype=q_storage_dtype,
                device="cpu",
                pin_memory=pin,
            )
            h_idx_h, h_idx_d = _alloc_host_device_pair(
                (local_rows, topk_blocks), torch.int32, device
            )
            self.plan.configure_block_layer(
                slot_idx,
                int(layer_id),
                key_view,
                values,
                int(block_size),
                float(scale_log2e),
                bool(score_lse),
                in_q,
                h_idx_h,
            )
            self.in_q_host.append(in_q)
            self.hist_indices_host.append(h_idx_h)
            self.hist_indices_dev.append(h_idx_d)

    def matches_cache(self, cache: MiniMaxIndexKeyCache) -> bool:
        return self.cache_ref() is cache

    def record_step_done(self, stream: Any) -> None:
        if self.device.type != "cuda":
            return
        if self.prev_step_done_event is None:
            self.prev_step_done_event = torch.cuda.Event(enable_timing=False)
        self.prev_step_done_event.record(stream)

    def prepare_step(
        self,
        *,
        page_table_cpu: torch.Tensor,
        lengths_cpu: torch.Tensor,
        row_slice: slice,
        num_reqs: int,
    ) -> tuple[int, bool, torch.Tensor]:
        self.worker.wait_idle()
        if self.prev_step_done_event is not None:
            self.prev_step_done_event.synchronize()

        valid_limit = min(int(num_reqs), int(row_slice.stop))
        has_scored = bool(
            self.kernel_mod.build_block_dirty_meta(
                lengths_cpu,
                self.block_size,
                self.topk,
                int(row_slice.start),
                valid_limit,
                self.dirty_meta_host,
            )
        )
        pt_slice = page_table_cpu[row_slice]
        cols = max(1, pt_slice.size(1))
        pt_local = torch.zeros((self.local_rows, cols), dtype=torch.int32, device="cpu")
        if pt_slice.numel() > 0:
            pt_local[: pt_slice.size(0), : pt_slice.size(1)].copy_(pt_slice)

        step_seq = int(self.worker.allocate_step_seq())
        self.step_ctrl_host[0] = step_seq
        self.step_ctrl_host[1] = 0
        self.step_ctrl_host[2] = 1 if has_scored else 0
        self.step_ctrl_host[3] = 0
        return step_seq, has_scored, pt_local

    def stage_query_d2h(
        self,
        slot_idx: int,
        q: torch.Tensor,
        row_slice: slice,
        *,
        record_stream: bool,
        emit_event: bool,
    ) -> Any:
        valid_rows = max(0, int(row_slice.stop) - int(row_slice.start))
        q_sub = q[row_slice].contiguous()
        if q_sub.element_size() == 1:
            q_sub = q_sub.view(torch.uint8)
        elif q_sub.dtype != self.in_q_host[slot_idx].dtype:
            q_sub = q_sub.to(self.in_q_host[slot_idx].dtype)

        if self.device.type == "cpu":
            if valid_rows > 0:
                self.in_q_host[slot_idx][:valid_rows].copy_(q_sub)
            self.mailbox_sync_host[slot_idx, 0] = int(self.step_ctrl_host[0].item())
            return None

        from sglang.kernels.ops.attention.dsv4.c4_tail_merge import (
            c4_publish_q_ready,
            c4_record_q_begin,
        )

        device_module = torch.get_device_module(self.device)
        copy_stream = _query_copy_stream(self.device)
        copy_stream.wait_stream(get_current_stream(self.device))
        with device_module.stream(copy_stream):
            c4_record_q_begin(self.step_ctrl_dev, self.mailbox_sync_dev, slot_idx)
            if valid_rows > 0:
                self.in_q_host[slot_idx][:valid_rows].copy_(q_sub, non_blocking=True)
                if record_stream:
                    q.record_stream(copy_stream)
            c4_publish_q_ready(self.step_ctrl_dev, self.mailbox_sync_dev, slot_idx)
            return copy_stream.record_event() if emit_event else None

    def kick(
        self,
        step_seq: int,
        page_table_local: torch.Tensor,
        *,
        num_threads: int,
        use_avx512_topk: bool,
        init_blocks: int,
        local_blocks: int,
        local_rank: int = 0,
        local_ranks: int = 1,
    ) -> None:
        if self.device.type == "cuda" and hasattr(self.worker, "set_core_affinity"):
            dev_idx = self.device.index or 0
            pin_cores = _resolve_worker_core_affinity(
                dev_idx, num_threads, local_rank, local_ranks
            )
            if self._last_pin_cores != pin_cores:
                self.worker.set_core_affinity(list(pin_cores))
                self._last_pin_cores = pin_cores
        self.worker.kick_plan(
            self.plan,
            step_seq,
            page_table_local,
            num_threads,
            False,  # use_amx (single-head block scorer uses AVX-512)
            use_avx512_topk,
            True,  # use_batch
            int(init_blocks),
            int(local_blocks),
            False,
        )

    def wait_and_copy(self, slot_idx: int, out_local: torch.Tensor) -> None:
        if self.device.type == "cpu":
            has_scored = int(self.step_ctrl_host[2].item()) != 0
            target_seq = int(self.step_ctrl_host[0].item())
            if has_scored:
                deadline = time.monotonic() + 10.0
                while int(self.mailbox_sync_host[slot_idx, 8].item()) < target_seq:
                    if int(self.step_ctrl_host[3].item()) != 0:
                        self.worker.wait_step(target_seq)
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"MiniMax CPU mailbox timeout at slot {slot_idx} seq {target_seq}"
                        )
                    time.sleep(0.0001)
                self.worker.wait_step(target_seq)
            for lr in range(self.local_rows):
                nb = int(self.dirty_meta_host[lr, 0].item())
                if nb <= self.topk:
                    for j in range(self.topk):
                        out_local[lr, j] = j if j < nb else -1
                else:
                    out_local[lr].copy_(self.hist_indices_host[slot_idx][lr])
            return

        from sglang.kernels.ops.attention.dsv4.c4_tail_merge import (
            c4_wait_and_copy_clean,
        )

        c4_wait_and_copy_clean(
            step_ctrl=self.step_ctrl_dev,
            mailbox_sync=self.mailbox_sync_dev,
            hist_indices=self.hist_indices_dev[slot_idx],
            dirty_meta=self.dirty_meta_dev,
            out_indices=out_local,
            slot_idx=slot_idx,
        )


def _get_minimax_mailbox_workspace(
    *,
    device: torch.device,
    cache: MiniMaxIndexKeyCache,
    global_rows: int,
    local_rows: int,
    topk_blocks: int,
    chain: tuple[tuple[int, int, float, bool], ...],
    q_dtype: torch.dtype,
) -> _MiniMaxMailboxWorkspace:
    dev = torch.device(device)
    if dev.type == "cuda":
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        dev = torch.device("cuda", dev_idx)
    else:
        dev_idx = -1
    kernel_mod = _cpu_kernel(amx=False)
    worker = _shared_mailbox_worker(dev_idx, kernel_mod)
    key = (
        dev.type,
        dev_idx,
        id(cache),
        global_rows,
        local_rows,
        topk_blocks,
        chain,
        q_dtype,
    )
    with _MM_MAILBOX_LOCK:
        ws = _MM_MAILBOX_WORKSPACES.get(key)
        if ws is not None and ws.matches_cache(cache):
            return ws
    ws = _MiniMaxMailboxWorkspace(
        device=dev,
        cache=cache,
        global_rows=global_rows,
        local_rows=local_rows,
        topk_blocks=topk_blocks,
        chain=chain,
        q_dtype=q_dtype,
        kernel_mod=kernel_mod,
        worker=worker,
    )
    with _MM_MAILBOX_LOCK:
        _MM_MAILBOX_WORKSPACES[key] = ws
    return ws


class MiniMaxIndexKeyCache:
    """Host-offloaded single-head Index-K cache for MiniMax-M3.1-Flash sparse layers."""

    def __init__(
        self,
        *,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_dim: int,
        layer_ids: list[int] | tuple[int, ...],
        device: str | torch.device,
        replica_size: int | None = None,
        enable_first_gpu: bool | None = None,
    ):

        self.size = int(size)
        self.page_size = int(page_size)
        self.dtype = dtype
        self.store_dtype = dtype
        self.head_num = 1
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.model_layer_ids = tuple(int(lid) for lid in layer_ids)
        self.layer_num = len(self.model_layer_ids)
        self.layer_id_to_slot: dict[int, int] = {
            lid: i for i, lid in enumerate(self.model_layer_ids)
        }

        assert self.size % self.page_size == 0, (
            f"MiniMaxIndexKeyCache size ({self.size}) must be divisible by "
            f"page_size ({self.page_size})"
        )
        self.num_pages = self.size // self.page_size + 1
        self.total_slots = self.num_pages * self.page_size

        first_gpu = (
            use_first_csa_gpu(self.device)
            if enable_first_gpu is None
            else bool(enable_first_gpu)
        )
        self.gpu_slot: int | None = 0 if (self.layer_num > 0 and first_gpu) else None
        self.gpu_layer_id: int | None = (
            self.model_layer_ids[self.gpu_slot] if self.gpu_slot is not None else None
        )

        self.host_buffers: list[torch.Tensor] = []
        self.gpu_buffers: list[torch.Tensor] = []
        self.dev_views: list[torch.Tensor] = []

        placement = index_placement()
        alloc_kwargs = {"placement": placement} if placement is not None else {}

        for slot in range(self.layer_num):
            if slot == self.gpu_slot:
                gpu_buf = torch.zeros(
                    (self.total_slots, 1, self.head_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                host_buf = torch.empty(
                    (0, self.page_size, 1, self.head_dim),
                    dtype=self.dtype,
                    device="cpu",
                )
                dev_view = gpu_buf
            else:
                host_buf, mapped = _alloc_host_device_pair(
                    (self.num_pages, self.page_size, 1, self.head_dim),
                    self.dtype,
                    self.device,
                    **alloc_kwargs,
                )
                dev_view = mapped.view(self.total_slots, 1, self.head_dim)
                gpu_buf = torch.empty(
                    (0, 1, self.head_dim), dtype=self.dtype, device=self.device
                )
            self.host_buffers.append(host_buf)
            self.gpu_buffers.append(gpu_buf)
            self.dev_views.append(dev_view)

        self.active_batch: MiniMaxPrefillIndexBatch | None = None
        self.active_staging_buf: torch.Tensor | None = None
        self._last_backup_event: torch.Event | None = None
        self.coordinator_ref: weakref.ReferenceType[Any] | None = None

        self._replica_size = replica_size
        self._cpu_indexer: CPUDecodeIndexer | None = None
        self._page_table_cpu: torch.Tensor | None = None
        self._seq_lens_cpu: torch.Tensor | None = None
        self._num_reqs: int = 0
        self._active_ws: _MiniMaxMailboxWorkspace | None = None

    @property
    def mem_usage(self) -> float:
        k_bytes, _ = self.get_kv_size_bytes()
        return k_bytes / (1024**3)

    def get_kv_size_bytes(self) -> tuple[int, int]:
        gpu_bytes = sum(buf.nbytes for buf in self.gpu_buffers)
        return gpu_bytes, 0

    def is_gpu_layer(self, layer_id: int) -> bool:
        slot = self.layer_id_to_slot.get(layer_id)
        return slot is not None and slot == self.gpu_slot

    def get_host_keys_3d(self, layer_id: int) -> torch.Tensor:
        slot = self.layer_id_to_slot[layer_id]
        host = self.host_buffers[slot]
        assert host.numel() > 0, f"layer_id={layer_id} is GPU-resident, not on host"
        return host.view(self.num_pages, self.page_size, self.head_dim)

    def get_key_buffer(self, slot: int) -> torch.Tensor:
        if slot == self.gpu_slot:
            return self.gpu_buffers[slot]
        if self.active_staging_buf is not None:
            return self.active_staging_buf
        return self.dev_views[slot]

    def set_k_buffer(
        self,
        slot: int,
        loc: torch.Tensor,
        cache_idx_k: torch.Tensor,
        k_scale: float | None = None,
    ) -> None:
        if cache_idx_k.dtype != self.dtype:
            if k_scale is not None and k_scale != 1.0:
                cache_idx_k = cache_idx_k / k_scale
            cache_idx_k = cache_idx_k.to(self.dtype)
        cache_idx_k = cache_idx_k.reshape(-1, 1, self.head_dim).contiguous()

        if slot == self.gpu_slot:
            self.gpu_buffers[slot][loc.clamp_min(0).long()] = cache_idx_k
            return

        if self.active_batch is not None:
            ev = self.active_batch.store_new_keys(
                slot, loc, cache_idx_k, self.dev_views[slot]
            )
            if ev is not None:
                self._last_backup_event = ev
            return

        # Decode write: non-blocking scatter to mapped pinned host DRAM.
        # Since local_blocks >= 1 always pins the newest block, this step's CPU
        # block scorer never reads the live decode block being written here.
        if loc.numel() > 0:
            self.dev_views[slot].view(torch.uint8).index_copy_(
                0,
                loc.clamp_min(0).long(),
                cache_idx_k.view(torch.uint8),
            )

    def state_mem_kinds(self) -> list[str]:
        return [
            "VRAM" if slot == self.gpu_slot else "DRAM"
            for slot in range(self.layer_num)
        ]

    def state_buf_infos(self) -> tuple[list[int], list[int], list[int]]:
        token_bytes = self.head_dim * self.dtype.itemsize
        page_bytes = token_bytes * self.page_size
        data_ptrs: list[int] = []
        data_lens: list[int] = []
        item_lens: list[int] = []
        for slot in range(self.layer_num):
            buf = (
                self.gpu_buffers[slot]
                if slot == self.gpu_slot
                else self.host_buffers[slot]
            )
            data_ptrs.append(buf.data_ptr())
            data_lens.append(buf.nbytes)
            item_lens.append(page_bytes)
        return data_ptrs, data_lens, item_lens

    def ensure_cpu_indexer(self, replica_size: int | None = None) -> CPUDecodeIndexer:
        eff_replica = replica_size if replica_size is not None else self._replica_size
        if self._cpu_indexer is None:
            self._cpu_indexer = CPUDecodeIndexer(
                self.page_size,
                default_ahead_scoring="target_main",
                use_amx=False,
                use_avx512_topk=envs.SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK.get(),
                use_batch=True,
                replica_size=eff_replica,
            )
        return self._cpu_indexer

    def prepare_extend(
        self, forward_batch: ForwardBatch, req_to_token: torch.Tensor
    ) -> MiniMaxPrefillIndexBatch:
        self.active_batch = MiniMaxPrefillIndexBatch(
            forward_batch, req_to_token, self.page_size, self.device
        )
        self.active_staging_buf = None
        return self.active_batch

    def begin_extend_layer(
        self, layer_id: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.active_batch is None or self.is_gpu_layer(layer_id):
            self.active_staging_buf = None
            return None, None
        slot = self.layer_id_to_slot[layer_id]
        self.active_staging_buf = self.active_batch.begin_layer(
            id(self), slot, self.dev_views[slot], self.dtype, self.head_dim
        )
        return self.active_batch.idx_req_to_token, self.active_batch.idx_slot_ids

    def end_extend_layer(self, layer_id: int) -> None:
        self.active_staging_buf = None
        if self.active_batch is None or self.is_gpu_layer(layer_id):
            return
        slot = self.layer_id_to_slot[layer_id]
        self.active_batch.end_layer(id(self), slot)

    def finish_extend(self) -> None:
        self.active_staging_buf = None
        self.active_batch = None

    def prepare_decode(
        self,
        forward_batch: ForwardBatch,
        req_to_token: torch.Tensor,
        *,
        replica_size: int | None = None,
    ) -> None:
        self.finish_extend()
        if self._last_backup_event is not None:
            self._last_backup_event.synchronize()
            self._last_backup_event = None

        self.ensure_cpu_indexer(replica_size=replica_size)
        num_reqs = int(forward_batch.req_pool_indices.numel())
        self._num_reqs = num_reqs
        if forward_batch.seq_lens_cpu is not None:
            seq_cpu = forward_batch.seq_lens_cpu[:num_reqs].to(
                device="cpu", dtype=torch.int32
            )
        else:
            seq_cpu = forward_batch.seq_lens[:num_reqs].to(
                device="cpu", dtype=torch.int32
            )
        self._seq_lens_cpu = seq_cpu.contiguous()

        max_seq = int(self._seq_lens_cpu.max().item()) if num_reqs > 0 else 0
        max_pages = max(1, (max_seq + self.page_size - 1) // self.page_size)
        req_ids = forward_batch.req_pool_indices[:num_reqs].long()
        page_cols = (
            torch.arange(max_pages, device=req_to_token.device, dtype=torch.int64)
            * self.page_size
        )
        if num_reqs > 0 and page_cols[-1] < req_to_token.size(1):
            pages_dev = (
                req_to_token.index_select(0, req_ids).index_select(1, page_cols)
                // self.page_size
            ).to(torch.int32)
        elif num_reqs > 0:
            avail_pages = max(1, req_to_token.size(1) // self.page_size)
            sub_cols = page_cols[:avail_pages]
            pages_dev = torch.zeros(
                (num_reqs, max_pages),
                dtype=torch.int32,
                device=req_to_token.device,
            )
            pages_dev[:, :avail_pages] = (
                req_to_token.index_select(0, req_ids).index_select(1, sub_cols)
                // self.page_size
            ).to(torch.int32)
        else:
            pages_dev = torch.zeros((0, 1), dtype=torch.int32, device="cpu")
        self._page_table_cpu = pages_dev.to(
            device="cpu", dtype=torch.int32
        ).contiguous()

    def _score_single_layer_cpu(
        self,
        *,
        layer_id: int,
        q_cpu: torch.Tensor,
        row_slice: slice,
        local_rows: int,
        block_size: int,
        topk_blocks: int,
        init_blocks: int,
        local_blocks: int,
        scale_log2e: float,
        score_lse: bool,
    ) -> torch.Tensor:
        assert self._page_table_cpu is not None and self._seq_lens_cpu is not None
        cpu_idx = self.ensure_cpu_indexer()
        kernel_mod = _cpu_kernel(amx=False)
        host_keys = self.host_buffers[self.layer_id_to_slot[layer_id]]
        key_view = (
            host_keys.view(torch.uint8) if host_keys.element_size() == 1 else host_keys
        )
        need_lut = q_cpu.element_size() == 1 or host_keys.element_size() == 1
        fp8_for_lut = (
            self.dtype
            if self.dtype.itemsize == 1
            else (q_cpu.dtype if q_cpu.element_size() == 1 else None)
        )
        values = (
            _value_table(fp8_for_lut)
            if need_lut
            else torch.empty((0,), dtype=torch.float32, device="cpu")
        )
        q_in = (
            q_cpu.view(torch.uint8).contiguous()
            if q_cpu.element_size() == 1
            else q_cpu.contiguous()
        )
        valid_rows = max(0, min(self._num_reqs, row_slice.stop) - row_slice.start)
        pt_local = torch.zeros(
            (local_rows, max(1, self._page_table_cpu.size(1))),
            dtype=torch.int32,
            device="cpu",
        )
        lens_local = torch.zeros((local_rows,), dtype=torch.int32, device="cpu")
        if valid_rows > 0:
            pt_sub = self._page_table_cpu[
                row_slice.start : row_slice.start + valid_rows
            ]
            pt_local[:valid_rows, : pt_sub.size(1)].copy_(pt_sub)
            lens_local[:valid_rows].copy_(
                self._seq_lens_cpu[row_slice.start : row_slice.start + valid_rows]
            )
            if q_in.shape[0] < local_rows:
                q_pad = torch.zeros(
                    (local_rows, q_in.shape[1], q_in.shape[2]),
                    dtype=q_in.dtype,
                    device="cpu",
                )
                q_pad[: q_in.shape[0]].copy_(q_in)
                q_in = q_pad
        elif q_in.shape[0] != local_rows:
            q_in = torch.zeros(
                (local_rows, q_in.shape[1], q_in.shape[2]),
                dtype=q_in.dtype,
                device="cpu",
            )

        out_cpu = torch.full(
            (local_rows, topk_blocks), -1, dtype=torch.int32, device="cpu"
        )
        kernel_mod.minimax_block_topk(
            q_in,
            key_view,
            pt_local,
            lens_local,
            values,
            int(block_size),
            int(topk_blocks),
            int(init_blocks),
            int(local_blocks),
            float(scale_log2e),
            bool(score_lse),
            int(cpu_idx.num_threads),
            bool(cpu_idx.use_avx512_topk),
            out_cpu,
        )
        return out_cpu

    def _schedule_prefetch_blocks(
        self,
        *,
        forward_batch: ForwardBatch,
        ws: _MiniMaxMailboxWorkspace,
        prediction: IndexPrediction,
        row_slice: slice,
        target_layer_id: int,
        sparse_block_size: int,
    ) -> None:
        coord = self.coordinator_ref() if self.coordinator_ref is not None else None
        if coord is None or getattr(coord, "c4_prefetch_stream", None) is None:
            return
        slot = prediction.mailbox_slot
        assert slot is not None
        launch = partial(
            coord.prefetch_minimax_blocks,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            layer_id=target_layer_id,
            sparse_block_size=sparse_block_size,
            rows=row_slice,
            step_ctrl=ws.step_ctrl_dev,
            mailbox_sync=ws.mailbox_sync_dev,
            hist_indices=ws.hist_indices_dev[slot],
            dirty_meta=ws.dirty_meta_dev,
            slot_idx=slot,
            q_ready=prediction.d2h_done,
        )
        mode = getattr(coord, "c4_prefetch_mode", "legacy")
        if mode in ("oneshot", "delta"):
            prediction.deferred_prefetch = launch
        else:
            prediction.kv_prefetch_done = launch()

    def _predict_target_query(
        self,
        target: Any,
        attn_input: Any,
        positions: torch.Tensor | None,
        *,
        rows: slice | None,
        global_rows: int,
        fp8_attn_gemm: bool,
    ) -> torch.Tensor:
        if rows is not None:
            sliced = _slice_prediction_inputs(attn_input, positions, rows, global_rows)
            if sliced is not None:
                pred_q = target.predict_index_query(sliced[0], sliced[1])
            else:
                pred_q = target.predict_index_query(attn_input, positions)[rows]
        else:
            pred_q = target.predict_index_query(attn_input, positions)
        if fp8_attn_gemm:
            from sglang.srt.layers.attention.minimax_sparse.metadata import _quant_q_fp8

            pred_q = _quant_q_fp8(pred_q, target.attn.idx_q_scale_float)
        return pred_q

    def decode_topk(
        self,
        *,
        forward_batch: ForwardBatch,
        layer: Any,
        idx_q: torch.Tensor,
        block_size: int,
        topk_blocks: int,
        init_blocks: int,
        local_blocks: int,
        score_type: str,
        fp8_attn_gemm: bool = False,
        owner_attn: Any = None,
        attn_input: Any = None,
        positions: torch.Tensor | None = None,
        allow_cpu_in_graph: bool = False,
    ) -> torch.Tensor | None:
        """Compute or consume predicted `[1, batch_size, topk_blocks]` int32 block IDs.

        Returns ``None`` when ``layer`` is the GPU-resident first sparse layer
        (after staging/kicking lookahead prediction for subsequent offloaded layers
        when enabled), so the caller runs its native GPU indexer on ``gpu_slot``.
        """
        layer_id = int(layer.layer_id)
        gpu_first = self.is_gpu_layer(layer_id)
        replica_size = (
            getattr(owner_attn, "idx_replica_size", None)
            if owner_attn is not None
            else self._replica_size
        )
        cpu_idx = self.ensure_cpu_indexer(replica_size=replica_size)
        if self._page_table_cpu is None or self._seq_lens_cpu is None:
            raise RuntimeError(
                "MiniMaxIndexKeyCache.prepare_decode was not called before decode_topk"
            )

        global_rows = int(idx_q.shape[0])
        if global_rows == 0:
            if gpu_first:
                return None
            return torch.empty(
                (1, 0, topk_blocks), dtype=torch.int32, device=idx_q.device
            )

        shard = cpu_idx._shard_for(global_rows)
        if shard is not None:
            row_slice = shard.local_rows(global_rows)
            local_rows = shard.rows_per_rank(global_rows)
        else:
            row_slice = slice(0, global_rows)
            local_rows = global_rows

        prediction = IndexPrediction.take(forward_batch, layer_id)
        target_ref = (
            _next_target_ref(owner_attn, forward_batch)
            if attn_input is not None and positions is not None
            else None
        )
        target = target_ref() if target_ref is not None else None

        in_graph_active = prediction is not None and prediction.mailbox_slot is not None
        configured_mode = envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.get()
        if configured_mode not in ("baseline", "split", "fused", "in_graph"):
            raise ValueError(
                "SGLANG_DSV4_C4_INDEX_GRAPH_MODE expects baseline, split, "
                "fused or in_graph"
            )

        can_in_graph = (
            self.device.type == "cuda" or allow_cpu_in_graph
        ) and idx_q.shape[1] == 1
        graph_mode = "baseline"
        chain: tuple[tuple[int, int, float, bool], ...] = ()
        if (target is not None or in_graph_active) and (
            cpu_idx.ahead_scoring == "target_main"
        ):
            if in_graph_active:
                graph_mode = "in_graph"
            elif configured_mode == "in_graph" and target is not None and can_in_graph:
                chain = _collect_minimax_chain(
                    owner_attn, self, block_size, score_type, fp8_attn_gemm
                )
                if chain:
                    graph_mode = "in_graph"
            elif target is not None:
                graph_mode = (
                    configured_mode if configured_mode != "in_graph" else "fused"
                )

        q_scale = (layer.idx_q_scale_float or 1.0) if fp8_attn_gemm else 1.0
        k_scale = layer.idx_k_scale_float or 1.0
        scale_log2e = float((self.head_dim**-0.5) * _LOG2E * q_scale * k_scale)
        score_lse = score_type == "lse"

        # Path 1: in_graph persistent C++ mailbox worker (and/or GPU-first layer 0).
        if graph_mode == "in_graph" or gpu_first:
            if prediction is None and graph_mode == "in_graph":
                with _relaxed_cuda_capture_mode(self.device):
                    ws = _get_minimax_mailbox_workspace(
                        device=self.device,
                        cache=self,
                        global_rows=global_rows,
                        local_rows=local_rows,
                        topk_blocks=topk_blocks,
                        chain=chain,
                        q_dtype=idx_q.dtype,
                    )
                self._active_ws = ws
                if gpu_first and get_breakable_capture_recorder() is None:
                    step_seq, _, pt_local = ws.prepare_step(
                        page_table_cpu=self._page_table_cpu,
                        lengths_cpu=self._seq_lens_cpu,
                        row_slice=row_slice,
                        num_reqs=self._num_reqs,
                    )
                    ws.kick(
                        step_seq,
                        pt_local,
                        num_threads=cpu_idx.num_threads,
                        use_avx512_topk=cpu_idx.use_avx512_topk,
                        init_blocks=init_blocks,
                        local_blocks=local_blocks,
                        local_rank=cpu_idx._local_rank,
                        local_ranks=cpu_idx._local_ranks,
                    )

            ws = self._active_ws
            stage0_pred_q: torch.Tensor | None = None
            local_proj = (
                shard is not None
                and shard.world > 1
                and cpu_idx.options.local_prediction
                and (gpu_first or prediction is not None)
                and shard.rows_per_rank(global_rows) * (shard.world - 1) < global_rows
            )

            if target is not None and graph_mode == "in_graph":
                assert ws is not None
                next_slot = 0 if prediction is None else (prediction.mailbox_slot + 1)
                pred_q = self._predict_target_query(
                    target,
                    attn_input,
                    positions,
                    rows=row_slice if local_proj else None,
                    global_rows=global_rows,
                    fp8_attn_gemm=fp8_attn_gemm,
                )
                next_pred = IndexPrediction(
                    int(target.layer_id),
                    (pred_q, pred_q),
                    self.dtype,
                    False,
                    1.0,
                    mailbox_slot=next_slot,
                    global_rows=global_rows if local_proj else None,
                )
                if gpu_first or prediction is not None:
                    d2h_slice = (
                        slice(0, row_slice.stop - row_slice.start)
                        if local_proj
                        else row_slice
                    )
                    next_pred.d2h_done = ws.stage_query_d2h(
                        next_slot,
                        pred_q,
                        d2h_slice,
                        record_stream=(get_breakable_capture_recorder() is None),
                        emit_event=True,
                    )
                    forward_batch.index_prediction = next_pred
                    self._schedule_prefetch_blocks(
                        forward_batch=forward_batch,
                        ws=ws,
                        prediction=next_pred,
                        row_slice=row_slice,
                        target_layer_id=int(target.layer_id),
                        sparse_block_size=block_size,
                    )
                else:
                    forward_batch.index_prediction = next_pred
                    stage0_pred_q = pred_q
            elif target is not None and gpu_first:
                # GPU-first with non-in_graph lookahead schedule (fused/split/baseline/worker).
                pred_q = self._predict_target_query(
                    target,
                    attn_input,
                    positions,
                    rows=None,
                    global_rows=global_rows,
                    fp8_attn_gemm=fp8_attn_gemm,
                )
                self._stage_eager_prediction(
                    forward_batch=forward_batch,
                    target=target,
                    pred_q=pred_q,
                    row_slice=row_slice,
                    local_rows=local_rows,
                    block_size=block_size,
                    topk_blocks=topk_blocks,
                    init_blocks=init_blocks,
                    local_blocks=local_blocks,
                    score_type=score_type,
                    fp8_attn_gemm=fp8_attn_gemm,
                )

            if gpu_first:
                return None

            out_2d = torch.empty(
                (global_rows, topk_blocks), dtype=torch.int32, device=idx_q.device
            )
            local_out = (
                out_2d
                if shard is None
                else torch.empty(
                    (local_rows, topk_blocks), dtype=torch.int32, device=idx_q.device
                )
            )

            if prediction is None:
                # CPU-first bootstrap layer before predicted in_graph chain.
                idx_q_local = idx_q[row_slice].detach()

                def _run_bootstrap():
                    q_cpu = idx_q_local.to(device="cpu")
                    if stage0_pred_q is not None and ws is not None:
                        step_seq, has_scored, pt_local = ws.prepare_step(
                            page_table_cpu=self._page_table_cpu,
                            lengths_cpu=self._seq_lens_cpu,
                            row_slice=row_slice,
                            num_reqs=self._num_reqs,
                        )
                        if has_scored:
                            ws.stage_query_d2h(
                                0,
                                stage0_pred_q,
                                row_slice,
                                record_stream=True,
                                emit_event=False,
                            )
                        out_cpu = self._score_single_layer_cpu(
                            layer_id=layer_id,
                            q_cpu=q_cpu,
                            row_slice=row_slice,
                            local_rows=local_rows,
                            block_size=block_size,
                            topk_blocks=topk_blocks,
                            init_blocks=init_blocks,
                            local_blocks=local_blocks,
                            scale_log2e=scale_log2e,
                            score_lse=score_lse,
                        )
                        local_out.copy_(out_cpu, non_blocking=True)
                        ws.kick(
                            step_seq,
                            pt_local,
                            num_threads=cpu_idx.num_threads,
                            use_avx512_topk=cpu_idx.use_avx512_topk,
                            init_blocks=init_blocks,
                            local_blocks=local_blocks,
                            local_rank=cpu_idx._local_rank,
                            local_ranks=cpu_idx._local_ranks,
                        )
                    else:
                        out_cpu = self._score_single_layer_cpu(
                            layer_id=layer_id,
                            q_cpu=q_cpu,
                            row_slice=row_slice,
                            local_rows=local_rows,
                            block_size=block_size,
                            topk_blocks=topk_blocks,
                            init_blocks=init_blocks,
                            local_blocks=local_blocks,
                            scale_log2e=scale_log2e,
                            score_lse=score_lse,
                        )
                        local_out.copy_(out_cpu, non_blocking=True)

                if get_breakable_capture_recorder() is not None:
                    break_graph(_run_bootstrap)
                else:
                    _run_bootstrap()

                if forward_batch.index_prediction is not None and ws is not None:
                    self._schedule_prefetch_blocks(
                        forward_batch=forward_batch,
                        ws=ws,
                        prediction=forward_batch.index_prediction,
                        row_slice=row_slice,
                        target_layer_id=forward_batch.index_prediction.layer_id,
                        sparse_block_size=block_size,
                    )
            else:
                assert ws is not None and prediction.mailbox_slot is not None
                slot_idx = prediction.mailbox_slot
                is_last = target is None
                if self.device.type == "cuda":
                    main_stream = get_current_stream(self.device)
                    if prediction.d2h_done is not None:
                        main_stream.wait_event(prediction.d2h_done)
                        prediction.d2h_done = None
                    if is_last:
                        main_stream.wait_stream(_query_copy_stream(self.device))
                ws.wait_and_copy(slot_idx, local_out)
                prediction.operands = None
                if shard is not None:
                    shard.gather_into(out_2d, local_out)
                if (
                    self.device.type == "cuda"
                    and prediction.kv_prefetch_done is not None
                ):
                    get_current_stream(self.device).wait_event(
                        prediction.kv_prefetch_done
                    )
                    prediction.kv_prefetch_done = None
                if is_last and get_breakable_capture_recorder() is None:
                    ws.record_step_done(
                        get_current_stream(self.device)
                        if self.device.type == "cuda"
                        else None
                    )
                return out_2d.unsqueeze(0)

            if shard is not None:
                shard.gather_into(out_2d, local_out)
            return out_2d.unsqueeze(0)

        # Path 2: Non-in_graph modes (baseline / split / fused / worker / CPU device).
        next_pred_q: torch.Tensor | None = None
        if target is not None:
            next_pred_q = self._predict_target_query(
                target,
                attn_input,
                positions,
                rows=None,
                global_rows=global_rows,
                fp8_attn_gemm=fp8_attn_gemm,
            )
            if graph_mode == "baseline":
                self._stage_eager_prediction(
                    forward_batch=forward_batch,
                    target=target,
                    pred_q=next_pred_q,
                    row_slice=row_slice,
                    local_rows=local_rows,
                    block_size=block_size,
                    topk_blocks=topk_blocks,
                    init_blocks=init_blocks,
                    local_blocks=local_blocks,
                    score_type=score_type,
                    fp8_attn_gemm=fp8_attn_gemm,
                )
                next_pred_q = None

        out_2d = torch.empty(
            (global_rows, topk_blocks), dtype=torch.int32, device=idx_q.device
        )
        local_out = (
            out_2d
            if shard is None
            else torch.empty(
                (local_rows, topk_blocks), dtype=torch.int32, device=idx_q.device
            )
        )
        idx_q_local = idx_q[row_slice].detach()

        def _score_and_stage():
            if next_pred_q is not None and target is not None:
                self._stage_eager_prediction(
                    forward_batch=forward_batch,
                    target=target,
                    pred_q=next_pred_q,
                    row_slice=row_slice,
                    local_rows=local_rows,
                    block_size=block_size,
                    topk_blocks=topk_blocks,
                    init_blocks=init_blocks,
                    local_blocks=local_blocks,
                    score_type=score_type,
                    fp8_attn_gemm=fp8_attn_gemm,
                )
            if prediction is not None:
                fut: Future | None = prediction.history
                score_fn = prediction.score_at_target
                prediction.history = None
                prediction.score_at_target = None
                prediction.operands = None
                if fut is None and score_fn is not None:
                    if cpu_idx.ahead_scoring == "target_worker":
                        fut = _index_worker(self.device).submit(score_fn)
                    else:
                        out_cpu = score_fn()()
                        local_out.copy_(out_cpu, non_blocking=True)
                        return
                assert fut is not None
                out_cpu = fut.result()()
                local_out.copy_(out_cpu, non_blocking=True)
                return

            q_cpu = idx_q_local.to(device="cpu")
            out_cpu = self._score_single_layer_cpu(
                layer_id=layer_id,
                q_cpu=q_cpu,
                row_slice=row_slice,
                local_rows=local_rows,
                block_size=block_size,
                topk_blocks=topk_blocks,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                scale_log2e=scale_log2e,
                score_lse=score_lse,
            )
            local_out.copy_(out_cpu, non_blocking=True)

        if get_breakable_capture_recorder() is not None:
            break_graph(_score_and_stage)
        else:
            _score_and_stage()

        if shard is not None:
            shard.gather_into(out_2d, local_out)
        return out_2d.unsqueeze(0)

    def _stage_eager_prediction(
        self,
        *,
        forward_batch: ForwardBatch,
        target: Any,
        pred_q: torch.Tensor,
        row_slice: slice,
        local_rows: int,
        block_size: int,
        topk_blocks: int,
        init_blocks: int,
        local_blocks: int,
        score_type: str,
        fp8_attn_gemm: bool,
    ) -> None:
        cpu_idx = self.ensure_cpu_indexer()
        target_lid = int(target.layer_id)
        radix = target.attn
        q_scale = (radix.idx_q_scale_float or 1.0) if fp8_attn_gemm else 1.0
        k_scale = radix.idx_k_scale_float or 1.0
        t_scale_log2e = float((self.head_dim**-0.5) * _LOG2E * q_scale * k_scale)
        t_lse = score_type == "lse"

        q_sub = pred_q[row_slice].detach()
        if self.device.type == "cpu":
            q_host = q_sub.clone()
            q_ready_ev = None
        else:
            dev_mod = torch.get_device_module(self.device)
            cstream = _query_copy_stream(self.device)
            cstream.wait_stream(get_current_stream(self.device))
            q_host = torch.empty(
                q_sub.shape, dtype=q_sub.dtype, device="cpu", pin_memory=True
            )
            with dev_mod.stream(cstream):
                q_host.copy_(q_sub, non_blocking=True)
                q_ready_ev = cstream.record_event()
            q_sub.record_stream(cstream)

        def _score_target() -> Callable[[], torch.Tensor]:
            if q_ready_ev is not None:
                q_ready_ev.synchronize()
            started = perf_counter_ns()
            out_cpu = self._score_single_layer_cpu(
                layer_id=target_lid,
                q_cpu=q_host,
                row_slice=row_slice,
                local_rows=local_rows,
                block_size=block_size,
                topk_blocks=topk_blocks,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                scale_log2e=t_scale_log2e,
                score_lse=t_lse,
            )
            _ = perf_counter_ns() - started
            return lambda: out_cpu

        pred = IndexPrediction(target_lid, (pred_q, pred_q), self.dtype, False, 1.0)
        if cpu_idx.ahead_scoring == "early_worker":
            pred.history = _index_worker(self.device).submit(_score_target)
        else:
            pred.score_at_target = _score_target
        forward_batch.index_prediction = pred
