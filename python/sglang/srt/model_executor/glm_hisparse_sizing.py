"""Concurrency-based joint HBM sizing for hybrid linear (KDA/Mamba) + HiSparse DSA models.

Opt in via ``--hisparse-config '{"pool_mode": "auto", ...}'`` on hybrid linear +
DSA models such as GLM-5.3-Flash (``Glm5Next``). Instead of splitting HBM with a
static ``--mamba-full-memory-ratio`` wall and tying logical host capacity to
``device_tokens * host_to_device_ratio``, this solver jointly maximizes request
concurrency ``B`` across:
1. KDA/Mamba state slots (``max_mamba_cache_size``),
2. HiSparse DSA hot device KV buffers (``padded_buffer_size`` per request +
   prefill staging headroom on combined servers or PD decode prealloc slots),
3. KPool compressor request-tail buffers, and
4. Optional first-active-DSA-layer GPU-resident Index-K over the decoupled
   logical host token capacity (``hisparse_host_tokens``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.configs.model_config import (
    dsa_layer_skips_topk,
    get_dsa_index_head_dim,
    get_dsa_index_kpool,
    is_deepseek_dsa,
    use_glm_index_offload,
)
from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.mem_cache.allocation_sizing import get_mamba_tracking_slots
from sglang.srt.mem_cache.deepseek_v4_memory_pool import use_first_csa_gpu
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.mem_cache.sparsity import parse_hisparse_config
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import is_float4_e2m1fn_x2

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

logger = logging.getLogger(__name__)


def uses_glm_hisparse_auto_sizing(kvc: KVCacheConfigurator) -> bool:
    if (
        kvc.is_draft_worker
        or kvc.mambaish_config is None
        or kvc.is_hybrid_swa
        or get_memory().enable_unified_memory
        or not get_memory().enable_hisparse
        or not is_deepseek_dsa(kvc.model_config.hf_config)
    ):
        return False
    mode = parse_hisparse_config().sparse_extra_config.get("pool_mode", "ratio")
    if mode == "ratio":
        return False
    if mode != "auto":
        raise ValueError(
            f"GLM hybrid-linear HiSparse supports pool_mode 'ratio' or 'auto', got {mode!r}"
        )
    return True


@dataclass(frozen=True)
class GLMHiSparseAutoPlan:
    max_running_requests: int
    max_mamba_cache_size: int
    dsa_device_tokens: int
    hisparse_host_tokens: int
    mamba_bytes: int
    dsa_device_kv_bytes: int
    index_hbm_bytes: int
    kpool_tail_bytes: int


def compute_glm_hisparse_auto_plan(
    kvc: KVCacheConfigurator,
    budget_bytes: int,
    *,
    cap_tokens: int | None = None,
) -> GLMHiSparseAutoPlan:
    from sglang.srt.mem_cache.kv_cache_configurator import calculate_mla_kv_cache_dim

    sparse = parse_hisparse_config()
    extra = sparse.sparse_extra_config
    mode = extra.get("pool_mode", "ratio")
    if mode != "auto":
        raise ValueError(
            f"GLM hybrid-linear HiSparse auto sizing expects pool_mode='auto', got {mode!r}"
        )
    if not kvc.spec_algorithm.is_none() or not get_memory().disable_radix_cache:
        raise ValueError(
            "GLM HiSparse pool_mode='auto' requires --disable-radix-cache and "
            "no speculative decoding"
        )

    schedule = get_schedule()
    page_size = schedule.page_size
    device_buffer_size = sparse.device_buffer_size
    if (
        type(device_buffer_size) is not int
        or device_buffer_size <= 0
        or device_buffer_size % page_size != 0
    ):
        raise ValueError(
            f"HiSparse device_buffer_size ({device_buffer_size}) must be a positive "
            f"multiple of page_size ({page_size})"
        )

    hf_config = kvc.model_config.hf_config
    hf_text = getattr(kvc.model_config, "hf_text_config", hf_config)
    index_kpool = get_dsa_index_kpool(hf_config)
    raw_topk = getattr(hf_text, "index_topk", sparse.top_k)
    effective_topk = int(raw_topk) + (index_kpool - 1 if index_kpool > 1 else 0)
    if effective_topk <= 0 or device_buffer_size < effective_topk:
        raise ValueError(
            f"HiSparse device_buffer_size ({device_buffer_size}) must cover "
            f"effective top-k ({effective_topk})"
        )

    def _positive_int(name: str, default: int) -> int:
        val = extra.get(name, default)
        if type(val) is not int or val <= 0:
            raise ValueError(f"HiSparse {name} must be a positive integer")
        return val

    model_ctx = int(kvc.model_config.context_len)
    context_len = _positive_int("target_context_len", model_ctx)
    prompt_len = _positive_int("target_prompt_len", context_len)
    if not prompt_len <= context_len <= model_ctx:
        raise ValueError(
            "Require target_prompt_len <= target_context_len <= model context_len"
        )

    disagg_mode = get_disagg().disaggregation_mode
    staging = 0 if disagg_mode == "decode" else _positive_int("prefill_requests", 1)
    pre_alloc_size = kvc._req_pool_pre_alloc_size()

    # 1. KDA / Mamba per-slot & per-row HBM cost.
    mamba_cfg = kvc.mambaish_config
    assert mamba_cfg is not None
    all_mamba_layers = mamba_cfg.mamba2_cache_params.layers
    if kvc.pp_size > 1 and all_mamba_layers:
        max_stage_mamba_layers = max(
            sum(1 for i in all_mamba_layers if start <= i < end)
            for start, end in (
                get_pp_indices(
                    kvc.model_config.num_hidden_layers,
                    rank,
                    kvc.pp_size,
                )
                for rank in range(kvc.pp_size)
            )
        )
    else:
        max_stage_mamba_layers = len(all_mamba_layers)
    pp_layer_scale = max_stage_mamba_layers / max(len(all_mamba_layers), 1)
    fused_state_entry = kvc.fused_entry_bytes("mamba")
    per_req_mamba = (
        mamba_cfg.mamba2_cache_params.mamba_cache_per_req
        if fused_state_entry is None
        else fused_state_entry
    )
    stage_per_req = int(per_req_mamba * pp_layer_scale)
    extra_per_slot = int(kvc.extra_mamba_cache_bytes_per_req * pp_layer_scale)
    per_row_extra = int(kvc.extra_mamba_cache_bytes_per_request_row * pp_layer_scale)
    per_mamba_slot = stage_per_req + extra_per_slot

    mamba_ratio = kvc._calculate_mamba_ratio()
    if disagg_mode == "decode":
        tracking_slots = get_mamba_tracking_slots(
            extra_buffer=get_exec().mamba.enable_mamba_extra_buffer,
            overlap=not schedule.disable_overlap_schedule,
            lazy=False,
        )
        slots_per_req = max(mamba_ratio, 1 + tracking_slots)
    else:
        slots_per_req = mamba_ratio

    # 2. HiSparse DSA hot device KV, KPool tail, and optional GPU-first Index-K cost.
    local_dsa_layer_ids = [
        i
        for i in mamba_cfg.full_attention_layer_ids
        if kvc.layer_info.start_layer <= i < kvc.layer_info.end_layer
    ]
    num_dsa_layers = len(local_dsa_layer_ids)
    num_active_dsa_layers = sum(
        not dsa_layer_skips_topk(hf_config, lid) for lid in local_dsa_layer_ids
    )
    kv_elem_size = torch._utils._element_size(kvc.kv_cache_dtype)
    mla_per_layer_bytes = (
        calculate_mla_kv_cache_dim(
            model_config=kvc.model_config,
            kv_cache_dtype=kvc.kv_cache_dtype,
        )
        * kv_elem_size
    )
    mla_kv_cell_size = mla_per_layer_bytes * num_dsa_layers
    if is_float4_e2m1fn_x2(kvc.kv_cache_dtype):
        scale_block_size = 16
        mla_kv_cell_size = (mla_kv_cell_size // 2) + (
            (
                (kvc.model_config.kv_lora_rank + kvc.model_config.qk_rope_head_dim)
                // scale_block_size
            )
            * num_dsa_layers
            * kv_elem_size
        )

    padded_buffer_size = device_buffer_size + page_size
    peak_prefill_extra = max(0, ceil_align(prompt_len, page_size) - padded_buffer_size)
    logical_per_req = ceil_align(context_len, page_size) + page_size

    index_head_dim = get_dsa_index_head_dim(hf_config)
    offload_index = use_glm_index_offload(hf_config, kvc.server_args)
    device_str = getattr(kvc, "device", None) or getattr(
        kvc.server_args, "device", "cpu"
    )
    if offload_index:
        hbm_index_layers = (
            1 if (use_first_csa_gpu(device_str) and num_active_dsa_layers > 0) else 0
        )
    else:
        hbm_index_layers = num_active_dsa_layers

    index_bytes_per_entry = DSATokenToKVPool.index_bytes_per_token_for(
        index_head_dim,
        get_exec().kernel.enable_fp4_indexer
        or get_exec().kernel.enable_dsa_fp4_indexer,
    )
    index_page_row_bytes = (page_size // index_kpool) * index_bytes_per_entry

    kpool_compress = bool(getattr(hf_text, "index_kpool_compress", index_kpool > 1))
    kpool_tail_per_row = (
        2 * num_dsa_layers * index_kpool * index_head_dim * 2
        if (index_kpool > 1 and kpool_compress)
        else 0
    )

    def _plan_for(reqs: int) -> GLMHiSparseAutoPlan:
        req_slots = reqs + (pre_alloc_size if disagg_mode == "decode" else 0)
        mamba_slots = req_slots * slots_per_req
        mamba_b = (mamba_slots + 1) * per_mamba_slot + (
            reqs + pre_alloc_size + 1
        ) * per_row_extra

        if disagg_mode == "decode":
            dsa_tokens = (reqs + pre_alloc_size) * padded_buffer_size
        else:
            dsa_tokens = (
                reqs * padded_buffer_size + min(reqs, staging) * peak_prefill_extra
            )
        dsa_tokens = ceil_align(dsa_tokens, page_size)
        dsa_kv_b = (dsa_tokens + page_size) * mla_kv_cell_size

        host_tokens = ceil_align(
            max(dsa_tokens, logical_per_req * (reqs + pre_alloc_size)),
            page_size,
        )
        if hbm_index_layers > 0:
            num_index_pages = (host_tokens + page_size + 1) // page_size
            idx_b = hbm_index_layers * num_index_pages * index_page_row_bytes
        else:
            idx_b = 0

        tail_b = (reqs + pre_alloc_size + 1) * kpool_tail_per_row
        return GLMHiSparseAutoPlan(
            max_running_requests=reqs,
            max_mamba_cache_size=mamba_slots,
            dsa_device_tokens=dsa_tokens,
            hisparse_host_tokens=host_tokens,
            mamba_bytes=mamba_b,
            dsa_device_kv_bytes=dsa_kv_b,
            index_hbm_bytes=idx_b,
            kpool_tail_bytes=tail_b,
        )

    tok_caps = [c for c in (schedule.max_total_tokens, cap_tokens) if c is not None]
    tok_cap = min(tok_caps) if tok_caps else None

    def _fits(plan: GLMHiSparseAutoPlan) -> bool:
        total_b = (
            plan.mamba_bytes
            + plan.dsa_device_kv_bytes
            + plan.index_hbm_bytes
            + plan.kpool_tail_bytes
        )
        if total_b > budget_bytes:
            return False
        if tok_cap is not None and plan.dsa_device_tokens > tok_cap:
            return False
        return True

    if schedule.max_running_requests is not None:
        upper = max(1, schedule.max_running_requests // kvc.attn_dp_size)
    else:
        upper = 4096

    if schedule.max_mamba_cache_size is not None:
        explicit_mamba_slots = max(1, schedule.max_mamba_cache_size // kvc.attn_dp_size)
        mamba_req_cap = explicit_mamba_slots // slots_per_req - (
            pre_alloc_size if disagg_mode == "decode" else 0
        )
        if mamba_req_cap <= 0:
            raise RuntimeError(
                f"Explicit --max-mamba-cache-size={schedule.max_mamba_cache_size} "
                f"is too small for slots_per_req={slots_per_req} and "
                f"pre_alloc_size={pre_alloc_size}."
            )
        upper = min(upper, mamba_req_cap)

    min_plan = _plan_for(1)
    if not _fits(min_plan):
        needed_gb = (
            min_plan.mamba_bytes
            + min_plan.dsa_device_kv_bytes
            + min_plan.index_hbm_bytes
            + min_plan.kpool_tail_bytes
        ) / (1 << 30)
        raise RuntimeError(
            f"Not enough GPU HBM for even 1 request under GLM HiSparse pool_mode='auto': "
            f"need {needed_gb:.2f} GB (KDA={min_plan.mamba_bytes / (1 << 20):.1f} MB, "
            f"DSA_KV={min_plan.dsa_device_kv_bytes / (1 << 20):.1f} MB, "
            f"GPU_IndexK={min_plan.index_hbm_bytes / (1 << 20):.1f} MB), "
            f"budget={budget_bytes / (1 << 30):.2f} GB."
        )

    low, high = 1, upper
    while low < high:
        mid = (low + high + 1) // 2
        if _fits(_plan_for(mid)):
            low = mid
        else:
            high = mid - 1

    if get_parallel().pp_size > 1 and torch.distributed.is_initialized():
        tensor = torch.tensor(low, dtype=torch.int64)
        torch.distributed.all_reduce(
            tensor,
            op=torch.distributed.ReduceOp.MIN,
            group=get_parallel().world_group.cpu_group,
        )
        low = int(tensor.item())

    return _plan_for(low)


def solve_glm_hisparse_auto_config(
    kvc: KVCacheConfigurator,
    budget_bytes: int,
    *,
    cap_tokens: int | None = None,
) -> MemoryPoolConfig:
    plan = compute_glm_hisparse_auto_plan(kvc, budget_bytes, cap_tokens=cap_tokens)
    get_context().override(
        "mamba_pool.glm_hisparse_auto",
        max_mamba_cache_size=plan.max_mamba_cache_size,
    )
    logger.info(
        "GLM HiSparse joint HBM sizing (pool_mode='auto'): max_running_requests=%d, "
        "max_mamba_cache_size=%d (%.2f GB), dsa_device_tokens=%d (%.2f GB), "
        "hisparse_host_tokens=%d, gpu_index_k=%.2f GB, budget=%.2f GB",
        plan.max_running_requests,
        plan.max_mamba_cache_size,
        plan.mamba_bytes / (1 << 30),
        plan.dsa_device_tokens,
        plan.dsa_device_kv_bytes / (1 << 30),
        plan.hisparse_host_tokens,
        plan.index_hbm_bytes / (1 << 30),
        budget_bytes / (1 << 30),
    )
    return MemoryPoolConfig(
        max_total_num_tokens=plan.dsa_device_tokens,
        max_running_requests=plan.max_running_requests,
        hisparse_host_tokens=plan.hisparse_host_tokens,
    )
