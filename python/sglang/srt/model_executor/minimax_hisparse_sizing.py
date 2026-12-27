"""Joint request-based and shared-arena HBM sizing for MiniMax-M3.1 HiSparse.

Eliminates the static two-pool wall between ``dense_pool`` (full-context KV for
dense attention layers) and ``HiSparseMHAMainPool`` (hot working-set KV for
sparse attention layers) when index-K is offloaded to host DRAM:

* ``pool_mode="auto"`` solves optimal request concurrency ``B`` so ``dense_pool``
  (``hisparse_host_tokens``) and ``HiSparseMHAMainPool`` (``max_total_num_tokens``)
  exhaust the GPU HBM budget simultaneously for ``target_context_len``.
* ``pool_mode="shared"`` backs ``dense_pool`` and ``HiSparseMHAMainPool`` with a
  single stripe-aliased physical HBM arena (``MiniMaxSharedMHAStorage``) whose
  convertible blocks transfer dynamically in free-list metadata between the two
  allocators without moving live KV bytes or altering per-layer buffer pointers.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import (
    get_minimax_sparse_attention_config,
    get_minimax_sparse_disable_value_layer_ids,
    get_minimax_sparse_layer_ids,
    is_minimax_sparse,
    use_minimax_index_offload,
    uses_minimax_m3_packed_nvfp4_kv,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.deepseek_v4_memory_pool import use_first_csa_gpu
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseMHAMainPool
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    get_minimax_sparse_index_dtype,
)
from sglang.srt.mem_cache.sparsity import parse_hisparse_config
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import m3_fp8_attn_gemm_enabled
from sglang.srt.utils.common import ceil_align, ceil_div

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MiniMaxSharedLayout:
    """Two-role stripe layout aliasing ``dense_pool`` (role 0) and ``main_pool`` (role 1).

    Both pools share identical single-layer K/V page byte geometry
    ``[page_size, head_num, head_dim]``. Let ``M = min(num_dense, num_sparse)``
    and ``Q = ceil_div(max(num_dense, num_sparse), M)``. Each of the ``2 * M``
    stripes (``M`` for K, ``M`` for V) contains ``Q`` sub-lanes of width
    ``H = total_blocks + 2`` pages:

    * Column ``0`` of sub-lane ``0`` is the full-stripe role's padding sink (page 0).
    * Column ``1`` of each sub-lane ``q`` is the sub-lane role's padding sink (page 0).
    * Columns ``2 .. total_blocks + 1`` across ``q = 0 .. Q - 1`` are the
      ``total_blocks`` convertible physical blocks ``b = 0 .. total_blocks - 1``.
    """

    counts: tuple[int, int]
    layers: tuple[int, int]
    page_size: int
    page_bytes: int

    def __post_init__(self) -> None:
        if min(self.layers) < 1:
            raise ValueError(
                f"MiniMaxSharedLayout requires positive dense and sparse layers, got {self.layers}"
            )
        if self.page_size <= 0 or self.page_bytes <= 0:
            raise ValueError(
                "MiniMaxSharedLayout requires positive page_size and page_bytes"
            )

    @property
    def dense_is_wide(self) -> bool:
        """True when ``num_dense <= num_sparse`` so role 0 spans full stripes."""
        return self.layers[0] <= self.layers[1]

    @property
    def wide_role(self) -> int:
        return 0 if self.dense_is_wide else 1

    @property
    def narrow_role(self) -> int:
        return 1 if self.dense_is_wide else 0

    @property
    def num_layer_stripes(self) -> int:
        return min(self.layers)

    @property
    def sublanes(self) -> int:
        return ceil_div(max(self.layers), min(self.layers))

    @property
    def total_blocks(self) -> int:
        return self.counts[0] + self.counts[1]

    @property
    def sublane_pages(self) -> int:
        # Column 0 = wide sink (q == 0), Column 1 = narrow sink, Columns 2..K+1 = data blocks.
        return self.total_blocks + 2

    @property
    def stripe_pages(self) -> int:
        return self.sublanes * self.sublane_pages

    @property
    def stripe_bytes(self) -> int:
        return self.stripe_pages * self.page_bytes

    @property
    def nbytes(self) -> int:
        # 2 * num_layer_stripes planes (K stripes followed by V stripes).
        return 2 * self.num_layer_stripes * self.stripe_bytes

    @property
    def pages_per_block(self) -> tuple[int, int]:
        if self.dense_is_wide:
            return (self.sublanes, 1)
        return (1, self.sublanes)

    def virtual_pages(self, role: int) -> int:
        """Highest addressable page index (1-based; page 0 is the padding sink)."""
        if role == self.wide_role:
            return self.stripe_pages - 1
        return self.total_blocks

    def virtual_tokens(self, role: int) -> int:
        return self.virtual_pages(role) * self.page_size

    def block_page_ids(self, role: int, block: int) -> list[int]:
        if role == self.wide_role:
            h = self.sublane_pages
            return [q * h + (block + 2) for q in range(self.sublanes)]
        return [block + 1]

    def page_blocks(self, role: int, pages: torch.Tensor) -> torch.Tensor:
        """Map valid data page IDs of ``role`` to owning block indices ``[0, K)``."""
        if role == self.wide_role:
            h = self.sublane_pages
            sublane = torch.div(pages, h, rounding_mode="floor")
            return pages - sublane * h - 2
        return pages - 1

    def sort_pages(self, role: int, pages: torch.Tensor) -> torch.Tensor:
        """Pack all ``Q`` sub-lane pages of each block contiguously in free-list order."""
        if pages.numel() <= 1:
            return pages
        if role != self.wide_role or self.sublanes == 1:
            return torch.sort(pages)[0]
        h = self.sublane_pages
        q_cnt = self.sublanes
        sublane = torch.div(pages, h, rounding_mode="floor")
        block = pages - sublane * h - 2
        keys = block * q_cnt + sublane
        return pages[torch.argsort(keys)]

    @classmethod
    def plan(
        cls,
        layers: tuple[int, int],
        page_size: int,
        page_bytes: int,
        demand_pages: tuple[int, int],
    ) -> MiniMaxSharedLayout:
        probe = cls((0, 0), layers, page_size, page_bytes)
        counts = (
            ceil_div(demand_pages[0], probe.pages_per_block[0]),
            ceil_div(demand_pages[1], probe.pages_per_block[1]),
        )
        return cls(counts, layers, page_size, page_bytes)


class _SharedMHATokenToKVPool(MHATokenToKVPool):
    """``MHATokenToKVPool`` backed by pre-sliced views into ``MiniMaxSharedMHAStorage``."""

    def __init__(
        self,
        *,
        shared_kv_views: tuple[list[torch.Tensor], list[torch.Tensor]],
        **kwargs,
    ):
        self._shared_kv_views = shared_kv_views
        super().__init__(**kwargs)

    def _create_buffers_normal(self):
        k_views, v_views = self._shared_kv_views
        k_shape, v_shape = self._kv_buffer_shapes()
        self.k_buffer = [t.view(*k_shape) for t in k_views]
        self.v_buffer = [t.view(*v_shape) for t in v_views]


class _SharedHiSparseMHAMainPool(HiSparseMHAMainPool):
    """``HiSparseMHAMainPool`` backed by pre-sliced views into ``MiniMaxSharedMHAStorage``."""

    def __init__(
        self,
        *,
        shared_kv_views: tuple[list[torch.Tensor], list[torch.Tensor]],
        **kwargs,
    ):
        self._shared_kv_views = shared_kv_views
        super().__init__(**kwargs)

    def _create_buffers_normal(self):
        k_views, v_views = self._shared_kv_views
        k_shape, v_shape = self._kv_buffer_shapes()
        self.k_buffer = [t.view(*k_shape) for t in k_views]
        self.v_buffer = [t.view(*v_shape) for t in v_views]


class MiniMaxSharedMHAStorage:
    """Shared physical KV arena and dynamic block broker for MiniMax HiSparse."""

    def __init__(
        self,
        layout: MiniMaxSharedLayout,
        *,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        device: str | torch.device,
        live_limit: int | None = None,
        memory_saver_adapter: Any = None,
        custom_mem_pool: Any = None,
    ) -> None:
        self.layout = layout
        self.dtype = dtype
        self.store_dtype = torch.uint8 if dtype.itemsize == 1 else dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.device = device
        self.live_limit = (
            int(live_limit)
            if live_limit is not None
            else layout.total_blocks * layout.pages_per_block[0] * layout.page_size
        )
        region_ctx = (
            memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE)
            if memory_saver_adapter is not None
            else nullcontext()
        )
        pool_ctx = (
            torch.cuda.use_mem_pool(custom_mem_pool)
            if custom_mem_pool is not None
            else nullcontext()
        )
        with region_ctx, pool_ctx:
            self.storage = torch.zeros(layout.nbytes, dtype=torch.uint8, device=device)
        self.mem_usage = self.storage.nbytes / (1 << 30)
        self.transfers = 0
        self.last_shortfall: str | None = None
        self.pools: tuple[Any, Any] | None = None
        self.owners: list[int] = []

        num_blocks = layout.total_blocks
        self._block_pages = tuple(
            torch.tensor(
                [layout.block_page_ids(role, b) for b in range(num_blocks)],
                dtype=torch.int64,
                device=device,
            )
            if num_blocks > 0
            else torch.empty(
                (0, layout.pages_per_block[role]), dtype=torch.int64, device=device
            )
            for role in range(2)
        )

    def virtual_tokens(self, role: int) -> int:
        return self.layout.virtual_tokens(role)

    def _role_kv_views(
        self, role: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        layout = self.layout
        num_layers = layout.layers[role]
        m_stripes = layout.num_layer_stripes
        stripe_bytes = layout.stripe_bytes
        page_bytes = layout.page_bytes
        h_pages = layout.sublane_pages

        k_views: list[torch.Tensor] = []
        v_views: list[torch.Tensor] = []
        if role == layout.wide_role:
            total_pages = layout.stripe_pages
            span_bytes = total_pages * page_bytes
            for idx in range(num_layers):
                k_off = idx * stripe_bytes
                v_off = (m_stripes + idx) * stripe_bytes
                k_views.append(
                    self.storage.narrow(0, k_off, span_bytes).view(self.store_dtype)
                )
                v_views.append(
                    self.storage.narrow(0, v_off, span_bytes).view(self.store_dtype)
                )
        else:
            # Narrow role views (total_blocks + 1) pages starting at col 1 of sub-lane q.
            total_pages = layout.total_blocks + 1
            span_bytes = total_pages * page_bytes
            for idx in range(num_layers):
                stripe_idx = idx % m_stripes
                sublane_idx = idx // m_stripes
                sub_off = (sublane_idx * h_pages + 1) * page_bytes
                k_off = stripe_idx * stripe_bytes + sub_off
                v_off = (m_stripes + stripe_idx) * stripe_bytes + sub_off
                k_views.append(
                    self.storage.narrow(0, k_off, span_bytes).view(self.store_dtype)
                )
                v_views.append(
                    self.storage.narrow(0, v_off, span_bytes).view(self.store_dtype)
                )
        return k_views, v_views

    def build_pools(
        self,
        *,
        dense_layer_ids: list[int],
        sparse_layer_ids: list[int],
        start_layer: int,
        end_layer: int,
        enable_memory_saver: bool,
    ) -> tuple[MHATokenToKVPool, HiSparseMHAMainPool]:
        if (len(dense_layer_ids), len(sparse_layer_ids)) != self.layout.layers:
            raise ValueError(
                "MiniMaxSharedMHAStorage layer counts mismatch: "
                f"expected {self.layout.layers}, got {(len(dense_layer_ids), len(sparse_layer_ids))}"
            )
        dense_pool = _SharedMHATokenToKVPool(
            shared_kv_views=self._role_kv_views(0),
            size=self.layout.virtual_tokens(0),
            page_size=self.layout.page_size,
            dtype=self.dtype,
            head_num=self.head_num,
            head_dim=self.head_dim,
            layer_num=len(dense_layer_ids),
            device=str(self.device),
            enable_memory_saver=enable_memory_saver,
            start_layer=start_layer,
            end_layer=start_layer + len(dense_layer_ids),
        )
        main_pool = _SharedHiSparseMHAMainPool(
            shared_kv_views=self._role_kv_views(1),
            size=self.layout.virtual_tokens(1),
            page_size=self.layout.page_size,
            dtype=self.dtype,
            head_num=self.head_num,
            head_dim=self.head_dim,
            layer_num=len(sparse_layer_ids),
            device=str(self.device),
            enable_memory_saver=enable_memory_saver,
            start_layer=sparse_layer_ids[0],
            end_layer=end_layer,
        )
        return dense_pool, main_pool

    def bind(self, logical_allocator: Any, hisparse_allocator: Any) -> None:
        self.pools = (logical_allocator, hisparse_allocator)
        for role, pool in enumerate(self.pools):
            pool.need_sort = True
            pool.page_sort_fn = partial(self.layout.sort_pages, role)
        self.reset()

    def reset(self) -> None:
        assert self.pools is not None
        self.owners = [
            role for role, count in enumerate(self.layout.counts) for _ in range(count)
        ]
        for role, pool in enumerate(self.pools):
            owned = [b for b, owner in enumerate(self.owners) if owner == role]
            if owned:
                pages = self._block_pages[role][owned].reshape(-1)
                if int(pages.max().item()) > pool.num_pages:
                    raise ValueError(
                        "Shared MiniMax HiSparse page ID exceeds allocator span"
                    )
                pool.free_pages = pages.to(device=pool.device)
            else:
                pool.free_pages = torch.empty(
                    (0,), dtype=torch.int64, device=pool.device
                )
            if hasattr(pool, "staged_pages"):
                pool.staged_pages = []
                pool.num_staged_pages = 0
                pool._staged_guard_event = None

    def capacity(self, role: int) -> int:
        assert self.pools is not None
        return (
            self.owners.count(role)
            * self.layout.pages_per_block[role]
            * self.pools[role].page_size
        )

    def full_headroom(self) -> int:
        assert self.pools is not None
        used = self.capacity(0) - self.pools[0].available_size()
        return max(0, self.live_limit - used)

    def available_extend_tokens(self) -> int:
        """Maximum simultaneous ``alloc_extend`` token count achievable via block transfer."""
        assert self.pools is not None
        p = self.layout.page_size
        headroom = (self.full_headroom() // p) * p
        if headroom <= 0:
            return 0
        free0 = self.pools[0].available_size()
        free1 = self.pools[1].available_size()
        s0 = self.layout.pages_per_block[0] * p
        s1 = self.layout.pages_per_block[1] * p

        lo = 0
        hi = headroom // p
        while lo < hi:
            mid = (lo + hi + 1) // 2
            x = mid * p
            def0 = ceil_div(max(0, x - free0), s0)
            def1 = ceil_div(max(0, x - free1), s1)
            sur0 = max(0, (free0 - x) // s0)
            sur1 = max(0, (free1 - x) // s1)
            if sur0 + sur1 >= def0 + def1:
                lo = mid
            else:
                hi = mid - 1
        return lo * p

    def ensure(self, dense: int = 0, sparse: int = 0) -> bool:
        """Ensure ``dense`` and ``sparse`` free tokens simultaneously, transferring
        whole free blocks between ``logical_attn_allocator`` and ``hisparse_attn_allocator``."""
        assert self.pools is not None
        self.last_shortfall = None
        demand = (dense, sparse)
        free = [pool.available_size() for pool in self.pools]
        if dense > self.full_headroom():
            self.last_shortfall = "dense_live_limit"
            return False
        if demand[0] <= free[0] and demand[1] <= free[1]:
            return True

        per = self.layout.pages_per_block
        deficits: list[int] = []
        surplus: list[int] = []
        for role, pool in enumerate(self.pools):
            size = per[role] * pool.page_size
            spare = (free[role] - demand[role]) // size
            deficits.extend([role] * max(0, -spare))
            surplus.append(max(0, spare))
        if sum(surplus) < len(deficits):
            names = "_".join(("dense", "sparse")[r] for r in sorted(set(deficits)))
            self.last_shortfall = f"shared_blocks_{names}"
            return False

        if self.storage.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cannot transfer MiniMax shared HiSparse blocks during CUDA graph capture"
            )

        num_blocks = len(self.owners)
        sorted_free: list[torch.Tensor] = []
        page_block_ids: list[torch.Tensor] = []
        free_counts: list[list[int]] = []
        for role, pool in enumerate(self.pools):
            pool.merge_and_sort_free()
            fp = self.layout.sort_pages(role, pool.free_pages)
            if fp.numel() > 1 and bool((fp[1:] == fp[:-1]).any().item()):
                raise RuntimeError(
                    "Duplicate free pages in MiniMax shared HiSparse arena"
                )
            blocks = self.layout.page_blocks(role, fp)
            counts = (
                torch.bincount(blocks, minlength=num_blocks).tolist()
                if fp.numel()
                else [0] * num_blocks
            )
            sorted_free.append(fp)
            page_block_ids.append(blocks)
            free_counts.append(counts)

        updates: list[tuple[int, int, int]] = []
        for block in reversed(range(num_blocks)):
            donor = self.owners[block]
            if not surplus[donor] or free_counts[donor][block] != per[donor]:
                continue
            updates.append((block, donor, deficits.pop()))
            surplus[donor] -= 1
            if not deficits:
                break
        if deficits:
            self.last_shortfall = "shared_fragmentation"
            return False

        remove_blocks: tuple[list[int], list[int]] = ([], [])
        add_blocks: tuple[list[int], list[int]] = ([], [])
        for block, donor, recipient in updates:
            self.owners[block] = recipient
            remove_blocks[donor].append(block)
            add_blocks[recipient].append(block)

        for role, pool in enumerate(self.pools):
            fp = sorted_free[role]
            if remove_blocks[role]:
                rm = torch.tensor(
                    remove_blocks[role], dtype=torch.int64, device=fp.device
                )
                fp = fp[~torch.isin(page_block_ids[role], rm)]
            if add_blocks[role]:
                added = (
                    self._block_pages[role][add_blocks[role]]
                    .reshape(-1)
                    .to(device=fp.device)
                )
                fp = self.layout.sort_pages(role, torch.cat((fp, added)))
            pool.free_pages = fp

        self.transfers += len(updates)
        return True


def uses_minimax_hisparse_request_sizing(kvc: KVCacheConfigurator) -> bool:
    if kvc.is_draft_worker:
        return False
    if not is_minimax_sparse(kvc.model_config.hf_config):
        return False
    if uses_minimax_m3_packed_nvfp4_kv(
        kvc.model_config.quantization,
        speculative_algorithm=get_spec().speculative_algorithm,
    ):
        return False
    if not get_memory().enable_hisparse:
        return False
    mode = parse_hisparse_config().sparse_extra_config.get("pool_mode", "ratio")
    return mode != "ratio"


@dataclass(frozen=True)
class MiniMaxHiSparsePlan:
    pool_mode: str
    base_requests: int
    max_running_requests: int
    sparse_device_tokens: int
    hisparse_host_tokens: int
    dense_virtual_tokens: int
    shared_blocks: tuple[int, int] | None
    main_kv_bytes: int
    index_hbm_bytes: int
    prefill_staging_bytes: int
    metadata_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.main_kv_bytes
            + self.index_hbm_bytes
            + self.prefill_staging_bytes
            + self.metadata_bytes
        )


def compute_minimax_hisparse_plan(
    kvc: KVCacheConfigurator,
    budget_bytes: int,
    *,
    cap_tokens: int | None = None,
) -> MiniMaxHiSparsePlan:
    sparse_cfg = parse_hisparse_config()
    extra = sparse_cfg.sparse_extra_config
    mode = extra.get("pool_mode", "ratio")
    if mode not in ("auto", "shared"):
        raise ValueError(
            f"MiniMax HiSparse pool_mode must be 'ratio', 'auto', or 'shared', got {mode!r}"
        )
    if not get_memory().disable_radix_cache:
        raise ValueError(
            f"MiniMax HiSparse pool_mode={mode!r} requires --disable-radix-cache."
        )

    disagg_mode = get_disagg().disaggregation_mode
    if disagg_mode not in ("null", "decode"):
        raise ValueError(
            f"MiniMax HiSparse pool_mode={mode!r} is only supported on standalone "
            f"or PD decode servers, got disaggregation_mode={disagg_mode!r}."
        )
    if mode == "shared" and get_parallel().pp_size != 1:
        raise ValueError("MiniMax shared HiSparse requires PP=1.")

    def _positive_int(name: str, default: int) -> int:
        val = extra.get(name, default)
        if type(val) is not int or val <= 0:
            raise ValueError(
                f"MiniMax HiSparse {name} must be a positive integer, got {val!r}"
            )
        return val

    page_size = kvc.pool_page_size
    context_limit = int(kvc.model_config.context_len)
    target_context = _positive_int("target_context_len", context_limit)
    target_prompt = _positive_int("target_prompt_len", target_context)
    if not target_prompt <= target_context <= context_limit:
        raise ValueError(
            "Require target_prompt_len <= target_context_len <= model context_len "
            f"({target_prompt=}, {target_context=}, {context_limit=})."
        )
    min_context = _positive_int("min_context_len", target_context)
    if min_context > target_context:
        raise ValueError("Require min_context_len <= target_context_len.")
    if mode != "shared" and min_context != target_context:
        raise ValueError("HiSparse min_context_len requires pool_mode 'shared'.")

    staging = 0 if disagg_mode == "decode" else _positive_int("prefill_requests", 1)
    device_buffer_size = sparse_cfg.device_buffer_size
    if (
        type(device_buffer_size) is not int
        or device_buffer_size <= 0
        or device_buffer_size % page_size != 0
    ):
        raise ValueError(
            f"HiSparse device_buffer_size={device_buffer_size!r} must be a positive "
            f"multiple of page_size={page_size}."
        )
    if sparse_cfg.top_k > device_buffer_size:
        raise ValueError(
            f"HiSparse device_buffer_size={device_buffer_size} must cover top_k={sparse_cfg.top_k}."
        )

    hf_config = kvc.model_config.hf_config
    mm_sparse_cfg = get_minimax_sparse_attention_config(hf_config)
    dense_layer_ids, sparse_layer_ids = get_minimax_sparse_layer_ids(mm_sparse_cfg)
    disable_value_ids = set(get_minimax_sparse_disable_value_layer_ids(mm_sparse_cfg))

    local_dense = [
        lid
        for lid in dense_layer_ids
        if kvc.layer_info.start_layer <= lid < kvc.layer_info.end_layer
    ]
    local_sparse = [
        lid
        for lid in sparse_layer_ids
        if kvc.layer_info.start_layer <= lid < kvc.layer_info.end_layer
    ]
    num_dense = len(local_dense)
    num_sparse = len(local_sparse)
    num_k_only = sum(1 for lid in local_sparse if lid in disable_value_ids)
    num_kv_idx = num_sparse - num_k_only

    kv_heads = kvc.model_config.get_num_kv_heads(get_parallel().attn_tp_size)
    head_dim = kvc.model_config.head_dim
    kv_elem_size = torch._utils._element_size(kvc.kv_cache_dtype)
    single_plane_page_bytes = page_size * kv_heads * head_dim * kv_elem_size
    main_layer_token_bytes = 2 * kv_heads * head_dim * kv_elem_size

    idx_head_dim = int(mm_sparse_cfg["sparse_index_dim"])
    idx_dtype = get_minimax_sparse_index_dtype(
        fp8_attn_gemm=m3_fp8_attn_gemm_enabled(resolving_view(kvc.server_args)),
        kv_cache_dtype=kvc.kv_cache_dtype,
        model_dtype=kvc.model_dtype,
    )
    idx_elem_size = torch._utils._element_size(idx_dtype)
    index_layer_token_bytes = idx_head_dim * idx_elem_size

    offload_index_k = use_minimax_index_offload(hf_config, kvc.server_args)
    if offload_index_k and num_kv_idx == 0:
        has_local_first_sparse = bool(
            sparse_layer_ids
            and sparse_layer_ids[0] in local_sparse
            and use_first_csa_gpu(kvc.device)
        )
        hbm_index_layers = 1 if has_local_first_sparse else 0
        cpu_offloaded_layers = max(0, num_k_only - hbm_index_layers)
    else:
        hbm_index_layers = num_kv_idx * 2 + num_k_only
        cpu_offloaded_layers = 0

    schedule = get_schedule()
    pre_alloc_size = (
        schedule.disaggregation_decode_pre_alloc_size if disagg_mode == "decode" else 0
    )
    padded_buffer_size = device_buffer_size + page_size
    logical_per_req = ceil_align(target_context, page_size) + page_size
    min_logical_per_req = ceil_align(min_context, page_size) + page_size
    peak_prefill_extra = max(
        0, ceil_align(target_prompt, page_size) - padded_buffer_size
    )
    min_prompt = min(target_prompt, min_context)
    min_peak_prefill_extra = max(
        0, ceil_align(min_prompt, page_size) - padded_buffer_size
    )

    if offload_index_k and staging > 0 and cpu_offloaded_layers > 0:
        prompt_pages = ceil_div(target_prompt, page_size)
        temp_pages = 1 + (1 << max(0, prompt_pages - 1).bit_length())
        temp_slots = temp_pages * page_size
    else:
        temp_slots = 0

    tok_caps = [c for c in (schedule.max_total_tokens, cap_tokens) if c is not None]
    tok_cap = min(tok_caps) if tok_caps else None

    requested_max_reqs = (
        max(1, schedule.max_running_requests // kvc.attn_dp_size)
        if schedule.max_running_requests is not None
        else None
    )
    upper_reqs = requested_max_reqs if requested_max_reqs is not None else 4096
    use_shared_arena = mode == "shared" and num_dense > 0 and num_sparse > 0

    def _burst_requests(
        base_reqs: int,
        total_blocks: int,
        pages_per_block: tuple[int, int],
    ) -> int:
        if min_context >= target_context:
            return base_reqs
        hi = requested_max_reqs if requested_max_reqs is not None else 4096
        if tok_cap is not None:
            hi = min(hi, max(base_reqs, tok_cap // padded_buffer_size))
        if hi <= base_reqs:
            return base_reqs
        lo = base_reqs
        while lo < hi:
            mid = (lo + hi + 1) // 2
            dense_tok = min_logical_per_req * (mid + pre_alloc_size)
            if disagg_mode == "decode":
                sparse_tok = (mid + pre_alloc_size) * padded_buffer_size
            else:
                sparse_tok = (
                    mid * padded_buffer_size
                    + min(mid, staging) * min_peak_prefill_extra
                )
            need_blk = ceil_div(dense_tok // page_size, pages_per_block[0]) + ceil_div(
                ceil_align(sparse_tok, page_size) // page_size, pages_per_block[1]
            )
            if need_blk <= total_blocks:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _reachable_live_tokens(
        total_blocks: int,
        max_reqs: int,
        initial_host_tokens: int,
        pages_per_block: tuple[int, int],
    ) -> int:
        dense_tok_per_blk = pages_per_block[0] * page_size
        sparse_pages_per_req = padded_buffer_size // page_size
        max_per_req = ceil_align(context_limit, page_size) + page_size
        best = initial_host_tokens
        total_req_slots = max_reqs + pre_alloc_size
        for r in range(1, total_req_slots + 1):
            min_sparse_pages = r * sparse_pages_per_req
            min_sparse_blk = ceil_div(min_sparse_pages, pages_per_block[1])
            avail_dense_tok = max(0, total_blocks - min_sparse_blk) * dense_tok_per_blk
            best = max(best, min(r * max_per_req, avail_dense_tok))
        return ceil_align(best, page_size)

    def _plan_for(reqs: int) -> MiniMaxHiSparsePlan:
        if disagg_mode == "decode":
            sparse_tokens = (reqs + pre_alloc_size) * padded_buffer_size
        else:
            sparse_tokens = (
                reqs * padded_buffer_size + min(reqs, staging) * peak_prefill_extra
            )
        sparse_tokens = ceil_align(sparse_tokens, page_size)
        host_tokens = ceil_align(
            max(sparse_tokens, logical_per_req * (reqs + pre_alloc_size)),
            page_size,
        )

        if use_shared_arena:
            layout = MiniMaxSharedLayout.plan(
                (num_dense, num_sparse),
                page_size,
                single_plane_page_bytes,
                (host_tokens // page_size, sparse_tokens // page_size),
            )
            shared_blocks = layout.counts
            main_kv_b = layout.nbytes
            max_reqs = _burst_requests(
                reqs, layout.total_blocks, layout.pages_per_block
            )
            live_host_tokens = _reachable_live_tokens(
                layout.total_blocks,
                max_reqs,
                host_tokens,
                layout.pages_per_block,
            )
            dense_virtual_tokens = layout.virtual_tokens(0)
            sparse_pool_tokens = layout.virtual_tokens(1)
        else:
            shared_blocks = None
            max_reqs = (
                reqs
                if mode != "shared" or min_context >= target_context
                else max(
                    reqs,
                    min(
                        upper_reqs,
                        sparse_tokens // padded_buffer_size,
                    ),
                )
            )
            live_host_tokens = ceil_align(
                max(
                    host_tokens,
                    min_logical_per_req * (max_reqs + pre_alloc_size),
                ),
                page_size,
            )
            dense_virtual_tokens = live_host_tokens
            sparse_pool_tokens = sparse_tokens
            sparse_kv_b = (
                (sparse_pool_tokens + page_size) * num_sparse * main_layer_token_bytes
            )
            dense_kv_b = (
                (dense_virtual_tokens + page_size) * num_dense * main_layer_token_bytes
                if num_dense > 0
                else 0
            )
            main_kv_b = sparse_kv_b + dense_kv_b

        idx_b = (
            (dense_virtual_tokens + page_size)
            * hbm_index_layers
            * index_layer_token_bytes
        )
        staging_b = (
            min(max_reqs, staging)
            * temp_slots
            * index_layer_token_bytes
            * cpu_offloaded_layers
        )
        req_slots = max_reqs + pre_alloc_size + 2
        meta_b = (dense_virtual_tokens + page_size + 1) * 8 + req_slots * (
            (context_limit + 1) * 4
            + (context_limit + page_size + 1) * 8
            + padded_buffer_size * 8
            + device_buffer_size * 4
            + sparse_cfg.top_k * 4
            + num_sparse * (8 * padded_buffer_size + 2 * device_buffer_size)
        )
        return MiniMaxHiSparsePlan(
            pool_mode=mode,
            base_requests=reqs,
            max_running_requests=max_reqs,
            sparse_device_tokens=sparse_pool_tokens,
            hisparse_host_tokens=live_host_tokens,
            dense_virtual_tokens=dense_virtual_tokens,
            shared_blocks=shared_blocks,
            main_kv_bytes=main_kv_b,
            index_hbm_bytes=idx_b,
            prefill_staging_bytes=staging_b,
            metadata_bytes=meta_b,
        )

    def _fits(plan: MiniMaxHiSparsePlan) -> bool:
        if plan.total_bytes > budget_bytes:
            return False
        if tok_cap is not None and plan.sparse_device_tokens > tok_cap:
            return False
        return True

    min_plan = _plan_for(1)
    if not _fits(min_plan):
        raise RuntimeError(
            f"Not enough GPU HBM for 1 request under MiniMax HiSparse pool_mode={mode!r}: "
            f"need {min_plan.total_bytes / (1 << 30):.2f} GB "
            f"(main_kv={min_plan.main_kv_bytes / (1 << 20):.1f} MB, "
            f"gpu_index_k={min_plan.index_hbm_bytes / (1 << 20):.1f} MB, "
            f"prefill_staging={min_plan.prefill_staging_bytes / (1 << 20):.1f} MB, "
            f"meta={min_plan.metadata_bytes / (1 << 20):.1f} MB), "
            f"budget={budget_bytes / (1 << 30):.2f} GB."
        )

    low, high = 1, upper_reqs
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


def solve_minimax_hisparse_config(
    kvc: KVCacheConfigurator,
    budget_bytes: int,
    *,
    cap_tokens: int | None = None,
) -> MemoryPoolConfig:
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig

    plan = compute_minimax_hisparse_plan(kvc, budget_bytes, cap_tokens=cap_tokens)
    logger.info(
        "MiniMax HiSparse HBM sizing (pool_mode=%r): target_requests=%d, "
        "max_running_requests=%d, sparse_device_tokens=%d, hisparse_host_tokens=%d, "
        "dense_virtual_tokens=%d, shared_blocks=%s, main_kv=%.2f GB, "
        "gpu_index_k=%.2f GB, prefill_staging=%.2f GB, total=%.2f/%.2f GB",
        plan.pool_mode,
        plan.base_requests,
        plan.max_running_requests,
        plan.sparse_device_tokens,
        plan.hisparse_host_tokens,
        plan.dense_virtual_tokens,
        plan.shared_blocks,
        plan.main_kv_bytes / (1 << 30),
        plan.index_hbm_bytes / (1 << 30),
        plan.prefill_staging_bytes / (1 << 30),
        plan.total_bytes / (1 << 30),
        budget_bytes / (1 << 30),
    )
    return MemoryPoolConfig(
        max_total_num_tokens=plan.sparse_device_tokens,
        max_running_requests=plan.max_running_requests,
        hisparse_host_tokens=plan.hisparse_host_tokens,
        minimax_shared_blocks=plan.shared_blocks,
    )
