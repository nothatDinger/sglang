"""Host-resident GLM DSA index keys and request-owned prefill device pages."""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from typing import Any, Callable

import torch

from sglang.kernels.ops.kvcache import dsa_index_k_cache
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    append_kpool_tail_to_topk,
    build_pooled_page_table_64,
    expand_pooled_groups_to_topk,
)
from sglang.srt.layers.attention.dsa.utils import aiter_can_use_preshuffle_paged_mqa
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    CPUDecodeIndexer,
    IndexPrediction,
)
from sglang.srt.layers.attention.dsv4.cpu_numa import index_placement
from sglang.srt.layers.attention.dsv4.prefill_index_cache import (
    PrefillIndexBatch,
    PrefillIndexCache,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.mem_cache.deepseek_v4_memory_pool import use_first_csa_gpu
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.model_executor.forward_context import get_req_to_token_pool
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    break_graph,
    get_breakable_capture_recorder,
)


def _next_target_ref(indexer: Any, fb: Any):
    target_ref = getattr(indexer, "next_index_attention", None)
    if target_ref is None or (
        getattr(indexer, "next_index_crosses_subbatch_split", False)
        and getattr(fb, "can_run_tbo", False)
    ):
        return None
    return target_ref


def _replicated_glm_prediction(target: Any) -> bool:
    idx = getattr(target, "indexer", None)
    if idx is None or getattr(idx, "use_fp4_indexer", False):
        return False
    q_a = (
        target.q_a_proj
        if hasattr(target, "q_a_proj")
        else getattr(target, "fused_qkv_a_proj_with_mqa", None)
    )
    linear_mods = [
        q_a,
        getattr(idx, "wq_b", None),
        getattr(idx, "weights_proj", None),
    ]
    if getattr(idx, "use_dsa_indexer_fusion", False):
        linear_mods.append(getattr(idx, "wk", None))
    return all(
        isinstance(m, ReplicatedLinear) and not getattr(m, "set_lora", False)
        for m in linear_mods
    )


def _slice_prediction_inputs(
    x: Any, positions: torch.Tensor, rows: slice, total_rows: int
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


class GLMPrefillIndexBatch(PrefillIndexBatch):
    def __init__(self, fb, pool, num_host_pages):
        owners = fb.hisparse_prefill_caches
        if owners is None:
            owners = [PrefillIndexCache() for _ in fb.extend_seq_lens_cpu]
            fb.hisparse_prefill_caches = owners
        n = len(owners)
        lengths = fb.seq_lens_cpu[:n].tolist()
        extends = [int(v) for v in fb.extend_seq_lens_cpu[:n]]
        ratio = pool.index_kpool
        page_size = pool.index_page_size
        # Cache addresses follow token order even when the model uses M-RoPE.
        positions = fb.positions
        loc = fb.out_cache_loc[: positions.numel()]
        pos = positions[: loc.numel()]
        # An incomplete group's K and gate state live in the compressor tail.
        # Only a group's last token publishes a historical FP8 index row.
        host_slots = torch.where((loc > 0) & ((pos + 1) % ratio == 0), loc // ratio, 0)
        max_rows = max(lengths, default=0) // ratio
        super().__init__(
            req_to_token=get_req_to_token_pool().req_to_token,
            req_pool_indices=fb.req_pool_indices,
            seq_lens=lengths,
            extend_lens=extends,
            page_size=page_size,
            physical_out_loc=host_slots,
            max_pages=(max_rows + page_size - 1) // page_size,
            causal_seq_lens=positions + 1,
            query_index=None,
            caches=owners,
            finals=(fb.extend_is_final_cpu or [True] * n)[:n],
            compress_ratio=ratio,
            per_request_table=True,
        )
        # The native ragged gather and pooled compressor carry canonical page IDs.
        # Only index-K addresses use this map. Attention keeps its own page table.
        self.page_lookup = self.page_table.new_zeros(num_host_pages)
        host_pages = torch.where(self.page_table != 0, self.host_pages, 0)
        self.page_lookup.scatter_(
            0, host_pages.flatten().long(), self.page_table.flatten()
        )

    def compact_pages(self, pages):
        # Kernels mask each row to its visible length. The incoming rectangular
        # table can contain stale entries past it; never dereference those.
        valid = (pages >= 0) & (pages < self.page_lookup.numel())
        return self.page_lookup[torch.where(valid, pages, 0).long()]

    def compact_slots(self, loc):
        page = self.compact_pages(loc.clamp_min(0) // self.page_size)
        return torch.where(
            (loc > 0) & (page > 0),
            page.to(loc.dtype) * self.page_size + loc % self.page_size,
            0,
        )


class GLMIndexKeyCache(IndexKeyCache):
    """The persistent accelerator views alias host RAM (except optional GPU-first slot)."""

    def __init__(self, pool, index_buf_size):
        self.host_buffers: list[torch.Tensor] = []
        self.active_batch = None
        self.active_buffer = None
        self.coordinator_ref: weakref.ReferenceType[Any] | None = None
        first_active_slot = next(
            (i for i in range(pool.layer_num) if not pool.skip_topk_layers[i]),
            None,
        )
        self.gpu_slot: int | None = (
            first_active_slot
            if first_active_slot is not None and use_first_csa_gpu(pool.device)
            else None
        )
        super().__init__(pool, index_buf_size)

    def _allocate_buffer(self, shape):
        from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

        slot = len(self.host_buffers)
        dtype = self.pool.index_k_with_scale_buffer_dtype
        if slot == self.gpu_slot and shape[0]:
            host = torch.empty((0, shape[1]), dtype=dtype, device="cpu")
            view = torch.zeros(shape, dtype=dtype, device=self.pool.device)
        elif shape[0]:
            placement = index_placement()
            kwargs = {"placement": placement} if placement is not None else {}
            host, view = alloc_mapped_host_buffer(
                shape, dtype, self.pool.device, **kwargs
            )
        else:
            host = torch.empty(shape, dtype=dtype, device="cpu")
            view = torch.empty(shape, dtype=dtype, device=self.pool.device)
        self.host_buffers.append(host)
        return view

    def clear(self):
        super().clear()
        self.host_buffers.clear()

    def _slot(self, outer_pool, layer_id):
        mapping = getattr(outer_pool, "full_attention_layer_id_mapping", None)
        return (
            mapping[layer_id] if mapping is not None else layer_id
        ) - self.pool.start_layer

    def is_gpu_layer(self, outer_pool, layer_id: int) -> bool:
        return (
            self.gpu_slot is not None
            and self._slot(outer_pool, layer_id) == self.gpu_slot
        )

    def get_host_index_k_buffers(self, slot):
        return self._kernel_view(self.host_buffers[slot]), None

    def get_index_k_with_scale_buffer(self, slot: int) -> torch.Tensor | None:
        buf = self.buffer[slot]
        return self._kernel_view(buf) if buf.shape[0] > 0 else None

    def get_local_buffer(self, layer_id):
        if self.active_buffer is not None:
            return self.active_buffer
        return super().get_local_buffer(layer_id)

    def state_mem_kinds(self) -> list[str]:
        return [
            "DRAM" if self.host_buffers[i].numel() > 0 else "VRAM"
            for i in range(self.pool.layer_num)
        ]

    def state_buf_infos(self):
        layer_num = self.pool.layer_num
        data_ptrs = []
        data_lens = []
        item_lens = []
        for i in range(layer_num):
            host = self.host_buffers[i]
            if host.numel() > 0:
                data_ptrs.append(host.data_ptr())
                data_lens.append(host.nbytes)
                item_lens.append(host[0].nbytes)
            else:
                buf = self.buffer[i]
                data_ptrs.append(buf.data_ptr())
                data_lens.append(buf.nbytes)
                item_lens.append(self._item_len(i))
        return data_ptrs, data_lens, item_lens

    def get_k_and_scale(
        self, layer_id, seq_len_tensor, page_indices, seq_len_sum, max_seq_len
    ):
        if self.active_batch is not None:
            page_indices = self.active_batch.compact_pages(page_indices)
        return super().get_k_and_scale(
            layer_id, seq_len_tensor, page_indices, seq_len_sum, max_seq_len
        )

    def store_quantized(self, layer_id, loc, index_k, index_k_scale):
        if self.active_batch is None:
            return super().store_quantized(layer_id, loc, index_k, index_k_scale)
        dsa_index_k_cache.SetKAndS.execute(
            pool=self.pool,
            buf=self.active_buffer,
            loc=self.active_batch.compact_slots(loc),
            index_k=index_k,
            index_k_scale=index_k_scale,
        )

    @contextmanager
    def prefill_layer(self, outer_pool, layer_id, fb):
        if self.is_gpu_layer(outer_pool, layer_id):
            yield
            return
        slot = self._slot(outer_pool, layer_id)
        host_view = self._kernel_view(self.buffer[slot])
        batch = getattr(fb, "_glm_prefill_index_batch", None)
        if batch is None:
            batch = GLMPrefillIndexBatch(fb, self.pool, host_view.size(0))
            fb._glm_prefill_index_batch = batch
        layer = (id(self.pool), layer_id)
        self.active_buffer = batch.begin_layer(layer, (host_view,))[0]
        self.active_batch = batch
        self.active_layer = layer
        self.active_host = (host_view,)
        try:
            yield
            # K-only prefill still needs to publish rows for the first decode.
            self.publish()
        finally:
            batch.finish_layer(layer)
            batch.active_layers.pop(layer, None)
            self.active_batch = self.active_buffer = self.active_host = None

    def publish(self):
        batch = self.active_batch
        if batch is not None and self.active_layer in batch.active_layers:
            batch.publish(
                self.active_layer, self.active_host, fp4=False, preshuffle=False
            )
            batch.take_for_scoring(self.active_layer)

    def _make_scorer(self, indexer: Any) -> CPUDecodeIndexer:
        return CPUDecodeIndexer(
            self.pool.index_page_size,
            num_init_tokens=getattr(indexer, "num_init_tokens", 0),
            num_local_tokens=getattr(indexer, "num_local_tokens", 0),
            default_ahead_scoring="target_main",
            use_amx=envs.SGLANG_DSV4_CPU_INDEXER_AMX.get(),
            use_avx512_topk=envs.SGLANG_DSV4_CPU_INDEXER_AVX512_TOPK.get(),
            use_batch=envs.SGLANG_DSV4_CPU_INDEXER_BATCH.get(),
        )

    def _prepare_decode_step(self, outer_pool, indexer, fb, metadata):
        ratio = self.pool.index_kpool
        slot = self._slot(outer_pool, indexer.layer_id)
        # Each TBO child has its own rows and may enter after a dense prefix.
        state = getattr(fb, "_glm_decode_index", None)
        if state is None:
            scorer = self._make_scorer(indexer)
            state = fb._glm_decode_index = (slot, scorer)
        first_slot, scorer = state
        rows = min(fb.out_cache_loc.numel(), fb.seq_lens.numel())
        loc = fb.out_cache_loc[:rows]
        lengths = torch.where(loc > 0, fb.seq_lens[:rows], 0)
        if slot == first_slot:
            pages = metadata.get_page_table_64()
            if ratio > 1:
                pages = build_pooled_page_table_64(pages, ratio)
            writes = torch.where((loc > 0) & (lengths % ratio == 0), loc // ratio, -1)
            scorer.prepare(pages, lengths // ratio, writes)
        return slot, scorer, lengths

    def _collect_predicted_chain(
        self, outer_pool, first_indexer: Any, fb: Any
    ) -> tuple[tuple[int, float, bool], ...]:
        chain: list[tuple[int, float, bool]] = []
        ref = _next_target_ref(first_indexer, fb)
        while ref is not None:
            attn = ref()
            if attn is None:
                break
            idx = attn.indexer
            target_slot = self._slot(outer_pool, int(attn.layer_id))
            if self.host_buffers[target_slot].numel() == 0:
                return ()
            chain.append(
                (
                    target_slot,
                    float(getattr(idx, "weight_scale", 1.0)),
                    bool(getattr(idx, "use_fp4_indexer", False)),
                )
            )
            ref = _next_target_ref(idx, fb)
        return tuple(chain)

    def _resolve_graph_mode(
        self,
        *,
        outer_pool,
        indexer: Any,
        fb: Any,
        scorer: CPUDecodeIndexer,
        slot: int,
        device: torch.device,
        prediction: IndexPrediction | None,
        gpu_first: bool = False,
    ) -> tuple[str, tuple[tuple[int, float, bool], ...]]:
        target_ref = _next_target_ref(indexer, fb)
        in_graph_active = prediction is not None and prediction.mailbox_slot is not None
        if not (target_ref is not None or in_graph_active):
            return "baseline", ()
        if scorer.ahead_scoring != "target_main":
            return "baseline", ()
        configured_mode = envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.get()
        if configured_mode not in ("baseline", "split", "fused", "in_graph"):
            raise ValueError(
                "SGLANG_DSV4_C4_INDEX_GRAPH_MODE expects baseline, split, "
                "fused or in_graph"
            )
        if in_graph_active:
            return "in_graph", ()
        if configured_mode == "in_graph" and target_ref is not None:
            chain = self._collect_predicted_chain(outer_pool, indexer, fb)
            check_slot = chain[0][0] if gpu_first and chain else slot
            if chain and scorer.can_use_in_graph(self, check_slot, device):
                return "in_graph", chain
            if get_breakable_capture_recorder() is not None:
                return "fused", ()
            return "baseline", ()
        if get_breakable_capture_recorder() is not None and target_ref is not None:
            return configured_mode, ()
        return "baseline", ()

    def _predict_target_query(
        self,
        scorer: CPUDecodeIndexer,
        target: Any,
        fb: Any,
        x: Any,
        positions: torch.Tensor,
        total_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        rows = scorer.local_prediction_slice(total_rows)
        if rows is not None and _replicated_glm_prediction(target):
            sliced = _slice_prediction_inputs(x, positions, rows, total_rows)
            if sliced is not None:
                x_local, pos_local = sliced
                q, weights = target.predict_index_query(x_local, pos_local, fb)
                return q, weights, True
        q, weights = target.predict_index_query(x, positions, fb)
        return q, weights, False

    def _get_coordinator(self):
        return self.coordinator_ref() if self.coordinator_ref is not None else None

    def _expand_topk(
        self, raw_out: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        ratio = self.pool.index_kpool
        if ratio == 1:
            return raw_out
        # All-gather only group IDs. Expand on-device for each rank's main KV
        # swap. The trailing incomplete group is visible on every decode step.
        if lengths.numel() < raw_out.size(0):
            lengths = torch.nn.functional.pad(
                lengths, (0, raw_out.size(0) - lengths.numel())
            )
        else:
            lengths = lengths[: raw_out.size(0)]
        expanded = expand_pooled_groups_to_topk(
            raw_out, raw_out >= 0, raw_out.size(1) * ratio, ratio
        )
        return append_kpool_tail_to_topk(expanded, lengths, lengths // ratio, ratio)

    def begin_gpu_first_decode(
        self,
        outer_pool,
        indexer: Any,
        fb: Any,
        metadata: Any,
        x: Any,
        positions: torch.Tensor,
        q: torch.Tensor,
        weights: torch.Tensor,
    ) -> str:
        ratio = self.pool.index_kpool
        raw_out_shape = (q.size(0), indexer.index_topk // ratio)
        slot, scorer, lengths = self._prepare_decode_step(
            outer_pool, indexer, fb, metadata
        )
        target_ref = _next_target_ref(indexer, fb)
        if target_ref is None:
            return "none"
        graph_mode, in_graph_chain = self._resolve_graph_mode(
            outer_pool=outer_pool,
            indexer=indexer,
            fb=fb,
            scorer=scorer,
            slot=slot,
            device=q.device,
            prediction=None,
            gpu_first=True,
        )
        if graph_mode != "in_graph":
            return "eager_predict"
        preshuffle = aiter_can_use_preshuffle_paged_mqa()
        req_indices = getattr(fb, "req_pool_indices", None)
        num_reqs = req_indices.numel() if req_indices is not None else lengths.numel()
        scorer.bind_gpu_first_in_graph(
            q,
            weights,
            self,
            slot,
            num_reqs,
            raw_out_shape,
            in_graph_chain=in_graph_chain,
            fp8_dtype=torch.float8_e4m3fn,
            preshuffle=preshuffle,
        )
        target = target_ref()
        pred_q, pred_weights, local_proj = self._predict_target_query(
            scorer, target, fb, x, positions, raw_out_shape[0]
        )
        in_graph_stage0 = scorer.predict_in_graph(
            fb,
            target.layer_id,
            pred_q,
            pred_weights,
            raw_out_shape,
            num_reqs=num_reqs,
            fp8_dtype=torch.float8_e4m3fn,
            preshuffle=preshuffle,
            weight_scale=float(getattr(target.indexer, "weight_scale", 1.0)),
            slot_idx=0,
            stage_in_graph=True,
            local_projection=local_proj,
        )
        coordinator = self._get_coordinator()
        if (
            in_graph_stage0 is None
            and getattr(coordinator, "c4_prefetch_stream", None) is not None
        ):
            scorer.prefetch_next_csa(
                fb,
                coordinator,
                lengths,
                source_layer_id=indexer.layer_id,
            )
        return "in_graph"

    def end_gpu_first_decode(
        self,
        outer_pool,
        indexer: Any,
        fb: Any,
        x: Any,
        positions: torch.Tensor,
        raw_out_shape: tuple[int, int],
        gpu_first_state: str,
    ) -> None:
        if gpu_first_state == "in_graph":
            _, scorer = fb._glm_decode_index
            scorer.mark_gpu_first_done()
        elif gpu_first_state == "eager_predict":
            self.predict_next(outer_pool, indexer, fb, x, positions, raw_out_shape)

    def decode_host_index(
        self,
        outer_pool,
        indexer: Any,
        fb: Any,
        metadata: Any,
        x: Any,
        positions: torch.Tensor,
        q: torch.Tensor | None,
        weights: torch.Tensor | None,
        prediction: IndexPrediction | None,
        write_fn: Callable[[], None],
        return_indices: bool,
    ) -> torch.Tensor | None:
        if not return_indices:
            write_fn()
            return None
        assert q is not None and weights is not None
        ratio = self.pool.index_kpool
        total_rows = (
            prediction.global_rows
            if prediction is not None and prediction.global_rows is not None
            else q.size(0)
        )
        raw_out = torch.empty(
            (total_rows, indexer.index_topk // ratio),
            dtype=torch.int32,
            device=q.device,
        )
        slot, scorer, lengths = self._prepare_decode_step(
            outer_pool, indexer, fb, metadata
        )
        preshuffle = aiter_can_use_preshuffle_paged_mqa()
        req_indices = getattr(fb, "req_pool_indices", None)
        num_reqs = req_indices.numel() if req_indices is not None else lengths.numel()
        target_ref = _next_target_ref(indexer, fb)
        graph_mode, in_graph_chain = self._resolve_graph_mode(
            outer_pool=outer_pool,
            indexer=indexer,
            fb=fb,
            scorer=scorer,
            slot=slot,
            device=raw_out.device,
            prediction=prediction,
        )
        weight_scale = float(getattr(indexer, "weight_scale", 1.0))

        if graph_mode == "in_graph":
            target = target_ref() if target_ref is not None else None
            if prediction is None:
                scorer.stage_query(
                    q,
                    weights,
                    self,
                    slot,
                    num_reqs,
                    raw_out.shape,
                    in_graph_chain=in_graph_chain,
                    fp8_dtype=torch.float8_e4m3fn,
                    preshuffle=preshuffle,
                )
            in_graph_stage0 = None
            coordinator = self._get_coordinator()
            prefetch_next = (
                target is not None
                and getattr(coordinator, "c4_prefetch_stream", None) is not None
            )
            if target is not None:
                pred_q, pred_weights, local_proj = self._predict_target_query(
                    scorer, target, fb, x, positions, raw_out.size(0)
                )
                in_graph_stage0 = scorer.predict_in_graph(
                    fb,
                    target.layer_id,
                    pred_q,
                    pred_weights,
                    raw_out.shape,
                    num_reqs=num_reqs,
                    fp8_dtype=torch.float8_e4m3fn,
                    preshuffle=preshuffle,
                    weight_scale=float(getattr(target.indexer, "weight_scale", 1.0)),
                    slot_idx=(0 if prediction is None else prediction.mailbox_slot + 1),
                    stage_in_graph=prediction is not None,
                    local_projection=local_proj,
                )
                if prefetch_next and in_graph_stage0 is None:
                    scorer.prefetch_next_csa(
                        fb,
                        coordinator,
                        lengths,
                        source_layer_id=indexer.layer_id,
                    )
            write_fn()
            if prediction is None:
                scorer.write_topk(
                    raw_out,
                    fp8_dtype=torch.float8_e4m3fn,
                    preshuffle=preshuffle,
                    weight_scale=weight_scale,
                    prediction=None,
                    in_graph_stage0=in_graph_stage0,
                )
                if prefetch_next:
                    scorer.prefetch_next_csa(
                        fb,
                        coordinator,
                        lengths,
                        source_layer_id=indexer.layer_id,
                    )
            else:
                scorer.write_topk_in_graph(
                    raw_out,
                    prediction=prediction,
                    is_last_csa=target is None,
                )
            return self._expand_topk(raw_out, lengths)

        if prediction is None:
            scorer.stage_query(
                q,
                weights,
                self,
                slot,
                num_reqs,
                raw_out.shape,
                fp8_dtype=torch.float8_e4m3fn,
                preshuffle=preshuffle,
            )
        stage_with_topk = graph_mode != "baseline"

        def _predict():
            target = target_ref()
            pred_q, pred_weights = target.predict_index_query(x, positions, fb)
            return scorer.predict(
                fb,
                target.layer_id,
                pred_q,
                pred_weights,
                self,
                raw_out.shape,
                cache_layer_id=self._slot(outer_pool, target.layer_id),
                fp8_dtype=torch.float8_e4m3fn,
                preshuffle=preshuffle,
                weight_scale=float(getattr(target.indexer, "weight_scale", 1.0)),
                stage_with_topk=stage_with_topk,
            )

        next_query = (
            _predict() if (target_ref is not None and stage_with_topk) else None
        )
        if graph_mode == "split":
            break_graph()
        write_fn()
        scorer.write_topk(
            raw_out,
            fp8_dtype=torch.float8_e4m3fn,
            preshuffle=preshuffle,
            weight_scale=weight_scale,
            prediction=prediction,
            next_query=next_query,
        )
        if target_ref is not None and not stage_with_topk:
            _predict()
        return self._expand_topk(raw_out, lengths)

    def stage_decode(
        self, outer_pool, indexer, fb, metadata, q, weights, prediction=None
    ):
        ratio = self.pool.index_kpool
        slot, scorer, lengths = self._prepare_decode_step(
            outer_pool, indexer, fb, metadata
        )
        total_rows = (
            prediction.global_rows
            if prediction is not None and prediction.global_rows is not None
            else q.size(0)
        )
        out = torch.empty(
            (total_rows, indexer.index_topk // ratio),
            dtype=torch.int32,
            device=q.device,
        )
        if prediction is None:
            scorer.stage_query(
                q,
                weights,
                self,
                slot,
                lengths.numel(),
                out.shape,
                fp8_dtype=torch.float8_e4m3fn,
                preshuffle=aiter_can_use_preshuffle_paged_mqa(),
            )
        return out, lengths

    def predict_next(self, outer_pool, indexer, fb, x, positions, out_shape):
        target_ref = _next_target_ref(indexer, fb)
        if target_ref is None:
            return
        target = target_ref()
        q, weights = target.predict_index_query(x, positions, fb)
        _, scorer = fb._glm_decode_index
        scorer.predict(
            fb,
            target.layer_id,
            q,
            weights,
            self,
            out_shape,
            cache_layer_id=self._slot(outer_pool, target.layer_id),
            fp8_dtype=torch.float8_e4m3fn,
            preshuffle=aiter_can_use_preshuffle_paged_mqa(),
            weight_scale=float(getattr(target.indexer, "weight_scale", 1.0)),
        )

    def finish_decode(self, fb, out, lengths, prediction=None):
        _, scorer = fb._glm_decode_index
        scorer.write_topk(
            out,
            fp8_dtype=torch.float8_e4m3fn,
            preshuffle=aiter_can_use_preshuffle_paged_mqa(),
            weight_scale=1.0,
            prediction=prediction,
        )
        return self._expand_topk(out, lengths)
