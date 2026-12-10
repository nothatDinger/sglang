"""Host-resident GLM DSA index keys and request-owned prefill device pages."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from sglang.kernels.ops.kvcache import dsa_index_k_cache
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    append_kpool_tail_to_topk,
    build_pooled_page_table_64,
    expand_pooled_groups_to_topk,
)
from sglang.srt.layers.attention.dsv4.cpu_indexer import CPUDecodeIndexer
from sglang.srt.layers.attention.dsv4.prefill_index_cache import (
    PrefillIndexBatch,
    PrefillIndexCache,
)
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.model_executor.forward_context import get_req_to_token_pool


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
    """The persistent accelerator views alias host RAM. Only prefill allocates HBM."""

    def __init__(self, pool, index_buf_size):
        self.host_buffers = []
        self.active_batch = None
        self.active_buffer = None
        super().__init__(pool, index_buf_size)

    def _allocate_buffer(self, shape):
        from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

        dtype = self.pool.index_k_with_scale_buffer_dtype
        if shape[0]:
            host, view = alloc_mapped_host_buffer(shape, dtype, self.pool.device)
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

    def get_host_index_k_buffers(self, slot):
        return self._kernel_view(self.host_buffers[slot]), None

    def get_local_buffer(self, layer_id):
        if self.active_buffer is not None:
            return self.active_buffer
        return super().get_local_buffer(layer_id)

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

    def stage_decode(
        self, outer_pool, indexer, fb, metadata, q, weights, prediction=None
    ):
        ratio = self.pool.index_kpool
        slot = self._slot(outer_pool, indexer.layer_id)
        # Each TBO child has its own rows and may enter after a dense prefix.
        state = getattr(fb, "_glm_decode_index", None)
        if state is None:
            scorer = CPUDecodeIndexer(
                self.pool.index_page_size,
                num_init_tokens=getattr(indexer, "num_init_tokens", 0),
                num_local_tokens=getattr(indexer, "num_local_tokens", 0),
                default_ahead_scoring="early_worker",
            )
            state = fb._glm_decode_index = (slot, scorer)
        first_slot, scorer = state
        rows = min(fb.out_cache_loc.numel(), fb.seq_lens.numel())
        loc = fb.out_cache_loc[:rows]
        lengths = torch.where(loc > 0, fb.seq_lens[:rows], 0)
        if slot == first_slot:
            pages = metadata.get_page_table_64()
            if ratio > 1:
                pages = build_pooled_page_table_64(pages, ratio)
            writes = torch.where((loc > 0) & (lengths % ratio == 0), loc // ratio, 0)
            scorer.prepare(pages, lengths // ratio, writes)
        out = torch.empty(
            (q.size(0), indexer.index_topk // ratio), dtype=torch.int32, device=q.device
        )
        if prediction is None:
            scorer.stage_query(q, weights, self, slot, lengths.numel(), out.shape)
        return out, lengths

    def predict_next(self, outer_pool, indexer, fb, x, positions, out_shape):
        target_ref = getattr(indexer, "next_index_attention", None)
        if target_ref is None or (
            getattr(indexer, "next_index_crosses_subbatch_split", False)
            and getattr(fb, "can_run_tbo", False)
        ):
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
            preshuffle=False,
            weight_scale=1.0,
        )

    def finish_decode(self, fb, out, lengths, prediction=None):
        _, scorer = fb._glm_decode_index
        scorer.write_topk(
            out,
            fp8_dtype=torch.float8_e4m3fn,
            preshuffle=False,
            weight_scale=1.0,
            prediction=prediction,
        )
        ratio = self.pool.index_kpool
        if ratio == 1:
            return out
        # All-gather only group IDs. Expand on-device for each rank's main KV
        # swap. The trailing incomplete group is visible on every decode step.
        if lengths.numel() < out.size(0):
            lengths = torch.nn.functional.pad(
                lengths, (0, out.size(0) - lengths.numel())
            )
        else:
            lengths = lengths[: out.size(0)]
        expanded = expand_pooled_groups_to_topk(
            out, out >= 0, out.size(1) * ratio, ratio
        )
        return append_kpool_tail_to_topk(expanded, lengths, lengths // ratio, ratio)
