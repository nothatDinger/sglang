"""Unit tests for MiniMax-M3.1 HiSparse ScoutIndex CPU index-K offload, prediction, and pool sizing."""

import contextlib
import math
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import PretrainedConfig

from sglang.srt.configs.model_config import use_minimax_index_offload
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    _cpu_kernel,
    _value_table,
    link_index_prediction_layers,
)
from sglang.srt.layers.attention.dsv4.prefill_index_cache import PrefillIndexCache
from sglang.srt.layers.attention.dsv4.row_shard import RowShard
from sglang.srt.layers.attention.minimax_sparse.minimax_index_offload import (
    MiniMaxIndexKeyCache,
)
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.minimax_hisparse_sizing import (
    MiniMaxSharedLayout,
    MiniMaxSharedMHAStorage,
    compute_minimax_hisparse_plan,
    uses_minimax_hisparse_request_sizing,
)
from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
from sglang.srt.models.minimax_m3 import MiniMaxM3Attention
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_LOG2E = 1.4426950408889634
_FP8 = torch.float8_e4m3fn


def _reference_minimax_block_topk(
    q: torch.Tensor,
    keys: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    block_size: int,
    topk_blocks: int,
    init_blocks: int,
    local_blocks: int,
    scale_log2e: float,
    score_lse: bool,
) -> torch.Tensor:
    """Pure PyTorch reference mirroring MiniMax `_decode_score_kernel`."""
    rows, heads, head_dim = q.shape
    assert keys.shape[1] == 1 and keys.shape[2] == head_dim
    q_f32 = q.to(torch.float32)
    k_f32 = keys[:, 0, :].to(torch.float32)
    out = torch.full((rows, heads, topk_blocks), -1, dtype=torch.int32)
    for r in range(rows):
        seq_len = int(seq_lens[r].item())
        num_blocks = (seq_len + block_size - 1) // block_size if seq_len > 0 else 0
        if num_blocks <= topk_blocks:
            for j in range(min(num_blocks, topk_blocks)):
                out[r, :, j] = j
            continue
        for h in range(heads):
            scores = torch.empty(num_blocks, dtype=torch.float32)
            qv = q_f32[r, h]
            for b in range(num_blocks):
                is_init = b < init_blocks
                is_local = (b + local_blocks) >= num_blocks
                if is_init:
                    scores[b] = 1e30
                elif is_local:
                    scores[b] = 1e29
                else:
                    valid = min(block_size, seq_len - b * block_size)
                    page_id = int(page_table[r, b].item())
                    base = page_id * block_size
                    kb = k_f32[base : base + valid]
                    dots = (kb @ qv) * scale_log2e
                    max_s = float(dots.max().item())
                    if score_lse:
                        scores[b] = max_s + math.log2(
                            float(torch.exp2(dots - max_s).sum().item())
                        )
                    else:
                        scores[b] = max_s
            # Top-k with lower block-id tie-break, emitted sorted ascending.
            order = sorted(
                range(num_blocks),
                key=lambda bid: (-float(scores[bid].item()), bid),
            )
            chosen = sorted(order[:topk_blocks])
            out[r, h] = torch.tensor(chosen, dtype=torch.int32)
    return out if heads > 1 else out[:, 0, :]


def _make_m3_hf_config(
    *,
    num_dense: int = 2,
    num_sparse: int = 3,
    disable_all_value: bool = True,
) -> PretrainedConfig:
    total_layers = num_dense + num_sparse
    freq = [0] * num_dense + [1] * num_sparse
    disable_val = (
        [0] * num_dense + [1] * num_sparse if disable_all_value else [0] * total_layers
    )
    return PretrainedConfig(
        architectures=["MiniMaxM3SparseForCausalLM"],
        hidden_size=256,
        num_hidden_layers=total_layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=128,
        rotary_dim=64,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        use_qk_norm=True,
        qk_norm_type="per_head",
        use_gemma_norm=True,
        vocab_size=1024,
        sparse_attention_config={
            "sparse_attention_freq": freq,
            "sparse_disable_index_value": disable_val,
            "sparse_block_size": 128,
            "sparse_topk": 16,
            "sparse_init_blocks": 1,
            "sparse_local_blocks": 1,
            "sparse_num_index_heads": 4,
            "sparse_index_dim": 128,
            "sparse_rope_dim": 64,
            "sparse_rope_theta": 10000.0,
            "sparse_score_type": "max",
        },
    )


class _DummyNextAttn:
    def __init__(self, layer_id: int, weight: torch.Tensor):
        self.layer_id = layer_id
        self.weight = weight
        self.idx_replica_size = 1
        self.next_index_attention = None
        self.next_index_crosses_subbatch_split = False
        self.attn = SimpleNamespace(
            layer_id=layer_id,
            idx_q_scale_float=1.0,
            idx_k_scale_float=1.0,
        )

    def predict_index_query(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        del positions
        q = hidden_states.to(torch.float32) @ self.weight
        return q.to(hidden_states.dtype).unsqueeze(1)


class TestMiniMaxHiSparseIndexOffload(CustomTestCase):
    def test_cpp_minimax_block_topk_matches_reference(self):
        torch.manual_seed(2026)
        kernel_mod = _cpu_kernel(amx=False)
        block_size = 128
        topk_blocks = 4
        head_dim = 128
        num_pages = 32
        total_slots = (num_pages + 1) * block_size

        for dtype in (torch.bfloat16, _FP8):
            for score_lse in (False, True):
                for use_avx512_topk in (True, False):
                    with self.subTest(
                        dtype=dtype,
                        score_lse=score_lse,
                        avx512=use_avx512_topk,
                    ):
                        raw_k = (
                            torch.randn((total_slots, 1, head_dim), dtype=torch.float32)
                            * 0.5
                        )
                        raw_q = torch.randn((4, 1, head_dim), dtype=torch.float32) * 0.5
                        keys = raw_k.to(dtype)
                        q = raw_q.to(dtype)

                        # Mix short (<= topk_blocks), exact-multiple, and partial-tail rows.
                        seq_lens = torch.tensor(
                            [200, 128 * 4, 128 * 7 + 37, 128 * 9 + 5],
                            dtype=torch.int32,
                        )
                        page_table = torch.zeros((4, 12), dtype=torch.int32)
                        perm = torch.randperm(num_pages, dtype=torch.int32) + 1
                        cursor = 0
                        for r in range(4):
                            nb = (
                                int(seq_lens[r].item()) + block_size - 1
                            ) // block_size
                            page_table[r, :nb] = perm[cursor : cursor + nb]
                            cursor += nb

                        scale_log2e = float((head_dim**-0.5) * _LOG2E)
                        values = (
                            _value_table(_FP8)
                            if dtype == _FP8
                            else torch.empty((0,), dtype=torch.float32)
                        )
                        q_in = q.view(torch.uint8) if dtype == _FP8 else q
                        k_in = keys.view(torch.uint8) if dtype == _FP8 else keys
                        out = torch.full((4, topk_blocks), -99, dtype=torch.int32)
                        kernel_mod.minimax_block_topk(
                            q_in,
                            k_in,
                            page_table,
                            seq_lens,
                            values,
                            block_size,
                            topk_blocks,
                            1,  # init_blocks
                            1,  # local_blocks
                            scale_log2e,
                            score_lse,
                            2,  # num_threads
                            use_avx512_topk,
                            out,
                        )
                        expected = _reference_minimax_block_topk(
                            q,
                            keys,
                            page_table,
                            seq_lens,
                            block_size=block_size,
                            topk_blocks=topk_blocks,
                            init_blocks=1,
                            local_blocks=1,
                            scale_log2e=scale_log2e,
                            score_lse=score_lse,
                        )
                        self.assertTrue(
                            torch.equal(out, expected),
                            f"Mismatch for dtype={dtype}, lse={score_lse}: {out} vs {expected}",
                        )

    def test_prefill_chunking_and_decode_schedules_including_in_graph_mailbox(self):
        torch.manual_seed(77)
        page_size = 128
        head_dim = 128
        topk_blocks = 4
        layer_ids = [2, 3, 4]
        req_to_token = torch.zeros((4, 1024), dtype=torch.int32)
        # Assign pages 1..6 to req 0 (700 tokens) and pages 7..12 to req 1 (660 tokens).
        for p in range(6):
            req_to_token[0, p * 128 : (p + 1) * 128] = torch.arange(
                (1 + p) * 128, (2 + p) * 128, dtype=torch.int32
            )
            req_to_token[1, p * 128 : (p + 1) * 128] = torch.arange(
                (7 + p) * 128, (8 + p) * 128, dtype=torch.int32
            )

        for first_gpu in (False, True):
            cache = MiniMaxIndexKeyCache(
                size=16 * page_size,
                page_size=page_size,
                dtype=_FP8,
                head_dim=head_dim,
                layer_ids=layer_ids,
                device="cpu",
                replica_size=1,
                enable_first_gpu=first_gpu,
            )
            self.assertEqual(cache.gpu_slot, 0 if first_gpu else None)
            req_caches = [PrefillIndexCache(), PrefillIndexCache()]

            # Two-step chunked prefill for req 0 (300 + 400 = 700), single-step for req 1 (660).
            full_keys = {
                lid: (torch.randn((2, 700, 1, head_dim)) * 0.5).to(_FP8)
                for lid in layer_ids
            }

            # Chunk 1: req 0 prefix=0, seq_len=300
            fb_c1 = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([0], dtype=torch.int32),
                extend_prefix_lens_cpu=[0],
                extend_seq_lens_cpu=[300],
                seq_lens_cpu=torch.tensor([300], dtype=torch.int32),
                out_cache_loc=req_to_token[0, :300].to(torch.int64),
                extend_is_final_cpu=[False],
                hisparse_prefill_caches=[req_caches[0]],
            )
            cache.prepare_extend(fb_c1, req_to_token)
            for lid in layer_ids:
                slot = cache.layer_id_to_slot[lid]
                idx_r2t, _ = cache.begin_extend_layer(lid)
                k_buf = cache.get_key_buffer(slot)
                cache.set_k_buffer(slot, fb_c1.out_cache_loc, full_keys[lid][0, :300])
                cache.end_extend_layer(lid)
                if cache.is_gpu_layer(lid):
                    self.assertIsNone(idx_r2t)
                    self.assertIs(k_buf, cache.gpu_buffers[slot])
                else:
                    self.assertIsNotNone(idx_r2t)
            cache.finish_extend()
            self.assertEqual(len(req_caches[0].layers), 2 if first_gpu else 3)

            # Chunk 2: req 0 (prefix=300, extend=400 -> 700, final) + req 1 (prefix=0, extend=660, final)
            out_locs_c2 = torch.cat(
                [req_to_token[0, 300:700], req_to_token[1, :660]]
            ).to(torch.int64)
            fb_c2 = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                extend_prefix_lens_cpu=[300, 0],
                extend_seq_lens_cpu=[400, 660],
                seq_lens_cpu=torch.tensor([700, 660], dtype=torch.int32),
                out_cache_loc=out_locs_c2,
                extend_is_final_cpu=[True, True],
                hisparse_prefill_caches=req_caches,
            )
            cache.prepare_extend(fb_c2, req_to_token)
            for lid in layer_ids:
                slot = cache.layer_id_to_slot[lid]
                cat_k = torch.cat(
                    [full_keys[lid][0, 300:700], full_keys[lid][1, :660]], dim=0
                )
                cache.begin_extend_layer(lid)
                cache.set_k_buffer(slot, out_locs_c2, cat_k)
                cache.end_extend_layer(lid)
            cache.finish_extend()
            self.assertEqual(len(req_caches[0].layers), 0)
            self.assertEqual(len(req_caches[1].layers), 0)

            # Build linked attention chain for layer-ahead prediction.
            weights = {
                lid: torch.randn((64, head_dim), dtype=torch.float32) * 0.25
                for lid in layer_ids
            }
            attns = {lid: _DummyNextAttn(lid, weights[lid]) for lid in layer_ids}
            attns[2].next_index_attention = weakref.ref(attns[3])
            attns[3].next_index_attention = weakref.ref(attns[4])

            hidden = torch.randn((2, 64), dtype=torch.bfloat16)
            positions = torch.tensor([700, 660], dtype=torch.int64)
            decode_seq_lens = torch.tensor([701, 661], dtype=torch.int32)
            decode_locs = torch.tensor(
                [req_to_token[0, 700].item(), req_to_token[1, 660].item()],
                dtype=torch.int64,
            )
            new_decode_k = {
                lid: (torch.randn((2, 1, head_dim)) * 0.5).to(_FP8) for lid in layer_ids
            }
            for lid in layer_ids:
                cache.set_k_buffer(
                    cache.layer_id_to_slot[lid], decode_locs, new_decode_k[lid]
                )

            scale_log2e = float((head_dim**-0.5) * _LOG2E)
            page_table_dec = (
                torch.stack(
                    [req_to_token[0, :768:128], req_to_token[1, :768:128]], dim=0
                )
                // page_size
            )

            for graph_mode, ahead_scoring in (
                ("baseline", "target_main"),
                ("fused", "target_main"),
                ("baseline", "early_worker"),
                ("in_graph", "target_main"),
            ):
                with (
                    self.subTest(
                        first_gpu=first_gpu,
                        graph_mode=graph_mode,
                        ahead=ahead_scoring,
                    ),
                    envs.SGLANG_INDEX_LAYER_AHEAD.override(True),
                    envs.SGLANG_DSV4_C4_INDEX_GRAPH_MODE.override(graph_mode),
                    envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.override(ahead_scoring),
                ):
                    cache._cpu_indexer = None
                    fb_dec = SimpleNamespace(
                        forward_mode=ForwardMode.DECODE,
                        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                        seq_lens=decode_seq_lens,
                        seq_lens_cpu=decode_seq_lens,
                        out_cache_loc=decode_locs,
                        index_prediction=None,
                    )
                    cache.prepare_decode(fb_dec, req_to_token)
                    for lid in layer_ids:
                        idx_q = attns[lid].predict_index_query(hidden, positions)
                        got = cache.decode_topk(
                            forward_batch=fb_dec,
                            layer=attns[lid].attn,
                            idx_q=idx_q,
                            block_size=page_size,
                            topk_blocks=topk_blocks,
                            init_blocks=1,
                            local_blocks=1,
                            score_type="max",
                            owner_attn=attns[lid],
                            attn_input=hidden,
                            positions=positions,
                            allow_cpu_in_graph=(graph_mode == "in_graph"),
                        )
                        if first_gpu and lid == layer_ids[0]:
                            self.assertIsNone(got)
                            self.assertIsNotNone(fb_dec.index_prediction)
                            continue
                        self.assertEqual(tuple(got.shape), (1, 2, topk_blocks))
                        host_k = cache.host_buffers[cache.layer_id_to_slot[lid]].view(
                            -1, 1, head_dim
                        )
                        expected = _reference_minimax_block_topk(
                            idx_q,
                            host_k,
                            page_table_dec,
                            decode_seq_lens,
                            block_size=page_size,
                            topk_blocks=topk_blocks,
                            init_blocks=1,
                            local_blocks=1,
                            scale_log2e=scale_log2e,
                            score_lse=False,
                        )
                        self.assertTrue(
                            torch.equal(got.squeeze(0), expected),
                            f"Layer {lid} mismatch under {graph_mode}/{ahead_scoring}: "
                            f"{got.squeeze(0)} vs {expected}",
                        )

    def test_predict_index_query_and_layer_linking(self):
        from sglang.srt.layers.rotary_embedding import base as rope_base

        torch.manual_seed(99)
        cfg = _make_m3_hf_config(num_dense=1, num_sparse=2)
        with (
            patch.object(rope_base, "_is_cpu", True),
            get_context().override_server_args(device="cpu"),
            get_parallel().override(
                attn_tp_rank=0,
                attn_tp_size=1,
                attn_dp_size=1,
                tp_rank=0,
                tp_size=1,
                attn_cp_size=1,
                attn_dcp_size=1,
                pp_size=1,
            ),
        ):
            layers = [
                SimpleNamespace(
                    self_attn=MiniMaxM3Attention(
                        config=cfg,
                        layer_id=lid,
                        is_sparse_attention_layer=(lid >= 1),
                        disable_index_value=(lid >= 1),
                    )
                )
                for lid in range(3)
            ]
            link_index_prediction_layers(layers)
            self.assertIsNone(layers[0].self_attn.next_index_attention)
            self.assertIs(
                layers[1].self_attn.next_index_attention(), layers[2].self_attn
            )
            self.assertIsNone(layers[2].self_attn.next_index_attention)

            attn = layers[2].self_attn.to(torch.bfloat16)
            with torch.no_grad():
                for p in attn.parameters():
                    p.normal_(0.0, 0.2)
            hidden = torch.randn((5, cfg.hidden_size), dtype=torch.bfloat16)
            positions = torch.tensor([0, 7, 63, 255, 1024], dtype=torch.int64)

            # Reference: full index_qkv_proj + split + norm + RoPE
            idx_qkv, _ = attn.index_qkv_proj(hidden)
            ref_q, ref_k, _ = attn._split_index_qkv(idx_qkv)
            ref_q, _ = attn._index_qk_norm_rope(
                positions,
                ref_q.clone(),
                ref_k.clone(),
            )
            ref_q = ref_q.view(5, attn.num_idx_heads, attn.idx_head_dim)

            # 1) Before fused_qkv_index is built
            pred_unfused = attn.predict_index_query(hidden, positions)
            self.assertTrue(torch.equal(pred_unfused, ref_q))

            # 2) After maybe_build_fused_qkv_index builds _idx_q_proj
            attn._fuse_qkv_index_enabled = True
            attn._use_fused_qknorm_rope = False
            attn.maybe_build_fused_qkv_index()
            self.assertIsNotNone(attn._idx_q_proj)
            pred_fused = attn.predict_index_query(hidden, positions)
            self.assertTrue(torch.equal(pred_fused, ref_q))

    def test_row_shard_tp8_replica_subgroup_gather(self):
        # Simulate TP8 with 4 index heads -> 4 replica pairs of world=2 sharing one 8-rank group.
        rank_locals = [
            torch.tensor([[100 * r + 1, 100 * r + 2]], dtype=torch.int32)
            for r in range(8)
        ]

        class _FakeEightRankGroup:
            def all_gather_into_tensor(
                self, gathered: torch.Tensor, local: torch.Tensor
            ):
                del local
                for r in range(8):
                    gathered[r : r + 1].copy_(rank_locals[r])

        group = _FakeEightRankGroup()
        # Rank 5 belongs to replica pair (4, 5): rank_in_replica=1, group_offset=4.
        shard_r5 = RowShard(
            group=group,
            rank=1,
            world=2,
            row_align=1,
            group_world=8,
            group_offset=4,
        )
        self.assertEqual(shard_r5.local_rows(2), slice(1, 2))
        dst = torch.zeros((2, 2), dtype=torch.int32)
        shard_r5.gather_into(dst, rank_locals[5])
        expected = torch.cat([rank_locals[4], rank_locals[5]], dim=0)
        self.assertTrue(torch.equal(dst, expected))

        # Verify TP4 (replica_size == 1) leaves row_shard disabled on CPUDecodeIndexer.
        cache_tp4 = MiniMaxIndexKeyCache(
            size=256,
            page_size=128,
            dtype=_FP8,
            head_dim=128,
            layer_ids=[1, 2],
            device="cpu",
            replica_size=1,
        )
        with get_context().override_server_args(device="cpu"):
            self.assertIsNone(cache_tp4.ensure_cpu_indexer().row_shard)

    def test_gating_and_pd_hybrid_vram_dram_descriptors(self):
        hf_ok = _make_m3_hf_config(num_dense=2, num_sparse=3, disable_all_value=True)
        hf_with_v = _make_m3_hf_config(
            num_dense=2, num_sparse=3, disable_all_value=False
        )
        base_args = dict(
            device="cuda",
            tp_size=4,
            attn_tp_size=4,
            enable_hisparse=True,
            speculative_algorithm=None,
            quantization=None,
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
        )
        with override_platform(is_hip=False):
            self.assertTrue(
                use_minimax_index_offload(hf_ok, SimpleNamespace(**base_args))
            )
            self.assertTrue(
                use_minimax_index_offload(
                    hf_ok,
                    SimpleNamespace(**(base_args | {"disaggregation_mode": "decode"})),
                )
            )
            self.assertFalse(
                use_minimax_index_offload(
                    hf_ok,
                    SimpleNamespace(
                        **(
                            base_args
                            | {
                                "disaggregation_mode": "decode",
                                "disaggregation_transfer_backend": "nixl",
                            }
                        )
                    ),
                )
            )
            self.assertFalse(
                use_minimax_index_offload(
                    hf_ok,
                    SimpleNamespace(**(base_args | {"disaggregation_mode": "prefill"})),
                )
            )
            self.assertFalse(
                use_minimax_index_offload(hf_with_v, SimpleNamespace(**base_args))
            )
            with envs.SGLANG_ENABLE_MINIMAX_INDEX_OFFLOAD.override(False):
                self.assertFalse(
                    use_minimax_index_offload(hf_ok, SimpleNamespace(**base_args))
                )

        # Verify StaticKVStorage registers StateType.MINIMAX_INDEX_K with hybrid VRAM/DRAM kinds.
        with get_context().override_server_args(device="cpu"):
            pool = MiniMaxSparseKVPool(
                size=256,
                page_size=128,
                dtype=torch.bfloat16,
                index_dtype=_FP8,
                head_num=1,
                head_dim=128,
                idx_head_dim=128,
                dense_layer_ids=[0, 1],
                sparse_layer_ids=[2, 3, 4],
                disable_value_sparse_layer_ids=[2, 3, 4],
                device="cpu",
                start_layer=0,
                end_layer=5,
                enable_hisparse=True,
                host_to_device_ratio=2,
                offload_index_k=True,
            )
            pool.index_k_cache = MiniMaxIndexKeyCache(
                size=512,
                page_size=128,
                dtype=_FP8,
                head_dim=128,
                layer_ids=[2, 3, 4],
                device="cpu",
                enable_first_gpu=True,
            )
            ptrs, lens, items = pool.get_index_k_state_buf_infos()
            self.assertEqual(len(ptrs), 3)
            self.assertEqual(len(lens), 3)
            self.assertEqual(len(items), 3)
            self.assertEqual(
                pool.get_index_k_state_mem_kinds(), ["VRAM", "DRAM", "DRAM"]
            )
            storage = StaticKVStorage(
                None,
                SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool),
            )
            wire_types = [entry.state_type for entry in storage.wire_entries()]
            self.assertIn(StateType.MINIMAX_INDEX_K, wire_types)

    def test_hisparse_prefetch_minimax_blocks_unit(self):
        from sglang.kernels.ops.attention.dsv4 import c4_tail_merge
        from sglang.srt.managers import hisparse_coordinator as hc_mod

        coord = object.__new__(HiSparseCoordinator)
        coord.is_m3_hisparse = True
        coord.c4_prefetch_stream = SimpleNamespace(
            wait_stream=lambda _s: None,
            wait_event=lambda _e: None,
            record_event=lambda: "mm_prefetch_evt",
        )
        coord.c4_prefetch_mode = "oneshot"
        coord.device_buffer_size = 512  # 4 blocks of 128
        coord.swap_in_block_size = 64
        coord.item_size_bytes = 256
        coord.skip_io = True
        coord._mm_prefetch_block_ids = {}
        coord.num_real_reqs = torch.tensor([2], dtype=torch.int32)
        coord._c4_prefetch_count = torch.zeros(1, dtype=torch.int32)
        coord._c4_prefetch_locs = torch.full((4, 512), -1, dtype=torch.int32)
        coord.req_to_host_pool = torch.zeros((4, 16), dtype=torch.int64)
        coord.req_device_buffer_tokens = torch.full((2, 4, 640), -1, dtype=torch.int32)
        coord.req_device_buffer_token_locs = torch.full(
            (2, 4, 640), -1, dtype=torch.int32
        )
        coord.lru_slots = torch.zeros((2, 4, 512), dtype=torch.int16)
        coord.mem_pool_host = SimpleNamespace(
            k_buffer=[torch.zeros((16, 1, 128)), torch.zeros((16, 1, 128))],
            v_buffer=[torch.zeros((16, 1, 128)), torch.zeros((16, 1, 128))],
        )
        dummy_kv = SimpleNamespace(
            key=lambda: torch.zeros((32, 1, 128)),
            value=lambda: torch.zeros((32, 1, 128)),
        )
        coord.mem_pool_device = SimpleNamespace(
            start_layer=2,
            layer_router=SimpleNamespace(read=lambda _lid: dummy_kv),
        )

        recorded = {}

        def _fake_stage(
            _sc,
            _ms,
            hist,
            _dm,
            _nr,
            local_cnt,
            out,
            _slot,
            _rstart,
            hot_size,
            one_shot=False,
            clean_only=False,
        ):
            recorded["hot_size"] = hot_size
            recorded["one_shot"] = one_shot
            recorded["clean_only"] = clean_only
            local_cnt.fill_(hist.shape[0])
            out.copy_(hist)

        def _fake_mha_load(**kwargs):
            recorded["top_k_blocks"] = kwargs["top_k_blocks"].tolist()
            recorded["sparse_block_size"] = kwargs["sparse_block_size"]
            recorded["locs_width"] = kwargs["top_k_device_locs"].shape[1]

        with (
            patch.object(
                hc_mod,
                "device_module",
                SimpleNamespace(
                    current_stream=lambda: None,
                    stream=lambda _s: contextlib.nullcontext(),
                ),
            ),
            patch.object(c4_tail_merge, "c4_stage_prefetch", _fake_stage),
            patch.object(hc_mod, "load_blocks_to_device_buffer_mha", _fake_mha_load),
        ):
            evt = coord.prefetch_minimax_blocks(
                req_pool_indices=torch.tensor([1, 3], dtype=torch.int32),
                seq_lens=torch.tensor([640, 896], dtype=torch.int32),
                layer_id=3,
                sparse_block_size=128,
                rows=slice(0, 2),
                step_ctrl=torch.zeros(8, dtype=torch.int64),
                mailbox_sync=torch.zeros((2, 16), dtype=torch.int64),
                hist_indices=torch.tensor([[0, 4], [0, 6]], dtype=torch.int32),
                dirty_meta=torch.zeros((2, 4), dtype=torch.int32),
                slot_idx=1,
                q_ready=None,
            )
        self.assertEqual(evt, "mm_prefetch_evt")
        self.assertEqual(recorded["hot_size"], 4)  # 512 // 128 blocks
        self.assertTrue(recorded["one_shot"])
        self.assertTrue(recorded["clean_only"])
        self.assertEqual(recorded["top_k_blocks"], [[0, 4], [0, 6]])
        self.assertEqual(recorded["locs_width"], 256)

    def test_pool_sizing_cell_size_auto_and_shared_dynamic_block_borrowing(self):
        hf_cfg = _make_m3_hf_config(num_dense=2, num_sparse=6, disable_all_value=True)
        model_cfg = SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            context_len=8192,
            head_dim=128,
            v_head_dim=128,
            quantization=None,
            is_encoder_decoder=False,
            get_num_kv_heads=lambda _tp, _dcp=1: 1,
        )

        def _make_args(hisparse_json: str):
            return SimpleNamespace(
                device="cuda",
                tp_size=4,
                attn_tp_size=4,
                attn_cp_size=1,
                dcp_size=1,
                page_size=128,
                kv_cache_dtype="bf16",
                attention_backend="fa3",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_algorithm=None,
                quantization=None,
                disable_radix_cache=True,
                enable_hisparse=True,
                hisparse_config=hisparse_json,
                disaggregation_mode="null",
                disaggregation_transfer_backend="mooncake",
                enable_prefill_cp=False,
                enable_hierarchical_cache=False,
            )

        def _make_kvc(args):
            return SimpleNamespace(
                is_draft_worker=False,
                model_config=model_cfg,
                modelslim_cache_layout=None,
                server_args=args,
                kv_cache_dtype=torch.bfloat16,
                kv_cache_dtype_str="bf16",
                model_dtype=torch.bfloat16,
                device="cuda",
                pool_page_size=128,
                page_size=128,
                attn_dp_size=1,
                pp_size=1,
                use_mla_backend=False,
                is_hybrid_swa=False,
                mambaish_config=None,
                layer_info=SimpleNamespace(
                    start_layer=0,
                    end_layer=8,
                    num_effective_layers=8,
                ),
            )

        # 1) DefaultPoolConfigurator._compute_cell_size saves offloaded index-K HBM bytes.
        hisparse_ratio_json = (
            '{"host_to_device_ratio": 4, "top_k": 512, "device_buffer_size": 512}'
        )
        args_ratio = _make_args(hisparse_ratio_json)
        with (
            get_context().override_server_args(
                device="cpu",
                page_size=128,
                disable_radix_cache=True,
                enable_hisparse=True,
                hisparse_config=hisparse_ratio_json,
            ),
            get_parallel().override(
                tp_size=4,
                attn_tp_size=4,
                attn_dp_size=1,
                attn_cp_size=1,
                attn_dcp_size=1,
                moe_tp_size=4,
                moe_ep_size=1,
                moe_dp_size=1,
                pp_size=1,
            ),
            override_platform(is_hip=False),
        ):
            kvc_ratio = _make_kvc(args_ratio)
            conf = object.__new__(DefaultPoolConfigurator)
            with envs.SGLANG_ENABLE_MINIMAX_INDEX_OFFLOAD.override(False):
                cell_no_offload = conf._compute_cell_size(kvc_ratio, num_layers=8)
            with (
                envs.SGLANG_ENABLE_MINIMAX_INDEX_OFFLOAD.override(True),
                envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(True),
                patch(
                    "sglang.srt.model_executor.pool_configurator.use_first_csa_gpu",
                    return_value=True,
                ),
            ):
                cell_gpu_first = conf._compute_cell_size(kvc_ratio, num_layers=8)
            with (
                envs.SGLANG_ENABLE_MINIMAX_INDEX_OFFLOAD.override(True),
                envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(False),
            ):
                cell_all_cpu = conf._compute_cell_size(kvc_ratio, num_layers=8)
            # 5 offloaded layers * 128 * 2B * ratio(4) = 5120 B/tok saved when gpu_first=True;
            # 6 offloaded layers * 128 * 2B * ratio(4) = 6144 B/tok saved when gpu_first=False.
            self.assertEqual(cell_no_offload - cell_gpu_first, 5 * 128 * 2 * 4)
            self.assertEqual(cell_no_offload - cell_all_cpu, 6 * 128 * 2 * 4)

        # 2) Compare pool_mode="auto" vs pool_mode="shared" with min_context_len < target_context_len.
        budget_bytes = 256 * (1 << 20)  # 256 MB
        hisparse_auto_json = (
            '{"pool_mode": "auto", "top_k": 512, "device_buffer_size": 512, '
            '"target_context_len": 4096, "target_prompt_len": 2048}'
        )
        hisparse_shared_json = (
            '{"pool_mode": "shared", "top_k": 512, "device_buffer_size": 512, '
            '"target_context_len": 4096, "target_prompt_len": 2048, "min_context_len": 512}'
        )
        args_auto = _make_args(hisparse_auto_json)
        args_shared = _make_args(hisparse_shared_json)
        with (
            get_context().override_server_args(
                device="cpu",
                page_size=128,
                disable_radix_cache=True,
                enable_hisparse=True,
                hisparse_config=hisparse_auto_json,
                max_running_requests=None,
                max_total_tokens=None,
                disaggregation_mode="null",
            ),
            get_parallel().override(
                tp_size=4,
                attn_tp_size=4,
                attn_dp_size=1,
                attn_cp_size=1,
                attn_dcp_size=1,
                moe_tp_size=4,
                moe_ep_size=1,
                moe_dp_size=1,
                pp_size=1,
            ),
            override_platform(is_hip=False),
        ):
            kvc_auto = _make_kvc(args_auto)
            self.assertTrue(uses_minimax_hisparse_request_sizing(kvc_auto))
            plan_auto = compute_minimax_hisparse_plan(kvc_auto, budget_bytes)
            self.assertLessEqual(plan_auto.total_bytes, budget_bytes)
            self.assertIsNone(plan_auto.shared_blocks)
            self.assertGreater(
                plan_auto.hisparse_host_tokens, plan_auto.sparse_device_tokens
            )

        with (
            get_context().override_server_args(
                device="cpu",
                page_size=128,
                disable_radix_cache=True,
                enable_hisparse=True,
                hisparse_config=hisparse_shared_json,
                max_running_requests=None,
                max_total_tokens=None,
                disaggregation_mode="null",
            ),
            get_parallel().override(
                tp_size=4,
                attn_tp_size=4,
                attn_dp_size=1,
                attn_cp_size=1,
                attn_dcp_size=1,
                moe_tp_size=4,
                moe_ep_size=1,
                moe_dp_size=1,
                pp_size=1,
            ),
            override_platform(is_hip=False),
        ):
            kvc_shared = _make_kvc(args_shared)
            self.assertTrue(uses_minimax_hisparse_request_sizing(kvc_shared))
            plan_shared = compute_minimax_hisparse_plan(kvc_shared, budget_bytes)
            self.assertLessEqual(plan_shared.total_bytes, budget_bytes)
            self.assertIsNotNone(plan_shared.shared_blocks)
            # Short-context burst concurrency exceeds base target_context concurrency!
            self.assertGreater(
                plan_shared.max_running_requests, plan_shared.base_requests
            )

        # 3) Live MiniMaxSharedMHAStorage + HiSparseTokenToKVPoolAllocator bidirectional block borrowing.
        page_size = 128
        page_bytes = page_size * 1 * 128 * 2
        layout = MiniMaxSharedLayout(
            counts=(4, 2),
            layers=(2, 6),
            page_size=page_size,
            page_bytes=page_bytes,
        )
        self.assertEqual(layout.pages_per_block, (3, 1))
        shared_storage = MiniMaxSharedMHAStorage(
            layout,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            device="cpu",
            live_limit=6 * 3 * page_size,
        )
        with get_context().override_server_args(
            device="cpu",
            page_size=128,
            disable_radix_cache=True,
            enable_hisparse=True,
            hisparse_config=hisparse_shared_json,
        ):
            mm_pool = MiniMaxSparseKVPool(
                size=layout.virtual_tokens(1),
                page_size=page_size,
                dtype=torch.bfloat16,
                index_dtype=_FP8,
                head_num=1,
                head_dim=128,
                idx_head_dim=128,
                dense_layer_ids=[0, 1],
                sparse_layer_ids=[2, 3, 4, 5, 6, 7],
                disable_value_sparse_layer_ids=[2, 3, 4, 5, 6, 7],
                device="cpu",
                start_layer=0,
                end_layer=8,
                enable_hisparse=True,
                offload_index_k=True,
                hisparse_host_tokens=shared_storage.live_limit,
                shared_mha_storage=shared_storage,
            )
            allocator = HiSparseTokenToKVPoolAllocator(
                size=layout.virtual_tokens(1),
                page_size=page_size,
                dtype=torch.bfloat16,
                device=torch.device("cpu"),
                kvcache=mm_pool,
                need_sort=True,
            )
            # Initial sparse pool only owns 2 blocks (256 tokens), but extend requests 4 pages (512 tokens).
            # Allocator must dynamically borrow 2 free blocks from dense_pool -> sparse_pool!
            self.assertEqual(shared_storage.transfers, 0)
            locs = allocator.alloc_extend(
                prefix_lens=torch.tensor([0], dtype=torch.int64),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([512], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([512], dtype=torch.int64),
                last_loc=torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=512,
            )
            self.assertIsNotNone(locs)
            self.assertEqual(locs.numel(), 512)
            self.assertEqual(shared_storage.transfers, 2)
            self.assertEqual(shared_storage.owners.count(1), 4)
            self.assertEqual(shared_storage.owners.count(0), 2)

            # Verify sink pages and active dense/sparse pages do not corrupt one another.
            mm_pool.dense_pool.k_buffer[0][0].fill_(99.0)
            mm_pool.main_pool.k_buffer[0][0].fill_(-77.0)
            self.assertTrue(torch.all(mm_pool.dense_pool.k_buffer[0][0] == 99.0))
            self.assertTrue(torch.all(mm_pool.main_pool.k_buffer[0][0] == -77.0))

            # Free the 512 tokens and allocate 1024 logical-only dense tokens (8 dense pages -> needs 3 dense blocks,
            # forcing a reverse transfer from sparse_pool back to dense_pool!).
            allocator.free(locs)
            dense_locs = allocator.alloc_logical_only(
                prefix_lens=torch.tensor([0], dtype=torch.int64),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([1024], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([1024], dtype=torch.int64),
                last_loc=torch.tensor([-1], dtype=torch.int64),
                extend_num_tokens=1024,
            )
            self.assertIsNotNone(dense_locs)
            self.assertEqual(dense_locs.numel(), 1024)
            self.assertGreaterEqual(shared_storage.transfers, 3)
            self.assertGreaterEqual(shared_storage.owners.count(0), 3)


if __name__ == "__main__":
    unittest.main()
