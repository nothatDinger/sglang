import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.deepseek_v4_hook import apply_deepseek_v4_defaults
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import supports_dsv4_indexer_offload
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import aiter_can_use_preshuffle_paged_mqa
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    _cpu_kernel,
    _dequantize_query,
    _key_views,
    _value_table,
    cpu_index_topk,
)
from sglang.srt.layers.attention.dsv4.indexer import FP8_DTYPE, C4IndexerBackendMixin
from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4IndexerPool,
    DeepSeekV4LayerItem,
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")
register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")


class TestC4CPUIndexer(unittest.TestCase):
    def test_graph_resolution_only_for_hisparse_flash_decode(self):
        arch = "DeepseekV4ForCausalLM"
        for hisparse, hidden_size, backend in (
            (True, 4096, Backend.DISABLED),
            (False, 4096, Backend.FULL),
            (True, 7168, Backend.FULL),
        ):
            hf = SimpleNamespace(
                architectures=[arch], model_type="deepseek_v4", hidden_size=hidden_size
            )
            cfg = SimpleNamespace(
                _model_config=SimpleNamespace(hf_config=hf),
                device="cuda",
                enable_hisparse=hisparse,
                engram_config=None,
                cuda_graph_config=CudaGraphConfig(),
                kv_cache_dtype="fp8_e4m3",
                dsv4_attn_backend="flashmla",
                max_running_requests=32,
                speculative_algorithm=None,
            )
            with (
                self.subTest(hisparse=hisparse, hidden_size=hidden_size),
                envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False),
            ):
                apply_deepseek_v4_defaults(cfg, arch)
                resolved = resolved_view(cfg).cuda_graph_config
                self.assertEqual(resolved.decode.backend, backend)
                self.assertEqual(resolved.prefill, cfg.cuda_graph_config.prefill)

    def test_flash_model_gate(self):
        config = dict(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            hidden_size=4096,
        )
        self.assertTrue(supports_dsv4_indexer_offload(config, "cuda:1"))
        self.assertTrue(supports_dsv4_indexer_offload(config, "xpu"))
        self.assertFalse(supports_dsv4_indexer_offload(config, "npu"))
        self.assertFalse(
            supports_dsv4_indexer_offload(dict(config, hidden_size=7168), "cuda")
        )
        self.assertFalse(
            supports_dsv4_indexer_offload(
                dict(config, model_type="deepseek_v41"), "cuda"
            )
        )

    def test_fp8_paged_scores_and_topk(self):
        torch.manual_seed(37)
        lengths = [133, 0, 11, 13, 4]
        topk = 11
        table = torch.tensor(
            [[3, 1, 2], [-1] * 3, [2, -1, -1], [1, -1, -1], [0, -1, -1]],
            dtype=torch.int32,
        )
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            q = torch.randn(5, 7, 128).to(dtype)
            k = torch.randn(4, 64, 128).to(dtype)
            scales = torch.rand(4, 64, 1) + 0.1
            weights = torch.randn(5, 7)
            for preshuffle in (False, True):
                with self.subTest(dtype=dtype, preshuffle=preshuffle):
                    payload = k.view(torch.uint8)
                    if preshuffle:
                        payload = payload.reshape(4, 4, 16, 8, 16).transpose(2, 3)
                    fused = torch.cat(
                        (
                            payload.reshape(4, -1),
                            scales.view(torch.uint8).reshape(4, -1),
                        ),
                        dim=1,
                    )
                    result = cpu_index_topk(
                        q,
                        weights,
                        (fused, None),
                        table,
                        lengths,
                        (6, topk),
                        page_size=64,
                        fp8_dtype=dtype,
                        preshuffle=preshuffle,
                        weight_scale=1,
                    )
                    keys, sf = _key_views(fused, None, 64, False, preshuffle)
                    for row, length in enumerate(lengths):
                        if length <= topk:
                            self.assertEqual(
                                result[row].tolist(),
                                list(range(length)) + [-1] * (topk - length),
                            )
                            continue
                        ids = table[row, : (length + 63) // 64].long()
                        dense = k.float()[ids].flatten(0, 1)[:length]
                        ref = (
                            (dense @ q[row].float().T).relu() @ weights[row]
                        ) * scales[ids].flatten()[:length]
                        logits = _cpu_kernel().fp8_scores(
                            q[row].float(),
                            weights[row],
                            keys,
                            sf,
                            table[row],
                            length,
                            _value_table(dtype),
                        )
                        torch.testing.assert_close(logits, ref, atol=2e-4, rtol=1e-5)
                        self.assertEqual(
                            set(result[row].tolist()),
                            set(ref.topk(topk).indices.tolist()),
                        )
                    self.assertTrue(result[-1].eq(-1).all())

    def test_fp4_packed_and_split_layouts(self):
        torch.manual_seed(83)
        heads = 32
        # Construct the logical operands first, then write the cache and Q ABI.
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )

        def operands(shape):
            nibbles = torch.randint(16, (*shape, 128), dtype=torch.uint8)
            exp = torch.randint(124, 130, (*shape, 4), dtype=torch.uint8)
            dense = lut[nibbles.long()] * (2.0 ** (exp.int() - 127)).repeat_interleave(
                32, dim=-1
            )
            return nibbles[..., ::2] | (nibbles[..., 1::2] << 4), exp, dense

        k, kexp, kd = operands((3, 64))
        q, qexp, qd = operands((1, heads))
        w = torch.randn(1, heads)
        table = torch.tensor([[2, 0]], dtype=torch.int32)
        length = 107
        ref = (
            (kd[table[0].long()].reshape(-1, 128)[:length] @ qd[0].T).relu() @ w[0]
        ) * 0.125
        for split in (False, True):
            with self.subTest(split=split):
                if split:
                    payload = (
                        k.view(3, 64, 4, 16).transpose(1, 2).contiguous().unsqueeze(1)
                    )
                    scales = torch.empty(3, 1, 4, 64, dtype=torch.uint8)
                    slots = torch.arange(64)
                    scales[:, 0, :, (slots % 16) * 4 + slots // 16] = kexp.transpose(
                        1, 2
                    )
                    scale_q = torch.zeros(1, 1, 4, 16, 4, dtype=torch.uint8)
                    scale_q[:, 0, :, :, : heads // 16] = qexp.reshape(
                        1, heads // 16, 16, 4
                    ).permute(0, 3, 2, 1)
                else:
                    payload = torch.cat((k.flatten(1), kexp.flatten(1)), dim=1)
                    scales = None
                    scale_q = qexp.view(torch.int32).squeeze(-1)
                torch.testing.assert_close(
                    _dequantize_query((q, scale_q), FP8_DTYPE, split), qd
                )
                keys, sf = _key_views(payload, scales, 64, True, False)
                logits = _cpu_kernel().fp4_scores(
                    qd[0], w[0] * 0.125, keys, sf, table[0], length, _value_table(None)
                )
                torch.testing.assert_close(logits, ref, atol=1e-4, rtol=2e-5)
                result = cpu_index_topk(
                    (q, scale_q),
                    w if split else w * 0.125,
                    (payload, scales),
                    table,
                    [length],
                    (1, 17),
                    page_size=64,
                    fp8_dtype=FP8_DTYPE,
                    preshuffle=False,
                    weight_scale=0.125,
                )
                self.assertEqual(
                    set(result[0].tolist()), set(ref.topk(17).indices.tolist())
                )

    def test_decode_swaps_logical_indices_for_the_local_csa_layer(self):
        table = torch.tensor([[2, 0], [1, -1]], dtype=torch.int32)
        lengths = torch.tensor([65, 2], dtype=torch.int32)
        meta = PagedIndexerMetadata(256, 64, table, lengths, True, cpu_decode=True)
        fused = torch.zeros(3, 64 * 132, dtype=torch.uint8)
        keys = fused[:, : 64 * 128].view(FP8_DTYPE).view(3, 64, 128)
        fused[:, 64 * 128 :].view(torch.float32).fill_(1)
        q = torch.zeros(2, 1, 128).to(FP8_DTYPE)
        q[..., 0] = 1
        keys[2, 3, 0] = 1
        keys[0, 0, 0] = 2
        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool.wait_layer_transfer = Mock()
        pool.layer_mapping = {19: DeepSeekV4LayerItem(4, 1)}
        pool.c4_indexer_kv_pool = object.__new__(DeepSeekV4IndexerPool)
        pool.c4_indexer_kv_pool.uses_aiter_fp4_layout = False
        pool.c4_indexer_kv_pool.host_buffers = [torch.zeros_like(fused), fused]
        backend = C4IndexerBackendMixin()
        backend.token_to_kv_pool = pool
        page_indices = torch.full((2, 2), -1, dtype=torch.int32)
        core = SimpleNamespace(
            positions=torch.arange(2),
            c4_sparse_page_indices=page_indices,
            c4_sparse_raw_indices=None,
        )
        backend.forward_metadata = SimpleNamespace(
            indexer_metadata=meta, core_metadata=core
        )
        backend._forward_prepare_normal = Mock(return_value=(q, torch.ones(2, 1, 1)))
        coordinator = Mock(raw_indices_buffer=page_indices.clone())
        coordinator.swap_in_selected_pages.return_value = torch.tensor(
            [[5, 7], [12, 9]], dtype=torch.int32
        )
        backend.hisparse_coordinator = coordinator
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, req_pool_indices=torch.tensor([13, 8])
        )
        indexer = SimpleNamespace(use_fp4_indexer=False, layer_id=19, weight_scale=1.0)

        with (
            patch(
                "sglang.srt.layers.attention.dsv4.indexer.get_global_indexer_capturer"
            ) as capture,
            patch(
                "sglang.srt.layers.attention.dsv4.indexer.aiter_can_use_preshuffle_paged_mqa",
                return_value=False,
            ),
        ):
            for slot, capturer in ((3, None), (6, Mock())):
                capture.return_value = capturer
                keys[2, slot, 0] = 4
                backend.forward_c4_indexer(
                    torch.empty(2, 1), torch.empty(2, 1), indexer, batch
                )
                kwargs = coordinator.swap_in_selected_pages.call_args.kwargs
                self.assertEqual(kwargs["layer_id"], 1)
                self.assertIs(kwargs["req_pool_indices"], batch.req_pool_indices)
                self.assertIs(kwargs["compressed_seq_lens"], lengths)
                self.assertEqual(set(kwargs["top_k_result"][0].tolist()), {slot, 64})
                self.assertEqual(kwargs["top_k_result"][1].tolist(), [0, 1])
                if capturer is None:
                    self.assertEqual(
                        kwargs["top_k_result"].data_ptr(),
                        coordinator.raw_indices_buffer.data_ptr(),
                    )
                else:
                    capturer.capture.assert_called_with(1, kwargs["top_k_result"])
                self.assertIs(
                    core.c4_sparse_page_indices,
                    coordinator.swap_in_selected_pages.return_value,
                )
                keys[2, slot, 0] = 0
        pool.wait_layer_transfer.assert_called_with(19)

    @unittest.skipUnless(
        torch.cuda.is_available() or torch.xpu.is_available(),
        "requires a mapped host allocation",
    )
    def test_gpu_store_is_visible_to_cpu_decode(self):
        device = "cuda" if torch.cuda.is_available() else "xpu"
        pool = DeepSeekV4IndexerPool(
            size=256,
            page_size=64,
            dtype=torch.uint8,
            index_head_dim=128,
            layer_num=2,
            device=device,
            enable_memory_saver=False,
            use_fp4_indexer=False,
            offload_to_cpu=True,
        )
        self.assertTrue(all(buf.is_pinned() for buf in pool.host_buffers))
        q = torch.ones(1, 1, 128, device=device).to(FP8_DTYPE)
        w = torch.ones(1, 1, device=device)
        table = torch.tensor([[2, 1]], dtype=torch.int32)
        for layer, best in ((0, 5), (1, 17)):
            locations = torch.tensor(
                [2 * 64 + best, 64], dtype=torch.int64, device=device
            )
            keys = torch.ones(2, 128, device=device).to(FP8_DTYPE)
            pool.set_index_k_scale_buffer(
                layer, locations, keys, torch.ones(2, device=device)
            )
        for layer, best in ((0, 5), (1, 17)):
            result = cpu_index_topk(
                q,
                w,
                pool.get_host_buffers(layer),
                table,
                [65],
                (1, 2),
                page_size=64,
                fp8_dtype=FP8_DTYPE,
                preshuffle=aiter_can_use_preshuffle_paged_mqa(),
                weight_scale=1,
            )
            self.assertEqual(set(result[0].tolist()), {best, 64})


if __name__ == "__main__":
    unittest.main()
