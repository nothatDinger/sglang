"""Exercise the GLM HiSparse index pool with native stores, gathers and CPU TopK."""

import contextlib
import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.kvcache import dsa_index_k_cache, dsv4_index_k_cache
from sglang.srt.arg_groups.model_overrides.deepseek_v2 import _deepseek_family_overrides
from sglang.srt.configs.model_config import dsa_layer_skips_topk, use_glm_index_offload
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import (
    dsa_indexer,
    dsa_indexer_kpool,
    glm_index_offload,
    kpool_fp8_index,
)
from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
    DeepseekSparseAttnBackendKPoolMixin,
    hisparse_kpool_attention_table,
)
from sglang.srt.layers.attention.dsv4.cpu_indexer import link_index_prediction_layers
from sglang.srt.layers.attention.dsv4.prefill_index_cache import request_index_caches
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.pool_host import common
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

FP8 = torch.float8_e4m3fn


@pytest.fixture(params=["cpu", "cuda"])
def device(request, monkeypatch):
    device = torch.device(request.param)
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.version.hip:
            pytest.skip("requires an NVIDIA GPU")
        return device

    def mapped(shape, dtype, target_device):
        host = torch.zeros(shape, dtype=dtype, device="cpu")
        return host, host

    monkeypatch.setattr(common, "alloc_mapped_host_buffer", mapped)
    # Use the interpreter for reductions and nested KPool helpers as well.
    monkeypatch.setattr(tl, "sum", lambda x: tl.reduce(x, 0, tl.standard._sum_combine))
    monkeypatch.setattr(
        tl, "max", lambda x, axis: tl.reduce(x, axis, tl.standard._elementwise_max)
    )
    for module, name in (
        (dsa_index_k_cache, "_set_k_and_s_triton_kernel"),
        (dsa_index_k_cache, "_get_k_and_s_triton_kernel"),
        (dsv4_index_k_cache, "_copy_index_rows"),
        (kpool_fp8_index, "_append_kpool_tail_to_topk_kernel"),
        (kpool_fp8_index, "_kpool_decode_update_and_maybe_write_cache_kernel"),
        (kpool_fp8_index, "_kpool_cache_k_offsets"),
        (kpool_fp8_index, "_gather_index_k_scale_prefix_into_kernel"),
        (kpool_fp8_index, "_hadamard128"),
        (kpool_fp8_index, "_hadamard128_stage"),
    ):
        monkeypatch.setattr(module, name, InterpretedFunction(getattr(module, name).fn))
    return device


def make_pool(device, ratio, *, pages=7, offload=True, skip_topk_layers=(False, True)):
    return HiSparseDSATokenToKVPool(
        size=pages * 64 * ratio,
        page_size=64 * ratio,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dim=576,
        dtype=torch.bfloat16,
        layer_num=len(skip_topk_layers),
        index_head_dim=128,
        device=str(device),
        index_kpool=ratio,
        index_kpool_compress=ratio > 1,
        enable_memory_saver=False,
        max_running_requests=4,
        skip_topk_layers=list(skip_topk_layers),
        host_to_device_ratio=2,
        offload_index_k=offload,
    )


@pytest.mark.parametrize("ratio", [1, 4], ids=["ordinary", "flash"])
def test_chunked_prefill_and_first_decode(device, ratio, monkeypatch):
    pool = make_pool(device, ratio)
    cache = pool.glm_index_cache
    host = cache.host_buffers[0]
    assert host.shape == (15, 64 * 132)
    resident = make_pool(device, ratio, offload=False)
    assert resident.get_kv_size_bytes() - pool.get_kv_size_bytes() == host.nbytes
    assert (
        len(resident.get_device_pool_infos()) == len(pool.get_device_pool_infos()) + 1
    )
    assert host.device.type == "cpu" and cache.host_buffers[1].numel() == 0
    if device.type == "cuda":
        assert host.is_pinned()

    # Fragment even the first two logical pages. No index transformation may
    # accidentally substitute the compact HBM page number in attention's table.
    full_page = 64 * ratio
    slots = (
        torch.tensor([5, 2], device=device)[:, None] * full_page
        + torch.arange(full_page, device=device)
    ).reshape(1, -1)
    req_pool = SimpleNamespace(req_to_token=slots)
    monkeypatch.setattr(glm_index_offload, "get_req_to_token_pool", lambda: req_pool)
    req = SimpleNamespace(kv=ReqKvInfo())
    model_layer = 3 if ratio > 1 else 0
    outer = (
        SimpleNamespace(full_attention_layer_id_mapping={3: 0}) if ratio > 1 else pool
    )
    layer = (id(pool), model_layer)
    start = 0
    for end, final in [(63 * ratio + 1, False), (68 * ratio - 1, True)]:
        positions = torch.arange(start, end, device=device)
        loc = slots[0, positions]
        owners = request_index_caches([req], [final])
        fb = SimpleNamespace(
            positions=positions,
            hisparse_prefill_caches=owners,
            seq_lens_cpu=torch.tensor([end]),
            extend_seq_lens_cpu=[end - start],
            extend_is_final_cpu=[final],
            out_cache_loc=loc,
            req_pool_indices=torch.tensor([0], device=device),
        )
        with cache.prefill_layer(outer, model_layer, fb):
            assert (
                pool.get_index_k_with_scale_buffer(0).data_ptr()
                != cache.buffer[0].data_ptr()
            )
            closed = (positions + 1) % ratio == 0
            ids = positions[closed] // ratio
            keys = torch.zeros((ids.numel(), 128), device=device)
            keys[:, 0] = torch.where(ids % 2 == 0, 1.0, -1.0)
            pool.set_index_k_scale_buffer(
                0, loc[closed] // ratio, keys.to(FP8), ids.float() + 1.25
            )
            cache.publish()
            groups = end // ratio
            raw, scales = pool.get_index_k_scale_buffer(
                0,
                torch.tensor([groups], device=device),
                slots[:, ::full_page] // full_page,
                groups,
                groups,
            )
            if ratio == 4:
                # Flash's ragged prefill plan gathers K/scale from a flattened page list.
                pages = dsa_indexer_kpool._prefill_index_pages(
                    pool, (slots[0, ::full_page] // full_page)
                )
                gathered = torch.empty_like(raw)
                scale = torch.empty(groups, device=device)
                kpool_fp8_index.gather_index_k_scale_prefix_into(
                    pool,
                    pool.get_index_k_with_scale_buffer(0),
                    pages,
                    groups,
                    gathered,
                    scale,
                )
                torch.testing.assert_close(gathered, raw)
                torch.testing.assert_close(scale, scales.view(torch.float32).flatten())
            expected = torch.arange(groups, device=device)
            torch.testing.assert_close(
                raw.view(FP8).float()[:, 0], torch.where(expected % 2 == 0, 1.0, -1.0)
            )
            torch.testing.assert_close(
                scales.view(torch.float32).flatten(), expected.float() + 1.25
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        if not final:
            assert layer in owners[0].layers
            # Poison one host key. The next prefill must read its HBM copy.
            host[5, 0] = 0
        else:
            assert req.kv.prefill_index_cache is None and owners[0].final_layers
            ForwardBatch.release_finished_prefill_index_pages(fb)
            assert not owners[0].layers and not owners[0].final_layers
        start = end
    assert host[5, 0] == 0
    assert cache.active_buffer is None and not hasattr(fb, "_glm_decode_index")

    # Complete row 67 after staging Q. Both the just-written row and older
    # non-contiguous pages participate in one global selection.
    lengths = torch.tensor([68 * ratio], dtype=torch.int32, device=device)
    loc = slots[0, lengths.long() - 1]
    fb = SimpleNamespace(out_cache_loc=loc, seq_lens=lengths)
    meta = SimpleNamespace(get_page_table_64=lambda: slots[:, ::64] // 64)
    index = SimpleNamespace(
        layer_id=model_layer, index_topk=4 * ratio, num_init_tokens=int(ratio == 1)
    )
    q = torch.zeros(1, 2, 128, device=device)
    q[0, :, 0] = torch.tensor([1.0, -1.0], device=device)
    w = torch.tensor([[1.0, 0.5]], device=device)
    with envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(2):
        out, lengths = cache.stage_decode(outer, index, fb, meta, q.to(FP8), w)
    key = torch.zeros(1, 128, device=device)
    key[:, 0] = 1.0
    pool.set_index_k_scale_buffer(
        0, loc // ratio, key.to(FP8), torch.tensor([400.0], device=device)
    )
    selected = cache.finish_decode(fb, out, lengths)[0].tolist()
    groups = [0, 64, 66, 67] if ratio == 1 else [62, 64, 66, 67]
    expected = [g * ratio + t for g in groups for t in range(ratio)]
    assert sorted(t for t in selected if t >= 0) == expected
    assert selected.count(-1) == ratio - 1


def test_subbatches_start_with_their_own_index_rows(device):
    pool = make_pool(device, 1, skip_topk_layers=(False, False))
    cache = pool.glm_index_cache
    layers = []
    for layer_id in range(2):
        attention = torch.nn.Module()
        attention.layer_id = layer_id
        attention.indexer = SimpleNamespace(layer_id=layer_id, index_topk=2)
        layers.append(SimpleNamespace(self_attn=attention))
    link_index_prediction_layers(layers, subbatch_start=1)
    source, target = (layer.self_attn for layer in layers)
    target.predict_index_query = Mock()
    cache.predict_next(
        pool, source.indexer, SimpleNamespace(can_run_tbo=True), None, None, (2, 2)
    )
    target.predict_index_query.assert_not_called()

    q = torch.zeros((1, 1, 128), device=device).to(FP8)
    weights = torch.ones((1, 1), device=device)
    children = []
    for page, length in [(3, 2), (5, 1)]:
        table = torch.tensor([[page]], dtype=torch.int32, device=device)
        metadata = SimpleNamespace(get_page_table_64=lambda: table)
        fb = SimpleNamespace(
            seq_lens=table.new_tensor([length]),
            out_cache_loc=table.new_tensor([page * 64 + length - 1]),
        )
        out, lengths = cache.stage_decode(
            pool, target.indexer, fb, metadata, q, weights
        )
        children.append((fb, out, lengths))
    assert [cache.finish_decode(*child).tolist() for child in children] == [
        [[0, 1]],
        [[0, -1]],
    ]


def test_flash_full_width_and_ragged_tail(device):
    # The full 512-group selection, three possible tail slots and graph padding.
    pool = make_pool(device, 4)
    cache = pool.glm_index_cache
    lengths = torch.tensor(
        [2060, 2061, 2062, 2063, 3, 0], dtype=torch.int32, device=device
    )
    page_order = torch.arange(1, 10, device=device)
    real_pages = (page_order[:, None] * 4 + torch.arange(4, device=device)).flatten()
    meta = SimpleNamespace(get_page_table_64=lambda: real_pages.expand(6, -1))
    loc = torch.where(lengths > 0, lengths + 255, 0)
    fb = SimpleNamespace(out_cache_loc=loc, seq_lens=lengths)
    # Fill canonical host rows directly. This exercises the CPU selection with
    # monotonically increasing scores and exact cutoffs even at budget 512.
    buf = cache.host_buffers[0]
    buf[:, : 64 * 128].view(-1, 64, 128)[:, :, 0] = (
        torch.tensor(1.0).to(FP8).view(torch.uint8)
    )
    scales = buf[:, 64 * 128 :].view(torch.float32)
    scales.copy_(torch.arange(scales.numel(), dtype=torch.float32).reshape_as(scales))
    q = torch.zeros(6, 1, 128, device=device)
    q[:, :, 0] = 1
    with envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(2):
        out, valid_lens = cache.stage_decode(
            pool,
            SimpleNamespace(layer_id=0, index_topk=2048),
            fb,
            meta,
            q.to(FP8),
            torch.ones(6, 1, device=device),
        )
    result = cache.finish_decode(fb, out, valid_lens).cpu()
    assert result.shape == (6, 2051)
    for row, length in enumerate(lengths.tolist()):
        selected = result[row].tolist()
        begin = max(0, (length // 4 - 512) * 4)
        assert sorted(t for t in selected if t >= 0) == list(range(begin, length))
        assert selected[len(range(begin, length)) :] == [-1] * (2051 - (length - begin))


@pytest.mark.parametrize(
    "name,arch,ratio",
    [
        ("GLM-5.3", "GlmMoeDsaForCausalLM", 1),
        ("GLM-5.3-Flash", "Glm5NextForConditionalGeneration", 4),
    ],
)
def test_offload_switch_controls_budget_and_graph(name, arch, ratio):
    hf = SimpleNamespace(
        architectures=[arch], index_kpool=ratio, index_topk=2048, index_head_dim=128
    )
    args = SimpleNamespace(
        model_path=f"/models/{name}",
        device="cuda",
        enable_hisparse=True,
        dcp_size=1,
        enable_prefill_cp=False,
        attention_backend="dsa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        cuda_graph_config=CudaGraphConfig.from_dict(
            {"decode": {"backend": "full", "bs": [1, 4]}}
        ),
    )
    kvc = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf),
        server_args=args,
        is_draft_worker=False,
    )
    conf = object.__new__(DefaultPoolConfigurator)
    with get_context().override_server_args(
        enable_hisparse=True, hisparse_config='{"host_to_device_ratio":2}'
    ):
        with envs.SGLANG_GLM_INDEX_OFFLOAD.override(False):
            assert not use_glm_index_offload(hf, args)
            assert (
                conf._compute_dsa_indexer_cell_size(kvc=kvc, num_layers=2)
                == 2 * 2 * 132 // ratio
            )
            assert "cuda_graph_config" not in _deepseek_family_overrides(args, hf)
        with envs.SGLANG_GLM_INDEX_OFFLOAD.override(None):
            assert use_glm_index_offload(hf, args)
            assert conf._compute_dsa_indexer_cell_size(kvc=kvc, num_layers=2) == 0
            graph = _deepseek_family_overrides(args, hf)["cuda_graph_config"]
            assert graph.decode.backend == Backend.BREAKABLE and graph.decode.bs == [
                1,
                4,
            ]
            assert graph.prefill.backend == Backend.DISABLED
            args.cuda_graph_config = CudaGraphConfig.from_dict(
                {"decode": {"backend": "disabled"}}
            )
            assert (
                _deepseek_family_overrides(args, hf)["cuda_graph_config"].decode.backend
                == Backend.DISABLED
            )
            args.speculative_algorithm = "EAGLE"
            assert not use_glm_index_offload(hf, args)
            args.speculative_algorithm = None
            args.model_path = "/models/renamed"
            assert use_glm_index_offload(hf, args) == (ratio == 4)
            with envs.SGLANG_GLM_INDEX_OFFLOAD.override(True):
                assert use_glm_index_offload(hf, args)


@pytest.mark.parametrize("ratio", [1, 4])
@pytest.mark.parametrize("layer_ahead", [False, True])
def test_decode_entrypoint_with_live_key_updates(
    device, ratio, layer_ahead, monkeypatch
):
    from sglang.kernels.ops.quantization import act_quant_triton
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
        _finish_absorb_output,
    )
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    # Use small projections to exercise the indexer entry points, writer,
    # KPool gate/APE/tail kernel, CPU selector and graph without a checkpoint.
    pattern = "FSSFSFFS"
    config = SimpleNamespace(
        architectures=[
            "GlmMoeDsaForCausalLM" if ratio == 1 else "Glm5NextForConditionalGeneration"
        ],
        index_topk=ratio,
        indexer_types=["shared" if kind == "S" else "full" for kind in pattern]
        if ratio == 1
        else None,
        index_topk_pattern=pattern if ratio == 4 else None,
    )
    skip = [dsa_layer_skips_topk(config, i) for i in range(len(pattern))]
    pool = make_pool(device, ratio, skip_topk_layers=skip)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1], device=device),
        out_cache_loc=torch.zeros(1, dtype=torch.int64, device=device),
        seq_lens=torch.zeros(1, dtype=torch.int32, device=device),
    )
    table = (torch.arange(ratio, device=device) + 5 * ratio).int().view(1, -1)
    meta = SimpleNamespace(
        get_page_table_64=lambda: table, get_seqlens_int32=lambda: fb.seq_lens
    )
    backend = SimpleNamespace(get_indexer_metadata=lambda *_: meta)
    module = dsa_indexer_kpool if ratio == 4 else dsa_indexer
    monkeypatch.setattr(module, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(module, "get_token_to_kv_pool", lambda: pool)

    def quantize(x, *unused):
        return x.to(FP8), torch.ones(x.shape[:-1], device=device)

    monkeypatch.setattr(act_quant_triton, "act_quant", quantize)
    cls = module.IndexerKPool if ratio == 4 else module.Indexer
    index = object.__new__(cls)
    torch.nn.Module.__init__(index)
    index.index_topk = ratio
    index.block_size, index.scale_fmt, index.alt_stream = 128, None, None
    index.n_heads, index.head_dim = 1, 128
    index.wq_b = lambda latent: (latent, None)
    index.skip_rope = True
    index._get_k_bf16 = lambda hidden, positions: hidden
    q = torch.zeros(1, 1, 128, dtype=torch.bfloat16, device=device)
    q[:, :, 0] = 1
    x = torch.zeros(1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.ones(1, 1, device=device)
    if ratio == 4:
        monkeypatch.setattr(module, "rotate_activation", lambda query: query)
        index.index_kpool = 4
        index.index_kpool_compress_gate = torch.zeros(
            128, 128, device=device, dtype=x.dtype
        )
        index.index_kpool_compress_ape = torch.zeros(4, 128, device=device)
        index.index_kpool_compress_ape[0] = 8
        index._get_q_k_bf16 = lambda latent, hidden, *args: (q, hidden, None, None)
        index._resolve_head_gate_weights = lambda *args: weights
    else:
        index.use_aiter_fused_fp8_writer = index.apply_hadamard = False
        index.use_dsa_indexer_fusion = False
        index.weights_proj = SimpleNamespace(set_lora=False)
        index._get_q_k_bf16 = lambda latent, hidden, *args: (q, hidden, None)
        index._quantize_query = lambda q, fn: fn(q)
        index._get_logits_head_gate = lambda *args: weights
    pos = torch.zeros(1, dtype=torch.int64, device=device)
    result = torch.empty((1, 2 * ratio - 1), dtype=torch.int32, device=device)
    layers = []
    layer_inputs = [torch.full_like(x, -i - 1) for i in range(len(pattern))]
    layer_inputs[5].zero_()
    layer_inputs[5][:, 0] = 1
    layer_inputs[6] = x
    for i, shared in enumerate(skip):
        attn = object.__new__(DeepseekV2AttentionMLA)
        torch.nn.Module.__init__(attn)
        attn.layer_id, attn.skip_topk, attn.is_nextn = i, shared, False
        attn.next_skip_topk = dsa_layer_skips_topk(config, i + 1)
        attn.o_proj = lambda output: (output, None)
        layers.append(SimpleNamespace(self_attn=attn))
        if shared:
            # Use a sentinel to exercise IndexShare independently of module presence.
            attn.indexer = SimpleNamespace(layer_id=i) if i == 1 else None
            continue
        attn.indexer = copy.deepcopy(index)
        attn.indexer.layer_id = i
        attn.q_a_proj = Mock(side_effect=lambda hidden: (2 * hidden, None))
        attn.q_a_layernorm = torch.nn.Identity()
        if layer_ahead and i:
            attn.indexer._get_q_k_bf16 = Mock(
                side_effect=AssertionError("rescored real Q")
            )
    if layer_ahead:
        link_index_prediction_layers(layers)

    def step():
        model_pos = pos.expand(3, -1) if ratio == 4 else pos
        carried = None
        for layer, hidden in zip(layers, layer_inputs):
            attn = layer.self_attn
            if attn.should_run_indexer(carried):
                indices = attn.indexer.forward_cuda(
                    hidden, q, model_pos, fb, attn.layer_id
                )
            else:
                assert carried is not None
                indices = carried
            _, carried = _finish_absorb_output(attn, hidden, None, indices)
        result.copy_(indices)

    def inputs(length, value):
        x[:, 0].fill_(value)
        fb.seq_lens.fill_(length)
        pos.fill_(max(length - 1, 0))
        fb.out_cache_loc.fill_(5 * 64 * ratio + length - 1 if length else 0)

    with envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(2):
        if device.type == "cuda":
            inputs(12, 0)
            step()
            inputs(0, 0)
            torch.cuda.synchronize()
            graph = bcg.BreakableCUDAGraph()
            with bcg.BreakableCUDAGraphCapture(
                graph, pool=torch.cuda.graph_pool_handle(), stream=torch.cuda.Stream()
            ):
                step()
            run = graph.replay
        else:
            run = step
        values = [8, 1, 1, 1, 1, 10, 10, 10, 12, 1, 1, 1]
        for length, value in enumerate(values, 1):
            inputs(length, value)
            run()
            selected = result[0].tolist()
            if ratio == 1:
                # Each equal-score token is an admissible TopK tie.
                assert (
                    values[selected[0]] == max(values[:length])
                    and 0 <= selected[0] < length
                )
            else:
                # The learned APE favours the first key of each group. Averaging
                # the four keys would instead pick group 1 after its fourth token.
                full = length // 4
                best = 2 if full == 3 else 0
                expected = (list(range(4 * best, 4 * best + 4)) if full else []) + list(
                    range(full * 4, length)
                )
                assert selected == expected + [-1] * (len(selected) - len(expected))

    if envs.SGLANG_DEBUG_INDEX_AHEAD_SCORING.get() == "auto":
        assert fb._glm_decode_index[1].ahead_scoring == "target_main"
    layers[0].self_attn.q_a_proj.assert_not_called()
    for source, target in ((0, 3), (3, 5), (5, 6)):
        calls = layers[target].self_attn.q_a_proj.call_args_list
        if layer_ahead:
            assert calls and all(call.args[0] is layer_inputs[source] for call in calls)
        else:
            assert not calls
    assert getattr(fb, "index_prediction", None) is None


def test_hisparse_attention_preserves_flash_tail_and_scheduler_width():
    backend = DeepseekSparseAttnBackendKPoolMixin()
    backend.dsa_index_kpool, backend.dsa_index_topk = 4, 2048
    backend.dsa_kv_cache_store_fp8 = True
    backend.hisparse_coordinator = object()
    ids = torch.arange(2051, dtype=torch.int32).expand(2, -1)
    for impl in ("flashmla_sparse", "flashmla_kv", "flashinfer_sparse_mla"):
        backend._check_kpool_tail_backend(ids, impl, "decode")
        table = hisparse_kpool_attention_table(ids, 4, impl)
        assert table.shape == (2, backend.flashmla_topk) == (2, 2176)
        torch.testing.assert_close(table[:, :2051], ids)
        assert (table[:, 2051:] == -1).all()
    backend.device_sm_major = 9
    assert backend._resolve_kpool_tail_backend(ids, "flashmla_sparse") == "fa3"
    backend.device_sm_major = 10
    assert (
        backend._resolve_kpool_tail_backend(ids, "flashmla_sparse") == "flashmla_sparse"
    )


def test_gpu_first_dsa_layer_allocation_budget_and_mixed_decode(device, monkeypatch):
    from sglang.srt.layers.attention.dsa import glm_index_offload
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    monkeypatch.setattr(glm_index_offload, "use_first_csa_gpu", lambda _dev: True)
    # Slot 0 is skip_topk, so slot 1 is the first active DSA layer -> gpu_slot == 1.
    pool = make_pool(device, 4, skip_topk_layers=(True, False, False))
    cache = pool.glm_index_cache
    assert cache.gpu_slot == 1
    assert cache.host_buffers[0].numel() == 0 and cache.buffer[0].numel() == 0
    assert cache.host_buffers[1].numel() == 0 and cache.buffer[1].numel() > 0
    assert cache.host_buffers[2].numel() > 0 and cache.buffer[2].numel() > 0
    assert cache.state_mem_kinds() == ["VRAM", "VRAM", "DRAM"]
    ptrs, lens, item_lens = cache.state_buf_infos()
    assert lens[0] == 0 and item_lens[0] == 0
    assert ptrs[1] == cache.buffer[1].data_ptr() and lens[1] == cache.buffer[1].nbytes
    assert (
        ptrs[2] == cache.host_buffers[2].data_ptr()
        and lens[2] == cache.host_buffers[2].nbytes
    )

    # Prefill on gpu_slot must bypass GLMPrefillIndexBatch staging.
    fb_prefill = SimpleNamespace()
    with cache.prefill_layer(pool, 1, fb_prefill):
        assert cache.active_batch is None and cache.active_buffer is None
    assert not hasattr(fb_prefill, "_glm_prefill_index_batch")

    # _compute_dsa_indexer_cell_size charges 1 active layer when use_first_csa_gpu is True.
    hf = SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        index_kpool=4,
        index_topk=2048,
        index_head_dim=128,
        index_topk_pattern="SFF",
    )
    args = SimpleNamespace(
        model_path="/models/GLM-5.3-Flash",
        device="cuda",
        enable_hisparse=True,
        dcp_size=1,
        enable_prefill_cp=False,
    )
    kvc = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf),
        server_args=args,
        is_draft_worker=False,
        device="cuda",
    )
    conf = object.__new__(DefaultPoolConfigurator)
    with get_context().override_server_args(
        enable_hisparse=True, hisparse_config='{"host_to_device_ratio":2}'
    ):
        with envs.SGLANG_INDEX_LAYER_AHEAD.override(True):
            with envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(False):
                assert conf._compute_dsa_indexer_cell_size(kvc=kvc, num_layers=3) == 0
            with envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(True):
                assert (
                    conf._compute_dsa_indexer_cell_size(kvc=kvc, num_layers=3)
                    == 1 * 2 * 132 // 4
                )

    # Exercise mixed GPU-first (layer 1) -> predicted CPU-scored (layer 2) decode.
    from sglang.kernels.ops.quantization import act_quant_triton

    fb = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1], device=device),
        out_cache_loc=torch.tensor([5 * 256 + 3], dtype=torch.int64, device=device),
        seq_lens=torch.tensor([4], dtype=torch.int32, device=device),
    )
    table = (torch.arange(4, device=device) + 20).int().view(1, -1)
    meta = SimpleNamespace(
        get_page_table_64=lambda: table, get_seqlens_int32=lambda: fb.seq_lens
    )
    monkeypatch.setattr(
        dsa_indexer_kpool,
        "get_attn_backend",
        lambda: SimpleNamespace(get_indexer_metadata=lambda *_: meta),
    )
    monkeypatch.setattr(dsa_indexer_kpool, "get_token_to_kv_pool", lambda: pool)
    monkeypatch.setattr(
        act_quant_triton,
        "act_quant",
        lambda t, *_: (t.to(FP8), torch.ones(t.shape[:-1], device=device)),
    )
    monkeypatch.setattr(dsa_indexer_kpool, "rotate_activation", lambda q_in: q_in)

    q = torch.zeros(1, 1, 128, dtype=torch.bfloat16, device=device)
    q[:, :, 0] = 1
    x = torch.ones(1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.ones(1, 1, 1, device=device)

    def _make_idx(lid: int):
        idx = object.__new__(dsa_indexer_kpool.IndexerKPool)
        torch.nn.Module.__init__(idx)
        idx.layer_id = lid
        idx.index_topk, idx.index_kpool = 4, 4
        idx.block_size, idx.scale_fmt, idx.alt_stream = 128, None, None
        idx.n_heads, idx.head_dim = 1, 128
        idx.wq_b = lambda latent: (latent, None)
        idx.skip_rope = True
        idx._get_k_bf16 = lambda hidden, _pos: hidden
        idx.index_kpool_compress_gate = torch.zeros(
            128, 128, device=device, dtype=x.dtype
        )
        idx.index_kpool_compress_ape = torch.zeros(4, 128, device=device)
        idx._get_q_k_bf16 = lambda _lat, hidden, *_a: (q, hidden, None, None)
        idx._resolve_head_gate_weights = lambda *_a: weights
        return idx

    attns = []
    for lid, shared in enumerate((True, False, False)):
        attn = object.__new__(DeepseekV2AttentionMLA)
        torch.nn.Module.__init__(attn)
        attn.layer_id, attn.skip_topk, attn.is_nextn = lid, shared, False
        if shared:
            attn.indexer = None
        else:
            attn.indexer = _make_idx(lid)
            attn.q_a_proj = Mock(side_effect=lambda hidden: (hidden, None))
            attn.q_a_layernorm = torch.nn.Identity()
        attns.append(SimpleNamespace(self_attn=attn))
    link_index_prediction_layers(attns)

    gpu_expected = torch.tensor(
        [[0, 1, 2, 3, -1, -1, -1]], dtype=torch.int32, device=device
    )
    attns[1].self_attn.indexer._get_topk_paged = Mock(return_value=gpu_expected)
    attns[2].self_attn.indexer._get_q_k_bf16 = Mock(
        side_effect=AssertionError(
            "layer 2 should use predicted query from GPU layer 1"
        )
    )

    pos = torch.full((3, 1), 3, dtype=torch.int64, device=device)
    out1 = attns[1].self_attn.indexer.forward_cuda(x, q, pos, fb, 1)
    assert torch.equal(out1, gpu_expected)
    attns[1].self_attn.indexer._get_topk_paged.assert_called_once()
    attns[2].self_attn.q_a_proj.assert_called_once()
    out2 = attns[2].self_attn.indexer.forward_cuda(x, q, pos, fb, 2)
    assert out2[0].tolist() == [0, 1, 2, 3, -1, -1, -1]


def test_non_writing_kpool_steps_emit_negative_write_loc_and_zero_dirty_meta(device):
    from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel

    pool = make_pool(device, 4)
    cache = pool.glm_index_cache
    table = (torch.arange(4, device=device) + 4).int().view(1, -1)
    meta = SimpleNamespace(get_page_table_64=lambda: table)
    q = torch.zeros(1, 1, 128, device=device).to(FP8)
    w = torch.ones(1, 1, device=device)
    idx = SimpleNamespace(layer_id=0, index_topk=4)
    kernel = _cpu_kernel(amx=False)
    dirty_meta = torch.zeros((1, 16), dtype=torch.int32)

    # Step L=5 (5 % 4 == 1): open group -> write_loc must be -1, 0 dirty slots.
    fb_open = SimpleNamespace(
        out_cache_loc=torch.tensor([260], dtype=torch.int64, device=device),
        seq_lens=torch.tensor([5], dtype=torch.int32, device=device),
    )
    cache.stage_decode(pool, idx, fb_open, meta, q, w)
    _, scorer_open = fb_open._glm_decode_index
    assert scorer_open._write_locs_cpu.tolist() == [-1]
    assert scorer_open.stable_lengths == [1]
    kernel.build_dirty_meta(
        scorer_open.page_table,
        scorer_open._lengths_cpu,
        scorer_open._write_locs_cpu,
        64,
        1,
        0,
        1,
        dirty_meta,
        True,
    )
    assert dirty_meta[0, 1].item() == 0  # dcount == 0

    # Step L=8 (8 % 4 == 0): closes group 1 at physical slot 263 // 4 == 65 -> dcount == 1.
    fb_close = SimpleNamespace(
        out_cache_loc=torch.tensor([263], dtype=torch.int64, device=device),
        seq_lens=torch.tensor([8], dtype=torch.int32, device=device),
    )
    cache.stage_decode(pool, idx, fb_close, meta, q, w)
    _, scorer_close = fb_close._glm_decode_index
    assert scorer_close._write_locs_cpu.tolist() == [65]
    kernel.build_dirty_meta(
        scorer_close.page_table,
        scorer_close._lengths_cpu,
        scorer_close._write_locs_cpu,
        64,
        1,
        0,
        1,
        dirty_meta,
        True,
    )
    assert dirty_meta[0, 1].item() == 1  # dcount == 1
    assert dirty_meta[0, 2].item() == 1  # tail_only == 1
    assert dirty_meta[0, 4].item() == 1 and dirty_meta[0, 5].item() == 65


def test_mrope_tp_local_prediction_slicing(device):
    from sglang.srt.layers.attention.dsa.glm_index_offload import (
        _replicated_glm_prediction,
    )
    from sglang.srt.layers.linear import ReplicatedLinear

    pool = make_pool(device, 4)
    cache = pool.glm_index_cache

    target = SimpleNamespace()
    target.q_a_proj = object.__new__(ReplicatedLinear)
    target.indexer = SimpleNamespace(
        use_fp4_indexer=False,
        use_dsa_indexer_fusion=False,
        wq_b=object.__new__(ReplicatedLinear),
        weights_proj=object.__new__(ReplicatedLinear),
    )
    assert _replicated_glm_prediction(target)

    captured = {}

    def _predict(x_in, pos_in, _fb):
        captured["x_shape"] = tuple(x_in.shape)
        captured["pos_shape"] = tuple(pos_in.shape)
        captured["pos_vals"] = pos_in.tolist()
        return (
            torch.zeros((x_in.size(0), 2, 128), device=device).to(FP8),
            torch.ones((x_in.size(0), 2, 1), device=device),
        )

    target.predict_index_query = _predict
    scorer = SimpleNamespace(local_prediction_slice=lambda rows: slice(2, 4))
    x_full = torch.randn(8, 64, device=device)
    mrope_pos = torch.arange(24, device=device).view(3, 8)
    pred_q, pred_w, is_local = cache._predict_target_query(
        scorer, target, SimpleNamespace(), x_full, mrope_pos, 8
    )
    assert is_local
    assert captured["x_shape"] == (2, 64)
    assert captured["pos_shape"] == (3, 2)
    assert captured["pos_vals"] == [[2, 3], [10, 11], [18, 19]]
    assert pred_q.shape == (2, 2, 128) and pred_w.shape == (2, 2, 1)

    # Also verify 3-tuple fused-RMSNorm input unwrapping + slicing.
    tuple_x = (torch.empty(8, 64), torch.empty(8, 1), x_full)
    _, _, is_local_tuple = cache._predict_target_query(
        scorer, target, SimpleNamespace(), tuple_x, mrope_pos, 8
    )
    assert is_local_tuple and captured["x_shape"] == (2, 64)


def test_pd_disaggregation_gating_for_glm_index_offload():
    hf = SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        index_kpool=4,
        index_topk=2048,
        index_head_dim=128,
    )
    with envs.SGLANG_GLM_INDEX_OFFLOAD.override(None):
        for mode, backend, expected in (
            ("null", "mooncake", True),
            (None, None, True),
            ("decode", "mooncake", True),
            ("decode", "fake", True),
            ("decode", "nixl", False),
            ("prefill", "mooncake", False),
            ("prefill", "nixl", False),
        ):
            args = SimpleNamespace(
                model_path="/models/GLM-5.3-Flash",
                device="cuda",
                enable_hisparse=True,
                disaggregation_mode=mode,
                disaggregation_transfer_backend=backend,
            )
            assert use_glm_index_offload(hf, args) is expected


def test_glm_hisparse_joint_auto_pool_sizing(device):
    from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
    from sglang.srt.model_executor.glm_hisparse_sizing import (
        compute_glm_hisparse_auto_plan,
        solve_glm_hisparse_auto_config,
        uses_glm_hisparse_auto_sizing,
    )

    hf = SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        index_kpool=4,
        index_kpool_compress=True,
        index_topk=2048,
        index_head_dim=128,
        index_topk_pattern="F" * 11,
    )
    mamba_layers = [i for i in range(48) if i % 4 != 3]  # 36 KDA layers
    dsa_layers = [i for i in range(48) if i % 4 == 3]  # 12 DSA layers
    mamba_cfg = SimpleNamespace(
        full_attention_layer_ids=dsa_layers,
        mamba2_cache_params=SimpleNamespace(
            layers=mamba_layers,
            mamba_cache_per_req=64 * (1 << 20),  # 64 MB per KDA slot
        ),
    )
    args = SimpleNamespace(
        model_path="/models/GLM-5.3-Flash",
        device="cuda",
        enable_hisparse=True,
        disaggregation_mode="null",
        disaggregation_transfer_backend="mooncake",
    )
    kvc = SimpleNamespace(
        is_draft_worker=False,
        is_hybrid_swa=False,
        mambaish_config=mamba_cfg,
        model_config=SimpleNamespace(
            hf_config=hf,
            hf_text_config=hf,
            context_len=36998,
            num_hidden_layers=48,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        ),
        layer_info=SimpleNamespace(start_layer=0, end_layer=48),
        kv_cache_dtype=FP8,
        server_args=args,
        device="cuda",
        pp_size=1,
        attn_dp_size=1,
        extra_mamba_cache_bytes_per_req=0,
        extra_mamba_cache_bytes_per_request_row=0,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        fused_entry_bytes=lambda _kind: None,
        _calculate_mamba_ratio=lambda: 1,
        _req_pool_pre_alloc_size=lambda: 0,
    )

    budget_bytes = 10 * (1 << 30)  # 10 GB HBM
    hisparse_json = (
        '{"pool_mode":"auto","device_buffer_size":2304,"top_k":2048,'
        '"host_to_device_ratio":2,"target_context_len":32768,"prefill_requests":2}'
    )
    with get_context().override_server_args(
        enable_hisparse=True,
        disable_radix_cache=True,
        page_size=256,
        hisparse_config=hisparse_json,
        max_running_requests=None,
        max_mamba_cache_size=None,
        max_total_tokens=None,
        disaggregation_mode="null",
    ):
        with envs.SGLANG_INDEX_LAYER_AHEAD.override(True):
            with envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(False):
                assert uses_glm_hisparse_auto_sizing(kvc)
                plan = compute_glm_hisparse_auto_plan(kvc, budget_bytes)
                assert plan.index_hbm_bytes == 0
                used = (
                    plan.mamba_bytes
                    + plan.dsa_device_kv_bytes
                    + plan.index_hbm_bytes
                    + plan.kpool_tail_bytes
                )
                assert used <= budget_bytes
                assert plan.max_running_requests > 100
                assert plan.max_mamba_cache_size == plan.max_running_requests
                # Logical host capacity is decoupled from 2x device_tokens to cover B * 33024 tokens.
                assert plan.hisparse_host_tokens == plan.max_running_requests * (
                    32768 + 256
                )
                assert plan.hisparse_host_tokens > plan.dsa_device_tokens * 2
                cfg = solve_glm_hisparse_auto_config(kvc, budget_bytes)
                assert cfg.max_running_requests == plan.max_running_requests
                assert cfg.max_total_num_tokens == plan.dsa_device_tokens
                assert cfg.hisparse_host_tokens == plan.hisparse_host_tokens

            with envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(True):
                plan_gpu0 = compute_glm_hisparse_auto_plan(kvc, budget_bytes)
                assert plan_gpu0.index_hbm_bytes > 0
                assert plan_gpu0.max_running_requests <= plan.max_running_requests

    # PD decode reserves pre_alloc_size slots in both KDA and DSA device buffers with 0 prefill staging.
    args.disaggregation_mode = "decode"
    kvc._req_pool_pre_alloc_size = lambda: 4
    with get_context().override_server_args(
        enable_hisparse=True,
        disable_radix_cache=True,
        page_size=256,
        hisparse_config=hisparse_json,
        max_running_requests=None,
        max_mamba_cache_size=None,
        max_total_tokens=None,
        disaggregation_mode="decode",
        disable_overlap_schedule=False,
    ):
        with envs.SGLANG_DSV4_C4_FIRST_CSA_GPU.override(False):
            decode_plan = compute_glm_hisparse_auto_plan(kvc, budget_bytes)
            assert (
                decode_plan.max_mamba_cache_size == decode_plan.max_running_requests + 4
            )
            assert decode_plan.dsa_device_tokens == (
                decode_plan.max_running_requests + 4
            ) * (2304 + 256)

    # Verify HiSparseDSATokenToKVPool and HiSparseTokenToKVPoolAllocator wire decoupled hisparse_host_tokens.
    pool = HiSparseDSATokenToKVPool(
        size=512,
        page_size=256,
        kv_lora_rank=16,
        dtype=FP8,
        qk_rope_head_dim=8,
        layer_num=1,
        device=str(device),
        index_head_dim=128,
        enable_memory_saver=False,
        kv_cache_dim=32,
        index_kpool=4,
        index_kpool_compress=True,
        max_running_requests=4,
        skip_topk_layers=[False],
        host_to_device_ratio=2,
        offload_index_k=True,
        hisparse_host_tokens=4096,
    )
    allocator = HiSparseTokenToKVPoolAllocator(
        size=512,
        page_size=256,
        dtype=FP8,
        device=device,
        kvcache=pool,
        need_sort=False,
        host_to_device_ratio=2,
    )
    assert pool.index_buf_size == 4096
    assert allocator._size_full == 4096
    assert allocator._size_hisparse == 512


def test_glm_hisparse_prefetch_kpool_expansion(device, monkeypatch):
    from sglang.kernels.ops.attention.dsv4 import c4_tail_merge
    from sglang.srt.managers import hisparse_coordinator as hc_mod
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator

    if device.type != "cpu":
        pytest.skip("CPU stub unit test")
    # Construct a lightweight HiSparseCoordinator stub for index_kpool=4 (top_k=4+3=7).
    coord = object.__new__(HiSparseCoordinator)
    coord.c4_prefetch_stream = contextlib.nullcontext()
    coord.c4_prefetch_stream = SimpleNamespace(
        wait_stream=lambda _s: None,
        wait_event=lambda _e: None,
        record_event=lambda: "prefetch_done_evt",
    )
    coord.c4_prefetch_mode = "oneshot"
    coord.top_k = 7  # index_topk=4 (1 group of 4) + 3 open tail slots
    coord.device_buffer_size = 8
    coord.mem_pool_device = SimpleNamespace(index_kpool=4)
    coord._pool_layer_index = {3: 0, 7: 1}
    coord.num_real_reqs = torch.tensor([2], dtype=torch.int32)
    coord._c4_prefetch_count = torch.zeros(1, dtype=torch.int32)
    coord._c4_prefetch_group_ids = torch.full((2, 1), -1, dtype=torch.int32)
    coord._c4_prefetch_ids = torch.full((2, 7), -1, dtype=torch.int32)

    monkeypatch.setattr(
        hc_mod,
        "device_module",
        SimpleNamespace(
            current_stream=lambda: None,
            stream=lambda _s: contextlib.nullcontext(),
        ),
    )

    def _fake_stage_prefetch(
        _step_ctrl,
        _mailbox_sync,
        hist_in,
        _dirty_meta,
        _num_real,
        _local_count,
        out,
        _slot_idx,
        _row_start,
        hot_size,
        one_shot=False,
        clean_only=False,
    ):
        # hot_size for device_buffer_size=8, kpool=4 must be (8 - 3) // 4 == 1.
        assert hot_size == 1 and one_shot and clean_only
        out.copy_(hist_in)

    monkeypatch.setattr(c4_tail_merge, "c4_stage_prefetch", _fake_stage_prefetch)
    swap_calls = []
    coord._run_swap_in_kernel = (
        lambda reqs, lens, ids, lid, prefetch=False, delta=None: swap_calls.append(
            (reqs.tolist(), lens.tolist(), ids.tolist(), lid, prefetch)
        )
    )

    # Row 0 eligible: group 2 -> tokens [8, 9, 10, 11], seq_len=14 -> 2 open tail tokens [12, 13] + [-1].
    # Row 1 ineligible: group -1 -> all 7 entries stay -1 (even though seq_len=15 has 3 open tail tokens).
    hist_indices = torch.tensor([[2], [-1]], dtype=torch.int32)
    evt = coord.prefetch_c4_history(
        req_pool_indices=torch.tensor([10, 11], dtype=torch.int32),
        compressed_seq_lens=torch.tensor([14, 15], dtype=torch.int32),
        layer_id=7,
        rows=slice(0, 2),
        step_ctrl=torch.zeros(8, dtype=torch.int64),
        mailbox_sync=torch.zeros((2, 16), dtype=torch.int64),
        hist_indices=hist_indices,
        dirty_meta=torch.zeros((2, 8), dtype=torch.int32),
        slot_idx=0,
        q_ready=None,
    )
    assert evt == "prefetch_done_evt"
    assert len(swap_calls) == 1
    reqs, lens, ids, lid, is_prefetch = swap_calls[0]
    assert reqs == [10, 11] and lens == [14, 15] and lid == 1 and is_prefetch
    assert ids == [
        [8, 9, 10, 11, 12, 13, -1],
        [-1, -1, -1, -1, -1, -1, -1],
    ]
