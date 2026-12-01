"""Physical KV addressing from the V4 sparse-prefill page table to the workspace."""

from types import SimpleNamespace

import pytest
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsv4 import dequant_k_cache as dequant
from sglang.kernels.ops.attention.dsv4 import sparse_prefill_kernels
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache import dsv4_main_kv_store as store
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import SparsePrefillKVBuffer
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4SingleKVPool,
    HiSparseC4DevicePool,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.fixture
def device(monkeypatch):
    if torch.cuda.is_available():
        if torch.cuda.get_device_capability() < (8, 9):
            pytest.skip("requires FP8")
        return torch.device("cuda", torch.cuda.current_device())
    for mod, name in [
        (tl, "zeros"),
        (sparse_prefill_kernels, "_build_swa_token_ids_kernel"),
        (sparse_prefill_kernels, "_combine_topk_swa_indices_kernel"),
        (store, "_set_k_and_s_triton_kernel"),
        (dequant, "_dequantize_k_cache_paged_kernel"),
        (dequant, "_gather_dequant_requant_fp8_paged_kernel"),
    ]:
        monkeypatch.setattr(mod, name, InterpretedFunction(getattr(mod, name).fn))
    return torch.device("cpu")


@pytest.mark.parametrize(
    "hisparse,index_offload", [(False, False), (True, False), (True, True)]
)
def test_chunk_gathers_the_rows_written_by_c4_pool(device, hisparse, index_offload):
    # Two requests, including a partial second page. Logical page 9 exceeds
    # the HiSparse device pool; logical page 2 is in range but holds another KV.
    logical_pages = torch.tensor([[9, 3], [2, 7]], dtype=torch.int32, device=device)
    physical_pages = (
        torch.tensor([[2, 4], [1, 3]], device=device) if hisparse else logical_pages
    )
    swa_pages = torch.tensor([[4, 2], [3, 1]], device=device)
    seq_lens = [260, 12]

    def slots(pages, page_size):
        return (
            pages[:, :, None] * page_size + torch.arange(page_size, device=device)
        ).flatten(1)

    full = slots(logical_pages, 256)
    swa = slots(swa_pages, 256)
    logical_c4 = slots(logical_pages, 64)
    physical_c4 = slots(physical_pages, 64)
    full_to_swa = torch.zeros(10 * 256, dtype=torch.int64, device=device)
    full_to_swa[full] = swa
    pool = (HiSparseC4DevicePool if hisparse else DeepSeekV4SingleKVPool)(
        size=(4 if hisparse else 9) * 64,
        page_size=64,
        dtype=dequant.fp8_dtype,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        layer_num=1,
        device=str(device),
        enable_memory_saver=False,
    )
    if hisparse:
        mapping = torch.zeros(10 * 64, dtype=torch.int64, device=device)
        mapping[logical_c4] = physical_c4
        pool.register_mapping(mapping)

    backend = object.__new__(DeepseekV4AttnBackend)
    backend.sparse_prefill_kv_buffer = SparsePrefillKVBuffer(device)
    backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
    backend.req_to_token = full.int()
    backend.token_to_kv_pool = SimpleNamespace(
        c4_kv_pool=pool,
        offload_c4_indexer=index_offload,
        full_to_swa_index_mapping=full_to_swa,
        get_swa_key_page_size=lambda: 256,
    )
    batch = SimpleNamespace(
        seq_lens_cpu=torch.tensor(seq_lens),
        seq_lens=torch.tensor(seq_lens, device=device),
        extend_seq_lens_cpu=[2, 1],
        extend_seq_lens=torch.tensor([2, 1], device=device),
        req_pool_indices=torch.tensor([0, 1], device=device),
    )
    raw_topk = torch.tensor([[1, 0], [0, 64], [2, 0]], dtype=torch.int32, device=device)
    core = SimpleNamespace(
        seq_lens_casual=torch.tensor([259, 260, 12], dtype=torch.int32, device=device),
        request_window_layout=None,
        page_table=logical_pages[[0, 0, 1]],
        sparse_raw_indices=lambda ratio: raw_topk,
    )
    cache = backend._build_sparse_prefill_chunk_cache(batch, core, num_qo_tokens=3)
    gather_slots, indices, _ = cache.layer_inputs(4, core, 64)
    torch.testing.assert_close(
        gather_slots, torch.cat([physical_c4[0, :65], physical_c4[1, :3]]).int()
    )
    torch.testing.assert_close(
        cache.swa_token_ids, torch.cat([swa[0, 131:260], swa[1, :12]]).int()
    )
    assert indices[:, :2].tolist() == [[1, 0], [0, 64], [67, 65]]
    assert cache.layer_inputs(4, core, 64)[0] is gather_slots

    # Run the actual writer on logical compressed slots, then both sparse
    # readers on the gather. Use a distinct, FP8-exact RoPE pattern per row.
    write_slots = torch.cat([full[0, 3:260:4], full[1, 3:12:4]]) // 4
    rows = write_slots.numel()
    rope = (
        torch.arange(rows * 64, device=device)
        .reshape(rows, 64)
        .remainder(137)
        .float()
        .to(dequant.fp8_dtype)
        .bfloat16()
    )
    pack = store.NopeFp8RopeBf16Pack(
        torch.ones((rows, 448), device=device).to(dequant.fp8_dtype),
        rope,
        torch.full((rows, 7), 128, dtype=torch.uint8, device=device),
    )
    pool.set_key_buffer(0, write_slots, pack)
    kv = pool.get_key_buffer(0)
    want = torch.cat([torch.full_like(rope[:, :1], 2).expand(-1, 448), rope], dim=1)
    bf16 = dequant.dequantize_k_cache_paged_dsv4(kv, gather_slots, 64)
    torch.testing.assert_close(bf16[:, 0], want, rtol=0, atol=0)
    fp8 = dequant.gather_dequant_requant_fp8_paged_dsv4(
        kv, gather_slots, 64, extra_rows=1
    )
    torch.testing.assert_close(
        fp8[:-1, 0].float(), want.to(dequant.fp8_dtype).float(), rtol=0, atol=0
    )
    assert fp8[-1].float().count_nonzero() == 0


def test_swa_gather_page_and_workspace_boundaries(device):
    page_size, num_pages = 256, 3360
    cache = torch.empty((num_pages, 149760), dtype=torch.uint8, device=device)
    for start, stop in ((1, 17), (num_pages - 1, num_pages)):
        pages = cache[start:stop]
        pos = torch.arange(start * page_size, stop * page_size, device=device).view(
            -1, page_size, 1
        )
        data = pages[:, : page_size * 576].view(-1, page_size, 576)
        data[..., :448].view(dequant.fp8_dtype).copy_(1 + pos % 4)
        data[..., 448:].view(torch.bfloat16).copy_(pos % 193 - 96)
        scales = pages[:, page_size * 576 : page_size * 584].view(-1, page_size, 8)
        scales.copy_(127 + pos % 3)

    # Use a strided input view, offset output with row padding, and the last
    # legal physical slot to exercise the FP8, BF16, scale and output pointers.
    locs = torch.cat(
        [
            torch.arange(256, 4352, device=device),
            torch.tensor([num_pages * page_size - 1], device=device),
        ]
    )
    table = torch.stack((locs, torch.full_like(locs, 256)), dim=1).int()[:, 0]
    workspace = torch.full(
        (len(locs) + 2, 1, 520), -128, dtype=torch.bfloat16, device=device
    )
    out = workspace[1:-1, :, :512]
    with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
        for part in (slice(None, -1), slice(-1, None)):
            dequant.dequantize_k_cache_paged_dsv4(
                cache, table[part], page_size, out=out[part]
            )
    nope = ((1 + locs % 4) * (2 ** (locs % 3)))[:, None].expand(-1, 448)
    rope = (locs % 193 - 96)[:, None].expand(-1, 64)
    torch.testing.assert_close(
        out[:, 0], torch.cat((nope, rope), dim=1).bfloat16(), atol=0, rtol=0
    )
    assert (workspace[[0, -1]] == -128).all()
    assert (workspace[:, :, 512:] == -128).all()


@pytest.mark.parametrize(
    "gather,dtype",
    [
        (dequant.dequantize_k_cache_paged_dsv4, torch.bfloat16),
        (dequant.gather_dequant_requant_fp8_paged_dsv4, dequant.fp8_dtype),
    ],
)
def test_reject_invalid_slot_or_layout_before_launch(gather, dtype):
    # Check the debug assertion on CPU so a failing device assert cannot poison a CUDA context.
    cache = torch.empty((2, KVLayout.V4.page_bytes(64)), dtype=torch.uint8)
    with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
        for invalid in (-1, 128):
            with pytest.raises(
                RuntimeError, match=r"physical KV token slots must be in \[0, 128\)"
            ):
                gather(cache, torch.tensor([invalid]), 64)
    with pytest.raises(AssertionError, match="V4 KV page"):
        gather(cache, torch.tensor([0]), 256)
    with pytest.raises(AssertionError, match="contiguous 512-element rows"):
        out = torch.empty((1, 1, 1024), dtype=dtype)[:, :, ::2]
        gather(cache, torch.tensor([0]), 64, out=out)
