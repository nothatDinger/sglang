"""CPU scoring and logical TopK for the HiSparse C4 decode indexer."""

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool


class CPUDecodeIndexer:
    """Share the current step's host page table and lengths across its CSA layers."""

    def __init__(self, page_size: int):
        self.page_size = page_size

    @eager_on_graph
    def prepare(
        self, page_table: torch.Tensor, compressed_seq_lens: torch.Tensor
    ) -> None:
        self.lengths = compressed_seq_lens.reshape(-1).tolist()
        pages = -(-max(self.lengths, default=0) // self.page_size)
        self.page_table = page_table[:, :pages].to(device="cpu", dtype=torch.int32)

    @eager_on_graph
    def write_topk(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        pool: "DeepSeekV4TokenToKVPool",
        layer_id: int,
        num_reqs: int,
        out: torch.Tensor,
        *,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
    ) -> None:
        indices = cpu_index_topk(
            q,
            weights,
            pool.get_host_index_k_buffers(layer_id),
            self.page_table,
            self.lengths[:num_reqs],
            out.shape,
            page_size=self.page_size,
            fp8_dtype=fp8_dtype,
            preshuffle=preshuffle,
            weight_scale=weight_scale,
        )
        # The next GPU segment consumes this buffer at its captured address.
        out.copy_(indices, non_blocking=True)


@cache
def _cpu_kernel():
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    return load_extension_with_recovery(
        "sglang_c4_cpu_indexer",
        [str(Path(__file__).with_suffix(".cpp"))],
        extra_cflags=["-O3", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        with_cuda=False,
    )


@cache
def _value_table(fp8_dtype: torch.dtype | None):
    if fp8_dtype is None:
        from sglang.srt.layers.quantization.kvfp4_tensor import E2M1_VALUES

        return torch.tensor(E2M1_VALUES, device="cpu", dtype=torch.float32)
    return torch.arange(256, dtype=torch.uint8, device="cpu").view(fp8_dtype).float()


def _key_views(payload, split_scales, page_size, fp4, preshuffle):
    # Views only. Address a row as [page, slot // 16, slot % 16, group, byte]
    # in all three wire layouts without gathering or transposing entire pages.
    pages, tiles = payload.size(0), page_size // 16
    if split_scales is not None:
        assert fp4 and page_size == 64
        keys = payload.view(pages, 4, tiles, 16, 16).permute(0, 2, 3, 1, 4)
        scales = split_scales.view(pages, 4, 16, tiles).permute(0, 3, 2, 1)
        return keys, scales

    groups = 4 if fp4 else 8
    keys, scales = payload.split((page_size * groups * 16, page_size * 4), dim=1)
    if preshuffle and not fp4:
        keys = keys.view(pages, tiles, groups, 16, 16).transpose(2, 3)
    else:
        keys = keys.view(pages, tiles, 16, groups, 16)
    if not fp4:
        scales = scales.view(torch.float32)
    return keys, scales.view(pages, tiles, 16, -1)


def _dequantize_query(q, fp8_dtype, split_fp4):
    if isinstance(q, torch.Tensor):
        return q.view(fp8_dtype).float().contiguous()
    packed, exponents = q
    packed = packed.view(torch.uint8)
    batch, heads, _ = packed.shape
    if split_fp4:
        # FlyDSL pads the final axis to four 16-head tiles.
        exponents = exponents[:, 0, :, :, : heads // 16].permute(0, 3, 2, 1)
    else:
        exponents = exponents.contiguous().view(torch.uint8)
    scales = (exponents.reshape(batch, heads, 4).int() << 23).view(torch.float32)
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    values = _value_table(None)[nibbles].view(batch, heads, 4, 32)
    return (values * scales.unsqueeze(-1)).view(batch, heads, 128)


def cpu_index_topk(
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    host_buffers: tuple[torch.Tensor, torch.Tensor | None],
    page_table: torch.Tensor,
    lengths: list[int],
    out_shape: tuple[int, int],
    *,
    page_size: int,
    fp8_dtype: torch.dtype,
    preshuffle: bool,
    weight_scale: float,
) -> torch.Tensor:
    """Return compressed token positions per request, padded with -1."""
    result = torch.full(
        out_shape,
        -1,
        device="cpu",
        dtype=torch.int32,
        pin_memory=weights.device.type != "cpu",
    )
    topk = result.size(1)
    rows = min(len(lengths), weights.size(0), result.size(0))
    scoring_rows = []
    for row, length in enumerate(lengths[:rows]):
        if length <= topk:
            torch.arange(length, device="cpu", out=result[row, :length])
        else:
            scoring_rows.append((row, length))
    if not scoring_rows:
        return result

    fp4 = isinstance(q, tuple)
    if fp4:
        packed, scales = q
        q = (
            packed.view(torch.uint8).to("cpu", non_blocking=True),
            scales.to("cpu", non_blocking=True),
        )
    else:
        q = q.to("cpu", non_blocking=True)
    w = weights.to("cpu", non_blocking=True)
    if weights.device.type != "cpu":
        # Wait once for Q, weights, and this layer's preceding compressor
        # stores to the mapped host keys before dereferencing any of them.
        torch.get_device_module(weights.device).current_stream(
            weights.device
        ).synchronize()

    payload, split_scales = host_buffers
    query = _dequantize_query(q, fp8_dtype, split_scales is not None)
    w = w.float().reshape(query.shape[:2]).contiguous()
    if split_scales is not None:
        # CUDA folds this factor into the weights during query preparation.
        w = w * weight_scale
    keys, scales = _key_views(payload, split_scales, page_size, fp4, preshuffle)
    values = _value_table(None if fp4 else fp8_dtype)
    score = _cpu_kernel().fp4_scores if fp4 else _cpu_kernel().fp8_scores
    for row, length in scoring_rows:
        logits = score(
            query[row], w[row], keys, scales, page_table[row], length, values
        )
        result[row].copy_(logits.topk(topk, sorted=False).indices)
    return result
