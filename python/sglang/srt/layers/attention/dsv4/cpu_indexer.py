"""CPU scoring and logical TopK for the HiSparse C4 decode indexer."""

from __future__ import annotations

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
    """Stage each CSA query against the decode step's shared host page metadata."""

    def __init__(self, page_size: int):
        self.page_size = page_size

    @eager_on_graph
    def prepare(
        self,
        page_table: torch.Tensor,
        compressed_seq_lens: torch.Tensor,
        write_locs: torch.Tensor | None,
    ) -> None:
        self.lengths = compressed_seq_lens.reshape(-1).tolist()
        pages = -(-max(self.lengths, default=0) // self.page_size)
        self.page_table = page_table[:, :pages].to(device="cpu", dtype=torch.int32)
        self.stable_lengths = [0] * len(self.lengths)
        if pages and write_locs is not None:
            # A page may appear in several requests. Exclude every physical
            # destination of this step, including the compressor's dummy slot.
            writing_pages = write_locs.to(device="cpu") // self.page_size
            busy = torch.isin(self.page_table, writing_pages)
            columns = torch.arange(pages, device="cpu", dtype=torch.int32)
            first_busy = torch.where(busy, columns, pages).amin(dim=1).tolist()
            self.stable_lengths = [
                min(length, first * self.page_size)
                for length, first in zip(self.lengths, first_busy)
            ]

    @eager_on_graph
    def stage_query(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool,
        layer_id: int,
        num_reqs: int,
        out_shape: tuple[int, int],
    ) -> None:
        # The layer-load wait from the pool must precede the query-ready event
        # so the CPU can safely read historical pages as soon as Q arrives.
        self.pending = _CPUIndexQuery(
            q,
            weights,
            pool.get_host_index_k_buffers(layer_id),
            self.lengths[:num_reqs],
            out_shape,
        )

    @eager_on_graph
    def write_topk(
        self,
        out: torch.Tensor,
        *,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
    ) -> None:
        pending, self.pending = self.pending, None
        writes_done = None
        if pending.rows and out.device.type != "cpu":
            # Recorded on every replay, immediately after the compressor segment
            # was launched. Recording does not block the CPU on the writer.
            writes_done = (
                torch.get_device_module(out.device)
                .current_stream(out.device)
                .record_event()
            )
        indices = pending.topk(
            self.page_table,
            page_size=self.page_size,
            fp8_dtype=fp8_dtype,
            preshuffle=preshuffle,
            weight_scale=weight_scale,
            stable_lengths=self.stable_lengths,
            writes_done=writes_done,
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


@cache
def _query_copy_stream(device: torch.device):
    return torch.get_device_module(device).Stream(device=device)


def _copy_to_host(tensor, stream):
    host = torch.empty_like(tensor, device="cpu", pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    tensor.record_stream(stream)
    return host


class _CPUIndexQuery:
    """One layer's in-flight host query and logical TopK output."""

    def __init__(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        host_buffers: tuple[torch.Tensor, torch.Tensor | None],
        lengths: list[int],
        out_shape: tuple[int, int],
    ):
        self.host_buffers = host_buffers
        self.out_shape = out_shape
        self.pin_memory = weights.device.type != "cpu"
        self.lengths = lengths[: min(weights.size(0), out_shape[0])]
        self.rows = [
            (row, length)
            for row, length in enumerate(self.lengths)
            if length > out_shape[1]
        ]
        self.query_ready = None
        if not self.rows:
            return
        if weights.device.type == "cpu":
            self.q, self.weights = q, weights
            return

        device = weights.device
        device_module = torch.get_device_module(device)
        copy_stream = _query_copy_stream(device)
        copy_stream.wait_stream(device_module.current_stream(device))
        with device_module.stream(copy_stream):
            if isinstance(q, tuple):
                packed, scales = q
                self.q = (
                    _copy_to_host(packed.view(torch.uint8), copy_stream),
                    _copy_to_host(scales, copy_stream),
                )
            else:
                self.q = _copy_to_host(q, copy_stream)
            self.weights = _copy_to_host(weights, copy_stream)
            self.query_ready = copy_stream.record_event()

    def topk(
        self,
        page_table: torch.Tensor,
        *,
        page_size: int,
        fp8_dtype: torch.dtype,
        preshuffle: bool,
        weight_scale: float,
        stable_lengths: list[int],
        writes_done: torch.Event | None = None,
    ) -> torch.Tensor:
        result = torch.full(
            self.out_shape,
            -1,
            device="cpu",
            dtype=torch.int32,
            pin_memory=self.pin_memory,
        )
        topk = result.size(1)
        for row, length in enumerate(self.lengths):
            if length <= topk:
                torch.arange(length, device="cpu", out=result[row, :length])
        if not self.rows:
            return result
        if self.query_ready is not None:
            self.query_ready.synchronize()

        payload, split_scales = self.host_buffers
        fp4 = isinstance(self.q, tuple)
        query = _dequantize_query(self.q, fp8_dtype, split_scales is not None)
        weights = self.weights.float().reshape(query.shape[:2]).contiguous()
        if split_scales is not None:
            weights = weights * weight_scale
        keys, scales = _key_views(payload, split_scales, page_size, fp4, preshuffle)
        values = _value_table(None if fp4 else fp8_dtype)
        score = _cpu_kernel().fp4_scores if fp4 else _cpu_kernel().fp8_scores

        def score_range(row, start, end):
            # A partial range always starts on a page boundary.
            pages = page_table[row, start // page_size :]
            return score(
                query[row], weights[row], keys, scales, pages, end - start, values
            )

        def select(row, logits):
            result[row].copy_(logits.topk(topk, sorted=False).indices)

        # Preserve logical order for the single final TopK, including score ties.
        # Only keep partial logits for rows encountered while the writer is busy.
        deferred = []
        for row, length in self.rows:
            if writes_done is not None and writes_done.query():
                writes_done = None
            prefix = length if writes_done is None else stable_lengths[row]
            if prefix == length:
                select(row, score_range(row, 0, length))
            else:
                history = score_range(row, 0, prefix) if prefix else None
                deferred.append((row, prefix, length, history))

        if deferred and writes_done is not None:
            writes_done.synchronize()
        for row, prefix, length, history in deferred:
            suffix = score_range(row, prefix, length)
            select(row, suffix if history is None else torch.cat((history, suffix)))
        return result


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
    return _CPUIndexQuery(q, weights, host_buffers, lengths, out_shape).topk(
        page_table,
        page_size=page_size,
        fp8_dtype=fp8_dtype,
        preshuffle=preshuffle,
        weight_scale=weight_scale,
        stable_lengths=lengths,
    )
