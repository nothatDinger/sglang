#!/usr/bin/env python3
"""BG-3: Standalone CPU Indexer Microbenchmark (Naive PyTorch vs. C++ Scalar/AVX vs. ScoutIndex AMX + 2-Phase AVX-512 Top-k).

Covers:
  - Paper Figure 3 (§3.3): Naive CPU indexing latency breakdown (FP8 Unpack + QK^T Scoring
    vs. Top-k Selection) across batch sizes vs. GPU 1-Layer & Inter-Sparse Maskable Window.
  - Paper Table 3 (§6): Naive CPU vs. GPU 1-Layer vs. Maskable Window vs. ScoutIndex CPU.

Can run standalone on any x86-64 CPU server (without GPUs or model checkpoints!).
To pin to a single GPU's local NUMA node and physical cores (e.g., 14 physical cores/rank
on a dual-socket 112-core Xeon server with 8 GPUs):
  numactl --cpunodebind=0 --membind=0 \
    python3 benchmark/scoutindex_bg_eval/scripts/bench_bg3_cpu_indexer.py \
      --threads 14 --context-len 131072 --batch-sizes 1 8 16 32 64 --update-json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

DEFAULT_JSON = (
    Path(__file__).resolve().parents[1] / "data" / "bg_eval_results.json"
)


def build_synthetic_paged_c4_cache(
    batch_size: int,
    context_len: int,
    compress_ratio: int = 4,
    page_size: int = 64,
    num_heads: int = 32,
    head_dim: int = 128,
    seed: int = 42,
):
    """Allocate realistic paged FP8 + FP32-scale Indexer-K host memory matching DeepSeek-V4 C4."""
    import torch

    fp8_dtype = torch.float8_e4m3fn
    torch.manual_seed(seed)
    slots_per_req = context_len // compress_ratio
    pages_per_req = (slots_per_req + page_size - 1) // page_size
    total_pages = batch_size * pages_per_req + 8
    row_bytes = head_dim + 4  # 128 B FP8 e4m3 + 4 B float32 scale = 132 B

    perm = torch.randperm(batch_size * pages_per_req, dtype=torch.int32) + 1
    page_table = perm.view(batch_size, pages_per_req).contiguous()

    raw_fp8 = torch.randn(total_pages * page_size, head_dim, dtype=torch.float32).clamp(-2.0, 2.0)
    fp8_bytes = raw_fp8.to(fp8_dtype).view(torch.uint8)
    scales = (torch.rand(total_pages * page_size, 1, dtype=torch.float32) * 0.05 + 0.01).view(
        torch.uint8
    )
    kv_flat = torch.cat([fp8_bytes, scales], dim=1).view(total_pages, page_size, row_bytes).contiguous()

    q_bf16 = torch.randn(batch_size, num_heads, head_dim, dtype=torch.bfloat16) * 0.2
    weights_bf16 = torch.rand(batch_size, num_heads, dtype=torch.bfloat16) * 0.5 + 0.1
    seq_lens = torch.full((batch_size,), slots_per_req, dtype=torch.int32)
    return kv_flat, page_table, q_bf16, weights_bf16, seq_lens, slots_per_req


def bench_naive_pytorch_cpu(
    kv_flat: torch.Tensor,
    page_table: torch.Tensor,
    q_bf16: torch.Tensor,
    weights_bf16: torch.Tensor,
    slots_per_req: int,
    top_k: int,
    warmup: int,
    iters: int,
) -> tuple[float, float]:
    """Mirror python/sglang/srt/layers/attention/dsv4/indexer.py paged FP8 unpack + QK^T + torch.topk."""
    import torch
    import torch.nn.functional as F

    fp8_dtype = torch.float8_e4m3fn
    bsz, num_pages = page_table.shape
    head_dim = q_bf16.shape[-1]

    def run_unpack_and_qkt() -> torch.Tensor:
        gathered = kv_flat[page_table]  # [B, num_pages, page_size, 132]
        flat = gathered.view(bsz, num_pages * kv_flat.shape[1], kv_flat.shape[2])[:, :slots_per_req]
        k_bf16 = flat[..., :head_dim].contiguous().view(fp8_dtype).to(torch.bfloat16)
        k_scale = flat[..., head_dim:].contiguous().view(torch.float32).squeeze(-1)
        dots = torch.bmm(k_bf16, q_bf16.transpose(1, 2))
        weighted = F.relu(dots) * weights_bf16.unsqueeze(1)
        scores = weighted.sum(dim=2).to(torch.float32) * k_scale
        return scores

    with torch.inference_mode():
        for _ in range(warmup):
            scores = run_unpack_and_qkt()
            _ = torch.topk(scores, k=min(top_k, slots_per_req), dim=-1, sorted=False)

        qkt_times, topk_times = [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            scores = run_unpack_and_qkt()
            t1 = time.perf_counter()
            _ = torch.topk(scores, k=min(top_k, slots_per_req), dim=-1, sorted=False)
            t2 = time.perf_counter()
            qkt_times.append((t1 - t0) * 1000.0)
            topk_times.append((t2 - t1) * 1000.0)

    return statistics.median(qkt_times), statistics.median(topk_times)


def bench_scoutindex_cpp_kernels(
    kv_flat: torch.Tensor,
    page_table: torch.Tensor,
    q_bf16: torch.Tensor,
    weights_bf16: torch.Tensor,
    seq_lens: torch.Tensor,
    slots_per_req: int,
    top_k: int,
    num_threads: int,
    warmup: int,
    iters: int,
) -> dict[str, float | str | None]:
    """Benchmark SGLang's JIT C++ CPU Indexer kernels (FP32 baseline vs. AMX + 2-Phase AVX-512 Top-k)."""
    import torch

    fp8_dtype = torch.float8_e4m3fn
    try:
        from sglang.srt.layers.attention.dsv4.cpu_indexer import (
            _cpu_kernel,
            _value_table,
        )
    except Exception as exc:
        return {"error": f"Could not import sglang cpu_indexer JIT extension: {exc}"}

    bsz = page_table.shape[0]
    lut = _value_table(fp8_dtype)
    q_f32 = q_bf16.to(torch.float32).contiguous()
    w_f32 = weights_bf16.to(torch.float32).contiguous()
    w_scaled_bf16 = (weights_bf16.to(torch.float32)).to(torch.bfloat16).contiguous()
    kv_u8 = kv_flat.view(kv_flat.shape[0], -1).contiguous()
    out_indices = torch.full((bsz, top_k), -1, dtype=torch.int32)
    score_buf = torch.empty((bsz, slots_per_req), dtype=torch.float32)
    row_starts = torch.arange(0, (bsz + 1) * slots_per_req, slots_per_req, dtype=torch.int64)

    results: dict[str, float | str | None] = {}

    # 1) C++ FP32 dot + std::nth_element (amx=False, use_avx512_topk=False)
    mod_fp32 = _cpu_kernel(amx=False)
    for _ in range(warmup):
        mod_fp32.fp8_batch_topk(
            q_f32, w_f32, kv_u8, lut, page_table, seq_lens, out_indices,
            kv_flat.shape[1], top_k, 0, 0, num_threads, score_buf, row_starts, False, False
        )
    t_fp32 = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mod_fp32.fp8_batch_topk(
            q_f32, w_f32, kv_u8, lut, page_table, seq_lens, out_indices,
            kv_flat.shape[1], top_k, 0, 0, num_threads, score_buf, row_starts, False, False
        )
        t_fp32.append((time.perf_counter() - t0) * 1000.0)
    results["cpp_fp32_dot_nth_elem_ms"] = round(statistics.median(t_fp32), 3)

    # 2) ScoutIndex AMX-BF16 + 2-Phase AVX-512 Top-k
    mod_amx = _cpu_kernel(amx=True)
    amx_reason = ""
    if hasattr(mod_amx, "amx_unavailable_reason"):
        amx_reason = mod_amx.amx_unavailable_reason()
    results["amx_status"] = "OK" if not amx_reason else f"Fallback ({amx_reason})"

    # 2a) Score-only (isolates AMX QK^T + online AVX-512 LUT unpack)
    for _ in range(warmup):
        mod_amx.fp8_batch_topk(
            q_bf16.contiguous(), w_scaled_bf16, kv_u8, lut, page_table, seq_lens, out_indices,
            kv_flat.shape[1], top_k, 0, 0, num_threads, score_buf, row_starts, True, True
        )
    t_amx_score = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mod_amx.fp8_batch_topk(
            q_bf16.contiguous(), w_scaled_bf16, kv_u8, lut, page_table, seq_lens, out_indices,
            kv_flat.shape[1], top_k, 0, 0, num_threads, score_buf, row_starts, True, True
        )
        t_amx_score.append((time.perf_counter() - t0) * 1000.0)

    # 2b) Two-Phase AVX-512 Top-k selection on score_buf
    flat_scores = score_buf.view(-1)
    for _ in range(warmup):
        mod_amx.select_topk(
            flat_scores, row_starts, seq_lens, out_indices, top_k, 0, 0, num_threads, True
        )
    t_avx_topk = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mod_amx.select_topk(
            flat_scores, row_starts, seq_lens, out_indices, top_k, 0, 0, num_threads, True
        )
        t_avx_topk.append((time.perf_counter() - t0) * 1000.0)

    results["scoutindex_amx_qkt_ms"] = round(statistics.median(t_amx_score), 3)
    results["scoutindex_avx512_2phase_topk_ms"] = round(statistics.median(t_avx_topk), 3)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="BG-3 CPU Indexer Latency Breakdown Microbenchmark")
    parser.add_argument("--context-len", type=int, default=131072)
    parser.add_argument("--compress-ratio", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=512)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16, 32, 64])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--skip-cpp", action="store_true", help="Benchmark only PyTorch naive baseline")
    parser.add_argument("--update-json", action="store_true")
    parser.add_argument("--json-path", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    import torch

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    torch.set_num_threads(args.threads)

    print(
        f"=== [BG-3] CPU Single-CSA-Layer Indexing Benchmark "
        f"(L={args.context_len}, slots={args.context_len // args.compress_ratio}, "
        f"top_k={args.top_k}, threads={args.threads}) ==="
    )
    print(
        f"{'BS':>4} {'Naive QKT(ms)':>14} {'Naive TopK(ms)':>15} {'Naive Total':>12} "
        f"{'C++ FP32':>10} {'AMX QKT':>10} {'AVX512 TopK':>12} {'Scout Total':>12}"
    )

    naive_qkt_list, naive_topk_list = [], []
    cpp_fp32_list, amx_qkt_list, avx_topk_list = [], [], []

    for bsz in args.batch_sizes:
        kv_flat, page_table, q_bf16, weights_bf16, seq_lens, slots = build_synthetic_paged_c4_cache(
            batch_size=bsz,
            context_len=args.context_len,
            compress_ratio=args.compress_ratio,
            page_size=args.page_size,
        )
        nq, nt = bench_naive_pytorch_cpu(
            kv_flat, page_table, q_bf16, weights_bf16, slots, args.top_k, args.warmup, args.iters
        )
        naive_qkt_list.append(round(nq, 3))
        naive_topk_list.append(round(nt, 3))

        cpp_res: dict[str, float | str | None] = {}
        if not args.skip_cpp:
            cpp_res = bench_scoutindex_cpp_kernels(
                kv_flat, page_table, q_bf16, weights_bf16, seq_lens, slots,
                args.top_k, args.threads, args.warmup, args.iters
            )

        fp32_v = float(cpp_res.get("cpp_fp32_dot_nth_elem_ms") or 0.0)
        amx_v = float(cpp_res.get("scoutindex_amx_qkt_ms") or 0.0)
        avx_v = float(cpp_res.get("scoutindex_avx512_2phase_topk_ms") or 0.0)
        if fp32_v > 0:
            cpp_fp32_list.append(fp32_v)
            amx_qkt_list.append(amx_v)
            avx_topk_list.append(avx_v)

        print(
            f"{bsz:>4d} {nq:>14.3f} {nt:>15.3f} {nq + nt:>12.3f} "
            f"{fp32_v:>10.3f} {amx_v:>10.3f} {avx_v:>12.3f} {amx_v + avx_v:>12.3f}"
        )
        if "error" in cpp_res:
            print(f"     [Note] C++ kernel skipped: {cpp_res['error']}")
        elif bsz == args.batch_sizes[0] and "amx_status" in cpp_res:
            print(f"     [AMX Status] {cpp_res['amx_status']}")

    if args.update_json:
        data = json.loads(args.json_path.read_text(encoding="utf-8"))
        sec = data["bg3_cpu_indexer_latency"]
        sec["context_len"] = args.context_len
        sec["compressed_slots_per_req"] = args.context_len // args.compress_ratio
        sec["threads_per_rank"] = args.threads
        sec["batch_sizes"] = args.batch_sizes
        sec["naive_pytorch_unpack_qkt_ms"] = naive_qkt_list
        sec["naive_pytorch_topk_ms"] = naive_topk_list
        if cpp_fp32_list:
            sec["cpp_fp32_dot_nth_elem_ms"] = cpp_fp32_list
            sec["scoutindex_amx_qkt_ms"] = amx_qkt_list
            sec["scoutindex_avx512_2phase_topk_ms"] = avx_topk_list
        args.json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {args.json_path}")


if __name__ == "__main__":
    main()
