#!/usr/bin/env python3
"""Pure-CPU 11-core NUMA-local microbenchmark for ScoutIndex two-stage refinement (Exp 2).

Measures exact C++ latency breakdown across candidate expansion factors alpha:
  - Stage 1: AMX-BF16 (or FP32 fallback) QK^T full-history scan (O(L))
  - Stage 1: AVX-512 Top-M selection (M = ceil(alpha * K))
  - Stage 1: Contiguous L2-aligned key+scale Pre-Pack (sort + gather)
  - Stage 2 (Warm L2): Exact L2-resident AMX-BF16 re-scoring + L1 AVX-512 Top-K
  - Stage 2 (Cold Cache Control): Same Stage 2 after flushing caches via 256 MiB stream
    (directly quantifies the L2 residency speedup claimed in paper §4.1 / Fig. 8b)

Defaults match DeepSeek-V4-Flash 4:1 C4 indexer geometry on Xeon Platinum 8458P:
  - 11 disjoint physical cores on NUMA node 0 (44 cores / 4 GPUs per socket)
  - H = 64 heads, D = 128, K = 512, compress_ratio = 4, page_size = 64, FP8
  - Context lengths L in {32768, 65536, 131072, 262144} -> compressed slots L // 4
  - Batch sizes B in {1, 8, 16, 32, 64}
  - Alphas in {1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0}

Usage:
  python3 benchmark/scoutindex_accuracy/scripts/bench_alpha_cpu_latency.py \\
      --threads 11 --numa-node 0 \\
      --output benchmark/scoutindex_accuracy/results/exp2_cpu_latency.json \\
      --update-json benchmark/scoutindex_accuracy/data/accuracy_eval_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))


def _parse_cpulist(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.strip().split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


def _select_physical_cores(num_threads: int, numa_node: int) -> list[int]:
    cpu_root = Path("/sys/devices/system/cpu")
    avail = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
    node_path = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
    if node_path.is_file():
        try:
            node_cpus = set(_parse_cpulist(node_path.read_text()))
            if node_cpus & avail:
                avail = avail & node_cpus
        except OSError:
            pass
    seen: set[str] = set()
    phys: list[int] = []
    for cpu in sorted(avail):
        key = str(cpu)
        sib = cpu_root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        if sib.is_file():
            try:
                raw = sib.read_text().strip()
                if raw:
                    key = raw
            except OSError:
                pass
        if key not in seen:
            seen.add(key)
            phys.append(cpu)
    if len(phys) >= num_threads:
        return phys[:num_threads]
    return sorted(avail)[:num_threads]


def _read_governor(cpu: int) -> str:
    p = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
    try:
        return p.read_text().strip()
    except OSError:
        return "unknown"


def _read_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _flush_cpu_caches(trash_buf) -> int:
    """Stream over a 256 MiB buffer to evict L2/L3 caches for cold-cache control."""
    return int(trash_buf[::64].sum().item())


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from sglang.srt.layers.attention.dsv4.cpu_indexer import (
        _amx_backend,
        _cpu_kernel,
        _value_table,
    )

    pinned_cores = _select_physical_cores(args.threads, args.numa_node)
    if hasattr(os, "sched_setaffinity") and pinned_cores:
        try:
            os.sched_setaffinity(0, set(pinned_cores))
        except OSError:
            pass

    fp4 = bool(args.fp4)
    heads = int(args.heads)
    topk = int(args.topk)
    page_size = int(args.page_size)
    compress_ratio = int(args.compress_ratio)
    fp8_dtype = torch.float8_e4m3fn
    groups = 4 if fp4 else 8
    tiles_per_page = page_size // 16

    amx_backend = _amx_backend(heads) if not args.no_amx else None
    kernel = (
        amx_backend.kernel
        if (amx_backend is not None and amx_backend.kernel is not None)
        else _cpu_kernel(amx=False)
    )
    amx_available = amx_backend is not None and amx_backend.kernel is not None
    amx_reason = ""
    if hasattr(kernel, "amx_unavailable_reason"):
        amx_reason = kernel.amx_unavailable_reason()
    elif not args.no_amx:
        try:
            amx_reason = _cpu_kernel(amx=True).amx_unavailable_reason()
        except Exception as exc:
            amx_reason = str(exc)
    avx512_topk = bool(kernel.avx512_topk_available())

    values = _value_table(None if fp4 else fp8_dtype)
    stage1_fn = (
        kernel.fp4_stage1_shortlist_prepack
        if fp4
        else kernel.fp8_stage1_shortlist_prepack
    )
    stage2_fn = (
        kernel.fp4_stage2_refine_prepacked
        if fp4
        else kernel.fp8_stage2_refine_prepacked
    )

    # Allocate a 256 MiB cache-thrashing buffer for cold-cache control runs.
    trash_buf = (
        torch.ones((64 * 1024 * 1024,), dtype=torch.int32, device="cpu")
        if args.measure_cold_control
        else None
    )

    max_bs = max(args.batch_sizes)
    max_ctx = max(args.context_lengths)
    max_slots = max_ctx // compress_ratio
    max_pages_per_row = (max_slots + page_size - 1) // page_size
    # Share physical pages across rows with stride offset to keep RAM bounded while
    # still preserving realistic page-table indirection across multi-GB host memory.
    pool_pages = min(max_pages_per_row * max_bs, args.max_pool_pages)
    pool_pages = max(pool_pages, max_pages_per_row)

    print(
        f"[exp2-cpu] CPU={_read_cpu_model()} | threads={args.threads} "
        f"| pinned_cores={pinned_cores} | governor={_read_governor(pinned_cores[0]) if pinned_cores else 'unknown'}"
    )
    print(
        f"[exp2-cpu] AMX={amx_available} (reason='{amx_reason}') | AVX512-TopK={avx512_topk} "
        f"| FP4={fp4} | pool_pages={pool_pages} ({pool_pages * page_size * (68 if fp4 else 132) / 1e6:.1f} MB)"
    )

    rng_gen = torch.Generator(device="cpu").manual_seed(42)
    keys = torch.randint(
        0,
        256,
        (pool_pages, tiles_per_page, 16, groups, 16),
        dtype=torch.uint8,
        generator=rng_gen,
    )
    if fp4:
        scales = torch.randint(
            120,
            132,
            (pool_pages, tiles_per_page, 16, 4),
            dtype=torch.uint8,
            generator=rng_gen,
        )
    else:
        scales = torch.rand(
            (pool_pages, tiles_per_page, 16, 1), dtype=torch.float32, generator=rng_gen
        ) * 0.5 + 0.5

    max_alpha = max(args.alphas)
    max_cand_global = max(topk, int(math.ceil(max_alpha * topk)))
    max_cand_tiles = (max_cand_global + 15) // 16

    results: list[dict[str, Any]] = []
    for ctx_len in args.context_lengths:
        slots = ctx_len // compress_ratio
        if slots <= topk:
            print(f"[exp2-cpu] Skipping ctx={ctx_len} (compressed slots={slots} <= topk={topk})")
            continue
        req_pages = (slots + page_size - 1) // page_size
        for bs in args.batch_sizes:
            q_pred = torch.randn((bs, heads, 128), dtype=torch.float32, generator=rng_gen)
            w_pred = torch.rand((bs, heads), dtype=torch.float32, generator=rng_gen)
            q_exact = q_pred + 0.15 * torch.randn((bs, heads, 128), dtype=torch.float32, generator=rng_gen)
            w_exact = w_pred + 0.05 * torch.randn((bs, heads), dtype=torch.float32, generator=rng_gen)

            # Build distinct per-row page tables (wrapping cleanly into pool_pages)
            pt = torch.empty((bs, req_pages), dtype=torch.int32)
            for r in range(bs):
                base = (r * req_pages) % max(1, pool_pages - req_pages + 1)
                pt[r] = torch.arange(base, base + req_pages, dtype=torch.int32) % pool_pages

            dirty_meta = torch.zeros((bs, 4), dtype=torch.int32)
            dirty_meta[:, 0] = slots

            prepack_keys = torch.empty(
                (bs, max_cand_tiles, 16, groups, 16), dtype=torch.uint8
            )
            prepack_scales = torch.empty(
                (bs, max_cand_tiles, 16, 4 if fp4 else 1),
                dtype=torch.uint8 if fp4 else torch.float32,
            )
            cand_pos = torch.empty((bs, max_cand_global), dtype=torch.int32)
            cand_counts = torch.zeros((bs,), dtype=torch.int32)
            out_indices = torch.empty((bs, topk), dtype=torch.int32)
            out_scores = torch.empty((bs, topk), dtype=torch.float32)

            for alpha in args.alphas:
                max_cand = min(slots, max(topk, int(math.ceil(alpha * topk))))
                s1_score_list: list[float] = []
                s1_sel_list: list[float] = []
                s1_pack_list: list[float] = []
                s2_score_list: list[float] = []
                s2_sel_list: list[float] = []
                s2_cold_score_list: list[float] = []
                s2_cold_sel_list: list[float] = []
                used_amx_flag = False

                total_iters = args.warmup + args.iters
                for it in range(total_iters):
                    if alpha <= 1.0:
                        # Single-stage baseline (no prepack, no Stage 2)
                        t0 = time.perf_counter_ns()
                        d1 = stage1_fn(
                            q_pred,
                            w_pred,
                            keys,
                            scales,
                            pt,
                            dirty_meta,
                            values,
                            args.threads,
                            topk,
                            prepack_keys,
                            prepack_scales,
                            cand_pos,
                            cand_counts,
                            out_indices,
                            amx_available,
                            avx512_topk,
                            True,
                            0,
                            0,
                            True,
                            pinned_cores,
                        )
                        _ = time.perf_counter_ns() - t0
                        if it >= args.warmup:
                            s1_score_list.append(float(d1["score_ms"]))
                            s1_sel_list.append(float(d1["select_ms"]))
                            s1_pack_list.append(0.0)
                            s2_score_list.append(0.0)
                            s2_sel_list.append(0.0)
                            used_amx_flag = used_amx_flag or bool(d1["used_amx"])
                    else:
                        d1 = stage1_fn(
                            q_pred,
                            w_pred,
                            keys,
                            scales,
                            pt,
                            dirty_meta,
                            values,
                            args.threads,
                            max_cand,
                            prepack_keys,
                            prepack_scales,
                            cand_pos,
                            cand_counts,
                            out_indices,
                            amx_available,
                            avx512_topk,
                            True,
                            0,
                            0,
                            True,
                            pinned_cores,
                        )
                        d2 = stage2_fn(
                            q_exact,
                            w_exact,
                            prepack_keys,
                            prepack_scales,
                            cand_pos,
                            cand_counts,
                            dirty_meta,
                            values,
                            args.threads,
                            out_indices,
                            out_scores,
                            amx_available,
                            avx512_topk,
                            0,
                            0,
                            True,
                            pinned_cores,
                        )
                        if it >= args.warmup:
                            s1_score_list.append(float(d1["score_ms"]))
                            s1_sel_list.append(float(d1["select_ms"]))
                            s1_pack_list.append(float(d1["prepack_ms"]))
                            s2_score_list.append(float(d2["score_ms"]))
                            s2_sel_list.append(float(d2["select_ms"]))
                            used_amx_flag = used_amx_flag or bool(d1["used_amx"])

                        if trash_buf is not None and it >= args.warmup and it < args.warmup + min(5, args.iters):
                            _flush_cpu_caches(trash_buf)
                            d2_cold = stage2_fn(
                                q_exact,
                                w_exact,
                                prepack_keys,
                                prepack_scales,
                                cand_pos,
                                cand_counts,
                                dirty_meta,
                                values,
                                args.threads,
                                out_indices,
                                out_scores,
                                amx_available,
                                avx512_topk,
                                0,
                                0,
                                True,
                                pinned_cores,
                            )
                            s2_cold_score_list.append(float(d2_cold["score_ms"]))
                            s2_cold_sel_list.append(float(d2_cold["select_ms"]))

                def _med(xs: list[float]) -> float:
                    return round(statistics.median(xs), 4) if xs else 0.0

                s1_sc = _med(s1_score_list)
                s1_sel = _med(s1_sel_list)
                s1_pk = _med(s1_pack_list)
                s2_sc = _med(s2_score_list)
                s2_sel = _med(s2_sel_list)
                s1_tot = round(s1_sc + s1_sel + s1_pk, 4)
                s2_tot = round(s2_sc + s2_sel, 4)
                s2_cold_tot = round(_med(s2_cold_score_list) + _med(s2_cold_sel_list), 4)
                l2_bytes_per_row = max_cand * (68 if fp4 else 132)
                l2_bytes_per_core = (l2_bytes_per_row * bs) / max(1, args.threads)

                row_rec = {
                    "context_length": ctx_len,
                    "compressed_slots": slots,
                    "batch_size": bs,
                    "topk": topk,
                    "alpha": alpha,
                    "max_cand": max_cand,
                    "stage1_score_ms": s1_sc,
                    "stage1_select_ms": s1_sel,
                    "stage1_prepack_ms": s1_pk,
                    "stage1_total_ms": s1_tot,
                    "stage2_score_ms": s2_sc,
                    "stage2_select_ms": s2_sel,
                    "stage2_total_ms": s2_tot,
                    "stage2_cold_total_ms": s2_cold_tot if s2_cold_score_list else None,
                    "total_cpu_ms": round(s1_tot + s2_tot, 4),
                    "prepack_kb_per_row": round(l2_bytes_per_row / 1024.0, 2),
                    "prepack_kb_per_core": round(l2_bytes_per_core / 1024.0, 2),
                    "used_amx": used_amx_flag,
                }
                results.append(row_rec)
                print(
                    f"  L={ctx_len:>6d} B={bs:>2d} alpha={alpha:>4.2f} (M={max_cand:>4d}) | "
                    f"S1={s1_tot:6.3f}ms (qk={s1_sc:.3f}, sel={s1_sel:.3f}, pack={s1_pk:.3f}) | "
                    f"S2={s2_tot:6.3f}ms (qk={s2_sc:.3f}, sel={s2_sel:.3f})"
                    + (f" [cold={s2_cold_tot:.3f}ms]" if s2_cold_score_list else "")
                    + f" | L2/core={row_rec['prepack_kb_per_core']:.1f}KB"
                )

    payload = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cpu_model": _read_cpu_model(),
            "threads": args.threads,
            "numa_node": args.numa_node,
            "pinned_cores": pinned_cores,
            "governor": _read_governor(pinned_cores[0]) if pinned_cores else "unknown",
            "amx_available": amx_available,
            "amx_unavailable_reason": amx_reason,
            "avx512_topk_available": avx512_topk,
            "fp4": fp4,
            "heads": heads,
            "topk": topk,
            "page_size": page_size,
            "compress_ratio": compress_ratio,
            "warmup": args.warmup,
            "iters": args.iters,
        },
        "records": results,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[exp2-cpu] Wrote {len(results)} records to {args.output}")

    if args.update_json and args.update_json.is_file():
        db = json.loads(args.update_json.read_text(encoding="utf-8"))
        db["exp2_cpu_latency"] = {
            "is_placeholder": False,
            "meta": payload["meta"],
            "records": results,
        }
        args.update_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"[exp2-cpu] Updated exp2_cpu_latency in {args.update_json}")

    return payload


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pure-CPU 11-core NUMA-local alpha-sweep latency microbenchmark (Exp 2)."
    )
    ap.add_argument("--threads", type=int, default=11)
    ap.add_argument("--numa-node", type=int, default=0)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--compress-ratio", type=int, default=4)
    ap.add_argument("--fp4", action="store_true")
    ap.add_argument("--no-amx", action="store_true")
    ap.add_argument(
        "--context-lengths",
        nargs="+",
        type=int,
        default=[32768, 65536, 131072, 262144],
    )
    ap.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 8, 16, 32, 64],
    )
    ap.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0],
    )
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--max-pool-pages", type=int, default=65536)
    ap.add_argument("--measure-cold-control", action="store_true", default=True)
    ap.add_argument("--no-cold-control", dest="measure_cold_control", action="store_false")
    ap.add_argument("--quick", action="store_true", help="Fast smoke sweep (B=1,8; L=32K,128K; fewer iters).")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--update-json", type=Path, default=None)
    args = ap.parse_args()

    if args.quick:
        args.context_lengths = [32768, 131072]
        args.batch_sizes = [1, 8]
        args.alphas = [1.0, 1.5, 2.0, 3.0]
        args.warmup = 2
        args.iters = 5

    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
