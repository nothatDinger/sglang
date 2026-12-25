#!/usr/bin/env python3
"""Parse SGLang C4Timing JSONL traces (SGLANG_DSV4_C4_TIMING_DIR) for BG-2 & BG-3.

Extracts zero-graph-break steady-state decode metrics emitted by:
  python/sglang/srt/model_executor/runner_utils/c4_timing.py

Metrics extracted per batch size:
  - period_ms: End-to-end decode step TPOT (unperturbed by per-layer probe markers)
  - graph_ms: CUDA Graph replay duration
  - launch_overhead_ms: max(0, period_ms - graph_ms) host dispatch/break overhead
  - gpu_1layer_est_ms: graph_ms / num_total_layers (default 61 for DeepSeek-V4-Flash)
  - preceding_ms (mean / min / max across predicted CSA layers): exact GPU inter-sparse
    maskable compute window available to overlap CPU indexing!
  - gap_ms: GPU stall waiting on CPU mailbox completion
  - score_ms / select_ms / d2h_ms / h2d_ms: Per-CSA CPU kernel & PCIe handoff breakdown

Usage:
  python3 benchmark/scoutindex_bg_eval/scripts/parse_c4_timing.py \
      --timing-dir /tmp/c4_timing_in_graph --rank 0 --warmup 5
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def summarize(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(vals)
    return {
        "mean": statistics.fmean(s),
        "p50": percentile(s, 50),
        "p95": percentile(s, 95),
        "min": s[0],
        "max": s[-1],
    }


def load_timing_records(timing_dir: Path, rank: int | None, warmup: int) -> dict[int, list[dict[str, Any]]]:
    pattern = f"c4-rank{rank}-*.jsonl" if rank is not None else "c4-rank*.jsonl"
    files = sorted(timing_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} files found under {timing_dir}")

    by_bs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fp in files:
        records = []
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
        for rec in records[warmup:]:
            bs = int(rec.get("bs", 0))
            if bs > 0:
                by_bs[bs].append(rec)
    return dict(sorted(by_bs.items()))


def analyze_batch_group(records: list[dict[str, Any]], num_total_layers: int) -> dict[str, Any]:
    periods = [float(r["period_ms"]) for r in records if "period_ms" in r]
    graphs = [float(r["graph_ms"]) for r in records if "graph_ms" in r]
    overheads = [
        max(0.0, float(r["period_ms"]) - float(r["graph_ms"]))
        for r in records
        if "period_ms" in r and "graph_ms" in r
    ]
    gpu_1layer = [g / float(num_total_layers) for g in graphs]

    pred_preceding: list[float] = []
    pred_Preceding_by_hop: dict[str, list[float]] = defaultdict(list)
    pred_gap: list[float] = []
    pred_score: list[float] = []
    pred_select: list[float] = []
    pred_d2h: list[float] = []
    pred_h2d: list[float] = []

    for r in records:
        layers = r.get("layers", [])
        prev_lid = None
        for lyr in layers:
            lid = lyr.get("layer")
            hop = (int(lid) - int(prev_lid)) if (lid is not None and prev_lid is not None) else 1
            if lid is not None:
                prev_lid = lid
            if not lyr.get("predicted", True) or lyr.get("gpu_resident", False):
                continue
            prec = float(lyr.get("preceding_ms", 0.0))
            if prec > 0.0:
                pred_preceding.append(prec)
                hop_bucket = "1-hop" if hop <= 1 else ("2-hop" if hop == 2 else "3+-hop")
                pred_Preceding_by_hop[hop_bucket].append(prec)
            pred_gap.append(float(lyr.get("gap_ms", 0.0)))
            if "score_ms" in lyr:
                pred_score.append(float(lyr["score_ms"]))
            if "select_ms" in lyr:
                pred_select.append(float(lyr["select_ms"]))
            pred_d2h.append(float(lyr.get("d2h_ms", 0.0)))
            pred_h2d.append(float(lyr.get("h2d_ms", 0.0)))

    return {
        "samples": len(records),
        "period_ms": summarize(periods),
        "graph_ms": summarize(graphs),
        "launch_overhead_ms": summarize(overheads),
        "gpu_1layer_est_ms": summarize(gpu_1layer),
        "inter_sparse_window_ms": summarize(pred_preceding),
        "inter_sparse_window_by_hop_ms": {
            k: summarize(v) for k, v in sorted(pred_Preceding_by_hop.items())
        },
        "gpu_stall_gap_ms": summarize(pred_gap),
        "cpu_score_ms": summarize(pred_score),
        "cpu_select_ms": summarize(pred_select),
        "d2h_ms": summarize(pred_d2h),
        "h2d_ms": summarize(pred_h2d),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse SGLang C4Timing JSONL logs")
    parser.add_argument("--timing-dir", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--num-total-layers",
        type=int,
        default=61,
        help="Total decoder layers in model (61 for DeepSeek-V4-Flash)",
    )
    parser.add_argument("--dump-summary-json", type=Path, default=None)
    args = parser.parse_args()

    by_bs = load_timing_records(args.timing_dir, args.rank, args.warmup)
    full_summary: dict[str, Any] = {}

    print(
        f"=== C4Timing Summary ({args.timing_dir}, rank={args.rank}, "
        f"total_layers={args.num_total_layers}) ==="
    )
    print(
        f"{'BS':>4} {'Samples':>7} {'TPOT(ms)':>10} {'Graph(ms)':>10} "
        f"{'LaunchOH':>10} {'1-Lyr(ms)':>10} {'MaskWin(ms)':>12} "
        f"{'StallGap':>10} {'CPUScore':>10} {'CPUSelect':>10}"
    )
    for bs, recs in by_bs.items():
        stats = analyze_batch_group(recs, args.num_total_layers)
        full_summary[str(bs)] = stats
        print(
            f"{bs:>4d} {stats['samples']:>7d} "
            f"{stats['period_ms']['mean']:>10.2f} "
            f"{stats['graph_ms']['mean']:>10.2f} "
            f"{stats['launch_overhead_ms']['mean']:>10.2f} "
            f"{stats['gpu_1layer_est_ms']['mean']:>10.3f} "
            f"{stats['inter_sparse_window_ms']['mean']:>12.3f} "
            f"{stats['gpu_stall_gap_ms']['mean']:>10.3f} "
            f"{stats['cpu_score_ms']['mean']:>10.3f} "
            f"{stats['cpu_select_ms']['mean']:>10.3f}"
        )
        if stats["inter_sparse_window_by_hop_ms"]:
            hop_str = ", ".join(
                f"{hk}: {hv['mean']:.3f} ms"
                for hk, hv in stats["inter_sparse_window_by_hop_ms"].items()
            )
            print(f"     └─ Maskable Window by Hop: {hop_str}")

    if args.dump_summary_json is not None:
        args.dump_summary_json.write_text(
            json.dumps(full_summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nSaved parsed summary to {args.dump_summary_json}")


if __name__ == "__main__":
    main()
