#!/usr/bin/env python3
"""BG-0 & BG-1: Per-request HBM footprint & PCIe Indexer-K streaming bandwidth benchmark.

Uses the exact single-head MQA Indexer-K byte layout from SGLang:
  `get_dsv4_indexer_bytes_per_token(index_head_dim=128, use_fp4_indexer=False) = 132 B`
  (128 B FP8 e4m3 + 4 B float32 scale per compressed/raw index slot, replicated per TP rank).

Covers:
  - Paper Table 1 (§2.2) & BG-0 context scaling curve (33K -> 256K): Per-rank Indexer-K vs.
    Hot KV Buffer HBM footprint under HiSparse.
  - Paper Figure 2 (§2.3): Per-GPU PCIe streaming bandwidth required to stream host-resident
    Indexer-K for GPU scoring vs. physical PCIe Gen4/Gen5 x16 bandwidth limits.

Usage:
  # 1) Pure analytical footprint + bandwidth demand calculation:
  python3 benchmark/scoutindex_bg_eval/scripts/bench_bg1_pcie_streaming.py

  # 2) Measure physical pinned H2D PCIe bandwidth on local GPU(s) and update JSON:
  python3 benchmark/scoutindex_bg_eval/scripts/bench_bg1_pcie_streaming.py \
      --measure-pcie --target-tpot-ms 30 --context-len 131072 --update-json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_JSON = (
    Path(__file__).resolve().parents[1] / "data" / "bg_eval_results.json"
)


@dataclass(frozen=True)
class ModelIndexSpec:
    key: str
    display_name: str
    sparse_layers_desc: str
    precision_desc: str
    num_unique_index_layers: int
    compress_ratio: int
    index_row_bytes_per_rank: int  # 132 B (128 B FP8 + 4 B scale), MQA single key head per rank
    hot_kv_mib_per_rank: float  # Fixed O(1) Hot KV buffer per request per rank (MiB)
    swa_c128_base_mib_per_rank: float = 0.0
    c128_mib_per_128k_per_rank: float = 0.0


# Per-GPU-rank footprints matching SGLang's MLA + MQA Indexer memory pools (TP=8):
MODEL_SPECS: list[ModelIndexSpec] = [
    ModelIndexSpec(
        key="GLM-5.3-Flash",
        display_name="GLM-5.3-Flash (4:1 Pooled DSA)",
        sparse_layers_desc="11 DSA + 34 KDA (of 45)",
        precision_desc="FP8 (128 B + 4 B scale, kpool=4)",
        num_unique_index_layers=11,
        compress_ratio=4,
        index_row_bytes_per_rank=132,
        hot_kv_mib_per_rank=24.11,
    ),
    ModelIndexSpec(
        key="DS-V4-Flash",
        display_name="DeepSeek-V4-Flash (4:1 C4)",
        sparse_layers_desc="21 CSA (of 46)",
        precision_desc="FP8 (128 B + 4 B scale)",
        num_unique_index_layers=21,
        compress_ratio=4,
        index_row_bytes_per_rank=132,
        hot_kv_mib_per_rank=48.74,
        swa_c128_base_mib_per_rank=15.42,
        c128_mib_per_128k_per_rank=3.40,
    ),
    ModelIndexSpec(
        key="DS-V3.2",
        display_name="DeepSeek-V3.2 (1:1 DSA)",
        sparse_layers_desc="61 DSA",
        precision_desc="FP8 (128 B + 4 B scale)",
        num_unique_index_layers=61,
        compress_ratio=1,
        index_row_bytes_per_rank=132,
        hot_kv_mib_per_rank=158.75,
    ),
]


def compute_footprints_and_bw(
    context_len: int,
    target_tpot_ms: float,
    batch_sizes: list[int],
) -> dict[str, Any]:
    """Compute per-request per-rank HBM footprint (MiB) and per-GPU streaming BW (GB/s)."""
    mib = float(1024**2)
    gb = 1e9
    tpot_s = target_tpot_ms / 1000.0

    table1_rows = []
    bw_models = {}
    for spec in MODEL_SPECS:
        slots = context_len // spec.compress_ratio
        idx_bytes_per_rank = spec.num_unique_index_layers * slots * spec.index_row_bytes_per_rank
        idx_mib = idx_bytes_per_rank / mib
        hot_mib = spec.hot_kv_mib_per_rank
        table1_rows.append(
            {
                "model": spec.display_name,
                "sparse_layers": spec.sparse_layers_desc,
                "indexer_precision": spec.precision_desc,
                "indexer_k_mib": round(idx_mib, 2),
                "hot_kv_mib": round(hot_mib, 2),
                "ratio_pct": round(100.0 * idx_mib / max(hot_mib, 1e-9), 1),
            }
        )

        req_bw_list = []
        for b in batch_sizes:
            bytes_per_step = b * idx_bytes_per_rank
            req_bw_gbs = (bytes_per_step / gb) / tpot_s
            req_bw_list.append(round(req_bw_gbs + 1e-9, 1))
        bw_models[spec.key] = {
            "required_bw_gbs": req_bw_list,
        }

    # Context scaling for DeepSeek-V4-Flash (33K -> 512K, per rank in MiB)
    dsv4 = next(s for s in MODEL_SPECS if s.key == "DS-V4-Flash")
    ctx_k_list = [33, 64, 128, 256, 512]
    idx_curve, hot_curve, aux_curve = [], [], []
    for ck in ctx_k_list:
        ctx_tokens = ck * 1024
        slots = ctx_tokens // dsv4.compress_ratio
        idx_m = (dsv4.num_unique_index_layers * slots * dsv4.index_row_bytes_per_rank) / mib
        hot_m = dsv4.hot_kv_mib_per_rank
        aux_m = dsv4.swa_c128_base_mib_per_rank + (ck / 128.0) * dsv4.c128_mib_per_128k_per_rank
        idx_curve.append(round(idx_m, 2))
        hot_curve.append(round(hot_m, 2))
        aux_curve.append(round(aux_m, 2))

    return {
        "table1": table1_rows,
        "context_scaling_dsv4_mib": {
            "context_k": ctx_k_list,
            "indexer_k_mib": idx_curve,
            "hot_kv_mib": hot_curve,
            "swa_c128_mib": aux_curve,
        },
        "bw_models": bw_models,
    }


def measure_physical_pcie_h2d(payload_mb: int = 256, iters: int = 40) -> dict[str, float]:
    """Measure sustained pinned-host-to-GPU H2D PCIe bandwidth on local CUDA devices."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine; omit --measure-pcie.")

    n_gpus = torch.cuda.device_count()
    nbytes = payload_mb * 1024 * 1024

    host_buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    host_buf.fill_(1)
    dev_buf0 = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
    stream0 = torch.cuda.Stream(device="cuda:0")

    for _ in range(5):
        with torch.cuda.stream(stream0):
            dev_buf0.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize("cuda:0")

    t0 = time.perf_counter()
    with torch.cuda.stream(stream0):
        for _ in range(iters):
            dev_buf0.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize("cuda:0")
    elapsed0 = time.perf_counter() - t0
    single_gbs = (iters * nbytes / 1e9) / elapsed0

    host_bufs = [torch.empty(nbytes, dtype=torch.uint8, pin_memory=True) for _ in range(n_gpus)]
    dev_bufs = [torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n_gpus)]
    streams = [torch.cuda.Stream(device=f"cuda:{i}") for i in range(n_gpus)]
    for i in range(n_gpus):
        host_bufs[i].fill_(i + 1)
        with torch.cuda.stream(streams[i]):
            dev_bufs[i].copy_(host_bufs[i], non_blocking=True)
    torch.cuda.synchronize()

    t1 = time.perf_counter()
    for i in range(n_gpus):
        with torch.cuda.stream(streams[i]):
            for _ in range(iters):
                dev_bufs[i].copy_(host_bufs[i], non_blocking=True)
    torch.cuda.synchronize()
    elapsed_all = time.perf_counter() - t1
    per_gpu_concurrent_gbs = (iters * nbytes / 1e9) / elapsed_all

    return {
        "num_gpus": n_gpus,
        "single_gpu_pinned_h2d_gbs": round(single_gbs, 2),
        "all_gpu_concurrent_h2d_per_gpu_gbs": round(per_gpu_concurrent_gbs, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BG-0 & BG-1 Footprint and PCIe Bandwidth Tool")
    parser.add_argument("--context-len", type=int, default=131072)
    parser.add_argument("--target-tpot-ms", type=float, default=30.0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument(
        "--measure-pcie",
        action="store_true",
        help="Run live pinned H2D PCIe bandwidth measurement on local GPUs",
    )
    parser.add_argument("--payload-mb", type=int, default=256)
    parser.add_argument("--update-json", action="store_true")
    parser.add_argument("--json-path", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    res = compute_footprints_and_bw(
        context_len=args.context_len,
        target_tpot_ms=args.target_tpot_ms,
        batch_sizes=args.batch_sizes,
    )

    print(f"=== [BG-0] Per-Request Per-Rank HBM Footprint at L={args.context_len} ===")
    print(f"{'Model':<30} {'Indexer-K (MiB)':>16} {'Hot KV (MiB)':>14} {'Idx/Hot':>10}")
    for row in res["table1"]:
        print(
            f"{row['model']:<30} {row['indexer_k_mib']:>16.2f} "
            f"{row['hot_kv_mib']:>14.2f} {row['ratio_pct']:>8.1f}%"
        )

    print(
        f"\n=== [BG-1] Figure 2: Required Per-GPU Indexer-K Streaming BW "
        f"(L={args.context_len}, TPOT={args.target_tpot_ms} ms) ==="
    )
    header_b = " ".join(f"{'B=' + str(b):>12}" for b in args.batch_sizes)
    print(f"{'Model':<20} {header_b}   (vs PCIe Gen4 ~25 GB/s, Gen5 ~55 GB/s)")
    for m_key, m_val in res["bw_models"].items():
        vals = " ".join(f"{v:>10.1f}GB/s" for v in m_val["required_bw_gbs"])
        print(f"{m_key:<20} {vals}")

    pcie_meas = None
    if args.measure_pcie:
        print(f"\n=== [BG-1] Measuring Live Pinned H2D PCIe Bandwidth ({args.payload_mb} MiB) ===")
        pcie_meas = measure_physical_pcie_h2d(payload_mb=args.payload_mb)
        print(
            f"Single-GPU Pinned H2D: {pcie_meas['single_gpu_pinned_h2d_gbs']:.2f} GB/s | "
            f"All-{pcie_meas['num_gpus']}-GPU Concurrent Per-GPU H2D: "
            f"{pcie_meas['all_gpu_concurrent_h2d_per_gpu_gbs']:.2f} GB/s"
        )

    if args.update_json:
        data = json.loads(args.json_path.read_text(encoding="utf-8"))
        data["bg0_hbm_footprint"]["table1_per_rank"] = res["table1"]
        data["bg0_hbm_footprint"]["context_scaling_dsv4_mib"] = res["context_scaling_dsv4_mib"]
        data["bg1_pcie_streaming"]["target_tpot_ms"] = args.target_tpot_ms
        data["bg1_pcie_streaming"]["context_len"] = args.context_len
        data["bg1_pcie_streaming"]["batch_sizes"] = args.batch_sizes
        for k, v in res["bw_models"].items():
            if k in data["bg1_pcie_streaming"]["models"]:
                data["bg1_pcie_streaming"]["models"][k]["required_bw_gbs"] = v["required_bw_gbs"]
        if pcie_meas is not None:
            data["bg1_pcie_streaming"]["measured_pcie_h2d"][
                "single_gpu_pinned_h2d_gbs"
            ] = pcie_meas["single_gpu_pinned_h2d_gbs"]
            data["bg1_pcie_streaming"]["measured_pcie_h2d"][
                "all_8gpu_concurrent_h2d_per_gpu_gbs"
            ] = pcie_meas["all_gpu_concurrent_h2d_per_gpu_gbs"]
            data["bg1_pcie_streaming"]["pcie_gen5_peak_gbs"] = pcie_meas[
                "single_gpu_pinned_h2d_gbs"
            ]
        args.json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {args.json_path}")


if __name__ == "__main__":
    main()
