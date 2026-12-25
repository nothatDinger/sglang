#!/usr/bin/env python3
"""BG-5: HiSparse Original Static Multi-Pool Imbalance (`pool_mode="ratio"`) vs. ScoutIndex Unified Fixed-Address LCM Shared Pool (`pool_mode="shared"`) (§7 Figure 7).

Models the exact SGLang allocator behavior from:
  1) Original HiSparse Static Ratio Pools (`pool_configurator.py:1863-1867`, `pool_mode="ratio"`):
       full_tokens = F
       swa_tokens  = int(F * swa_ratio)
       c4_slots    = F // (4 * host_to_device_ratio)
     Because per-request Hot C4 (`device_buffer_size = 1024` C4 slots) and SWA (`~768` tokens)
     scale as O(1) with sequence length L whereas Full C128 scales as O(L), NO static ratio
     can balance HBM across varying request lengths:
       - Short/medium bursts (33K) exhaust O(1) Hot C4 / SWA pools while stranding Full C128.
       - Long/ultra-long contexts (128K / 256K) exhaust Full C128 (or over-allocate C4 slots per
         request under small `host_to_device_ratio`) while stranding sibling pools.
  2) ScoutIndex Unified Fixed-Address LCM Shared Pool (`dsv4_shared_pool.py`, `pool_mode="shared"`):
       layers = (4, 36, 21), stripes = 21 (2 halves/stripe), page_bytes = (1728, 149760, 37440),
       LCM unit = 449,280 B, pages_per_block = (520, 3, 24), block = 18.00 MiB.
     Dynamically reassigns whole free blocks across C128, SWA, and Hot C4 without changing virtual
     base addresses (preserving CUDA Graphs and RDMA memory registrations).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

DEFAULT_JSON = (
    Path(__file__).resolve().parents[1] / "data" / "bg_eval_results.json"
)

LAYERS = (4, 36, 21)  # (Full C128, SWA, Sparse C4)
PAGE_BYTES = (1728, 149760, 37440)  # Per 256-raw-token page (64 C4 slots for C4)
UNIT_BYTES = math.lcm(*PAGE_BYTES)  # 449,280 B
STRIPES = max(LAYERS[0], (LAYERS[1] + 1) // 2, LAYERS[2])  # 21 stripes
PAGES_PER_BLOCK = (
    2 * UNIT_BYTES // PAGE_BYTES[0],  # 520 Full pages (133,120 raw tokens)
    UNIT_BYTES // PAGE_BYTES[1],      # 3 SWA pages (768 raw tokens)
    2 * UNIT_BYTES // PAGE_BYTES[2],  # 24 C4 pages (1,536 C4 slots)
)
BLOCK_NBYTES = STRIPES * 2 * UNIT_BYTES  # 18,869,760 B (~18.00 MiB)
GUARD_NBYTES = STRIPES * 2 * 2 * UNIT_BYTES
INDEXER_ROW_BYTES = 132  # 128 B FP8 + 4 B FP32 scale per C4 slot per CSA layer


def per_req_demand_pages(
    ctx_tokens: int,
    device_buffer_c4_slots: int = 1024,
    swa_window_tokens: int = 512,
    page_size: int = 256,
) -> tuple[int, int, int]:
    """Steady-state decode pages required by 1 active request: (full_pages, swa_pages, c4_pages)."""
    c4_page = page_size // 4  # 64
    full_pages = math.ceil((ctx_tokens + page_size) / page_size)
    swa_pages = math.ceil((swa_window_tokens + page_size) / page_size)  # 3 pages = 768 tokens
    c4_pages = math.ceil((device_buffer_c4_slots + c4_page) / c4_page)  # 17 pages = 1088 C4 slots
    return full_pages, swa_pages, c4_pages


def solve_static_ratio_pools(
    budget_bytes: int,
    offload_indexer: bool,
    host_to_device_ratio: int = 12,
    swa_ratio: float = 0.015,
    page_size: int = 256,
) -> tuple[int, int, int]:
    """Solve `(full_pages, swa_pages, c4_pages)` allocated at startup by HiSparse `pool_mode='ratio'`."""
    c4_page = page_size // 4

    def cost_for_full_pages(fp: int) -> int:
        full_tok = fp * page_size
        sp = max(1, math.ceil((full_tok * swa_ratio) / page_size))
        cp = max(1, full_tok // (4 * host_to_device_ratio) // c4_page)
        kv_bytes = (
            fp * PAGE_BYTES[0] * LAYERS[0]
            + sp * PAGE_BYTES[1] * LAYERS[1]
            + cp * PAGE_BYTES[2] * LAYERS[2]
        )
        c4_ring_bytes = sp * 4 * 36 * 585
        idx_bytes = 0 if offload_indexer else ((full_tok // 4) * INDEXER_ROW_BYTES * LAYERS[2])
        meta_bytes = full_tok * 12
        return int(kv_bytes + c4_ring_bytes + idx_bytes + meta_bytes)

    lo, hi = 1, 200_000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost_for_full_pages(mid) <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    full_tok = lo * page_size
    sp = max(1, math.ceil((full_tok * swa_ratio) / page_size))
    cp = max(1, full_tok // (4 * host_to_device_ratio) // c4_page)
    return lo, sp, cp


def evaluate_static_admission(
    cap_pages: tuple[int, int, int],
    ctx_tokens: int,
) -> tuple[int, dict[str, Any]]:
    req_p = per_req_demand_pages(ctx_tokens)
    by_pool = [cap // req for cap, req in zip(cap_pages, req_p)]
    admitted = min(by_pool)
    used = [admitted * req for req in req_p]
    names = ["Full_C128", "SWA", "Hot_KV_C4"]
    bottleneck = names[by_pool.index(admitted)]
    util = {
        "Hot_KV_C4": round(100.0 * used[2] / max(1, cap_pages[2]), 1),
        "SWA": round(100.0 * used[1] / max(1, cap_pages[1]), 1),
        "Full_C128": round(100.0 * used[0] / max(1, cap_pages[0]), 1),
        "bottleneck_pool": bottleneck,
    }
    return admitted, util


def solve_pool_configs(
    hbm_budget_gib: float,
    short_ctx: int = 33792,
    mid_ctx: int = 131072,
    long_ctx: int = 262144,
    host_to_device_ratio: int = 12,
    swa_ratio: float = 0.015,
) -> dict[str, Any]:
    budget_bytes = int(hbm_budget_gib * (1024**3))

    # 1) HiSparse Baseline (GPU-resident Indexer-K + Static Ratio Pools)
    hisparse_caps = solve_static_ratio_pools(
        budget_bytes,
        offload_indexer=False,
        host_to_device_ratio=host_to_device_ratio,
        swa_ratio=swa_ratio,
    )
    hs_33k, _ = evaluate_static_admission(hisparse_caps, short_ctx)
    hs_128k, _ = evaluate_static_admission(hisparse_caps, mid_ctx)
    hs_256k, _ = evaluate_static_admission(hisparse_caps, long_ctx)

    # 2) CPU Index-Offload + HiSparse Static Ratio Pools (`pool_mode="ratio"`)
    offload_static_caps = solve_static_ratio_pools(
        budget_bytes,
        offload_indexer=True,
        host_to_device_ratio=host_to_device_ratio,
        swa_ratio=swa_ratio,
    )
    st_33k, util_33k = evaluate_static_admission(offload_static_caps, short_ctx)
    st_128k, _ = evaluate_static_admission(offload_static_caps, mid_ctx)
    st_256k, util_256k = evaluate_static_admission(offload_static_caps, long_ctx)

    # 3) ScoutIndex Unified Fixed-Address LCM Shared Pool (`pool_mode="shared"`)
    # Reserve ~8% for compressor state rings & page-table metadata, rest in SharedKVBlocks arena
    arena_budget = int(budget_bytes * 0.92) - GUARD_NBYTES
    total_blocks = max(1, arena_budget // BLOCK_NBYTES)

    def solve_shared(ctx_tokens: int) -> tuple[int, float]:
        rp = per_req_demand_pages(ctx_tokens)
        lo, hi = 0, 8192
        while lo < hi:
            mid = (lo + hi + 1) // 2
            blks = sum(math.ceil((mid * p) / ppb) for p, ppb in zip(rp, PAGES_PER_BLOCK))
            if blks <= total_blocks:
                lo = mid
            else:
                hi = mid - 1
        used_blks = sum(math.ceil((lo * p) / ppb) for p, ppb in zip(rp, PAGES_PER_BLOCK))
        return lo, round(100.0 * used_blks / total_blocks, 1)

    sh_33k, sh_u33 = solve_shared(short_ctx)
    sh_128k, sh_u128 = solve_shared(mid_ctx)
    sh_256k, sh_u256 = solve_shared(long_ctx)

    return {
        "lcm_geometry": {
            "stripes": STRIPES,
            "unit_bytes": UNIT_BYTES,
            "pages_per_block_c128_swa_c4": PAGES_PER_BLOCK,
            "physical_block_mib": round(BLOCK_NBYTES / (1024**2), 2),
            "total_blocks_in_budget": total_blocks,
        },
        "utilization_pct": {
            "33K Short Burst (Static Pools)": util_33k,
            "256K Ultra-Long (Static Pools)": util_256k,
            "ScoutIndex Unified LCM Pool": {
                "Hot_KV_C4": sh_u33,
                "SWA": sh_u128,
                "Full_C128": sh_u256,
                "bottleneck_pool": "Unified Arena (Zero Stranded HBM)",
            },
        },
        "concurrency": {
            "workloads": [
                f"{short_ctx // 1024}K Short Burst",
                f"{mid_ctx // 1024}K Long Context",
                f"{long_ctx // 1024}K Ultra-Long",
            ],
            "HiSparse (GPU Indexer-K + Static Pools)": [hs_33k, hs_128k, hs_256k],
            "CPU Index-Offload + Static Pools (ratio)": [st_33k, st_128k, st_256k],
            "ScoutIndex (CPU Index-Offload + Shared LCM Pool)": [sh_33k, sh_128k, sh_256k],
        },
    }


LOG_RE = re.compile(
    r"HiSparse sizing target_requests=(?P<target_req>\d+)\s+"
    r"max_running_requests=(?P<max_req>\d+)\s+"
    r"target=(?P<target_ctx>\d+)\s+min_context=(?P<min_ctx>\d+)\s+"
    r"live_tokens=(?P<live_tok>\d+)\s+HBM=(?P<cost>\d+)/(?P<budget>\d+)\s+"
    r"address spans full=(?P<full>\d+)\s+swa=(?P<swa>\d+)\s+c4=(?P<c4>\d+)\s+"
    r"blocks\(full,swa,c4\)=<?(?P<blocks>[^\n]+)"
)


def parse_sglang_sizing_log(log_path: Path) -> list[dict[str, Any]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = []
    for m in LOG_RE.finditer(text):
        d = m.groupdict()
        parsed.append(
            {
                "target_requests_at_long_ctx": int(d["target_req"]),
                "max_running_requests_at_min_ctx": int(d["max_req"]),
                "target_context_len": int(d["target_ctx"]),
                "min_context_len": int(d["min_ctx"]),
                "hbm_used_gib": round(int(d["cost"]) / (1024**3), 2),
                "hbm_budget_gib": round(int(d["budget"]) / (1024**3), 2),
                "hbm_utilization_pct": round(100.0 * int(d["cost"]) / max(1, int(d["budget"])), 1),
                "blocks_raw": d["blocks"].strip(),
            }
        )
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="BG-5 HBM Pool Imbalance & LCM Shared Pool Tool")
    parser.add_argument("--hbm-budget-gb", type=float, default=18.5)
    parser.add_argument("--short-ctx", type=int, default=33792)
    parser.add_argument("--long-ctx", type=int, default=131072)
    parser.add_argument("--ultra-long-ctx", type=int, default=262144)
    parser.add_argument("--host-to-device-ratio", type=int, default=30)
    parser.add_argument("--swa-ratio", type=float, default=0.006)
    parser.add_argument("--parse-server-log", type=Path, default=None)
    parser.add_argument("--update-json", action="store_true")
    parser.add_argument("--json-path", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    if args.parse_server_log is not None:
        entries = parse_sglang_sizing_log(args.parse_server_log)
        print(f"=== Parsed {len(entries)} HiSparse Sizing Entries from {args.parse_server_log} ===")
        print(json.dumps(entries, indent=2))

    res = solve_pool_configs(
        hbm_budget_gib=args.hbm_budget_gb,
        short_ctx=args.short_ctx,
        mid_ctx=args.long_ctx,
        long_ctx=args.ultra_long_ctx,
        host_to_device_ratio=args.host_to_device_ratio,
        swa_ratio=args.swa_ratio,
    )
    geom = res["lcm_geometry"]
    print(
        f"=== [BG-5] Exact SharedLayout LCM Geometry (Per Rank, Budget={args.hbm_budget_gb:.2f} GiB) ===\n"
        f"  Stripes = {geom['stripes']} (2 halves/stripe) | LCM Unit = {geom['unit_bytes']:,} B | "
        f"Physical Block = {geom['physical_block_mib']} MiB\n"
        f"  Pages/Block (Full_256, SWA_256, C4_64) = {geom['pages_per_block_c128_swa_c4']} | "
        f"Total Blocks = {geom['total_blocks_in_budget']}"
    )

    print("\n=== [BG-5] Figure 7a: Per-Pool HBM Utilization (%) at Admission Saturation ===")
    for scenario, u in res["utilization_pct"].items():
        print(
            f"  {scenario:<46} -> Hot_KV={u['Hot_KV_C4']:>5.1f}%, "
            f"SWA={u['SWA']:>5.1f}%, Full_C128={u['Full_C128']:>5.1f}% "
            f"[{u['bottleneck_pool']}]"
        )

    print("\n=== [BG-5] Figure 7b: Max Admitted Concurrency (Per TP Group) ===")
    hdr = " ".join(f"{w:>18}" for w in res["concurrency"]["workloads"])
    print(f"  {'Configuration':<48} {hdr}")
    for k, v in res["concurrency"].items():
        if k == "workloads":
            continue
        cols = " ".join(f"{val:>18d}" for val in v)
        print(f"  {k:<48} {cols}")

    if args.update_json:
        data = json.loads(args.json_path.read_text(encoding="utf-8"))
        sec = data["bg5_hbm_pool_imbalance"]
        sec["hbm_kv_budget_per_rank_gb"] = args.hbm_budget_gb
        sec["static_pool_utilization_at_saturation_pct"] = res["utilization_pct"]
        sec["max_admitted_concurrency"] = res["concurrency"]
        args.json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {args.json_path}")


if __name__ == "__main__":
    main()
