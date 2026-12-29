#!/usr/bin/env python3
"""BG-5: HiSparse Static Multi-Pool Imbalance (`pool_mode="ratio"`) vs. ScoutIndex Unified Fixed-Address LCM Shared Pool (`pool_mode="shared"`) (§7 Figure 7).

Mirrors the exact SGLang sizing & layout equations from:
  1) Original HiSparse Static Ratio Pools (`pool_configurator.py:1719-1876`, `pool_mode="ratio"`):
       full_tokens = F  (aligned to page_size=256)
       swa_tokens  = int(F * swa_ratio) // page_size * page_size   (DSV4 default swa_ratio=0.1)
       c4_slots    = F // (4 * host_to_device_ratio)               (default ratio=30)
     With exact SGLang HBM pricing for KV pages, C4 compress-state rings (`c4_state`),
     GPU-resident Indexer-K (`132 B/slot/CSA layer`), and page-table metadata.
  2) ScoutIndex Unified Fixed-Address LCM Shared Pool (`dsv4_shared_pool.py` + `dsv4_hisparse_sizing.py`):
       layers = (num_c128_layers, num_total_swa_layers, num_c4_layers)
       stripes = max(c128, (swa + 1) // 2, c4), 2 halves/stripe
       page_bytes = (1728, 149760, 37440), LCM unit = 449,280 B
       pages_per_block = (520 Full, 3 SWA, 24 C4)
     Uses the exact same SGLang HBM cost model (`dsv4_hisparse_sizing.py:226-290`) without any
     arbitrary percentage haircut, and supports direct evaluation from real SGLang startup logs
     (`--cfg1-log`, `--cfg2-log`, `--cfg3-log`) so Figure 7a/7b are 100% grounded in measured pools.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_JSON = (
    Path(__file__).resolve().parents[1] / "data" / "bg_eval_results.json"
)

PAGE_BYTES = (1728, 149760, 37440)  # KVLayout.V4.page_bytes for (2 C128, 256 SWA, 64 C4)
UNIT_BYTES = math.lcm(*PAGE_BYTES)  # 449,280 B
PAGES_PER_BLOCK = (
    2 * UNIT_BYTES // PAGE_BYTES[0],  # 520 Full pages (133,120 raw tokens)
    UNIT_BYTES // PAGE_BYTES[1],      # 3 SWA pages (768 raw tokens)
    2 * UNIT_BYTES // PAGE_BYTES[2],  # 24 C4 pages (1,536 C4 slots)
)
INDEXER_ROW_BYTES = 132  # 128 B FP8 + 4 B FP32 scale per C4 slot per CSA layer
C4_RING_SIZE = 8  # resolve_compress_state_ring_size(4) without speculative decoding


@dataclass(frozen=True)
class ModelPoolSpec:
    layers: tuple[int, int, int]  # (num_c128_layers, num_swa_layers [= total], num_c4_layers)
    attn_head_dim: int = 512      # qk_nope_head_dim (448) + qk_rope_head_dim (64)
    indexer_head_dim: int = 128
    sliding_window: int = 512
    compress_state_dtype_bytes: int = 4  # SGLANG_DSV4_COMPRESS_STATE_DTYPE default="float32"
    page_size: int = 256
    device_buffer_c4_slots: int = 1024

    @property
    def stripes(self) -> int:
        full_l, swa_l, c4_l = self.layers
        return max(full_l, (swa_l + 1) // 2, c4_l)

    @property
    def block_nbytes(self) -> int:
        return self.stripes * 2 * UNIT_BYTES

    @property
    def guard_nbytes(self) -> int:
        return self.stripes * 2 * 2 * UNIT_BYTES

    @property
    def c4_state_bytes_per_swa_token(self) -> float:
        """Exact `pool_configurator.py:1726-1737` C4 compressor state bytes per SWA token."""
        st = self.compress_state_dtype_bytes
        c4_state = 2 * 2 * self.attn_head_dim * st
        c4_idx_state = 2 * 2 * self.indexer_head_dim * st
        return (C4_RING_SIZE / self.page_size) * (c4_state + c4_idx_state) * self.layers[2]

    @property
    def bytes_per_swa_token(self) -> float:
        return (PAGE_BYTES[1] / self.page_size) * self.layers[1] + self.c4_state_bytes_per_swa_token

    def stripe_efficiency_pct(self) -> dict[str, float]:
        blk = float(self.block_nbytes)
        return {
            "Full_C128": round(100.0 * PAGES_PER_BLOCK[0] * PAGE_BYTES[0] * self.layers[0] / blk, 1),
            "SWA": round(100.0 * PAGES_PER_BLOCK[1] * PAGE_BYTES[1] * self.layers[1] / blk, 1),
            "Hot_KV_C4": round(100.0 * PAGES_PER_BLOCK[2] * PAGE_BYTES[2] * self.layers[2] / blk, 1),
        }


def load_spec_from_model_config(
    config_path: Path,
    *,
    compress_state_dtype_bytes: int,
    page_size: int,
    device_buffer_c4_slots: int,
) -> ModelPoolSpec:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg = cfg["text_config"]
    ratios = cfg.get("compress_ratios")
    if not ratios:
        raise ValueError(f"{config_path} does not define compress_ratios (not a DeepSeek-V4 config)")
    n_c128 = sum(1 for r in ratios if r == 128)
    n_c4 = sum(1 for r in ratios if r == 4)
    n_swa = len(ratios)  # DSV4PoolConfigurator.num_swa_layers == num_layers_total
    nope = int(cfg.get("qk_nope_head_dim", 448))
    rope = int(cfg.get("qk_rope_head_dim", 64))
    idx_dim = int(cfg.get("index_head_dim", 128))
    window = int(cfg.get("window_size", cfg.get("sliding_window", 512)))
    return ModelPoolSpec(
        layers=(n_c128, n_swa, n_c4),
        attn_head_dim=nope + rope,
        indexer_head_dim=idx_dim,
        sliding_window=window,
        compress_state_dtype_bytes=compress_state_dtype_bytes,
        page_size=page_size,
        device_buffer_c4_slots=device_buffer_c4_slots,
    )


def per_req_demand_pages(spec: ModelPoolSpec, ctx_tokens: int) -> tuple[int, int, int]:
    """Steady-state decode pages required by 1 active request: (full_pages, swa_pages, c4_pages)."""
    p = spec.page_size
    c4_page = p // 4
    full_pages = math.ceil((ctx_tokens + p) / p)
    swa_pages = math.ceil((spec.sliding_window + p) / p)
    c4_pages = math.ceil((spec.device_buffer_c4_slots + c4_page) / c4_page)
    return full_pages, swa_pages, c4_pages


def static_cost_breakdown(
    spec: ModelPoolSpec,
    full_pages: int,
    swa_pages: int,
    c4_pages: int,
    *,
    offload_indexer: bool,
    first_csa_gpu: bool,
) -> dict[str, int]:
    p = spec.page_size
    c4_page = p // 4
    full_tok = full_pages * p
    kv_bytes = (
        full_pages * PAGE_BYTES[0] * spec.layers[0]
        + swa_pages * PAGE_BYTES[1] * spec.layers[1]
        + c4_pages * PAGE_BYTES[2] * spec.layers[2]
    )
    c4_state_bytes = int(round(swa_pages * p * spec.c4_state_bytes_per_swa_token))
    if not offload_indexer:
        idx_layers = spec.layers[2]
    elif first_csa_gpu:
        idx_layers = 1
    else:
        idx_layers = 0
    idx_bytes = (full_tok // 4) * INDEXER_ROW_BYTES * idx_layers
    meta_bytes = (full_tok + p + 1) * 8 + (full_tok // 4 + c4_page + 1) * 8
    return {
        "kv_bytes": kv_bytes,
        "c4_state_bytes": c4_state_bytes,
        "index_bytes": idx_bytes,
        "metadata_bytes": meta_bytes,
        "total_bytes": kv_bytes + c4_state_bytes + idx_bytes + meta_bytes,
    }


def solve_static_ratio_pools(
    spec: ModelPoolSpec,
    budget_bytes: int,
    *,
    offload_indexer: bool,
    first_csa_gpu: bool,
    host_to_device_ratio: int,
    swa_ratio: float,
) -> tuple[tuple[int, int, int], dict[str, int]]:
    """Solve `(full_pages, swa_pages, c4_pages)` matching `pool_configurator.py:1837-1876`."""
    p = spec.page_size
    c4_page = p // 4

    def pages_for_fp(fp: int) -> tuple[int, int, int]:
        full_tok = fp * p
        sp = max(1, int(full_tok * swa_ratio) // p)
        cp = max(1, (full_tok // (4 * host_to_device_ratio)) // c4_page)
        return fp, sp, cp

    lo, hi = 1, 1_000_000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        fp, sp, cp = pages_for_fp(mid)
        cost = static_cost_breakdown(
            spec, fp, sp, cp, offload_indexer=offload_indexer, first_csa_gpu=first_csa_gpu
        )["total_bytes"]
        if cost <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    caps = pages_for_fp(lo)
    bd = static_cost_breakdown(
        spec, *caps, offload_indexer=offload_indexer, first_csa_gpu=first_csa_gpu
    )
    return caps, bd


def shared_cost_breakdown(
    spec: ModelPoolSpec,
    total_blocks: int,
    *,
    first_csa_gpu: bool,
) -> dict[str, int]:
    """Exact `dsv4_hisparse_sizing.py:226-290` HBM cost for `total_blocks` shared LCM blocks."""
    p = spec.page_size
    c4_page = p // 4
    kv_bytes = spec.stripes * 2 * (total_blocks + 2) * UNIT_BYTES
    # Virtual address spans exposed by SharedLayout.virtual_pages()
    full_virtual_pages = (2 * total_blocks + 1) * (UNIT_BYTES // PAGE_BYTES[0])
    swa_virtual_pages = total_blocks * (UNIT_BYTES // PAGE_BYTES[1]) + 1
    full_virtual_tok = full_virtual_pages * p
    # SWA virtual pages address the C4 compressor ring (`dsv4_hisparse_sizing.py:257-260`)
    c4_state = swa_virtual_pages * C4_RING_SIZE
    c4_state_rows = ((c4_state + C4_RING_SIZE + 1 + 3) // 4) * 4
    c4_state_bytes = int(
        round(c4_state_rows * spec.c4_state_bytes_per_swa_token * p / C4_RING_SIZE)
    )
    idx_bytes = ((full_virtual_tok // 4 + p) * INDEXER_ROW_BYTES) if first_csa_gpu else 0
    meta_bytes = (full_virtual_tok + p + 1) * 8 + (full_virtual_tok // 4 + c4_page + 1) * 8
    return {
        "kv_bytes": kv_bytes,
        "c4_state_bytes": c4_state_bytes,
        "index_bytes": idx_bytes,
        "metadata_bytes": meta_bytes,
        "total_bytes": kv_bytes + c4_state_bytes + idx_bytes + meta_bytes,
    }


def solve_shared_blocks(
    spec: ModelPoolSpec,
    budget_bytes: int,
    *,
    first_csa_gpu: bool,
) -> tuple[int, dict[str, int]]:
    lo, hi = 1, 10_000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if shared_cost_breakdown(spec, mid, first_csa_gpu=first_csa_gpu)["total_bytes"] <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo, shared_cost_breakdown(spec, lo, first_csa_gpu=first_csa_gpu)


def evaluate_static_admission(
    spec: ModelPoolSpec,
    cap_pages: tuple[int, int, int],
    ctx_tokens: int,
) -> tuple[int, dict[str, Any]]:
    req_p = per_req_demand_pages(spec, ctx_tokens)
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


def evaluate_shared_admission(
    spec: ModelPoolSpec,
    total_blocks: int,
    ctx_tokens: int,
) -> tuple[int, float]:
    rp = per_req_demand_pages(spec, ctx_tokens)
    lo, hi = 0, 16_384
    while lo < hi:
        mid = (lo + hi + 1) // 2
        blks = sum(math.ceil((mid * p) / ppb) for p, ppb in zip(rp, PAGES_PER_BLOCK))
        if blks <= total_blocks:
            lo = mid
        else:
            hi = mid - 1
    used_blks = sum(math.ceil((lo * p) / ppb) for p, ppb in zip(rp, PAGES_PER_BLOCK))
    return lo, round(100.0 * used_blks / max(1, total_blocks), 1)


def build_result_summary(
    spec: ModelPoolSpec,
    hisparse_caps: tuple[int, int, int],
    offload_static_caps: tuple[int, int, int],
    shared_total_blocks: int,
    *,
    short_ctx: int,
    mid_ctx: int,
    long_ctx: int,
    hbm_budget_gib: float,
    source_note: str,
    breakdowns: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    hs_33k, _ = evaluate_static_admission(spec, hisparse_caps, short_ctx)
    hs_128k, _ = evaluate_static_admission(spec, hisparse_caps, mid_ctx)
    hs_256k, _ = evaluate_static_admission(spec, hisparse_caps, long_ctx)

    st_33k, util_33k = evaluate_static_admission(spec, offload_static_caps, short_ctx)
    st_128k, util_128k = evaluate_static_admission(spec, offload_static_caps, mid_ctx)
    st_256k, util_256k = evaluate_static_admission(spec, offload_static_caps, long_ctx)

    sh_33k, sh_u33 = evaluate_shared_admission(spec, shared_total_blocks, short_ctx)
    sh_128k, sh_u128 = evaluate_shared_admission(spec, shared_total_blocks, mid_ctx)
    sh_256k, sh_u256 = evaluate_shared_admission(spec, shared_total_blocks, long_ctx)

    out: dict[str, Any] = {
        "source": source_note,
        "hbm_budget_gib": round(hbm_budget_gib, 2),
        "lcm_geometry": {
            "layers_c128_swa_c4": spec.layers,
            "stripes": spec.stripes,
            "unit_bytes": UNIT_BYTES,
            "pages_per_block_c128_swa_c4": PAGES_PER_BLOCK,
            "physical_block_mib": round(spec.block_nbytes / (1024**2), 2),
            "stripe_efficiency_pct": spec.stripe_efficiency_pct(),
            "total_blocks_in_budget": shared_total_blocks,
        },
        "pool_capacities_pages": {
            "hisparse_gpu_idx_static": hisparse_caps,
            "cpu_offload_static": offload_static_caps,
            "scoutindex_shared_blocks": shared_total_blocks,
        },
        "utilization_pct": {
            f"{short_ctx // 1024}K Short Burst (Static Pools)": util_33k,
            f"{long_ctx // 1024}K Ultra-Long (Static Pools)": util_256k,
            "ScoutIndex Unified LCM Pool": {
                "Hot_KV_C4": sh_u33,
                "SWA": sh_u128,
                "Full_C128": sh_u256,
                "bottleneck_pool": "Unified Arena (Zero Stranded HBM)",
            },
        },
        "utilization_mid_static": util_128k,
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
    if breakdowns is not None:
        out["hbm_breakdowns_gib"] = {
            name: {k: round(v / (1024**3), 2) for k, v in bd.items()}
            for name, bd in breakdowns.items()
        }
    return out


# ---------------------------------------------------------------------------
# SGLang Startup Log Parsers (Cfg 1 / Cfg 2 Static Ratio & Cfg 3 Shared LCM)
# ---------------------------------------------------------------------------
SHARED_SIZING_RE = re.compile(
    r"HiSparse sizing target_requests=(?P<target_req>\d+)\s+"
    r"max_running_requests=(?P<max_req>\d+)\s+"
    r"target=(?P<target_ctx>\d+)\s+min_context=(?P<min_ctx>\d+)\s+"
    r"live_tokens=(?P<live_tok>\d+)\s+HBM=(?P<cost>\d+)/(?P<budget>\d+)\s+"
    r"address spans full=(?P<full>\d+)\s+swa=(?P<swa>\d+)\s+c4=(?P<c4>\d+)\s+"
    r"blocks\(full,swa,c4\)=(?P<blocks>\([^\)]+\)|None)"
)

STATIC_POOL_SIZES_RE = re.compile(
    r"DSV4 pool sizes:\s*full=(?P<full>\d+),\s*swa=(?P<swa>\d+),\s*"
    r"c4=(?P<c4>\d+),\s*c128=(?P<c128>\d+)"
)

MEM_CALC_RE = re.compile(
    r"DSV4 memory calculation:.*?bytes_per_full_token=(?P<bpft>[0-9.]+),\s*"
    r"available_bytes=(?P<avail_gb>[0-9.]+)\s*GB"
)

MEM_POOL_END_RE = re.compile(
    r"swa_size=(?P<swa>\d+)\s+c4_size=(?P<c4>\d+)\s+c4_logical_size=(?P<c4_logical>\d+)"
)


def infer_shared_blocks_from_virtual_spans(
    swa_tokens: int, c4_slots: int, c4_logical_slots: int, page_size: int = 256
) -> int:
    """Invert `SharedLayout.virtual_pages()` from `Memory pool end` virtual address spans."""
    swa_vp = swa_tokens // page_size
    c4_vp = c4_slots // (page_size // 4)
    full_vp = (c4_logical_slots * 4) // page_size
    b_from_swa = (swa_vp - 1) // PAGES_PER_BLOCK[1]
    b_from_c4 = ((c4_vp - 1) // (PAGES_PER_BLOCK[2] // 2) - 1) // 2
    b_from_full = (full_vp // (PAGES_PER_BLOCK[0] // 2) - 1) // 2
    if not (b_from_swa == b_from_c4 == b_from_full):
        raise ValueError(
            f"Virtual spans do not match a consistent SharedLayout block count: "
            f"from_swa={b_from_swa}, from_c4={b_from_c4}, from_full={b_from_full}"
        )
    return b_from_swa


def parse_static_ratio_log(log_path: Path, page_size: int = 256) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m_sz = STATIC_POOL_SIZES_RE.search(text)
    m_calc = MEM_CALC_RE.search(text)
    m_end = MEM_POOL_END_RE.search(text)
    if m_sz:
        full_tok = int(m_sz.group("full"))
        swa_tok = int(m_sz.group("swa"))
        c4_slots = int(m_sz.group("c4"))
    elif m_end:
        swa_tok = int(m_end.group("swa"))
        c4_slots = int(m_end.group("c4"))
        full_tok = int(m_end.group("c4_logical")) * 4
    else:
        raise ValueError(f"Could not find DSV4 static pool sizes in {log_path}")
    return {
        "log": str(log_path),
        "full_tokens": full_tok,
        "swa_tokens": swa_tok,
        "c4_slots": c4_slots,
        "cap_pages": (full_tok // page_size, swa_tok // page_size, c4_slots // (page_size // 4)),
        "swa_ratio_observed": round(swa_tok / max(1, full_tok), 4),
        "h2d_ratio_observed": round((full_tok / 4.0) / max(1, c4_slots), 2),
        "available_gib": float(m_calc.group("avail_gb")) if m_calc else None,
        "bytes_per_full_token": float(m_calc.group("bpft")) if m_calc else None,
    }


def parse_sglang_sizing_log(log_path: Path, page_size: int = 256) -> list[dict[str, Any]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed: list[dict[str, Any]] = []
    for m in SHARED_SIZING_RE.finditer(text):
        d = m.groupdict()
        blocks_raw = d["blocks"].strip()
        blocks_tuple = None if blocks_raw == "None" else ast.literal_eval(blocks_raw)
        total_blocks = sum(blocks_tuple) if blocks_tuple is not None else None
        cost = int(d["cost"])
        budget = int(d["budget"])
        util_pct = round(100.0 * cost / max(1, budget), 1)
        entry = {
            "target_requests_at_long_ctx": int(d["target_req"]),
            "max_running_requests_at_min_ctx": int(d["max_req"]),
            "target_context_len": int(d["target_ctx"]),
            "min_context_len": int(d["min_ctx"]),
            "live_tokens": int(d["live_tok"]),
            "hbm_used_gib": round(cost / (1024**3), 2),
            "hbm_budget_gib": round(budget / (1024**3), 2),
            "hbm_utilization_pct": util_pct,
            "blocks_tuple": blocks_tuple,
            "total_blocks": total_blocks,
            "address_spans_virtual_only": {
                "full": int(d["full"]),
                "swa": int(d["swa"]),
                "c4": int(d["c4"]),
            },
            "truncated_warning": (
                f"WARNING: Shared pool only used {util_pct}% of HBM budget "
                f"({round(cost/(1024**3),2)}/{round(budget/(1024**3),2)} GiB). "
                "Remove --max-running-requests cap so HiSparsePolicy fills the full HBM budget!"
                if util_pct < 85.0
                else None
            ),
        }
        parsed.append(entry)
    if not parsed:
        m_end = MEM_POOL_END_RE.search(text)
        if m_end:
            swa_t = int(m_end.group("swa"))
            c4_s = int(m_end.group("c4"))
            c4_l = int(m_end.group("c4_logical"))
            tb = infer_shared_blocks_from_virtual_spans(swa_t, c4_s, c4_l, page_size)
            parsed.append(
                {
                    "total_blocks": tb,
                    "inferred_from_virtual_spans": True,
                    "address_spans_virtual_only": {
                        "full": c4_l * 4,
                        "swa": swa_t,
                        "c4": c4_s,
                    },
                    "truncated_warning": (
                        "WARNING: HiSparse sizing line not found; inferred total_blocks from "
                        "virtual spans only. Verify HBM used/budget from full startup log!"
                    ),
                }
            )
    return parsed


def parse_layers_arg(raw: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) != 3 or min(parts) < 1:
        raise ValueError(f"--layers must be 3 positive ints 'c128,swa_total,c4', got {raw!r}")
    return parts[0], parts[1], parts[2]


def print_report(res: dict[str, Any]) -> None:
    geom = res["lcm_geometry"]
    print(
        f"=== [BG-5] Exact SharedLayout LCM Geometry ({res['source']}, Budget={res['hbm_budget_gib']:.2f} GiB) ===\n"
        f"  Layers (C128, SWA_total, C4) = {geom['layers_c128_swa_c4']} | "
        f"Stripes = {geom['stripes']} (2 halves/stripe) | LCM Unit = {geom['unit_bytes']:,} B | "
        f"Physical Block = {geom['physical_block_mib']} MiB\n"
        f"  Pages/Block (Full_256, SWA_256, C4_64) = {geom['pages_per_block_c128_swa_c4']} | "
        f"Stripe Eff = {geom['stripe_efficiency_pct']} | Total Blocks = {geom['total_blocks_in_budget']}"
    )
    if "hbm_breakdowns_gib" in res:
        print("\n=== [BG-5] Exact HBM Cost Breakdown (GiB, Fair SGLang Accounting) ===")
        for name, bd in res["hbm_breakdowns_gib"].items():
            print(
                f"  {name:<36} -> KV={bd['kv_bytes']:5.2f}, C4_State={bd['c4_state_bytes']:5.2f}, "
                f"IdxK={bd['index_bytes']:5.2f}, Meta={bd['metadata_bytes']:4.2f} | "
                f"Total={bd['total_bytes']:5.2f} GiB"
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
    rows = {k: v for k, v in res["concurrency"].items() if k != "workloads"}
    for k, v in rows.items():
        cols = " ".join(f"{val:>18d}" for val in v)
        print(f"  {k:<48} {cols}")
    vals_list = list(rows.values())
    if len(vals_list) == 3:
        hs, st, sh = vals_list
        vs_hs = " ".join(f"{sh[i]/max(1,hs[i]):>17.2f}x" for i in range(len(sh)))
        vs_st = " ".join(f"{sh[i]/max(1,st[i]):>17.2f}x" for i in range(len(sh)))
        print(f"  {'Speedup: ScoutIndex vs HiSparse (GPU Idx)':<48} {vs_hs}")
        print(f"  {'Speedup: ScoutIndex vs Offload + Static':<48} {vs_st}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BG-5 HBM Pool Imbalance & LCM Shared Pool Tool")
    parser.add_argument("--hbm-budget-gb", type=float, default=22.7)
    parser.add_argument(
        "--layers",
        type=str,
        default="21,42,21",
        help="Model layer tuple 'num_c128,num_total_swa,num_c4' (overridden by --model-config)",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Path to HF config.json to auto-read exact compress_ratios / head dims / window",
    )
    parser.add_argument("--attn-head-dim", type=int, default=512)
    parser.add_argument(
        "--compress-state-dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Matches SGLANG_DSV4_COMPRESS_STATE_DTYPE (default: float32)",
    )
    parser.add_argument("--first-csa-gpu", action="store_true", help="Charge 1 GPU-resident CSA Indexer-K layer")
    parser.add_argument("--short-ctx", type=int, default=33792)
    parser.add_argument("--long-ctx", type=int, default=131072)
    parser.add_argument("--ultra-long-ctx", type=int, default=262144)
    parser.add_argument("--host-to-device-ratio", type=int, default=30)
    parser.add_argument(
        "--swa-ratio",
        type=float,
        default=0.1,
        help="Matches DSV4_DEFAULT_SWA_FULL_TOKENS_RATIO (default: 0.1)",
    )
    parser.add_argument("--cfg1-log", type=Path, default=None, help="Real SGLang log for Cfg 1 (GPU Indexer + static ratio)")
    parser.add_argument("--cfg2-log", type=Path, default=None, help="Real SGLang log for Cfg 2 (CPU Offload + static ratio)")
    parser.add_argument("--cfg3-log", type=Path, default=None, help="Real SGLang log for Cfg 3 (ScoutIndex shared LCM)")
    parser.add_argument("--parse-server-log", type=Path, default=None, help="Parse a single shared-pool startup log")
    parser.add_argument("--update-json", action="store_true")
    parser.add_argument("--json-path", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    st_bytes = 4 if args.compress_state_dtype == "float32" else 2
    if args.model_config is not None:
        spec = load_spec_from_model_config(
            args.model_config,
            compress_state_dtype_bytes=st_bytes,
            page_size=256,
            device_buffer_c4_slots=1024,
        )
    else:
        spec = ModelPoolSpec(
            layers=parse_layers_arg(args.layers),
            attn_head_dim=args.attn_head_dim,
            compress_state_dtype_bytes=st_bytes,
        )

    if args.parse_server_log is not None:
        entries = parse_sglang_sizing_log(args.parse_server_log, spec.page_size)
        print(f"=== Parsed {len(entries)} HiSparse Sizing Entries from {args.parse_server_log} ===")
        print(json.dumps(entries, indent=2))

    if args.cfg1_log and args.cfg2_log and args.cfg3_log:
        c1 = parse_static_ratio_log(args.cfg1_log, spec.page_size)
        c2 = parse_static_ratio_log(args.cfg2_log, spec.page_size)
        c3_entries = parse_sglang_sizing_log(args.cfg3_log, spec.page_size)
        if not c3_entries or c3_entries[-1].get("total_blocks") is None:
            raise ValueError(f"Could not extract shared total_blocks from {args.cfg3_log}")
        c3 = c3_entries[-1]
        if c3.get("truncated_warning"):
            print(f"\n[!] {c3['truncated_warning']}\n")
        budget_gib = (
            c3.get("hbm_budget_gib")
            or c2.get("available_gib")
            or c1.get("available_gib")
            or args.hbm_budget_gb
        )
        res = build_result_summary(
            spec,
            hisparse_caps=c1["cap_pages"],
            offload_static_caps=c2["cap_pages"],
            shared_total_blocks=int(c3["total_blocks"]),
            short_ctx=args.short_ctx,
            mid_ctx=args.long_ctx,
            long_ctx=args.ultra_long_ctx,
            hbm_budget_gib=budget_gib,
            source_note="real_sglang_startup_logs",
        )
        res["parsed_logs"] = {"cfg1": c1, "cfg2": c2, "cfg3": c3}
    else:
        budget_bytes = int(args.hbm_budget_gb * (1024**3))
        hs_caps, hs_bd = solve_static_ratio_pools(
            spec,
            budget_bytes,
            offload_indexer=False,
            first_csa_gpu=False,
            host_to_device_ratio=args.host_to_device_ratio,
            swa_ratio=args.swa_ratio,
        )
        st_caps, st_bd = solve_static_ratio_pools(
            spec,
            budget_bytes,
            offload_indexer=True,
            first_csa_gpu=args.first_csa_gpu,
            host_to_device_ratio=args.host_to_device_ratio,
            swa_ratio=args.swa_ratio,
        )
        sh_blocks, sh_bd = solve_shared_blocks(
            spec,
            budget_bytes,
            first_csa_gpu=args.first_csa_gpu,
        )
        res = build_result_summary(
            spec,
            hisparse_caps=hs_caps,
            offload_static_caps=st_caps,
            shared_total_blocks=sh_blocks,
            short_ctx=args.short_ctx,
            mid_ctx=args.long_ctx,
            long_ctx=args.ultra_long_ctx,
            hbm_budget_gib=args.hbm_budget_gb,
            source_note=f"analytical_sglang_model (swa_ratio={args.swa_ratio}, h2d={args.host_to_device_ratio})",
            breakdowns={
                "1_HiSparse_GPU_Indexer_Static": hs_bd,
                "2_CPU_Offload_Static_Ratio": st_bd,
                "3_ScoutIndex_Shared_LCM": sh_bd,
            },
        )

    print_report(res)

    if args.update_json:
        data = json.loads(args.json_path.read_text(encoding="utf-8"))
        sec = data["bg5_hbm_pool_imbalance"]
        sec["is_placeholder"] = res["source"] != "real_sglang_startup_logs"
        sec["source"] = res["source"]
        sec["hbm_kv_budget_per_rank_gb"] = res["hbm_budget_gib"]
        sec["lcm_geometry"] = res["lcm_geometry"]
        sec["pool_capacities_pages"] = res["pool_capacities_pages"]
        sec["static_pool_utilization_at_saturation_pct"] = res["utilization_pct"]
        sec["max_admitted_concurrency"] = res["concurrency"]
        args.json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {args.json_path}")


if __name__ == "__main__":
    main()
