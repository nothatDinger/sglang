#!/usr/bin/env python3
"""Generate publication-ready ATC'27 figures (.pdf/.png) and LaTeX snippets (.tex) for ScoutIndex.

Reads:
  benchmark/scoutindex_bg_eval/data/bg_eval_results.json

Outputs:
  1) Vector PDF + 300-DPI PNG figures under `benchmark/scoutindex_bg_eval/figures/`:
     - fig_bg0_hbm_footprint_scaling.{pdf,png}
     - fig2_pcie_streaming_bw.{pdf,png}        (Paper §2.3 Figure 2)
     - fig_bg2_cudagraph_modes.{pdf,png}       (Paper §3.2 CUDA Graph modes)
     - fig3_naive_cpu_latency.{pdf,png}        (Paper §3.3 Figure 3 & §6)
     - fig_bg4_pred_fidelity.{pdf,png}         (Paper §5.1 Prediction fidelity)
     - fig7_hbm_pool_imbalance.{pdf,png}       (Paper §7 Figure 7a & 7b)
  2) Ready-to-paste LaTeX booktabs tables & pgfplots coordinate snippets under
     `benchmark/scoutindex_bg_eval/latex_snippets/`:
     - tab1_hbm_footprint.tex
     - fig2_pgfplots_coords.tex
     - tab_bg2_cudagraph.tex
     - fig3_pgfplots_coords.tex
     - tab3_cpu_window_gap.tex
     - tab2_pred_fidelity.tex
     - fig7_pgfplots_coords.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = BASE_DIR / "data" / "bg_eval_results.json"
DEFAULT_FIG_DIR = BASE_DIR / "figures"
DEFAULT_TEX_DIR = BASE_DIR / "latex_snippets"

# Publication color palette (colorblind-safe academic palette matching ATC/OSDI papers)
PALETTE = {
    "navy": "#1D4E89",
    "blue": "#3A7CA5",
    "sky": "#7FB3D5",
    "orange": "#E07A35",
    "amber": "#F2B134",
    "red": "#C0392B",
    "teal": "#1B8A6B",
    "mint": "#76C7B7",
    "slate": "#5D6D7E",
    "lightgray": "#EAECEE",
    "darkgray": "#2C3E50",
}


def setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def maybe_stamp_placeholder(fig: plt.Figure, is_placeholder: bool) -> None:
    if is_placeholder:
        fig.text(
            0.99,
            1.045,
            "[PLACEHOLDER DATA]",
            ha="right",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#B03A2E",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#FDEDEC",
                edgecolor="#E6B0AA",
                linewidth=0.6,
            ),
        )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure BG-0: Per-Request HBM Footprint Scaling (33K -> 512K)
# ---------------------------------------------------------------------------
def plot_bg0_footprint_scaling(data: dict[str, Any], fig_dir: Path, is_ph: bool) -> None:
    sec = data["bg0_hbm_footprint"]["context_scaling_dsv4_mib"]
    ctx = np.array(sec["context_k"])
    idx_m = np.array(sec["indexer_k_mib"])
    hot_m = np.array(sec["hot_kv_mib"])
    aux_m = np.array(sec["swa_c128_mib"])

    fig, ax = plt.subplots(figsize=(3.85, 2.35))
    x = np.arange(len(ctx))
    width = 0.34

    b1 = ax.bar(
        x - width / 2,
        idx_m,
        width,
        label="Full-History Indexer-K",
        color=PALETTE["red"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        hot_m,
        width,
        label="Hot Sparse KV Buffer",
        color=PALETTE["navy"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        aux_m,
        width,
        bottom=hot_m,
        label="SWA + C128 KV",
        color=PALETTE["sky"],
        edgecolor="black",
        linewidth=0.6,
    )

    for rect, im, hm in zip(b1, idx_m, hot_m):
        pct = 100.0 * im / max(hm, 1e-6)
        ax.text(
            rect.get_x() + rect.get_width() * 0.45,
            rect.get_height() + max(idx_m) * 0.022,
            f"{im:.0f}M\n({pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            color=PALETTE["red"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}K" for c in ctx])
    ax.set_xlabel("Context Length (Tokens)")
    ax.set_ylabel("Per-Req Per-Rank HBM (MiB)")
    ax.set_title("DeepSeek-V4-Flash Per-Request HBM Scaling")
    ax.set_ylim(0, max(idx_m) * 1.28)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="upper left", edgecolor="#CCCCCC")
    maybe_stamp_placeholder(fig, is_ph)
    save_fig(fig, fig_dir, "fig_bg0_hbm_footprint_scaling")


# ---------------------------------------------------------------------------
# Figure 2 (§2.3): Required Per-GPU PCIe Streaming Bandwidth vs. Physical Limits
# ---------------------------------------------------------------------------
def plot_fig2_pcie_streaming(data: dict[str, Any], fig_dir: Path, is_ph: bool) -> None:
    sec = data["bg1_pcie_streaming"]
    batches = sec["batch_sizes"]
    models = list(sec["models"].keys())
    x = np.arange(len(models))
    width = 0.24
    colors = [PALETTE["sky"], PALETTE["blue"], PALETTE["navy"]]

    fig, ax = plt.subplots(figsize=(3.75, 2.4))
    for i, (bs, col) in enumerate(zip(batches, colors)):
        vals = [sec["models"][m]["required_bw_gbs"][i] for m in models]
        offset = (i - (len(batches) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=f"Batch B={bs}",
            color=col,
            edgecolor="black",
            linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            lbl = f"{val/1000:.1f}k" if val >= 1000 else f"{val:.0f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.13,
                lbl,
                ha="center",
                va="bottom",
                fontsize=6.2,
            )

    gen4 = sec["pcie_gen4_peak_gbs"]
    gen5 = sec["pcie_gen5_peak_gbs"]
    gen5_8gpu = sec.get(
        "pcie_gen5_8gpu_numa_local_gbs",
        sec.get("measured_pcie_h2d", {}).get("all_8gpu_numa_local_per_gpu_gbs_256mib", gen5),
    )
    ax.axhline(gen5, color="#7D3C98", linestyle=":", linewidth=1.05, zorder=4)
    ax.axhline(gen5_8gpu, color=PALETTE["red"], linestyle="--", linewidth=1.2, zorder=4)
    ax.axhline(gen4, color=PALETTE["orange"], linestyle="-.", linewidth=1.1, zorder=4)
    pill = dict(boxstyle="round,pad=0.10", facecolor="white", alpha=0.88, edgecolor="none")
    ax.text(
        len(models) - 0.48,
        gen5 * 1.18,
        f"1-GPU Gen5 ({gen5:.1f} GB/s)",
        color="#7D3C98",
        fontsize=6.0,
        fontweight="bold",
        ha="right",
        bbox=pill,
        zorder=5,
    )
    ax.text(
        len(models) - 0.48,
        gen5_8gpu * 0.60,
        f"8-GPU NUMA-Local ({gen5_8gpu:.1f} GB/s)",
        color=PALETTE["red"],
        fontsize=6.1,
        fontweight="bold",
        ha="right",
        bbox=pill,
        zorder=5,
    )
    ax.text(
        len(models) - 0.48,
        gen4 * 0.56,
        f"PCIe 4.0 x16 ({gen4:.0f} GB/s)",
        color=PALETTE["orange"],
        fontsize=6.0,
        fontweight="bold",
        ha="right",
        bbox=pill,
        zorder=5,
    )

    ax.set_yscale("log")
    ax.set_ylim(10, 45000)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Req. Per-GPU BW (GB/s, log)")
    ax.set_title(
        f"Host Indexer-K Streaming BW (L={sec['context_len']//1024}K, TPOT={sec['target_tpot_ms']:.0f}ms)"
    )
    ax.grid(axis="y", which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="upper left", ncol=3, fontsize=6.8, columnspacing=0.8)
    sec_ph = bool(sec.get("is_placeholder", is_ph))
    maybe_stamp_placeholder(fig, sec_ph)
    save_fig(fig, fig_dir, "fig2_pcie_streaming_bw")


# ---------------------------------------------------------------------------
# Figure BG-2 (§3.2): Multi-GPU MoE CUDA Graph Modes (TPOT & Host Launch Overhead)
# ---------------------------------------------------------------------------
def plot_bg2_cudagraph_modes(data: dict[str, Any], fig_dir: Path, is_ph: bool) -> None:
    sec = data["bg2_cudagraph_modes"]
    batches = sec["batch_sizes"]
    modes = sec["modes"]
    x = np.arange(len(batches))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    style_specs = [
        ("Eager (--disable-cuda-graph)", "Eager (No Graph)", PALETTE["red"]),
        ("Breakable Graph (22 Segments, split)", "Breakable Graph (22 Segs)", PALETTE["orange"]),
        ("ScoutIndex Single Main Graph (in_graph)", "ScoutIndex Single Graph", PALETTE["teal"]),
    ]

    for idx, (key, short_lbl, col) in enumerate(style_specs):
        offset = (idx - 1) * width
        ax1.bar(
            x + offset,
            modes[key]["tpot_ms"],
            width,
            label=short_lbl,
            color=col,
            edgecolor="black",
            linewidth=0.55,
        )
        ax2.bar(
            x + offset,
            modes[key]["host_launch_overhead_ms"],
            width,
            label=short_lbl,
            color=col,
            edgecolor="black",
            linewidth=0.55,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlabel("Decode Batch Size")
    ax1.set_ylabel("Decode Step TPOT (ms)")
    ax1.set_title("(a) End-to-End Decode Step Latency")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, loc="upper left", fontsize=6.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in batches])
    ax2.set_xlabel("Decode Batch Size")
    ax2.set_ylabel("Host Dispatch / Break Tax (ms)")
    ax2.set_title("(b) Unmasked Launch & Graph-Break Tax")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6)
    maybe_stamp_placeholder(fig, is_ph)
    save_fig(fig, fig_dir, "fig_bg2_cudagraph_modes")


# ---------------------------------------------------------------------------
# Figure 3 (§3.3 & §6): Naive CPU Indexing Breakdown vs. GPU Window & ScoutIndex CPU
# ---------------------------------------------------------------------------
def plot_fig3_cpu_latency(data: dict[str, Any], fig_dir: Path, is_ph: bool) -> None:
    sec = data["bg3_cpu_indexer_latency"]
    batches = sec["batch_sizes"]
    threads = sec.get("threads_per_rank", 11)
    x = np.arange(len(batches))
    width = 0.34

    n_qkt = np.array(sec["naive_pytorch_unpack_qkt_ms"])
    n_topk = np.array(sec["naive_pytorch_topk_ms"])
    cpp_fp32 = np.array(sec["cpp_fp32_dot_nth_elem_ms"])
    s_qkt = np.array(sec["scoutindex_amx_qkt_ms"])
    s_topk = np.array(sec["scoutindex_avx512_2phase_topk_ms"])
    gpu_ref = sec.get("gpu_ref_measured_bs8_tp4", {})
    win_ref = float(gpu_ref.get("gpu_inter_sparse_window_ms", sec["gpu_inter_sparse_window_avg_ms"][0]))
    gpu1_ref = float(gpu_ref.get("gpu_single_layer_ms", sec["gpu_single_layer_ms"][0]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.65))

    # Panel (a): Paper §3.3 Figure 3 — Naive CPU Breakdown (log scale) vs. Measured GPU Budgets
    b1 = ax1.bar(
        x - width / 2,
        n_qkt,
        width=width,
        label="Naive Key Unpack + QK^T",
        color=PALETTE["blue"],
        edgecolor="black",
        linewidth=0.6,
    )
    b2 = ax1.bar(
        x + width / 2,
        n_topk,
        width=width,
        label="torch.topk",
        color=PALETTE["orange"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax1.axhline(
        win_ref,
        color=PALETTE["red"],
        linestyle="--",
        linewidth=1.3,
        label=f"GPU Maskable Win. ({win_ref:.2f} ms)",
        zorder=4,
    )
    ax1.axhline(
        gpu1_ref,
        color=PALETTE["teal"],
        linestyle="-.",
        linewidth=1.1,
        label=f"GPU 1-Layer ({gpu1_ref:.2f} ms)",
        zorder=4,
    )
    for bar, val in zip(b1, n_qkt):
        lbl = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.14,
            lbl,
            ha="center",
            va="bottom",
            fontsize=5.8,
        )
    for bar, val in zip(b2, n_topk):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.14,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.6,
        )

    ax1.set_yscale("log")
    ax1.set_ylim(0.10, 5500)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlabel(f"Per-Rank Batch B (L=128K, {threads} Cores)")
    ax1.set_ylabel("Per-Layer Latency (ms, log)")
    ax1.set_title("(a) §3.3 Direct CPU vs. GPU Budget")
    ax1.grid(axis="y", which="major")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, loc="upper left", fontsize=5.8, ncol=2, columnspacing=0.6)

    # Panel (b): Paper §6 — ScoutIndex AMX + AVX-512 Top-k vs. C++ FP32 & GPU Window
    b_cpp = ax2.bar(
        x - width / 2,
        cpp_fp32,
        width=width,
        label="C++ FP32 + nth_element",
        color=PALETTE["slate"],
        alpha=0.80,
        edgecolor="black",
        linewidth=0.6,
    )
    ax2.bar(
        x + width / 2,
        s_qkt,
        width=width,
        label="ScoutIndex: AMX QK^T + LUT",
        color=PALETTE["navy"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax2.bar(
        x + width / 2,
        s_topk,
        width=width,
        bottom=s_qkt,
        label="ScoutIndex: AVX-512 Top-k",
        color=PALETTE["mint"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax2.axhline(
        win_ref,
        color=PALETTE["red"],
        linestyle="--",
        linewidth=1.3,
        label=f"GPU Maskable Win. ({win_ref:.2f} ms)",
        zorder=4,
    )
    for xi, tot, n_tot in zip(x, s_qkt + s_topk, n_qkt + n_topk):
        ax2.text(
            xi + width / 2,
            tot * 1.18,
            f"{tot:.2f}\n({n_tot/tot:.0f}x)",
            ha="center",
            va="bottom",
            fontsize=5.4,
            fontweight="bold",
            color=PALETTE["teal"],
        )
    for bar, val in zip(b_cpp, cpp_fp32):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.15,
            f"{val:.1f}" if val >= 1 else f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.5,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 1200)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in batches])
    ax2.set_xlabel(f"Per-Rank Batch B (L=128K, {threads} Cores)")
    ax2.set_ylabel("Per-Layer Latency (ms, log)")
    ax2.set_title("(b) §6 ScoutIndex Speedup vs. Window")
    ax2.grid(axis="y", which="major")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, loc="upper left", fontsize=5.6, ncol=2, columnspacing=0.6)

    fig.tight_layout(w_pad=1.6)
    sec_ph = bool(sec.get("is_placeholder", is_ph))
    maybe_stamp_placeholder(fig, sec_ph)
    save_fig(fig, fig_dir, "fig3_naive_cpu_latency")


# ---------------------------------------------------------------------------
# Figure BG-4 (§5.1): Layer-Ahead Query Prediction Fidelity Across Hop Distances
# ---------------------------------------------------------------------------
def plot_bg4_pred_fidelity(data: dict[str, Any], fig_dir: Path, is_ph: bool) -> None:
    groups = data["bg4_prediction_fidelity"]["hop_groups"]
    short_names = [
        "DS-V4\n1-Hop",
        "DS-V4\n2-Hop\n(SWA)",
        "DS-V4\n3-Hop\n(SWA+C128)",
        "DS-V4\nAll Avg",
        "GLM-5.3\n2-Hop\nShare",
    ]
    if len(short_names) != len(groups):
        short_names = [g["group"][:16] for g in groups]

    cos_pct = [g["query_cos_sim"] * 100.0 for g in groups]
    ovl_pct = [g["topk_overlap_pct"] for g in groups]
    rec_pct = [g["attn_mass_recall_pct"] for g in groups]

    x = np.arange(len(groups))
    width = 0.25

    fig, ax = plt.subplots(figsize=(4.95, 2.45))
    ax.bar(
        x - width,
        cos_pct,
        width,
        label="Query Cosine Sim (x100)",
        color=PALETTE["sky"],
        edgecolor="black",
        linewidth=0.55,
    )
    ax.bar(
        x,
        ovl_pct,
        width,
        label="Top-k Set Overlap (%)",
        color=PALETTE["blue"],
        edgecolor="black",
        linewidth=0.55,
    )
    b3 = ax.bar(
        x + width,
        rec_pct,
        width,
        label="Post-Softmax Mass Recall (%)",
        color=PALETTE["teal"],
        edgecolor="black",
        linewidth=0.55,
    )

    for bar, val in zip(b3, rec_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color=PALETTE["teal"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.0)
    ax.set_ylim(65, 105)
    ax.set_ylabel("Fidelity Metric (%)")
    ax.set_title("Layer-Ahead Query Prediction Fidelity Across Non-Sparse Hops")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, loc="lower right", fontsize=6.8)
    maybe_stamp_placeholder(fig, is_ph)
    save_fig(fig, fig_dir, "fig_bg4_pred_fidelity")


# ---------------------------------------------------------------------------
# Figure 7 (§7): Static Multi-Pool HBM Imbalance & Admitted Concurrency
# ---------------------------------------------------------------------------
def plot_fig7_hbm_pools(data: dict[str, Any], fig_dir: Path, is_ph: bool) -> None:
    sec = data["bg5_hbm_pool_imbalance"]
    sec_ph = bool(sec.get("is_placeholder", is_ph))
    util_map = sec["static_pool_utilization_at_saturation_pct"]
    conc_map = sec["max_admitted_concurrency"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.75))

    # Panel (a): Per-Pool HBM Utilization (%) at Admission Saturation
    scenarios = list(util_map.keys())
    short_scen = ["Static Pools\n(33K Burst)", "Static Pools\n(256K Long)", "ScoutIndex\nLCM Pool"]
    if len(short_scen) != len(scenarios):
        short_scen = [s[:16] for s in scenarios]

    hot_u = [util_map[s]["Hot_KV_C4"] for s in scenarios]
    swa_u = [util_map[s]["SWA"] for s in scenarios]
    full_u = [util_map[s]["Full_C128"] for s in scenarios]

    x1 = np.arange(len(scenarios))
    w1 = 0.24
    b_hot = ax1.bar(
        x1 - w1,
        hot_u,
        w1,
        label="Hot KV (C4)",
        color=PALETTE["orange"],
        edgecolor="black",
        linewidth=0.55,
    )
    b_swa = ax1.bar(
        x1,
        swa_u,
        w1,
        label="SWA",
        color=PALETTE["blue"],
        edgecolor="black",
        linewidth=0.55,
    )
    b_full = ax1.bar(
        x1 + w1,
        full_u,
        w1,
        label="Full (C128)",
        color=PALETTE["teal"],
        edgecolor="black",
        linewidth=0.55,
    )

    for bars in (b_hot, b_swa, b_full):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=5.6,
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(short_scen, fontsize=7.4)
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Pool HBM Utilization (%)")
    ax1.set_title("(a) Per-Pool Utilization at Saturation")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, loc="upper center", ncol=3, fontsize=6.2, columnspacing=0.8)

    # Panel (b): Max Admitted Concurrency
    workloads = [w.replace(" ", "\n", 1) for w in conc_map["workloads"]]
    x2 = np.arange(len(workloads))
    w2 = 0.24
    sys_keys = [k for k in conc_map.keys() if k != "workloads"]
    short_sys_labels = ["HiSparse (GPU Idx)", "Offload + Static Pools", "ScoutIndex (LCM Pool)"]
    sys_colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"]]

    base_vals = conc_map[sys_keys[0]]
    max_val = max(max(conc_map[k]) for k in sys_keys)
    for idx, (k, lbl, col) in enumerate(zip(sys_keys, short_sys_labels, sys_colors)):
        vals = conc_map[k]
        offset = (idx - 1) * w2
        bars = ax2.bar(
            x2 + offset,
            vals,
            w2,
            label=lbl,
            color=col,
            edgecolor="black",
            linewidth=0.55,
        )
        for j, (bar, v) in enumerate(zip(bars, vals)):
            gain = f"\n({v/max(base_vals[j],1):.1f}x)" if idx == 2 else ""
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + max_val * 0.018,
                f"{v}{gain}",
                ha="center",
                va="bottom",
                fontsize=6.0,
                fontweight="bold" if idx == 2 else "normal",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(workloads, fontsize=7.2)
    ax2.set_ylim(0, max_val * 1.42)
    ax2.set_ylabel("Max Admitted Requests")
    ax2.set_title("(b) Max Admitted Decode Concurrency")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, loc="upper right", fontsize=6.2)

    fig.tight_layout(w_pad=1.6)
    maybe_stamp_placeholder(fig, sec_ph)
    save_fig(fig, fig_dir, "fig7_hbm_pool_imbalance")


# ---------------------------------------------------------------------------
# LaTeX Table & pgfplots Coordinate Snippet Generation
# ---------------------------------------------------------------------------
def write_latex_snippets(data: dict[str, Any], tex_dir: Path) -> None:
    tex_dir.mkdir(parents=True, exist_ok=True)
    tag = " [PLACEHOLDER]" if data.get("_meta", {}).get("is_placeholder", True) else ""

    # 1) Table 1 (§2.2 HBM Footprint)
    t1_rows = []
    for r in data["bg0_hbm_footprint"]["table1_per_rank"]:
        t1_rows.append(
            f"    {r['model']} & {r['sparse_layers']} & {r['indexer_k_mib']:.2f}\\,MiB "
            f"& {r['hot_kv_mib']:.2f}\\,MiB & \\textbf{{{r['ratio_pct']:.1f}\\%}} \\\\"
        )
    (tex_dir / "tab1_hbm_footprint.tex").write_text(
        "% Auto-generated by plot_bg_figures.py for §2.2 Table 1 (Per-Rank at 128K)\n"
        "\\begin{tabular}{@{}lcccc@{}}\n"
        "  \\toprule\n"
        "  \\textbf{Model (128K)} & \\textbf{Idx Layers} & \\textbf{Indexer-K} & \\textbf{Hot KV Buf.} & \\textbf{Idx / Hot} \\\\\n"
        "  \\midrule\n"
        + "\n".join(t1_rows)
        + "\n  \\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 2) Figure 2 (§2.3 pgfplots coordinates)
    bg1 = data["bg1_pcie_streaming"]
    f2_lines = ["% Auto-generated pgfplots coordinates for §2.3 Figure 2"]
    for bi, bs in enumerate(bg1["batch_sizes"]):
        coords = " ".join(
            f"({m},{bg1['models'][m]['required_bw_gbs'][bi]:.1f})"
            for m in bg1["models"]
        )
        f2_lines.append(f"% Batch B={bs}:\n\\addplot coordinates {{{coords}}};")
    (tex_dir / "fig2_pgfplots_coords.tex").write_text(
        "\n".join(f2_lines) + "\n", encoding="utf-8"
    )

    # 3) §3.2 CUDA Graph modes summary table
    bg2 = data["bg2_cudagraph_modes"]
    bs_hdr = " & ".join(f"\\textbf{{B={b}}}" for b in bg2["batch_sizes"])
    bg2_rows = []
    for m_name, m_dict in bg2["modes"].items():
        vals = " & ".join(f"{v:.1f}" for v in m_dict["tpot_ms"])
        safe_name = m_name.replace("_", "\\_")
        bg2_rows.append(f"    {safe_name} & {vals} \\\\")
    (tex_dir / "tab_bg2_cudagraph.tex").write_text(
        f"% Auto-generated for §3.2 CUDA Graph modes (TPOT in ms){tag}\n"
        f"\\begin{{tabular}}{{@{{}}l{'c' * len(bg2['batch_sizes'])}@{{}}}}\n"
        f"  \\toprule\n  \\textbf{{Execution Mode}} & {bs_hdr} \\\\\n  \\midrule\n"
        + "\n".join(bg2_rows)
        + "\n  \\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 4) Figure 3 (§3.3 pgfplots coordinates) & Table 3 (§6 CPU Window Gap)
    bg3 = data["bg3_cpu_indexer_latency"]
    bs_list = bg3["batch_sizes"]
    c_qkt = " ".join(f"({b},{v:.2f})" for b, v in zip(bs_list, bg3["naive_pytorch_unpack_qkt_ms"]))
    c_tk = " ".join(f"({b},{v:.2f})" for b, v in zip(bs_list, bg3["naive_pytorch_topk_ms"]))
    c_win = " ".join(f"({b},{v:.2f})" for b, v in zip(bs_list, bg3["gpu_inter_sparse_window_avg_ms"]))
    (tex_dir / "fig3_pgfplots_coords.tex").write_text(
        "% Auto-generated pgfplots coordinates for §3.3 Figure 3\n"
        f"% Naive Unpack + QK^T:\n\\addplot coordinates {{{c_qkt}}};\n"
        f"% Naive Top-k Selection:\n\\addplot coordinates {{{c_tk}}};\n"
        f"% GPU Inter-Sparse Maskable Window:\n\\addplot coordinates {{{c_win}}};\n",
        encoding="utf-8",
    )

    t3_rows = []
    for i, b in enumerate(bs_list):
        naive_tot = bg3["naive_pytorch_unpack_qkt_ms"][i] + bg3["naive_pytorch_topk_ms"][i]
        cpp_tot = bg3["cpp_fp32_dot_nth_elem_ms"][i]
        amx_ms = bg3["scoutindex_amx_qkt_ms"][i]
        tk_ms = bg3["scoutindex_avx512_2phase_topk_ms"][i]
        scout_tot = amx_ms + tk_ms
        spd = naive_tot / max(scout_tot, 1e-6)
        t3_rows.append(
            f"    $B = {b}$ & {naive_tot:.2f}\\,ms & {cpp_tot:.2f}\\,ms "
            f"& \\textbf{{{scout_tot:.2f}\\,ms}} ({amx_ms:.2f} + {tk_ms:.2f}) "
            f"& \\textbf{{{spd:.1f}$\\times$}} \\\\"
        )
    t3_tag = " [PLACEHOLDER]" if bg3.get("is_placeholder", data.get("_meta", {}).get("is_placeholder", True)) else ""
    (tex_dir / "tab3_cpu_window_gap.tex").write_text(
        f"% Auto-generated by plot_bg_figures.py for §6 Table 3{t3_tag}\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n"
        "  \\toprule\n"
        "  \\textbf{Per-Rank $B$} & \\textbf{Naive PyTorch} & \\textbf{C++ FP32} & \\textbf{ScoutIndex (AMX + Top-$k$)} & \\textbf{Speedup} \\\\\n"
        "  \\midrule\n"
        + "\n".join(t3_rows)
        + "\n  \\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 5) Table 2 (§5.1 Prediction Fidelity)
    t2_rows = []
    for g in data["bg4_prediction_fidelity"]["hop_groups"]:
        g_lbl = g["group"].replace("->", "$\\to$")
        t2_rows.append(
            f"    {g_lbl} & {g['query_cos_sim']:.3f} & {g['topk_overlap_pct']:.1f}\\% "
            f"& \\textbf{{{g['attn_mass_recall_pct']:.1f}\\%}} \\\\"
        )
    (tex_dir / "tab2_pred_fidelity.tex").write_text(
        f"% Auto-generated by plot_bg_figures.py for §5.1 Table 2{tag}\n"
        "\\begin{tabular}{@{}lccc@{}}\n"
        "  \\toprule\n"
        "  \\textbf{Prediction Hop Group} & \\textbf{Cos.\\ Sim.} & \\textbf{Top-$k$ Ovl.} & \\textbf{Mass Recall} \\\\\n"
        "  \\midrule\n"
        + "\n".join(t2_rows)
        + "\n  \\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )

    # 6) Figure 7 (§7 pgfplots coordinates)
    bg5 = data["bg5_hbm_pool_imbalance"]
    f7_lines = ["% Auto-generated pgfplots coordinates for §7 Figure 7a & 7b"]
    for pool_key in ("Hot_KV_C4", "SWA", "Full_C128"):
        coords = " ".join(
            f"({idx},{u[pool_key]:.1f})"
            for idx, u in enumerate(bg5["static_pool_utilization_at_saturation_pct"].values())
        )
        f7_lines.append(f"% Pool {pool_key}:\n\\addplot coordinates {{{coords}}};")
    for sys_k, vals in bg5["max_admitted_concurrency"].items():
        if sys_k == "workloads":
            continue
        coords = " ".join(
            f"({w},{v})" for w, v in zip(bg5["max_admitted_concurrency"]["workloads"], vals)
        )
        f7_lines.append(f"% {sys_k}:\n\\addplot coordinates {{{coords}}};")
    (tex_dir / "fig7_pgfplots_coords.tex").write_text(
        "\n".join(f7_lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ScoutIndex ATC'27 Background Figures")
    parser.add_argument("--json-path", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--tex-dir", type=Path, default=DEFAULT_TEX_DIR)
    args = parser.parse_args()

    setup_pub_style()
    data = json.loads(args.json_path.read_text(encoding="utf-8"))
    is_ph = bool(data.get("_meta", {}).get("is_placeholder", True))

    plot_bg0_footprint_scaling(data, args.fig_dir, is_ph)
    plot_fig2_pcie_streaming(data, args.fig_dir, is_ph)
    plot_bg2_cudagraph_modes(data, args.fig_dir, is_ph)
    plot_fig3_cpu_latency(data, args.fig_dir, is_ph)
    plot_bg4_pred_fidelity(data, args.fig_dir, is_ph)
    plot_fig7_hbm_pools(data, args.fig_dir, is_ph)
    write_latex_snippets(data, args.tex_dir)

    print(f"Generated 6 figures (PDF + PNG) in: {args.fig_dir}")
    print(f"Generated 7 LaTeX snippets in:      {args.tex_dir}")


if __name__ == "__main__":
    main()
