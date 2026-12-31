#!/usr/bin/env python3
"""Generate publication-quality figures (PDF + PNG) and LaTeX tables for ScoutIndex accuracy evaluation.

Reads ``benchmark/scoutindex_accuracy/data/accuracy_eval_results.json`` and produces:
  Figures (300 DPI PDF + PNG):
    1. ``fig_exp1_layer_fidelity``    — All 21 CSA layers: Ahead (alpha=1) vs Two-Stage (alpha=2) & q_cos_sim
    2. ``fig_exp2_alpha_pareto``      — Dual-panel: Recall/RULER vs alpha AND CPU Latency vs alpha (with 0.927ms window)
    3. ``fig_exp2_stage_breakdown``   — Stage-1/PrePack/Stage-2 breakdown + Warm L2 vs Cold Cache control
    4. ``fig_exp3_layer_sensitivity`` — 20-layer single-layer LOI sensitivity ranking + Selective Gating curve
    5. ``fig_exp4_ruler_scaling``     — RULER 16K–256K Exact GPU vs ScoutIndex (alpha=2) vs Ahead-Only (alpha=1)

  LaTeX snippets (``latex_snippets/``):
    - ``table5_leval_13.tex``      (L-Eval 13 open-ended tasks)
    - ``table6_longbench_14.tex``  (LongBench 14 non-overlapping tasks)
    - ``table7_ruler_scaling.tex`` (RULER 16K–256K scaling)
    - ``pgfplots_coords.tex``      (Direct pgfplots coordinates for paper .tex files)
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

# Publication style matching USENIX ATC / OSDI aesthetics (colorblind-safe Okabe-Ito palette)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#555555"


def _add_placeholder_watermark(fig: plt.Figure, is_placeholder: bool) -> None:
    if is_placeholder:
        fig.text(
            0.5,
            0.5,
            "PLACEHOLDER PREVIEW\n(Awaiting GPU Measurements)",
            fontsize=18,
            color="#B00020",
            alpha=0.18,
            ha="center",
            va="center",
            rotation=20,
            weight="bold",
        )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[plot] Saved {out_dir / stem}.{{pdf,png}}")


def plot_exp1_layer_fidelity(db: dict[str, Any], out_dir: Path) -> None:
    sec = db.get("exp1_ahead_vs_2k") or {}
    layers = sec.get("per_layer_fidelity") or []
    if not layers:
        return
    xs = [int(r["csa_idx"]) for r in layers]
    ov1 = [100.0 * float(r["overlap_alpha1"]) for r in layers]
    ov2 = [100.0 * float(r.get("actual_overlap_alpha2", r["recall_alpha2"])) for r in layers]
    qcos = [100.0 * float(r["q_cos_sim"]) for r in layers]

    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.plot(xs, ov2, marker="o", linewidth=2.0, markersize=4.8, color=C_BLUE, label="Two-Stage Top-2k → k (α=2.0)")
    ax.plot(xs, ov1, marker="s", linewidth=1.8, markersize=4.5, color=C_ORANGE, label="Layer-Ahead Top-k Only (α=1.0)")
    ax.plot(xs, qcos, marker="^", linewidth=1.3, markersize=4.0, linestyle="--", color=C_GRAY, alpha=0.85, label="Query Cosine Similarity (×100)")

    ax.fill_between(xs, ov1, ov2, color=C_SKY, alpha=0.18, label="Exact Re-Ranking Recovery Gain")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"C{i}" for i in xs], fontsize=7.5)
    ax.set_xlabel("DeepSeek-V4-Flash Sparse CSA Layer Index (C0 = Exact GPU Anchor, C1–C20 = Offloaded)")
    ax.set_ylabel("Top-512 Overlap / Similarity (%)")
    ax.set_ylim(70, 102)
    ax.set_title("Per-Layer Index Fidelity: Layer-Ahead Top-k vs. Two-Stage Top-2k Refinement (128K)")
    ax.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92)
    _add_placeholder_watermark(fig, bool(sec.get("is_placeholder", False)))
    _save(fig, out_dir, "fig_exp1_layer_fidelity")


def plot_exp2_alpha_pareto(db: dict[str, Any], out_dir: Path) -> None:
    acc_sec = db.get("exp2_alpha_accuracy") or {}
    cpu_sec = db.get("exp2_cpu_latency") or {}
    curve = acc_sec.get("curve") or []
    cpu_recs = [
        r for r in (cpu_sec.get("records") or [])
        if int(r.get("context_length", 0)) == 131072 and int(r.get("batch_size", 0)) == 8
    ]
    if not curve and not cpu_recs:
        return

    mask_win = float((db.get("meta") or {}).get("gpu_maskable_window_ms_bs8", 0.927))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3))

    if curve:
        alphas = [float(r["alpha"]) for r in curve]
        recalls = [100.0 * float(r["shortlist_recall"]) for r in curve]
        scores = [float(r["ruler_128k_score"]) for r in curve]
        exact_ref = acc_sec.get("exact_ref_score")

        ax1.plot(alphas, recalls, marker="o", linewidth=2.0, color=C_BLUE, label="Top-512 Recall (%)")
        ax1.plot(alphas, scores, marker="s", linewidth=2.0, color=C_GREEN, label="RULER-128K Score")
        if exact_ref is not None:
            ax1.axhline(float(exact_ref), color=C_GRAY, linestyle=":", linewidth=1.4, label=f"Exact GPU ({float(exact_ref):.1f})")
        ax1.axvline(2.0, color=C_ORANGE, linestyle="--", linewidth=1.3, alpha=0.85, label="Operating Point (α=2.0)")
        ax1.set_xlabel("Candidate Expansion Factor α (Shortlist M = ⌈α·k⌉)")
        ax1.set_ylabel("Recall (%) / Benchmark Score")
        ax1.set_title("(a) Accuracy & Recall Knee vs. α")
        ax1.set_ylim(75, 102)
        ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    if cpu_recs:
        cpu_recs = sorted(cpu_recs, key=lambda r: float(r["alpha"]))
        a_cpu = [float(r["alpha"]) for r in cpu_recs]
        s1_tot = [float(r["stage1_total_ms"]) for r in cpu_recs]
        s2_tot = [float(r["stage2_total_ms"]) for r in cpu_recs]
        tot_cpu = [float(r["total_cpu_ms"]) for r in cpu_recs]

        ax2.plot(a_cpu, s1_tot, marker="o", linewidth=1.8, color=C_SKY, label="Stage 1 Async (QK^T + Top-M + PrePack)")
        ax2.plot(a_cpu, s2_tot, marker="^", linewidth=1.8, color=C_ORANGE, label="Stage 2 Sync In-L2 (Exact AMX + Top-k)")
        ax2.plot(a_cpu, tot_cpu, marker="s", linewidth=2.0, color=C_BLUE, label="Combined CPU Time (S1 + S2)")
        ax2.axhline(mask_win, color="#C00000", linestyle="--", linewidth=1.4, label=f"GPU Maskable Window ({mask_win:.2f} ms)")
        ax2.axvline(2.0, color=C_ORANGE, linestyle=":", linewidth=1.2, alpha=0.8)
        ax2.set_xlabel("Candidate Expansion Factor α")
        ax2.set_ylabel("CPU Latency per Sparse Layer (ms)")
        ax2.set_ylim(-0.03, max(mask_win * 1.12, max(tot_cpu) * 1.12))
        ax2.set_title("(b) 11-Core Xeon 8458P Latency vs. α (B=8, L=128K)")
        ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, framealpha=0.94, fontsize=7.6)

    fig.tight_layout()
    _add_placeholder_watermark(
        fig,
        bool(acc_sec.get("is_placeholder", False)) or bool(cpu_sec.get("is_placeholder", False)),
    )
    _save(fig, out_dir, "fig_exp2_alpha_pareto")


def plot_exp2_stage_breakdown(db: dict[str, Any], out_dir: Path) -> None:
    cpu_sec = db.get("exp2_cpu_latency") or {}
    recs = [
        r for r in (cpu_sec.get("records") or [])
        if int(r.get("context_length", 0)) == 131072 and int(r.get("batch_size", 0)) == 8 and float(r.get("alpha", 1.0)) > 1.0
    ]
    if not recs:
        return
    recs = sorted(recs, key=lambda r: float(r["alpha"]))
    labels = [f"α={r['alpha']:g}\n(M={r['max_cand']})" for r in recs]
    x = np.arange(len(recs))

    warm_s2 = [float(r["stage2_total_ms"]) * 1000.0 for r in recs]  # µs
    cold_s2 = [float(r["stage2_cold_total_ms"] or 0.0) * 1000.0 for r in recs]
    prepack = [float(r["stage1_prepack_ms"]) * 1000.0 for r in recs]

    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    w = 0.27
    ax.bar(x - w, prepack, width=w, color=C_SKY, label="Stage-1 L2 Pre-Pack (Async)")
    ax.bar(x, warm_s2, width=w, color=C_GREEN, label="Stage-2 Exact Refine (Warm L2, Sync)")
    if any(v > 0 for v in cold_s2):
        ax.bar(x + w, cold_s2, width=w, color=C_ORANGE, alpha=0.85, label="Stage-2 Cold-Cache Control (DRAM)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Latency (µs / Sparse Layer, B=8)")
    ax.set_title("Stage-2 In-L2 Pre-Packing Benefit: Warm L2 vs. Cold-Cache Control (11-Core Xeon 8458P)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    _add_placeholder_watermark(fig, bool(cpu_sec.get("is_placeholder", False)))
    _save(fig, out_dir, "fig_exp2_stage_breakdown")


def plot_exp3_layer_sensitivity(db: dict[str, Any], out_dir: Path) -> None:
    sec = db.get("exp3_layer_sensitivity") or {}
    layers = sec.get("per_layer_attribution") or []
    sel = sec.get("selective_gating") or []
    if not layers:
        return

    # Sort by csa_idx for left bar plot so early/mid/late U-shape is immediately visible
    by_idx = sorted(layers, key=lambda r: int(r["csa_idx"]))
    xs = np.arange(len(by_idx))
    lbls = [f"C{r['csa_idx']}" for r in by_idx]
    d_score = [float(r["delta_score"]) for r in by_idx]
    d_kl = [float(r["delta_kl_reduction"]) * 1000.0 for r in by_idx]  # ×1e-3 nats
    ranks = [int(r.get("rank", 20)) for r in by_idx]
    bar_colors = [C_ORANGE if rk <= 8 else C_SKY for rk in ranks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.bar(xs, d_score, color=bar_colors, edgecolor="#333333", linewidth=0.5, label="LOI ΔScore (Orange = Top-8 Sensitive)")
    ax1_r = ax1.twinx()
    ax1_r.plot(xs, d_kl, color=C_PURPLE, marker="o", linewidth=1.6, markersize=4.0, label="ΔKL Reduction (×10⁻³ nats)")
    ax1_r.spines["top"].set_visible(False)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(lbls, fontsize=7.2, rotation=45)
    ax1.set_xlabel("Offloaded CSA Layer (Leave-One-In Single-Layer α=2 Refinement)")
    ax1.set_ylabel("Task Score Uplift vs. Ahead-Only (ΔPts)")
    ax1_r.set_ylabel("Next-Token KL Reduction (×10⁻³)", color=C_PURPLE)
    ax1.set_title("(a) Single-Layer Sensitivity Attribution (20 CSA Layers)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.4, frameon=True, framealpha=0.92)

    if sel:
        n_ref = [int(r["num_refined"]) for r in sel]
        sc = [float(r["score"]) for r in sel]
        kl = [float(r["kl"]) * 1000.0 for r in sel]
        ax2.plot(n_ref, sc, marker="o", linewidth=2.0, color=C_BLUE, label="RULER-128K Diagnostic Score")
        exact_s = sec.get("exact_ref_score")
        if exact_s is not None:
            ax2.axhline(float(exact_s), color=C_GRAY, linestyle=":", linewidth=1.3, label=f"Exact GPU ({float(exact_s):.1f})")
        ax2_r = ax2.twinx()
        ax2_r.plot(n_ref, kl, marker="s", linestyle="--", linewidth=1.6, color=C_ORANGE, label="Next-Token KL (×10⁻³)")
        ax2_r.spines["top"].set_visible(False)
        ax2.set_xlabel("# of Offloaded CSA Layers Refined (out of 20)")
        ax2.set_ylabel("Benchmark Score", color=C_BLUE)
        ax2_r.set_ylabel("Next-Token KL (×10⁻³ nats)", color=C_ORANGE)
        ax2.set_title("(b) Selective Gating vs. Full Refinement")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    _add_placeholder_watermark(fig, bool(sec.get("is_placeholder", False)))
    _save(fig, out_dir, "fig_exp3_layer_sensitivity")


def plot_exp4_ruler_scaling(db: dict[str, Any], out_dir: Path) -> None:
    sec = db.get("exp4_formal_accuracy") or {}
    rs = sec.get("ruler_scaling") or {}
    lengths = rs.get("lengths") or []
    if not lengths:
        return
    x = np.arange(len(lengths))
    lbls = [f"{l // 1024}K" for l in lengths]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(x, rs["exact_gpu"], marker="o", linewidth=2.2, color=C_GRAY, linestyle="--", label="Exact GPU Indexer (Baseline)")
    ax.plot(x, rs["scoutindex_refine_all"], marker="s", linewidth=2.2, color=C_BLUE, label="ScoutIndex Full High-Precision (α=2, All 20 CSA)")
    if rs.get("scoutindex_ahead_only") and any(v > 0 for v in rs["scoutindex_ahead_only"]):
        ax.plot(x, rs["scoutindex_ahead_only"], marker="^", linewidth=1.9, color=C_ORANGE, label="Layer-Ahead Only (α=1, No Stage-2 Refine)")

    for i, (ex, sc) in enumerate(zip(rs["exact_gpu"], rs["scoutindex_refine_all"])):
        ax.annotate(f"{sc - ex:+.1f}", (x[i], sc), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5, color=C_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_xlabel("RULER Context Length (13 Tasks Average)")
    ax.set_ylabel("RULER Average Accuracy (%)")
    ax.set_ylim(70, 100)
    ax.set_title("DeepSeek-V4-Flash Formal RULER Accuracy Scaling (16K–256K, Single Main CUDA Graph)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    _add_placeholder_watermark(fig, bool(sec.get("is_placeholder", False)))
    _save(fig, out_dir, "fig_exp4_ruler_scaling")


def emit_latex_snippets(db: dict[str, Any], latex_dir: Path) -> None:
    latex_dir.mkdir(parents=True, exist_ok=True)
    exp4 = db.get("exp4_formal_accuracy") or {}
    tag = "% [PLACEHOLDER PREVIEW]\n" if exp4.get("is_placeholder", True) else "% [REAL GPU MEASUREMENTS]\n"

    # Table 5: L-Eval (13 open-ended tasks)
    leval = exp4.get("leval_13") or {}
    if leval:
        lines = [
            tag,
            "\\begin{table}[t]",
            "\\centering\\small",
            "\\caption{DeepSeek-V4-Flash accuracy on L-Eval (13 open-ended tasks): Exact GPU vs. ScoutIndex (all sparse layers, $\\alpha=2$, \\texttt{in\\_graph}).}",
            "\\label{tab:leval13}",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "\\textbf{Task} & \\textbf{Exact GPU} & \\textbf{ScoutIndex ($\\alpha=2$)} & \\textbf{$\\Delta$} \\\\",
            "\\midrule",
        ]
        ex_vals, sc_vals = [], []
        for task, vals in leval.items():
            ex, sc = float(vals["exact_gpu"]), float(vals["scoutindex_refine_all"])
            ex_vals.append(ex)
            sc_vals.append(sc)
            lines.append(f"{task.replace('_', '\\_')} & {ex:.2f} & {sc:.2f} & {sc - ex:+.2f} \\\\")
        ex_m = sum(ex_vals) / len(ex_vals)
        sc_m = sum(sc_vals) / len(sc_vals)
        lines += [
            "\\midrule",
            f"\\textbf{{Average (13 Tasks)}} & \\textbf{{{ex_m:.2f}}} & \\textbf{{{sc_m:.2f}}} & \\textbf{{{sc_m - ex_m:+.2f}}} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
        (latex_dir / "table5_leval_13.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 6: LongBench (14 tasks)
    lb = exp4.get("longbench_14") or {}
    if lb:
        lines = [
            tag,
            "\\begin{table}[t]",
            "\\centering\\small",
            "\\caption{DeepSeek-V4-Flash accuracy on LongBench (14 non-overlapping tasks): Exact GPU vs. ScoutIndex (all sparse layers, $\\alpha=2$, \\texttt{in\\_graph}).}",
            "\\label{tab:longbench14}",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "\\textbf{Task} & \\textbf{Exact GPU} & \\textbf{ScoutIndex ($\\alpha=2$)} & \\textbf{$\\Delta$} \\\\",
            "\\midrule",
        ]
        ex_vals, sc_vals = [], []
        for task, vals in lb.items():
            ex, sc = float(vals["exact_gpu"]), float(vals["scoutindex_refine_all"])
            ex_vals.append(ex)
            sc_vals.append(sc)
            lines.append(f"{task.replace('_', '\\_')} & {ex:.2f} & {sc:.2f} & {sc - ex:+.2f} \\\\")
        ex_m = sum(ex_vals) / len(ex_vals)
        sc_m = sum(sc_vals) / len(sc_vals)
        lines += [
            "\\midrule",
            f"\\textbf{{Average (14 Tasks)}} & \\textbf{{{ex_m:.2f}}} & \\textbf{{{sc_m:.2f}}} & \\textbf{{{sc_m - ex_m:+.2f}}} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
        (latex_dir / "table6_longbench_14.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 7: RULER 16K-256K scaling
    rs = exp4.get("ruler_scaling") or {}
    if rs.get("lengths"):
        lens = rs["lengths"]
        cols = "c" * len(lens)
        hdr = " & ".join(f"\\textbf{{{l // 1024}K}}" for l in lens)
        ex_row = " & ".join(f"{v:.2f}" for v in rs["exact_gpu"])
        sc_row = " & ".join(f"{v:.2f}" for v in rs["scoutindex_refine_all"])
        ah_row = " & ".join(f"{v:.2f}" for v in rs["scoutindex_ahead_only"])
        lines = [
            tag,
            "\\begin{table}[t]",
            "\\centering\\small",
            "\\caption{DeepSeek-V4-Flash RULER 13-task average accuracy across 16K--256K context lengths.}",
            "\\label{tab:ruler_scaling}",
            f"\\begin{{tabular}}{{l{cols}}}",
            "\\toprule",
            f"\\textbf{{Configuration}} & {hdr} \\\\",
            "\\midrule",
            f"Exact GPU Indexer & {ex_row} \\\\",
            f"Layer-Ahead Only ($\\alpha=1$) & {ah_row} \\\\",
            f"\\textbf{{ScoutIndex Full ($\\alpha=2$)}} & {sc_row} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
        (latex_dir / "table7_ruler_scaling.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # pgfplots coordinates dump for seamless pasting into scoutindex_atc27_v2/*.tex
    pgf_lines = [tag, "% Auto-generated pgfplots coordinates for ScoutIndex paper figures\n"]
    acc_curve = (db.get("exp2_alpha_accuracy") or {}).get("curve") or []
    if acc_curve:
        pts_rec = " ".join(f"({r['alpha']:g},{100.0 * r['shortlist_recall']:.2f})" for r in acc_curve)
        pts_rul = " ".join(f"({r['alpha']:g},{r['ruler_128k_score']:.2f})" for r in acc_curve)
        pgf_lines.append(f"% Fig. 4a / Fig. 8a: Recall vs alpha\n% \\addplot coordinates {{{pts_rec}}};\n")
        pgf_lines.append(f"% Fig. 8a: RULER-128K vs alpha\n% \\addplot coordinates {{{pts_rul}}};\n")
    (latex_dir / "pgfplots_coords.tex").write_text("\n".join(pgf_lines), encoding="utf-8")
    print(f"[plot] Wrote LaTeX snippets -> {latex_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Plot ScoutIndex accuracy figures and export LaTeX tables."
    )
    ap.add_argument(
        "--input-json",
        type=Path,
        default=Path("benchmark/scoutindex_accuracy/data/accuracy_eval_results.json"),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark/scoutindex_accuracy/figures"),
    )
    ap.add_argument(
        "--latex-dir",
        type=Path,
        default=Path("benchmark/scoutindex_accuracy/latex_snippets"),
    )
    args = ap.parse_args()

    db = json.loads(args.input_json.read_text(encoding="utf-8"))
    plot_exp1_layer_fidelity(db, args.output_dir)
    plot_exp2_alpha_pareto(db, args.output_dir)
    plot_exp2_stage_breakdown(db, args.output_dir)
    plot_exp3_layer_sensitivity(db, args.output_dir)
    plot_exp4_ruler_scaling(db, args.output_dir)
    emit_latex_snippets(db, args.latex_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
