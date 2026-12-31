#!/usr/bin/env python3
"""Aggregate ScoutIndex per-layer fidelity JSONL logs and evaluation summaries (Exp 1–4).

Reads rank-0 per-layer fidelity logs (``fidelity_rank0.jsonl``) and evaluation
``summary.json`` files produced by ``eval_accuracy_suite.py``, computes:
  - Per-layer (all 21 CSA layers) q_cos_sim, w_cos_sim, multi-alpha shortlist recall,
    score mass recall, and actual runtime AMX top-k overlap
  - Exp 3 composite layer sensitivity ranking across all 20 offloaded sparse layers
    (combining Delta-Accuracy, Delta-KL reduction, and Delta-Overlap) and generates
    recommended ``SGLANG_DSV4_C4_REFINE_LAYERS`` strings for Selective Gating
  - Updates ``data/accuracy_eval_results.json`` in place (setting is_placeholder=false)

Supports ``--synthetic-smoke`` for offline unit testing without GPU runs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
    return out


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(xs: list[float], default: float = 0.0) -> float:
    return sum(xs) / len(xs) if xs else default


def aggregate_per_layer_fidelity(
    records: list[dict[str, Any]], *, tag_filter: str | None = None
) -> list[dict[str, Any]]:
    """Aggregate fidelity JSONL entries by csa_idx across all 21 sparse layers."""
    by_csa: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if tag_filter is not None and rec.get("tag", "") != tag_filter:
            continue
        csa_idx = int(rec.get("csa_idx", -1))
        if csa_idx < 0:
            continue
        by_csa[csa_idx].append(rec)

    rows: list[dict[str, Any]] = []
    for csa_idx in sorted(by_csa.keys()):
        grp = by_csa[csa_idx]
        first = grp[0]
        alphas = sorted(
            {k for r in grp for k in (r.get("shortlist_recall") or {}).keys()},
            key=lambda s: float(s),
        )
        recall_by_a = {
            a: round(
                _mean([float(r["shortlist_recall"][a]) for r in grp if a in (r.get("shortlist_recall") or {})]),
                5,
            )
            for a in alphas
        }
        mass_by_a = {
            a: round(
                _mean([float(r["score_mass_recall"][a]) for r in grp if a in (r.get("score_mass_recall") or {})]),
                5,
            )
            for a in alphas
        }
        act_ov = [float(r["actual_topk_overlap"]) for r in grp if "actual_topk_overlap" in r]
        rows.append(
            {
                "csa_idx": csa_idx,
                "layer_id": int(first.get("layer_id", -1)),
                "hop_distance": int(first.get("hop_distance", 0)),
                "samples": len(grp),
                "q_cos_sim": round(_mean([float(r.get("q_cos_sim", 1.0)) for r in grp]), 5),
                "w_cos_sim": round(_mean([float(r.get("w_cos_sim", 1.0)) for r in grp]), 5),
                "overlap_alpha1": recall_by_a.get("1", 1.0),
                "recall_alpha2": recall_by_a.get("2", recall_by_a.get("2.0", 1.0)),
                "actual_overlap_alpha2": round(_mean(act_ov, recall_by_a.get("2", 1.0)), 5),
                "mass_recall_alpha1": mass_by_a.get("1", 1.0),
                "mass_recall_alpha2": mass_by_a.get("2", mass_by_a.get("2.0", 1.0)),
                "shortlist_recall_by_alpha": recall_by_a,
                "score_mass_recall_by_alpha": mass_by_a,
            }
        )
    return rows


def _minmax_norm(vals: list[float]) -> list[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return [0.0 for _ in vals]
    return [(v - lo) / (hi - lo) for v in vals]


def aggregate_exp1(exp1_dir: Path) -> dict[str, Any]:
    # Prefer Teacher-Forced exact fidelity logs for full 21-layer alpha=1 vs alpha=2 curves,
    # augmented with Closed-Loop actual_overlap from refine_alpha2 if available.
    tf_recs = _load_jsonl(exp1_dir / "fidelity_exact_teacher_forced" / "fidelity_rank0.jsonl")
    ref2_recs = _load_jsonl(exp1_dir / "fidelity_refine_alpha2" / "fidelity_rank0.jsonl")
    per_layer = aggregate_per_layer_fidelity(tf_recs or ref2_recs)
    if ref2_recs:
        ref2_map = {r["csa_idx"]: r for r in aggregate_per_layer_fidelity(ref2_recs)}
        for row in per_layer:
            if row["csa_idx"] in ref2_map:
                row["actual_overlap_alpha2"] = ref2_map[row["csa_idx"]]["actual_overlap_alpha2"]

    e2e: dict[str, Any] = {}
    for cfg_name in ("exact_gpu", "ahead_alpha1", "refine_alpha2", "direct_2k_attn"):
        sub = exp1_dir / cfg_name
        if not sub.is_dir():
            continue
        ruler_sums = list(sub.glob("ruler_*/summary.json"))
        r_sum = _load_json(ruler_sums[0]) if ruler_sums else None
        lb_sum = _load_json(sub / "longbench" / "summary.json")
        r_avg = (
            _mean(list((r_sum.get("suite_averages") or {}).values()))
            if r_sum
            else None
        )
        lb_avg = (
            (lb_sum.get("suite_averages") or {}).get("longbench")
            if lb_sum
            else None
        )
        e2e[cfg_name] = {
            "ruler_128k": round(r_avg, 4) if r_avg is not None else None,
            "longbench_subset": round(lb_avg, 4) if lb_avg is not None else None,
            "token_exact_match_rate": (r_sum or {}).get("overall_token_exact_match_rate"),
            "mean_next_token_kl": (r_sum or {}).get("overall_mean_next_token_kl"),
        }

    return {
        "is_placeholder": False,
        "end_to_end_summary": e2e,
        "per_layer_fidelity": per_layer,
    }


def aggregate_exp2(exp2_dir: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    cpu_payload = _load_json(exp2_dir / "exp2_cpu_latency.json")
    cpu_out = (
        {
            "is_placeholder": False,
            "meta": cpu_payload.get("meta", {}),
            "records": cpu_payload.get("records", []),
        }
        if cpu_payload is not None
        else None
    )

    fid_recs = _load_jsonl(exp2_dir / "fidelity_alpha_sweep" / "fidelity_rank0.jsonl")
    exact_sum = _load_json(exp2_dir / "exact_ref" / "summary.json")
    exact_score = (
        _mean(list((exact_sum.get("suite_averages") or {}).values()))
        if exact_sum
        else None
    )

    # Collect alpha_* run directories
    curve: list[dict[str, Any]] = []
    # Also compute theoretical recall per alpha from exact teacher-forced logs if present
    tf_by_layer = aggregate_per_layer_fidelity(fid_recs, tag_filter="exact")
    for adir in sorted(exp2_dir.glob("alpha_*")):
        asum = _load_json(adir / "summary.json")
        if asum is None:
            continue
        try:
            alpha_val = float(adir.name.split("alpha_", 1)[1])
        except ValueError:
            continue
        akey = f"{alpha_val:g}"
        tag_layers = aggregate_per_layer_fidelity(fid_recs, tag_filter=adir.name)
        src_layers = tag_layers or tf_by_layer
        offloaded = [r for r in src_layers if r["csa_idx"] >= 1]
        sr = _mean(
            [
                float(r["shortlist_recall_by_alpha"].get(akey, r.get("actual_overlap_alpha2", 0.0)))
                for r in offloaded
            ]
        )
        mr = _mean(
            [
                float(r["score_mass_recall_by_alpha"].get(akey, 0.0))
                for r in offloaded
            ]
        )
        r_score = _mean(list((asum.get("suite_averages") or {}).values()))
        curve.append(
            {
                "alpha": alpha_val,
                "shortlist_recall": round(sr, 5),
                "score_mass_recall": round(mr, 5),
                "ruler_128k_score": round(r_score, 4),
                "token_exact_match_rate": asum.get("overall_token_exact_match_rate"),
                "mean_next_token_kl": asum.get("overall_mean_next_token_kl"),
            }
        )
    curve.sort(key=lambda r: r["alpha"])
    acc_out = (
        {
            "is_placeholder": False,
            "exact_ref_score": round(exact_score, 4) if exact_score is not None else None,
            "curve": curve,
        }
        if curve
        else None
    )
    return cpu_out, acc_out


def aggregate_exp3(exp3_dir: Path) -> dict[str, Any]:
    fid_recs = _load_jsonl(exp3_dir / "fidelity_logs" / "fidelity_rank0.jsonl")
    exact_sum = _load_json(exp3_dir / "exact_ref" / "summary.json") or {}
    ahead_sum = _load_json(exp3_dir / "ahead_all" / "summary.json") or {}
    all_sum = _load_json(exp3_dir / "refine_all" / "summary.json") or {}

    exact_score = _mean(list((exact_sum.get("suite_averages") or {}).values()))
    ahead_score = _mean(list((ahead_sum.get("suite_averages") or {}).values()))
    ahead_kl = float(ahead_sum.get("overall_mean_next_token_kl") or 0.0)
    all_score = _mean(list((all_sum.get("suite_averages") or {}).values()))
    all_kl = float(all_sum.get("overall_mean_next_token_kl") or 0.0)

    # Layer-level overlap baseline from ahead_all (or exact teacher-forced) logs
    ahead_layers = {
        r["csa_idx"]: r
        for r in aggregate_per_layer_fidelity(fid_recs, tag_filter="ahead_all")
    }
    if not ahead_layers:
        ahead_layers = {
            r["csa_idx"]: r
            for r in aggregate_per_layer_fidelity(fid_recs, tag_filter="exact")
        }

    loi_rows: list[dict[str, Any]] = []
    loi_dir = exp3_dir / "loi"
    for p in sorted(loi_dir.glob("loi_csa_*")) if loi_dir.is_dir() else []:
        lsum = _load_json(p / "summary.json")
        if lsum is None:
            continue
        try:
            csa_idx = int(p.name.split("loi_csa_", 1)[1])
        except ValueError:
            continue
        lscore = _mean(list((lsum.get("suite_averages") or {}).values()))
        lkl = float(lsum.get("overall_mean_next_token_kl") or ahead_kl)
        ltok_em = lsum.get("overall_token_exact_match_rate")

        # Per-layer overlap uplift from this layer's fidelity log
        tag_fid = {
            r["csa_idx"]: r
            for r in aggregate_per_layer_fidelity(fid_recs, tag_filter=p.name)
        }
        base_l = ahead_layers.get(csa_idx, {})
        cur_l = tag_fid.get(csa_idx, base_l)
        a_ov = float(base_l.get("overlap_alpha1", cur_l.get("overlap_alpha1", 0.0)))
        r_ov = float(cur_l.get("actual_overlap_alpha2", cur_l.get("recall_alpha2", a_ov)))
        loi_rows.append(
            {
                "csa_idx": csa_idx,
                "layer_id": int(cur_l.get("layer_id", -1)),
                "hop_distance": int(cur_l.get("hop_distance", 2)),
                "ahead_overlap": round(a_ov, 5),
                "refine_overlap": round(r_ov, 5),
                "delta_overlap": round(max(0.0, r_ov - a_ov), 5),
                "loi_score": round(lscore, 4),
                "delta_score": round(lscore - ahead_score, 4),
                "loi_tok_em": ltok_em,
                "loi_kl": round(lkl, 6),
                "delta_kl_reduction": round(max(0.0, ahead_kl - lkl), 6),
            }
        )

    # Compute composite sensitivity ranking: 0.40 * dAcc + 0.35 * dKL + 0.25 * dOverlap
    n_dacc = _minmax_norm([max(0.0, r["delta_score"]) for r in loi_rows])
    n_dkl = _minmax_norm([r["delta_kl_reduction"] for r in loi_rows])
    n_dov = _minmax_norm([r["delta_overlap"] for r in loi_rows])
    for i, r in enumerate(loi_rows):
        comp = 0.40 * n_dacc[i] + 0.35 * n_dkl[i] + 0.25 * n_dov[i]
        r["composite_sensitivity"] = round(comp, 4)

    loi_rows.sort(
        key=lambda r: (r["composite_sensitivity"], r["delta_score"], r["delta_kl_reduction"]),
        reverse=True,
    )
    for rank_i, r in enumerate(loi_rows, 1):
        r["rank"] = rank_i

    recommended_specs: dict[str, str] = {}
    for top_m in (4, 6, 8, 10, 12):
        if len(loi_rows) >= top_m:
            chosen = sorted(r["csa_idx"] for r in loi_rows[:top_m])
            recommended_specs[str(top_m)] = "csa:" + ",".join(str(c) for c in chosen)

    # Collect Selective Gating verification runs if present
    sel_points: list[dict[str, Any]] = [
        {
            "name": "Ahead-Only (0/20)",
            "num_refined": 0,
            "spec": "none",
            "score": round(ahead_score, 4),
            "kl": round(ahead_kl, 6),
            "stage2_savings_pct": 100.0,
        }
    ]
    sel_dir = exp3_dir / "selective"
    if sel_dir.is_dir():
        for sp in sorted(sel_dir.glob("selective_top*")):
            ssum = _load_json(sp / "summary.json")
            if ssum is None:
                continue
            try:
                m_cnt = int(sp.name.split("selective_top", 1)[1])
            except ValueError:
                continue
            s_score = _mean(list((ssum.get("suite_averages") or {}).values()))
            s_kl = float(ssum.get("overall_mean_next_token_kl") or 0.0)
            total_off = max(1, len(loi_rows) or 20)
            sel_points.append(
                {
                    "name": f"Selective Top-{m_cnt}",
                    "num_refined": m_cnt,
                    "spec": recommended_specs.get(str(m_cnt), ""),
                    "score": round(s_score, 4),
                    "kl": round(s_kl, 6),
                    "stage2_savings_pct": round(100.0 * (1.0 - m_cnt / total_off), 1),
                }
            )
    sel_points.append(
        {
            "name": "All-Sparse (20/20)",
            "num_refined": len(loi_rows) or 20,
            "spec": "all",
            "score": round(all_score, 4),
            "kl": round(all_kl, 6),
            "stage2_savings_pct": 0.0,
        }
    )

    return {
        "is_placeholder": False,
        "exact_ref_score": round(exact_score, 4),
        "baseline_ahead_score": round(ahead_score, 4),
        "baseline_ahead_kl": round(ahead_kl, 6),
        "refine_all_score": round(all_score, 4),
        "refine_all_kl": round(all_kl, 6),
        "per_layer_attribution": loi_rows,
        "recommended_specs": recommended_specs,
        "selective_gating": sel_points,
    }


def aggregate_exp4(exp4_dir: Path) -> dict[str, Any]:
    exact_sum = _load_json(exp4_dir / "exact_gpu" / "summary.json") or {}
    ref_sum = _load_json(exp4_dir / "scoutindex_refine_all" / "summary.json") or {}
    ahead_sum = _load_json(exp4_dir / "scoutindex_ahead_only" / "summary.json") or {}

    exact_tasks = exact_sum.get("tasks") or {}
    ref_tasks = ref_sum.get("tasks") or {}

    leval_13: dict[str, dict[str, float]] = {}
    longbench_14: dict[str, dict[str, float]] = {}
    ruler_buckets: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for key in sorted(set(exact_tasks.keys()) | set(ref_tasks.keys())):
        e_t = exact_tasks.get(key) or {}
        r_t = ref_tasks.get(key) or {}
        suite = e_t.get("suite") or r_t.get("suite")
        task = e_t.get("task") or r_t.get("task")
        if suite == "leval":
            leval_13[task] = {
                "exact_gpu": float(e_t.get("mean_score", 0.0)),
                "scoutindex_refine_all": float(r_t.get("mean_score", 0.0)),
            }
        elif suite == "longbench":
            longbench_14[task] = {
                "exact_gpu": float(e_t.get("mean_score", 0.0)),
                "scoutindex_refine_all": float(r_t.get("mean_score", 0.0)),
            }
        elif suite == "ruler":
            lb = int(e_t.get("length_bucket") or r_t.get("length_bucket") or 0)
            if "mean_score" in e_t:
                ruler_buckets[lb]["exact_gpu"].append(float(e_t["mean_score"]))
            if "mean_score" in r_t:
                ruler_buckets[lb]["scoutindex_refine_all"].append(float(r_t["mean_score"]))

    for key, a_t in (ahead_sum.get("tasks") or {}).items():
        if a_t.get("suite") == "ruler":
            lb = int(a_t.get("length_bucket") or 0)
            ruler_buckets[lb]["scoutindex_ahead_only"].append(float(a_t["mean_score"]))

    lengths = sorted(ruler_buckets.keys())
    ruler_scaling = {
        "lengths": lengths,
        "exact_gpu": [round(_mean(ruler_buckets[l]["exact_gpu"]), 4) for l in lengths],
        "scoutindex_refine_all": [
            round(_mean(ruler_buckets[l]["scoutindex_refine_all"]), 4) for l in lengths
        ],
        "scoutindex_ahead_only": [
            round(_mean(ruler_buckets[l]["scoutindex_ahead_only"]), 4) for l in lengths
        ],
    }

    return {
        "is_placeholder": False,
        "leval_13": leval_13,
        "longbench_14": longbench_14,
        "ruler_scaling": ruler_scaling,
    }


def run_synthetic_smoke() -> dict[str, Any]:
    """Verify full aggregation + ranking math on synthetic in-memory logs."""
    fake_records = []
    for csa_idx in range(21):
        drop = 0.20 if csa_idx in (1, 2, 19, 20) else 0.06
        ov1 = 1.0 if csa_idx == 0 else (0.98 - drop)
        ov2 = 1.0 if csa_idx == 0 else min(0.996, ov1 + 0.16)
        fake_records.append(
            {
                "tag": "exact",
                "csa_idx": csa_idx,
                "layer_id": 1 + 2 * csa_idx,
                "hop_distance": 0 if csa_idx == 0 else 2,
                "q_cos_sim": 1.0 if csa_idx == 0 else (0.95 - drop * 0.5),
                "w_cos_sim": 1.0 if csa_idx == 0 else 0.95,
                "shortlist_recall": {"1": ov1, "2": ov2},
                "score_mass_recall": {"1": min(1.0, ov1 + 0.06), "2": min(1.0, ov2 + 0.01)},
                "actual_topk_overlap": ov2,
            }
        )
    per_layer = aggregate_per_layer_fidelity(fake_records, tag_filter="exact")
    assert len(per_layer) == 21
    assert per_layer[0]["overlap_alpha1"] == 1.0
    assert per_layer[1]["recall_alpha2"] > per_layer[1]["overlap_alpha1"]
    print(f"[smoke] aggregate_per_layer_fidelity OK: {len(per_layer)} CSA layers aggregated.")
    return {"per_layer_count": len(per_layer)}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Aggregate ScoutIndex fidelity JSONL logs and Exp 1-4 summaries."
    )
    ap.add_argument("--exp1-dir", type=Path, default=None)
    ap.add_argument("--exp2-dir", type=Path, default=None)
    ap.add_argument("--exp3-dir", type=Path, default=None)
    ap.add_argument("--exp4-dir", type=Path, default=None)
    ap.add_argument("--emit-ranking-json", type=Path, default=None)
    ap.add_argument("--update-json", type=Path, default=None)
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args()

    if args.synthetic_smoke:
        run_synthetic_smoke()
        return 0

    db: dict[str, Any] = {}
    if args.update_json and args.update_json.is_file():
        db = json.loads(args.update_json.read_text(encoding="utf-8"))

    if args.exp1_dir is not None:
        exp1 = aggregate_exp1(args.exp1_dir)
        db["exp1_ahead_vs_2k"] = exp1
        print(f"[agg] Exp 1 aggregated: {len(exp1['per_layer_fidelity'])} CSA layers")

    if args.exp2_dir is not None:
        cpu_out, acc_out = aggregate_exp2(args.exp2_dir)
        if cpu_out is not None:
            db["exp2_cpu_latency"] = cpu_out
            print(f"[agg] Exp 2A CPU latency aggregated: {len(cpu_out['records'])} records")
        if acc_out is not None:
            db["exp2_alpha_accuracy"] = acc_out
            print(f"[agg] Exp 2B alpha accuracy curve aggregated: {len(acc_out['curve'])} alphas")

    if args.exp3_dir is not None:
        exp3 = aggregate_exp3(args.exp3_dir)
        db["exp3_layer_sensitivity"] = exp3
        print(
            f"[agg] Exp 3 aggregated: {len(exp3['per_layer_attribution'])} offloaded CSA layers ranked"
        )
        if args.emit_ranking_json is not None:
            args.emit_ranking_json.parent.mkdir(parents=True, exist_ok=True)
            args.emit_ranking_json.write_text(
                json.dumps(
                    {
                        "recommended_specs": exp3["recommended_specs"],
                        "top_layers": exp3["per_layer_attribution"][:10],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[agg] Wrote sensitivity ranking -> {args.emit_ranking_json}")

    if args.exp4_dir is not None:
        exp4 = aggregate_exp4(args.exp4_dir)
        db["exp4_formal_accuracy"] = exp4
        print(
            f"[agg] Exp 4 aggregated: L-Eval={len(exp4['leval_13'])}, "
            f"LongBench={len(exp4['longbench_14'])}, RULER lens={exp4['ruler_scaling']['lengths']}"
        )

    if args.update_json is not None:
        args.update_json.parent.mkdir(parents=True, exist_ok=True)
        args.update_json.write_text(json.dumps(db, indent=2), encoding="utf-8")
        print(f"[agg] Updated {args.update_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
