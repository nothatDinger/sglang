#!/usr/bin/env python3
"""BG-4: Cross-Layer Ahead Query Prediction Fidelity Evaluator (§5.1 Table 2).

Computes three core fidelity metrics grouped by inter-sparse hop distance
(1-hop Adjacent CSA, 2-hop Across 1 SWA, 3+-hop Across SWA+C128, GLM-5.3 IndexShare):
  1. Query Cosine Similarity: cos(Q_pred^l, Q_exact^l) averaged across heads & decode steps.
  2. Top-k Index Set Overlap (%): |TopK(s_pred^l, k) ∩ TopK(s_exact^l, k)| / k * 100.
  3. Post-Softmax Attention Mass Recall (%):
       sum_{j in TopK(s_pred^l, k)} exp(a_j^l) / sum_{j in TopK(s_exact^l, k)} exp(a_j^l) * 100
     (where a_j^l are the exact full-context attention logits at layer l, or indexer score
     softmax/L1 mass when `--use-indexer-score-mass` is selected).

Supports two workflows:
  A) Offline evaluation over dumped `.pt` / `.jsonl` step traces (`--trace-dir <dir>`).
  B) Live runtime hook helper `attach_prediction_fidelity_hooks(model, out_jsonl_path)`
     that can be imported in 2 lines inside an SGLang offline `Engine` / unit eval script
     to log exact vs. layer-ahead predicted queries and top-k sets during real long-context
     decode on RULER-128K or LongBench.
  C) `--synthetic-smoke` to verify the metric math pipeline locally.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

DEFAULT_JSON = (
    Path(__file__).resolve().parents[1] / "data" / "bg_eval_results.json"
)


def evaluate_single_layer_pair(
    q_exact: torch.Tensor,  # [B, H_I, D_I]
    q_pred: torch.Tensor,  # [B, H_I, D_I]
    scores_exact: torch.Tensor,  # [B, N_slots]
    scores_pred: torch.Tensor,  # [B, N_slots]
    top_k: int,
    exact_attn_logits: torch.Tensor | None = None,  # Optional [B, H_A, N_slots] or [B, N_slots]
) -> dict[str, float]:
    """Compute Cosine Similarity, Top-k Overlap %, and Post-Softmax Attention Mass Recall %."""
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        qf_e = q_exact.to(torch.float32)
        qf_p = q_pred.to(torch.float32)
        cos = F.cosine_similarity(qf_e, qf_p, dim=-1).mean().item()

        k_eff = min(top_k, scores_exact.shape[-1])
        idx_e = torch.topk(scores_exact.to(torch.float32), k=k_eff, dim=-1, sorted=False).indices
        idx_p = torch.topk(scores_pred.to(torch.float32), k=k_eff, dim=-1, sorted=False).indices

        bsz = scores_exact.shape[0]
        overlaps = []
        recalls = []

        logits_ref = (
            exact_attn_logits.to(torch.float32)
            if exact_attn_logits is not None
            else scores_exact.to(torch.float32)
        )
        if logits_ref.dim() == 3:
            probs = torch.softmax(logits_ref, dim=-1).mean(dim=1)
        else:
            probs = torch.softmax(logits_ref, dim=-1)

        for b in range(bsz):
            set_e = set(idx_e[b].tolist())
            set_p = set(idx_p[b].tolist())
            overlaps.append(100.0 * len(set_e & set_p) / float(k_eff))

            mass_exact = probs[b, idx_e[b]].sum().item()
            mass_pred = probs[b, idx_p[b]].sum().item()
            recalls.append(100.0 * min(1.0, mass_pred / max(mass_exact, 1e-12)))

    return {
        "query_cos_sim": cos,
        "topk_overlap_pct": statistics.fmean(overlaps),
        "attn_mass_recall_pct": statistics.fmean(recalls),
    }


def classify_hop_group(model_tag: str, hop_distance: int) -> str:
    if "glm" in model_tag.lower():
        return "GLM-5.3 IndexShare (2-Layer Stride)"
    if hop_distance <= 1:
        return "DS-V4 1-Hop (Adjacent CSA -> CSA)"
    if hop_distance == 2:
        return "DS-V4 2-Hop (Across 1 SWA Layer)"
    return "DS-V4 3-Hop (Across SWA + C128 Layers)"


def attach_prediction_fidelity_hooks(model: Any, out_jsonl_path: str | Path, max_steps: int = 64):
    """Runtime helper: attach forward hooks onto linked SGLang indexers during decode."""
    import torch
    import torch.nn.functional as F

    out_path = Path(out_jsonl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handles = []
    cached_pred_q: dict[int, torch.Tensor] = {}
    step_counts: dict[int, int] = defaultdict(int)

    layers = getattr(getattr(model, "model", model), "layers", [])
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        indexer = getattr(attn, "indexer", None)
        if indexer is None:
            continue
        lid = int(getattr(attn, "layer_id", getattr(indexer, "layer_id", -1)))
        next_ref = getattr(indexer, "next_index_attention", None)
        next_attn = next_ref() if callable(next_ref) else None
        next_lid = int(getattr(next_attn, "layer_id", -1)) if next_attn is not None else None

        def _make_hook(cur_lid: int, target_next_lid: int | None, target_next_attn: Any):
            def _hook(module: Any, args: Any, output: Any):
                if step_counts[cur_lid] >= max_steps:
                    return
                hidden_states = args[0] if args else None
                if hidden_states is None or hidden_states.shape[0] > 128:
                    return
                if hasattr(module, "_get_query_and_weight"):
                    q_exact = module._get_query_and_weight(hidden_states)[0].detach().cpu()
                    if cur_lid in cached_pred_q:
                        q_pred, src_lid = cached_pred_q.pop(cur_lid)
                        cos = (
                            F.cosine_similarity(
                                q_exact.float(), q_pred.float(), dim=-1
                            )
                            .mean()
                            .item()
                        )
                        rec = {
                            "src_layer": src_lid,
                            "dst_layer": cur_lid,
                            "hop_distance": cur_lid - src_lid,
                            "query_cos_sim": cos,
                        }
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        step_counts[cur_lid] += 1
                if target_next_lid is not None and target_next_attn is not None:
                    next_idx = getattr(target_next_attn, "indexer", None)
                    if next_idx is not None and hasattr(next_idx, "_get_query_and_weight"):
                        q_next_pred = (
                            next_idx._get_query_and_weight(hidden_states)[0].detach().cpu()
                        )
                        cached_pred_q[target_next_lid] = (q_next_pred, cur_lid)

            return _hook

        handles.append(indexer.register_forward_hook(_make_hook(lid, next_lid, next_attn)))
    return handles


def aggregate_trace_dir(trace_dir: Path, model_tag: str, top_k: int) -> list[dict[str, Any]]:
    import torch

    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    layer_pairs: dict[str, set[tuple[int, int]]] = defaultdict(set)

    for pt_file in sorted(trace_dir.glob("*.pt")):
        blob = torch.load(pt_file, map_location="cpu", weights_only=True)
        src_l = int(blob["src_layer"])
        dst_l = int(blob["dst_layer"])
        hop = dst_l - src_l
        grp = classify_hop_group(blob.get("model", model_tag), hop)
        metrics = evaluate_single_layer_pair(
            q_exact=blob["q_exact"],
            q_pred=blob["q_pred"],
            scores_exact=blob["scores_exact"],
            scores_pred=blob["scores_pred"],
            top_k=int(blob.get("top_k", top_k)),
            exact_attn_logits=blob.get("exact_attn_logits"),
        )
        grouped[grp].append(metrics)
        layer_pairs[grp].add((src_l, dst_l))

    for jl_file in sorted(trace_dir.glob("*.jsonl")):
        for line in jl_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            hop = int(rec.get("hop_distance", int(rec["dst_layer"]) - int(rec["src_layer"])))
            grp = classify_hop_group(rec.get("model", model_tag), hop)
            grouped[grp].append(
                {
                    "query_cos_sim": float(rec["query_cos_sim"]),
                    "topk_overlap_pct": float(rec.get("topk_overlap_pct", 0.0)),
                    "attn_mass_recall_pct": float(rec.get("attn_mass_recall_pct", 0.0)),
                }
            )
            layer_pairs[grp].add((int(rec["src_layer"]), int(rec["dst_layer"])))

    rows = []
    for grp, items in grouped.items():
        rows.append(
            {
                "group": grp,
                "layer_pairs_count": len(layer_pairs[grp]),
                "query_cos_sim": round(statistics.fmean(x["query_cos_sim"] for x in items), 3),
                "topk_overlap_pct": round(
                    statistics.fmean(x["topk_overlap_pct"] for x in items), 1
                ),
                "attn_mass_recall_pct": round(
                    statistics.fmean(x["attn_mass_recall_pct"] for x in items), 1
                ),
            }
        )
    return rows


def run_synthetic_smoke(top_k: int = 512) -> None:
    """Verify the evaluation metrics across simulated 1-hop, 2-hop, and 3-hop residual drift."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(7)
    bsz, heads, dim, slots = 4, 32, 128, 32768
    k_keys = F.normalize(torch.randn(bsz, slots, dim), dim=-1)
    q_exact = F.normalize(torch.randn(bsz, heads, dim), dim=-1)

    print("=== [BG-4] Synthetic Smoke Check (Verifying Metric Pipeline) ===")
    for hop, noise in [(1, 0.34), (2, 0.43), (3, 0.50)]:
        q_pred = F.normalize(q_exact + noise * torch.randn_like(q_exact), dim=-1)
        salience = torch.zeros(bsz, slots)
        hot_pos = torch.randint(0, slots, (bsz, top_k // 2))
        salience.scatter_(1, hot_pos, 4.5)
        scores_e = F.relu(torch.bmm(k_keys, q_exact.transpose(1, 2))).sum(-1) + salience
        scores_p = F.relu(torch.bmm(k_keys, q_pred.transpose(1, 2))).sum(-1) + salience
        m = evaluate_single_layer_pair(q_exact, q_pred, scores_e, scores_p, top_k=top_k)
        print(
            f"  Hop={hop}: CosSim={m['query_cos_sim']:.3f}, "
            f"Top-{top_k} Overlap={m['topk_overlap_pct']:.1f}%, "
            f"Attn Mass Recall={m['attn_mass_recall_pct']:.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="BG-4 Layer-Ahead Prediction Fidelity Evaluator")
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--model-tag", type=str, default="dsv4")
    parser.add_argument("--top-k", type=int, default=512)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--update-json", action="store_true")
    parser.add_argument("--json-path", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    if args.synthetic_smoke or args.trace_dir is None:
        run_synthetic_smoke(top_k=args.top_k)
        if args.trace_dir is None:
            return

    rows = aggregate_trace_dir(args.trace_dir, args.model_tag, args.top_k)
    print(f"\n=== [BG-4] Aggregated Fidelity from {args.trace_dir} ===")
    print(
        f"{'Hop Group':<40} {'Pairs':>6} {'CosSim':>8} {'TopK Overlap':>14} {'Mass Recall':>13}"
    )
    for r in rows:
        print(
            f"{r['group']:<40} {r['layer_pairs_count']:>6d} "
            f"{r['query_cos_sim']:>8.3f} {r['topk_overlap_pct']:>13.1f}% "
            f"{r['attn_mass_recall_pct']:>12.1f}%"
        )

    if args.update_json and rows:
        data = json.loads(args.json_path.read_text(encoding="utf-8"))
        data["bg4_prediction_fidelity"]["hop_groups"] = rows
        args.json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {args.json_path}")


if __name__ == "__main__":
    main()
