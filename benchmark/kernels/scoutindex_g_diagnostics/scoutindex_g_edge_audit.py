#!/usr/bin/env python3
"""只读复核阶段 G --edges 的逐 seed 差值和相邻两步的 TP4 时间分布。"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

import scoutindex_g_window as w
from scoutindex_g_window import check

PARTS = {
    "matched_gpu_period_ms": ("replay_ms", "between_replays_ms"),
    "replay_ms": w.EDGE_PARTS,
    "head_ms": ("entry_ms", "metadata_ms", "to_callback_ms", "resume_ms", "pre_csa_ms"),
    "tail_ms": ("post_csa_ms", "logits_ms", "graph_tail_ms", "return_ms"),
    "between_replays_ms": ("post_to_load_ms", "next_load_ms"),
    "edges_ms": ("head_ms", "tail_ms"),
}
METRICS = tuple(dict.fromkeys([*PARTS, *itertools.chain.from_iterable(PARTS.values())]))


def same(actual, expected, label):
    check(
        math.isclose(float(actual), expected, abs_tol=1e-7, rel_tol=0),
        f"{label} 不一致，表中 {actual}，逐行复算 {expected:.9f}",
    )


def indexed(root, name, bs, *keys):
    data = w.rows(root / f"{name}.csv")
    index = {tuple(r[k] for k in keys): r for r in data}
    check(
        data and len(index) == len(data) and all(r["bs"] == bs for r in data),
        f"{name}.csv 为空、键重复或批量不一致",
    )
    return index


def verify(root):
    """Recompute the paired deltas from the 128 original TP4 intervals."""
    rows = w.rows(root / "ranks.csv")
    check(len(rows) == 6 * 128 * 4, "需要 --edges 的 6 × 128 × 4 行 ranks.csv")
    bs = rows[0]["bs"]
    trials = indexed(root, "trials", bs, "kind", "seed")
    steps = indexed(root, "steps", bs, "kind", "seed", "forward")
    pairs = indexed(root, "paired", bs, "seed")
    summary = indexed(root, "summary", bs, "metric")
    seeds = sorted(s for (s,) in pairs)
    check(len(seeds) == 3 and len(steps) == 768, "轮次或步数错误")
    for (seed,), pair in pairs.items():
        check(pair["orig_n"] == pair["scout_n"] == "128", f"{seed} 配对步数不符")
    for r in rows:
        for k in (*METRICS, "host_wait_ms", "host_replay_ms", "host_between_ms"):
            r[k] = float(r[k])
            check(math.isfinite(r[k]) and r[k] >= 0, f"非法时长 {k}")
        for k, parts in PARTS.items():
            same(
                r[k],
                sum(r[p] for p in parts),
                f"rank {r['rank']} forward {r['forward']} {k}",
            )
        r["log_io"] = int(r["log_io"])
        check(r["log_io"] in (0, 1), "无效 log_io")
    cases = w.groups(rows, "kind", "seed")
    check(
        set(cases) == set(trials) == set(itertools.product(w.BACKENDS, seeds)),
        "配对缺失",
    )
    totals, tables = {}, {}
    for key, data in cases.items():
        trial = trials[key]
        check(
            trial["complete"] == "128"
            and all(
                all(r[k] == trial[k] for k in ("bs", "bucket", "route")) for r in data
            ),
            f"{key} 图大小、批量、路径或步数不符",
        )
        table = {}
        for r in data:
            f, rank = int(r["forward"]), int(r["rank"])
            peers = table.setdefault(f, {})
            check(
                rank in range(4) and rank not in peers,
                f"{key} TP 记录异常",
            )
            peers[rank] = r
        ids = sorted(table)
        check(len(ids) == 128 and ids[-1] - ids[0] == 127, f"{key} forward 不连续")
        tables[key] = table
        averages = []
        for f in ids:
            peers = table[f]
            check(len(peers) == 4, f"{key} forward {f} TP4 不完整")
            step = steps[key + (str(f),)]
            for k in ("host_begin_spread_ms", "host_end_spread_ms"):
                step[k] = float(step[k])
                check(math.isfinite(step[k]) and step[k] >= 0, f"非法主机时间极差 {k}")
            avg = {k: mean(p[k] for p in peers.values()) for k in METRICS}
            for k, v in avg.items():
                same(step[k], v, f"steps {key} {f} {k}")
            same(
                step["log_ranks"],
                sum(p["log_io"] for p in peers.values()),
                f"logs {key} {f}",
            )
            averages.append(avg)
        totals[key] = {k: mean(r[k] for r in averages) for k in METRICS}
        for k, v in totals[key].items():
            same(trial[k], v, f"trials {key} {k}")
    result = comparisons(bs, seeds, totals)
    for row in result:
        k = row["metric"]
        for seed in seeds:
            same(pairs[seed,][k], row[f"delta_{seed}"], f"paired {seed} {k}")
        for field in (
            "orig_mean",
            "scout_mean",
            "delta_mean",
            "delta_median",
            "positive",
        ):
            same(summary[k,][field], row[field], f"summary {k} {field}")
    return bs, seeds, tables, steps, result


def comparisons(bs, seeds, totals):
    rows = []
    for metric in totals["orig", seeds[0]]:
        a = [totals["orig", seed][metric] for seed in seeds]
        b = [totals["scout", seed][metric] for seed in seeds]
        deltas = [y - x for x, y in zip(a, b)]
        rows.append(
            {
                "bs": bs,
                "metric": metric,
                "orig_mean": mean(a),
                "scout_mean": mean(b),
                **{f"delta_{seed}": d for seed, d in zip(seeds, deltas)},
                "delta_mean": mean(deltas),
                "delta_median": median(deltas),
                "positive": sum(d > 0 for d in deltas),
            }
        )
    return rows


def spread(vals):
    return max(vals) - min(vals)


def unique_rank(vals, extreme):
    target = extreme(vals)
    ties = [i for i, x in enumerate(vals) if abs(x - target) < 1e-9]
    return ties[0] if len(ties) == 1 else None


def boundary(prev, curr):
    """End(i-1) -> model(i) -> A2(i). Durations are local to each GPU."""
    post = [prev[i]["post_to_load_ms"] for i in range(4)]
    load = [prev[i]["next_load_ms"] for i in range(4)]
    pre = [curr[i]["pre_csa_ms"] for i in range(4)]
    lead = [
        prev[i]["between_replays_ms"]
        + curr[i]["head_ms"]
        - pre[i]
        + curr[i]["callback_ms"]
        for i in range(4)
    ]
    whole = [u + p for u, p in zip(lead, pre)]
    # Check that moving the starting landmark to the previous F42 doesn't
    # substantially change the picture. Previous endpoints need not be aligned.
    from_f = [u + prev[i]["tail_ms"] for i, u in enumerate(lead)]
    metrics = {
        "prior_between_ms": mean(post) + mean(load),
        "before_model_ms": mean(lead),
        "pre_ms": mean(pre),
        "pre_min_ms": min(pre),
        "pre_above_min_ms": mean(pre) - min(pre),
        "through_a2_ms": mean(whole),
        "prior_post_range_ms": spread(post),
        "prior_load_range_ms": spread(load),
        "before_model_range_ms": spread(lead),
        "pre_range_ms": spread(pre),
        "through_a2_range_ms": spread(whole),
        "f42_to_model_range_ms": spread(from_f),
        "f42_to_a2_range_ms": spread([u + p for u, p in zip(from_f, pre)]),
    }
    return metrics, lead, unique_rank(lead, max), unique_rank(pre, min)


def host_interval(raw, t, slot):
    # The first graph node executes after CPU begin. GPU enter (4) completes
    # before the existing D2H sync returns. GPU exit (5) runs after that sync.
    # Use GPU differences only, with the host clock as a common reference.
    lo = raw["begin_ns"] + max(t[slot] - t[2], raw["wait_ns"] + t[slot] - t[5])
    hi = raw["end_ns"] + (t[slot] - t[4])
    check(lo <= hi, "主机约束不一致，检查流顺序和计时器")
    return lo, hi


def spread_bounds(intervals):
    low = max(0, max(x for x, _ in intervals) - min(y for _, y in intervals))
    high = max(
        hi - lo
        for i, (_, hi) in enumerate(intervals)
        for j, (lo, _) in enumerate(intervals)
        if i != j
    )
    return low * 1e-6, high * 1e-6


def scout_bounds(folder, table, bs):
    """Optional same-host bounds for ScoutIndex only. Full graph has no sync anchor."""
    ids = sorted(table)
    raw = w.read_events(folder, set(ids))
    check(
        len(raw) == 128 * 4,
        f"{folder} 缺少 ScoutIndex 原始记录，只有 CSV 时使用 --csv-only",
    )
    result = {}
    previous = {}
    for f in ids:
        intervals = {7: [], 8: []}
        for rank, row in sorted(table[f].items()):
            r = raw[f, rank]
            route, t = w.edge_stamps(r, "scout", int(bs), int(row["bucket"]))
            check(route == row["route"], "原始日志路径不符")
            same(row["pre_csa_ms"], (t[8] - t[7]) * 1e-6, f"raw {f} {rank} pre_csa_ms")
            for k, v in (
                ("host_wait_ms", r["wait_ns"]),
                ("host_replay_ms", r["end_ns"] - r["begin_ns"]),
            ):
                same(row[k], v * 1e-6, f"raw {f} {rank} {k}")
            if rank in previous:
                for k, v in w.edge_period(previous[rank], t).items():
                    same(table[f - 1][rank][k], v, f"raw {f - 1} {rank} {k}")
            previous[rank] = t
            for slot, values in intervals.items():
                values.append(host_interval(r, t, slot))
        m_lo, m_hi = spread_bounds(intervals[7])
        a_lo, a_hi = spread_bounds(intervals[8])
        result[f] = {
            "model_spread_lower_ms": m_lo,
            "model_spread_upper_ms": m_hi,
            "a2_spread_lower_ms": a_lo,
            "a2_spread_upper_ms": a_hi,
            "contraction_lower_ms": max(0, m_lo - a_hi),
        }
    return result


def aggregate(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0] if k.endswith("_ms")}


def audit(root, out, csv_only=False):
    bs, seeds, tables, steps, verified = verify(root)
    bounds = {}
    plan = root / "scout/plan.json"
    if not csv_only and plan.is_file():
        jobs = json.loads(plan.read_text(encoding="utf8"))["jobs"]
        for job in jobs:
            case, seed = job["case"], str(job["seed"])
            check(case.startswith("wave-") and Path(case).name == case, "无效实验目录")
            check(
                seed in seeds and seed not in bounds and int(bs) == job["target"],
                "计划不匹配",
            )
            bounds[seed] = scout_bounds(
                root / "scout" / case, tables["scout", seed], bs
            )
        check(set(bounds) == set(seeds), "ScoutIndex 日志轮次不完整")
    totals, records, by_run, by_rank, by_io = {}, [], [], [], []
    for (kind, seed), table in tables.items():
        key = {"bs": bs, "kind": kind, "seed": seed}
        rows = []
        rank_rows = [[] for _ in range(4)]
        for before, fid in itertools.pairwise(sorted(table)):
            prev, curr = table[before], table[fid]
            metrics, lead, longest, shortest = boundary(prev, curr)
            step = steps[kind, seed, str(fid)]
            rows.append(
                {
                    **key,
                    "from_forward": before,
                    "forward": fid,
                    "prior_log_ranks": sum(p["log_io"] for p in prev.values()),
                    "longest_before_rank": longest,
                    "shortest_pre_rank": shortest,
                    "host_begin_spread_ms": step["host_begin_spread_ms"],
                    "host_end_spread_ms": step["host_end_spread_ms"],
                    **metrics,
                }
            )
            for i in range(4):
                rank_rows[i].append(
                    {
                        "prior_post_ms": prev[i]["post_to_load_ms"],
                        "prior_load_ms": prev[i]["next_load_ms"],
                        "before_model_ms": lead[i],
                        "pre_ms": curr[i]["pre_csa_ms"],
                        "host_wait_ms": curr[i]["host_wait_ms"],
                        "host_prior_between_ms": prev[i]["host_between_ms"],
                        "host_replay_ms": curr[i]["host_replay_ms"],
                    }
                )
        totals[kind, seed] = aggregate(rows)
        records.extend(rows)
        strict = [
            r
            for r in rows
            if r["longest_before_rank"] is not None
            and r["shortest_pre_rank"] is not None
        ]
        by_run.append(
            {
                **key,
                "n": len(rows),
                "unique_extremes": len(strict),
                "same_rank": sum(
                    r["longest_before_rank"] == r["shortest_pre_rank"] for r in strict
                ),
                **totals[kind, seed],
            }
        )
        for i, batch in enumerate(rank_rows):
            by_rank.append(
                {
                    **key,
                    "rank": i,
                    "n": len(batch),
                    "longest_before": sum(r["longest_before_rank"] == i for r in rows),
                    "shortest_pre": sum(r["shortest_pre_rank"] == i for r in rows),
                    **aggregate(batch),
                }
            )
        for logged in (False, True):
            group = [r for r in rows if bool(r["prior_log_ranks"]) == logged]
            if not group:
                continue
            by_io.append(
                {
                    **key,
                    "prior_log_io": int(logged),
                    "n": len(group),
                    **aggregate(group),
                }
            )
    compared = comparisons(bs, seeds, totals)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (
        ("verified", verified),
        ("arrival", compared),
        ("boundaries", records),
        ("runs", by_run),
        ("by_rank", by_rank),
        ("by_log", by_io),
    ):
        w.save(out / f"{name}.csv", data)
    print(
        "每轮 128 个间隔。已核对五张 CSV 和逐 rank 分解。差值为 ScoutIndex 减原版，单位 ms。"
    )
    print("metric", *seeds, "mean median")
    for r in verified:
        if r["metric"] in (
            "matched_gpu_period_ms",
            "replay_ms",
            "between_replays_ms",
            "pre_csa_ms",
            "csa_span_ms",
        ):
            print(
                r["metric"],
                *(f"{r['delta_' + s]:+.4f}" for s in seeds),
                f"{r['delta_mean']:+.4f}",
                f"{r['delta_median']:+.4f}",
            )
    print("跨步分析每轮 127 对。极差和相邻区间的抵消不能换算为可节省的等待。")
    print("metric  orig_mean  scout_mean  delta_mean")
    for r in compared:
        if r["metric"] in (
            "pre_ms",
            "pre_min_ms",
            "pre_above_min_ms",
            "before_model_range_ms",
            "through_a2_range_ms",
        ):
            print(
                f"{r['metric']}  {r['orig_mean']:.4f}  {r['scout_mean']:.4f}  {r['delta_mean']:+.4f}"
            )
    if bounds:
        summaries = []
        for seed, data in bounds.items():
            batch = list(data.values())
            summaries.append(
                {
                    "bs": bs,
                    "seed": seed,
                    "n": len(batch),
                    "contraction_detected": sum(
                        r["contraction_lower_ms"] > 0 for r in batch
                    ),
                    **aggregate(batch),
                }
            )
        w.save(out / "scout_bounds.csv", summaries)
        print(
            "scout_bounds.csv 使用同机主机时钟及同步顺序估计范围，不能证明具体通信耗时。"
        )
    else:
        print("已按 CSV 复核，未使用原始主机时钟记录。")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="原始 --edges 输出目录")
    parser.add_argument("--out", required=True, type=Path, help="新的结果目录")
    parser.add_argument("--csv-only", action="store_true", help="只读取五张 CSV")
    args = parser.parse_args()
    audit(args.folder, args.out, args.csv_only)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError) as exc:
        sys.exit(f"复核失败 {exc}")
