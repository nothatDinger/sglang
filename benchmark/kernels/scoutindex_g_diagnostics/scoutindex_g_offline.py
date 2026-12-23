#!/usr/bin/env python3
"""离线核对阶段 G 三份 g_match 结果。仅使用 Python 标准库，原始目录只读。"""

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

METRICS = ("tpot_mean_ms", "tpot_p95_ms", "step_ms", "step_p95_ms", "center_step_ms")
DEFAULTS = ("g-match", "g-match-rev", "g-match-diag")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check(bool(rows), f"空表 {path}")
    return rows


def write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()}
            )


def num(row, key):
    x = float(row[key])
    check(math.isfinite(x) and x >= 0, f"无效计时 {key}={x}")
    return x


def grouped(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return dict(sorted(out.items()))


def settings(main, reverse, diag):
    configs = []
    for folder, expected in zip(
        (main, reverse, diag), (["orig", "scout"], ["scout", "orig"], ["scout"])
    ):
        path = folder / "config.json"
        if not path.is_file():
            print(f"提示，缺少 {path}，无法核对该目录的设备和启动顺序")
            continue
        cfg = json.loads(path.read_text(encoding="utf8"))
        check(cfg["order"] == expected, f"启动顺序不符 {path}")
        check(cfg["mode"] == ("layers" if len(expected) == 1 else "main"), str(path))
        configs.append(cfg)
    for cfg in configs[1:]:
        check(
            all(configs[0][k] == cfg[k] for k in ("model", "node_map")),
            "模型或 NUMA 映射不同",
        )
        if any(configs[0].get(k) != cfg.get(k) for k in ("allocation", "devices")):
            print("注意，设备分配或顺序有变化，正反序差还可能包含机器或拓扑变化")


def pairs(folder):
    output = {}
    for r in read(folder / "paired.csv"):
        key = (int(r["bs"]), int(r["seed"]))
        check(key not in output and r["status"] == "ok", f"缺少合格配对或重复 {key}")
        check(
            int(r["orig_bucket"]) == int(r["scout_bucket"]) >= key[0]
            and min(int(r[s + "_quiet_n"]) for s in ("orig", "scout")) >= 129,
            f"稳定窗口或图批量不符 {key}",
        )
        for k in METRICS:
            actual = num(r, "scout_" + k) - num(r, "orig_" + k)
            check(abs(float(r["delta_" + k]) - actual) < 2e-5, f"差值不符 {key} {k}")
        output[key] = r
    return output


def compare(main, reverse):
    primary, repeat = pairs(main), pairs(reverse)
    check(primary.keys() == repeat.keys(), "正反序 BS 或 seed 未能一一匹配")
    detail, summary = [], []
    for (bs, seed), a in sorted(primary.items()):
        b = repeat[bs, seed]
        check(
            all(
                a[f"{v}_{k}"] == b[f"{v}_{k}"]
                for k in ("bucket", "backend")
                for v in ("orig", "scout")
            ),
            f"正反序图后端或图批量变化 BS={bs} seed={seed}",
        )
        event = {"bs": bs, "seed": seed}
        for k in METRICS:
            x, y = float(a["delta_" + k]), float(b["delta_" + k])
            event["ab_" + k], event["ba_" + k] = x, y
            event["paired_avg_" + k] = (x + y) / 2
            event["half_diff_" + k] = (x - y) / 2
        detail.append(event)
    for (bs,), rows in grouped(detail, "bs").items():
        check(len(rows) == 3, f"预期每档三对种子，BS={bs}")
        for k in METRICS:
            xs = [r["ab_" + k] for r in rows]
            ys = [r["ba_" + k] for r in rows]
            averages = [r["paired_avg_" + k] for r in rows]
            summary.append(
                {
                    "bs": bs,
                    "metric": k,
                    "ab_median": st.median(xs),
                    "ba_median": st.median(ys),
                    "median_of_seed_avgs": st.median(averages),
                    "positive_runs": sum(x > 0 for x in xs + ys),
                    "positive_both_orders": sum(
                        x > 0 and y > 0 for x, y in zip(xs, ys)
                    ),
                    "median_half_diff": st.median(r["half_diff_" + k] for r in rows),
                    "min_seed_avg": min(averages),
                    "max_seed_avg": max(averages),
                }
            )
    return detail, summary


def load_probes(case, bs, ids):
    paths = list(case.glob("c4-rank*-pid*.jsonl"))
    if not paths:
        print(f"{case.name} 缺少原始回放，仅分析 ranks.csv")
        return {}
    data = {}
    for path in paths:
        with path.open(encoding="utf8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["bs"] != bs or r["forward"] not in ids:
                    continue
                key = r["forward"], r["rank"]
                check(key not in data, f"重复 TP 记录 {case} {key}")
                data[key] = r
    check(
        set(data) == {(fid, k) for fid in ids for k in range(4)},
        f"TP 记录不完整 {case}",
    )
    return data


def per_step(case, trial, bs, seed):
    rows = read(case / "ranks.csv")
    for r in rows:
        for k in ("forward", "rank", "layer"):
            r[k] = int(r[k])
    steps = grouped(rows, "forward")
    check(len(steps) == int(trial["stable_samples"]), f"稳定采样数不符 {case}")
    raw = load_probes(case, bs, {k[0] for k in steps})
    results, ranks = [], []
    for (fid,), records in steps.items():
        layer_ids = sorted({r["layer"] for r in records})
        check(
            len(layer_ids) == 20
            and len(records) == 80
            and {(r["rank"], r["layer"]) for r in records}
            == {(rank, l) for rank in range(4) for l in layer_ids},
            f"需要 4×20 个事件 {case} {fid}",
        )
        local = []
        for (rank,), shard in grouped(records, "rank").items():
            # Sum disjoint recorded intervals on ONE rank first. All 20 rows
            # are predicted CSA layers, the initial GPU CSA is excluded.
            z = {"bs": bs, "seed": seed, "forward": fid, "rank": rank}
            for k in (
                "d2h_wait_ms",
                "gap_ms",
                "tail_merge_ms",
                "tp_gather_ms",
                "swap_ms",
                "service_ms",
                "q_wait_ms",
                "score_ms",
                "select_ms",
                "q_to_consumer_ms",
            ):
                z[k] = sum(num(r, k) for r in shard)
            z["merge_gather_ms"] = z["tail_merge_ms"] + z["tp_gather_ms"]
            z["merge_gather_swap_ms"] = z["merge_gather_ms"] + z["swap_ms"]
            z["recorded_wait_ms"] = z["gap_ms"] + z["d2h_wait_ms"]
            z["recorded_path_ms"] = z["merge_gather_swap_ms"] + z["recorded_wait_ms"]
            if raw:
                t = raw[fid, rank]
                check(
                    t["layers"][0].get("gpu_resident")
                    and [r["layer"] for r in t["layers"][1:]] == layer_ids,
                    f"CSA 分层不匹配 {case} {fid} rank={rank}",
                )
                for k in (
                    "head_ms",
                    "prepare_ms",
                    "prepare_gap_ms",
                    "metadata_wait_ms",
                    "worker_idle_wait_ms",
                    "previous_step_wait_ms",
                    "graph_ms",
                    "probe_ms",
                    "period_ms",
                ):
                    if k in t:
                        z[k] = num(t, k)
                z["between_ms"] = z["period_ms"] - z["graph_ms"]
                z["probe_minus_graph_ms"] = z["probe_ms"] - z["graph_ms"]
                z["first_gpu_segment_ms"] = num(t["layers"][0], "gpu_segment_ms")
            local.append(z)
        ranks.extend(local)
        s = {"bs": bs, "seed": seed, "forward": fid}
        for k in sorted(set.intersection(*(set(x) for x in local)) - set(s) - {"rank"}):
            vals = [x[k] for x in local]
            s["tp_med_" + k] = st.median(vals)
            s["tp_max_" + k] = max(vals)
        parts = ("tail_merge_ms", "tp_gather_ms", "swap_ms")
        s["separate_max_minus_same_rank_ms"] = (
            sum(s["tp_max_" + k] for k in parts) - s["tp_max_merge_gather_swap_ms"]
        )
        peers = list(grouped(records, "layer").values())
        s["sum_layer_max_gap_ms"] = sum(max(num(x, "gap_ms") for x in p) for p in peers)
        for name, fn in (("min", min), ("max", max)):
            s["sum_layer_" + name + "_gather_ms"] = sum(
                fn(num(x, "tp_gather_ms") for x in p) for p in peers
            )
        results.append(s)
    return results, ranks


def summarize(steps):
    stats, summary = [], []
    for (bs, seed), rows in grouped(steps, "bs", "seed").items():
        for k in sorted(
            set.intersection(*(set(r) for r in rows)) - {"bs", "seed", "forward"}
        ):
            a = sorted(r[k] for r in rows)
            stats.append(
                {
                    "bs": bs,
                    "seed": seed,
                    "metric": k,
                    "samples": len(a),
                    "p50": st.median(a),
                    "p95": a[math.ceil(0.95 * len(a)) - 1],
                }
            )
    for (bs, k), rows in grouped(stats, "bs", "metric").items():
        check(
            len(rows) == 3
            or k not in {"tp_max_merge_gather_ms", "sum_layer_max_gap_ms"},
            f"缺少诊断种子 BS={bs}",
        )
        if len(rows) == 3:
            summary.append(
                {
                    "bs": bs,
                    "metric": k,
                    "p50": st.median(r["p50"] for r in rows),
                    "p95": st.median(r["p95"] for r in rows),
                }
            )
    return stats, summary


def audit(main, reverse, diag, out):
    settings(main, reverse, diag)
    detail, summary = compare(main, reverse)
    valid = {(r["bs"], r["seed"]) for r in detail}
    seen = set()
    steps, ranks = [], []
    for trial in read(diag / "scout/trials.csv"):
        bs, seed = int(trial["bs"]), int(trial["seed"])
        check(
            (bs, seed) in valid - seen and trial["status"] == "ok",
            f"诊断轮次不匹配 {bs} {seed}",
        )
        seen.add((bs, seed))
        case = trial["case"]
        check(Path(case).name == case and case.startswith("wave-"), f"case 不符 {case}")
        x, y = per_step(diag / "scout" / case, trial, bs, seed)
        steps.extend(x)
        ranks.extend(y)
    stats, diagnostic = summarize(steps)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("by_seed", detail),
        ("orders", summary),
        ("steps", steps),
        ("ranks", ranks),
        ("diag_by_seed", stats),
        ("diagnostic", diagnostic),
    ):
        write(out / (name + ".csv"), rows)
    print("主测，ScoutIndex 减原版。按 seed 配对。单位 ms")
    for r in summary:
        print(
            f"BS={r['bs']} {r['metric']:<20} 正序 {r['ab_median']:+.4f} "
            f"反序 {r['ba_median']:+.4f} 正反均值的中位数 {r['median_of_seed_avgs']:+.4f} "
            f"两次都慢 {r['positive_both_orders']}/3"
        )
    print(
        "ScoutIndex 诊断，先逐步统计，再取三轮分位数的中位数。各指标有嵌套，不能累加推算收益。"
    )
    keys = {
        "tp_max_recorded_wait_ms",
        "sum_layer_max_gap_ms",
        "tp_max_merge_gather_ms",
        "tp_max_merge_gather_swap_ms",
        "separate_max_minus_same_rank_ms",
        "tp_med_prepare_gap_ms",
        "tp_max_metadata_wait_ms",
        "tp_med_between_ms",
        "tp_med_probe_minus_graph_ms",
        "sum_layer_min_gather_ms",
        "sum_layer_max_gather_ms",
    }
    for r in diagnostic:
        if r["metric"] in keys:
            print(
                f"BS={r['bs']} {r['metric']:<34} p50 {r['p50']:.4f}  p95 {r['p95']:.4f}"
            )
    print("probe 与 graph 来自相邻回放。差值含步间波动，不能当作可扣除的打点开销。")
    print(out.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", nargs="?", type=Path, default=Path.cwd(), help="三次实验共用的父目录"
    )
    for k in ("main", "reverse", "diag"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--out", type=Path, required=True, help="新的输出目录")
    a = p.parse_args()
    audit(
        a.main or a.root / DEFAULTS[0],
        a.reverse or a.root / DEFAULTS[1],
        a.diag or a.root / DEFAULTS[2],
        a.out,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
