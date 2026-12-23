#!/usr/bin/env python3
"""阶段 G，原版 HiSparse 与 ScoutIndex 在同一 CSA 准备区间的诊断。"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import signal
import sys
import tempfile
from collections import defaultdict
from functools import wraps
from inspect import unwrap
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
PROBE = HERE / "g_window_probe.py"
BASE = HERE / "scoutindex_g_match.py"
BASE_SHA = "3a8972b3d18199a5f11bd6c3b0d05a5306790d2be8cdc8a520842464971584b3"
BACKENDS = {"orig": "FullCudaGraphBackend", "scout": "BreakableCudaGraphBackend"}
PARTS = ("front_ms", "to_select_ms", "select_exposed_ms", "swap_exposed_ms", "join_ms")
GRAPH_PARTS = ("callback_ms", "first_ms", "later_ms", "other_ms")
EDGE_PARTS = ("head_ms", "callback_ms", "csa_span_ms", "tail_ms")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, data):
    check(data, f"空表 {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def groups(data, *keys):
    result = defaultdict(list)
    for r in data:
        result[tuple(r[k] for k in keys)].append(r)
    return dict(sorted(result.items()))


def pct95(vals):
    return sorted(vals)[math.ceil(len(vals) * 0.95) - 1]


def audit_peers(diag, aligned):
    """Only compare durations measured on the same rank. No cross-GPU clock subtraction."""
    expected = groups(aligned, "bs", "seed")
    seen, by_rank, steps = set(), [], []
    for t in rows(diag / "scout/trials.csv"):
        bs, seed = int(t["bs"]), int(t["seed"])
        case = t["case"]
        check(
            (bs, seed) in expected
            and (bs, seed) not in seen
            and t["status"] == "ok"
            and case.startswith("wave-")
            and Path(case).name == case,
            "诊断轮次不匹配",
        )
        seen.add((bs, seed))
        raw = rows(diag / "scout" / case / "ranks.csv")
        for r in raw:
            for k in ("forward", "layer", "rank"):
                r[k] = int(r[k])
            for k in (
                "service_ms",
                "gap_ms",
                "tail_merge_ms",
                "tp_gather_ms",
                "d2h_wait_ms",
            ):
                r[k] = float(r[k])
                check(math.isfinite(r[k]) and r[k] >= 0, f"无效计时 {k}")
            r["merge_gather_ms"] = r["tail_merge_ms"] + r["tp_gather_ms"]
            r["path_ms"] = r["merge_gather_ms"] + r["d2h_wait_ms"] + r["gap_ms"]
        fids = {r["forward"] for r in expected[bs, seed]}
        check(
            fids == {r["forward"] for r in raw}
            and len({r["layer"] for r in raw}) == 20,
            "诊断 forward 或 CSA 数量不匹配",
        )
        counts = [
            {
                "bs": bs,
                "seed": seed,
                "rank": i,
                "events": 0,
                "max_gather": 0,
                "min_gather": 0,
                "max_service": 0,
                "max_gap": 0,
                "slow_cpu_and_min_gather": 0,
                "slow_cpu_and_max_gather": 0,
            }
            for i in range(4)
        ]
        for (fid,), batch in groups(raw, "forward").items():
            step = {
                "bs": bs,
                "seed": seed,
                "forward": fid,
                "gather_range_ms": 0.0,
                "merge_gather_range_ms": 0.0,
                "path_range_ms": 0.0,
                "paired_layers": 0,
                "opposite_layers": 0,
                "merge_offset_ms": 0.0,
            }
            layers = groups(batch, "layer")
            check(len(layers) == 20, "缺少 CSA 层")
            for peers in layers.values():
                peers.sort(key=lambda x: x["rank"])
                check([r["rank"] for r in peers] == list(range(4)), "逐层 TP4 不完整")
                for src, dst in (
                    ("tp_gather_ms", "gather_range_ms"),
                    ("merge_gather_ms", "merge_gather_range_ms"),
                    ("path_ms", "path_range_ms"),
                ):
                    values = [r[src] for r in peers]
                    step[dst] += max(values) - min(values)
                hi = unique_rank(peers, "tp_gather_ms", max)
                lo = unique_rank(peers, "tp_gather_ms", min)
                slow = unique_rank(peers, "service_ms", max)
                gap = unique_rank(peers, "gap_ms", max)
                for i, rec in enumerate(counts):
                    rec["events"] += 1
                    rec["max_gather"] += hi == i
                    rec["min_gather"] += lo == i
                    rec["max_service"] += slow == i
                    rec["max_gap"] += gap == i
                    rec["slow_cpu_and_min_gather"] += slow == lo == i
                    rec["slow_cpu_and_max_gather"] += slow == hi == i
                if hi is not None and lo is not None:
                    offset = peers[lo]["tail_merge_ms"] - peers[hi]["tail_merge_ms"]
                    step["paired_layers"] += 1
                    step["opposite_layers"] += offset > 0
                    step["merge_offset_ms"] += offset
            steps.append(step)
        by_rank.extend(counts)
    check(seen == set(expected), "诊断档位或 seed 不完整")
    return steps, by_rank


def unique_rank(peers, key, fn):
    extreme = fn(p[key] for p in peers)
    winners = [p["rank"] for p in peers if p[key] == extreme]
    return winners[0] if len(winners) == 1 else None


def audit(folder, out, diag=None):
    # Same-event lower bound, computed BEFORE rank/step/seed quantiles.
    # The GPU end event is enqueued after the host synchronization has returned.
    data = rows(folder / "ranks.csv")
    required = ("prepare_gap_ms", "metadata_wait_ms", "prepare_ms")
    aligned = []
    for r in data:
        gpu, wait, host = [float(r[k]) for k in required]
        check(
            host >= wait >= 0
            and gpu >= 0
            and all(map(math.isfinite, (host, wait, gpu))),
            f"无效记录 {r}",
        )
        aligned.append(
            {
                "bs": int(r["bs"]),
                "seed": int(r["seed"]),
                "forward": int(r["forward"]),
                "rank": int(r["rank"]),
                "host_wait_ms": wait,
                "gpu_prepare_ms": gpu,
                "host_other_ms": host - wait,
                "before_start_lower_ms": max(0, wait - gpu),
            }
        )
    stats = []
    for (bs, seed), batch in groups(aligned, "bs", "seed").items():
        sample = []
        for (fid,), peers in groups(batch, "forward").items():
            check(
                sorted(r["rank"] for r in peers) == list(range(4)),
                f"TP4 不完整 {bs} {seed} {fid}",
            )
            sample.append(
                {k: median(r[k] for r in peers) for k in peers[0] if k.endswith("_ms")}
            )
        rec = {"bs": bs, "seed": seed, "samples": len(sample)}
        for k in sample[0]:
            vals = [s[k] for s in sample]
            rec[k + "_p50"], rec[k + "_p95"] = median(vals), pct95(vals)
        stats.append(rec)
    check(stats, "请传 g-match-offline 目录，需含逐步 ranks.csv")
    if diag:
        steps, by_rank = audit_peers(diag, aligned)
    out.mkdir(parents=True, exist_ok=False)
    if diag:
        save(out / "gather_steps.csv", steps)
        save(out / "gather_rank.csv", by_rank)
        for (bs, seed), batch in groups(steps, "bs", "seed").items():
            print(
                f"BS={bs} seed={seed} 逐层极差之和的中位数，"
                + "  ".join(
                    f"{k}={median(r[k] for r in batch):.4f}"
                    for k in (
                        "gather_range_ms",
                        "merge_gather_range_ms",
                        "path_range_ms",
                    )
                )
            )
        print("极差反映各 rank 所测区间的分散程度，不能折算为可消除等待。")
    save(out / "aligned.csv", aligned)
    save(out / "by_seed.csv", stats)
    for (bs,), batch in groups(stats, "bs").items():
        print(
            f"BS={bs} 共 {len(batch)} 个 seed，逐记录估计的主机等待落在 GPU "
            f"prepare 起点前的保守下界，中位数 {median(r['before_start_lower_ms_p50'] for r in batch):.4f} ms"
        )
    print("仅用于区分主机阻塞与 GPU 区间。该下界不代表可节省步时。")


def replace(path, old, new):
    src = path.read_text()
    check(src.count(old) == 1, f"统计插入点不唯一 {path.name} {old!r}")
    path.write_text(src.replace(old, new))


def patch(python, kind, edges=False):
    srt = python / "sglang/srt"
    model = srt / "models/deepseek_v4.py"
    attn = srt / "layers/attention/dsv4/indexer.py"
    runner = srt / "model_executor/runner/decode_cuda_graph_runner.py"
    probe = srt / "g_window_probe.py"
    probe.write_bytes(PROBE.read_bytes())
    changed = [model, attn, runner, probe]
    if edges:
        probe = srt / "g_edge_probe.py"
        probe.write_bytes((HERE / probe.name).read_bytes())
        changed.append(probe)

    # append a module-level import without interfering with __future__ imports
    def instrument(path):
        path.write_text(path.read_text() + f"\nimport sglang.srt.{probe.stem} as _gw\n")

    for f in (model, runner):
        instrument(f)

    def before(f, anchor, lines):
        replace(f, anchor, lines + anchor)

    def after(f, anchor, lines):
        replace(f, anchor, anchor + lines)

    after(
        runner,
        "        self.backend = resolve_decode_backend(self)\n",
        "        _gw.init(model_runner)\n",
    )
    begin = (
        "            _gw.begin(self.backend, self._replay_graph_key, "
        "forward_batch, self.model_runner.forward_pass_id)\n"
    )
    if kind == "scout":
        before(
            runner,
            "            if self._c4_timing is not None and forward_batch.forward_mode.is_decode():\n",
            begin,
        )
    else:
        before(
            runner,
            "            output = self.backend.replay(self._replay_graph_key, forward_batch)\n",
            begin,
        )
    before(
        runner,
        "            if shared_read_ends is SharedReadEnds.IN_REPLAY:\n",
        "            _gw.finish()\n",
    )
    if kind == "scout":
        patch_callback(srt, attn, changed, instrument, before)
    if edges:
        before(
            runner,
            "            if not self.backend.prepare_replay(forward_batch):\n",
            "            _gw.load(forward_batch)\n",
        )
        after(runner, "            def run_once():\n", "                _gw.tick(2)\n")
        before(
            runner,
            "                    out = forward(\n",
            "                    _gw.tick(7)\n",
        )
        after(
            runner,
            "                        capture_hook(self, out, forward_batch, num_tokens)\n",
            "                    _gw.tick(12)\n",
        )
        if kind == "scout":
            metadata = attn.with_name("metadata.py")
            instrument(metadata)
            changed.append(metadata)
            call = (
                "            self.cpu_indexer.prepare(\n"
                "                self.page_table, self.compressed_seq_lens, cpu_write_locs\n"
                "            )\n"
            )
            # The eager decorator ends segment 1 and opens segment 2 at this call.
            replace(
                metadata,
                call,
                "            _gw.tick(3)\n" + call + "            _gw.tick(6)\n",
            )
        before(
            model, "        output = self.logits_processor(\n", "        _gw.tick(10)\n"
        )
        after(
            model,
            "            output.hidden_states_token_indices = token_indices\n",
            "        _gw.tick(11)\n",
        )
    else:
        instrument(attn)
        patch_indexer(model, attn, kind, before, after)

    # Keep the original A and F positions. In edge mode record just the first
    # A and final F, using different slots for the two execution routes.
    guard = "self.indexer is not None and forward_batch.forward_mode.is_decode()"
    before(
        model,
        "        if enable_multi_stream:\n            # Multi-stream path always fuses cache write into the K kernel,\n",
        f"        if self.layer_id == 2 and {guard}:\n            _gw.tick(8 if enable_multi_stream else 14)\n"
        if edges
        else f"        if {guard}:\n            _gw.mark(self.layer_id, 0)\n",
    )
    before(
        model,
        "        if unified_fp8_prefill and is_cp_active(forward_batch):\n",
        f"        if self.layer_id == 42 and {guard}:\n            _gw.tick(9 if enable_multi_stream else 15)\n"
        if edges
        else f"        if {guard}:\n            _gw.mark(self.layer_id, 5)\n",
    )
    for f in changed:
        compile(f.read_text(), str(f), "exec")


def patch_indexer(model, attn, kind, before, after):
    guard = "self.indexer is not None and forward_batch.forward_mode.is_decode()"
    after(
        model,
        "        current_stream.wait_stream(stream_kv)\n        current_stream.wait_stream(stream_compressor)\n",
        f"        if {guard}:\n            _gw.mark(self.layer_id, 1)\n",
    )
    after(
        model,
        "            use_npu_cp_full_metadata = use_cp and _is_npu\n",
        f"            if {guard}:\n                _gw.mark(self.layer_id, 6)\n",
    )
    # C, D and E use the stream already running the real indexer and swap.
    if kind == "orig":
        before(
            attn,
            "        all_rows = slice(0, _c4sl.shape[0])\n",
            "        if hisparse_decode:\n            _gw.mark(c4_indexer.layer_id, 2)\n",
        )
    else:
        before(
            attn,
            "                if gpu_first:\n                    self._score_c4_indexer_on_device(\n",
            "                if hisparse_decode and graph_mode == 'in_graph':\n"
            "                    if gpu_first:\n"
            "                        _gw.mark(c4_indexer.layer_id, 7)\n"
            "                    elif prediction is not None and prediction.mailbox_slot is not None:\n"
            "                        _gw.mark(c4_indexer.layer_id, 2)\n",
        )
    before(
        attn,
        "                core_metadata.c4_sparse_page_indices = (\n                    hisparse_coordinator.swap_in_selected_pages(\n",
        "                _gw.mark(c4_indexer.layer_id, 3)\n",
    )
    before(
        attn,
        "            else:\n                # flash_mla C4 attention requires int32 page indices.\n",
        "                _gw.mark(c4_indexer.layer_id, 4)\n",
    )


def patch_callback(srt, attn, changed, instrument, before):
    cpu = attn.with_name("cpu_indexer.py")
    bcg = (
        srt
        / "model_executor/runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py"
    )
    changed += [cpu, bcg]
    instrument(cpu)
    instrument(bcg)
    anchor = "                    self._break_fns[i]()\n"
    replace(
        bcg,
        anchor,
        "                    _gw.event('enter')\n"
        + anchor
        + "                    _gw.event('exit')\n",
    )
    anchor = (
        "            torch.get_device_module(sync_device).current_stream(\n"
        "                sync_device\n            ).synchronize()\n"
    )
    replace(
        cpu,
        anchor,
        "            _gw.event('copy')\n" + anchor + "            _gw.wait_done()\n",
    )
    before(
        cpu,
        "        if ws_step is not None:\n            assert self._gpu_first_spec is not None\n",
        "        _gw.event('ready')\n",
    )


def setup(edges=False):
    check(
        hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA,
        "请使用同一提交中的 scoutindex_g_match.py",
    )
    import scoutindex_g_match as m

    # Repeated calls (including mode switches in offline checks) must never
    # instrument the same snapshot twice.
    snapshot, log_paths = unwrap(m.snapshot), unwrap(m.g.log_paths)

    @wraps(snapshot)
    def with_probe(dst, kind, orig_repo):
        src = snapshot(dst, kind, orig_repo)
        patch(src, kind, edges)
        return src

    @wraps(log_paths)
    def log_files(a):
        return log_paths(a) + list(a.d_logs.glob("window-rank*-pid*.jsonl"))

    m.snapshot = with_probe
    m.g.log_paths = log_files
    return m


def partition(marks, first, scout):
    check(
        len(marks) == 8 and all(isinstance(t, int) and t >= 0 for t in marks),
        "无效设备时间戳",
    )
    a, b, c, d, e, f, single, bootstrap = marks
    check(bool(b) != bool(single), "多流分支与单流分支标记异常")
    check(
        bool(bootstrap) == (scout and first) and bool(c) != bool(bootstrap),
        "未命中首层 GPU 及后续 20 层预期路径",
    )
    route = "multi" if b else "single"
    b, c = b or single, c or bootstrap
    check(0 < a <= b <= f and a <= c <= d <= e <= f, f"CSA 时间戳不满足流依赖 {marks}")
    # Clip the actual indexer intervals at the main-stream landmark B.
    # Clipping before summing avoids counting overlapping work twice.
    cuts = (a, b, max(b, c), max(b, d), max(b, e), f)
    result = {k: (v - u) * 1e-6 for k, u, v in zip(PARTS, cuts, cuts[1:])}
    result.update(
        window_ms=(f - a) * 1e-6,
        window_except_swap_ms=((d - a) + (f - e)) * 1e-6,
        after_b_ms=(f - b) * 1e-6,
        select_span_ms=(d - c) * 1e-6,
        swap_span_ms=(e - d) * 1e-6,
        select_swap_span_ms=(e - c) * 1e-6,
        select_clipped_ms=max(0, min(b, d) - c) * 1e-6,
        swap_clipped_ms=max(0, min(b, e) - d) * 1e-6,
    )
    return route, result


def analyze_sample(raw, kind, bs, seed, bucket):
    scout = kind == "scout"
    check(
        raw["backend"] == BACKENDS[kind]
        and raw["bucket"] == bucket
        and raw["bs"] == bs,
        "图后端、图大小或实际 BS 不符合预期",
    )
    check(
        raw["breaks"] == int(scout)
        and raw["hits"] == (["enter", "copy", "ready", "exit"] if scout else []),
        f"断点数或回调顺序变化 {raw['breaks']} {raw['hits']}",
    )
    head = {
        "kind": kind,
        "bs": bs,
        "seed": seed,
        "forward": raw["forward"],
        "rank": raw["rank"],
    }
    layers = []
    ids = sorted(map(int, raw["layers"]))
    check(len(ids) == 21, f"预期 21 个 CSA，实测 {ids}")
    previous = 0
    for i, layer in enumerate(ids):
        stamps = raw["layers"][str(layer)]
        route, intervals = partition(stamps, i == 0, scout)
        check(stamps[0] >= previous, "不同 CSA 窗口发生重叠")
        # All differences use integer globaltimer values from one GPU. The
        # first CSA has no preceding CSA in this replay.
        bounds = {
            "prev_layer": None,
            "between_csa_ms": None,
            "csa_finish_interval_ms": None,
        }
        if i:
            bounds.update(
                prev_layer=ids[i - 1],
                between_csa_ms=(stamps[0] - previous) * 1e-6,
                csa_finish_interval_ms=(stamps[5] - previous) * 1e-6,
            )
        previous = stamps[5]
        layers.append(dict(**head, layer=layer, route=route, **intervals, **bounds))
    modes = {x["route"] for x in layers}
    check(len(modes) == 1, "单次回放中 CSA 多流分支不一致")
    result = dict(**head, route=modes.pop(), breaks=raw["breaks"])
    for k in (
        "graph_ms",
        "callback_ms",
        "to_copy_ms",
        "after_copy_ms",
        "kick_ms",
        "host_wait_ms",
    ):
        v = float(raw[k]) if scout or k == "graph_ms" else 0.0
        check(math.isfinite(v) and v >= 0, f"无效 {k}")
        result[k] = v
    result["first_ms"] = layers[0]["window_ms"]
    for k in intervals:
        result["later_ms" if k == "window_ms" else k] = sum(r[k] for r in layers[1:])
    result["other_ms"] = (
        result["graph_ms"]
        - result["callback_ms"]
        - result["first_ms"]
        - result["later_ms"]
    )
    check(result["other_ms"] >= 0, "回放范围小于子区间总时长")
    result["between_csa_ms"] = sum(r["between_csa_ms"] for r in layers[1:])
    result["csa_finish_interval_ms"] = sum(
        r["csa_finish_interval_ms"] for r in layers[1:]
    )
    # The CUDA event pair has no shared epoch with globaltimer. Only the
    # combined head + tail residual can be recovered. Keep its sign.
    first_a = raw["layers"][str(ids[0])][0]
    result["edges_ms"] = (
        result["graph_ms"] - result["callback_ms"] - (previous - first_a) * 1e-6
    )
    check(
        abs(result["between_csa_ms"] + result["edges_ms"] - result["other_ms"]) < 1e-6
        and abs(
            result["between_csa_ms"]
            + result["later_ms"]
            - result["csa_finish_interval_ms"]
        )
        < 1e-6,
        "跨 CSA 区间分解未闭合",
    )
    return result, layers


def matched_periods(folder, graphs, good, events):
    """Compare GPU and host periods bounded by the same two stable launches."""
    launch = {g["model_forward"]: g["scheduler_forward"] for g in graphs}
    start, stop = launch[good[0]], launch[good[-1]]
    count = stop - start
    check(
        count > 0 and all(launch[b] > launch[a] for a, b in itertools.pairwise(good)),
        "采样顺序与发批顺序不符",
    )
    (trace,) = folder.glob("decode-pid*.jsonl")
    times = {}
    with trace.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["event"] == "decode" and r["scheduler_forward"] in (start, stop):
                    times[r["scheduler_forward"]] = r["time_ns"]
    check(len(times) == 2 and times[stop] > times[start], "发批时间戳缺失或逆序")
    periods = []
    for rank in range(4):
        starts = []
        for fid in good:
            layers = events[fid, rank]["layers"]
            starts.append(layers[min(layers, key=int)][0])
        check(
            all(b > a for a, b in itertools.pairwise(starts)),
            "同一 GPU 的首个 CSA 时间戳逆序",
        )
        periods.append((starts[-1] - starts[0]) * 1e-6 / count)
    return {
        "period_intervals": count,
        "matched_gpu_period_ms": mean(periods),
        "matched_dispatch_period_ms": (times[stop] - times[start]) * 1e-6 / count,
    }


def read_events(folder, wanted):
    events = {}
    for file in folder.glob("window-rank*-pid*.jsonl"):
        with file.open(encoding="utf8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = r["forward"], r["rank"]
                if key[0] in wanted:
                    check(
                        key not in events and key[1] in range(4),
                        f"重复或无效记录 {key}",
                    )
                    events[key] = r
    return events


def complete_samples(folder, graphs, kind, bs, seed, bucket):
    fids = [x["model_forward"] for x in graphs]
    check(
        all(type(x) is int for x in fids) and len(set(fids)) == len(fids),
        "模型 forward 不唯一",
    )
    wanted = {x for x in fids if x % 17 == 2}
    events = read_events(folder, wanted)
    good = sorted(fid for fid in wanted if all((fid, k) in events for k in range(4)))
    check(len(good) >= 5, f"{folder} 稳定窗口完整 TP4 样本只有 {len(good)} 个")
    by_rank, layers = [], []
    for fid in good:
        for rank in range(4):
            s, l = analyze_sample(events[fid, rank], kind, bs, seed, bucket)
            by_rank.append(s)
            layers.extend(l)
    types = {r["route"] for r in by_rank}
    check(
        len(types) == 1 and len({r["layer"] for r in layers}) == 21,
        "层号或多流分支发生变化",
    )
    trial = {
        "kind": kind,
        "bs": bs,
        "seed": seed,
        "bucket": bucket,
        "route": types.pop(),
        "eligible": len(wanted),
        "complete": len(good),
        "breaks": by_rank[0]["breaks"],
    }
    trial.update(matched_periods(folder, graphs, good, events))
    # Arithmetic means preserve the partition. The median of paired differences
    # is also reported separately, but its component medians need not sum.
    for k in by_rank[0]:
        if k.endswith("_ms"):
            trial[k] = mean(r[k] for r in by_rank)
            tp_means = [
                mean(r[k] for r in by_rank[i : i + 4])
                for i in range(0, len(by_rank), 4)
            ]
            trial[k + "_p50"] = median(tp_means)
            trial[k + "_p95"] = pct95(tp_means)
    return trial, by_rank, layers


def edge_stamps(raw, kind, bs, bucket):
    """Validate one row, mapping single and multi to common A2, F42 landmarks."""
    scout = kind == "scout"
    check(
        raw["backend"] == BACKENDS[kind]
        and raw["bucket"] == bucket
        and raw["bs"] == bs
        and raw["breaks"] == int(scout)
        and raw["hits"] == (["enter", "copy", "ready", "exit"] if scout else []),
        "首尾诊断配置或回调不符",
    )
    stamps = raw["stamps"]
    check(
        len(stamps) == 16 and all(type(t) is int and t >= 0 for t in stamps),
        "无效首尾时间戳",
    )
    t = stamps[:14]
    if t[8:10] == [0, 0]:
        t[8:10] = stamps[14:]
        route = "single"
    else:
        check(stamps[14:] == [0, 0], "首尾 CSA 分支不一致")
        route = "multi"
    if not scout:
        check(t[3:7] == [0] * 4, "原版出现断点标记")
        # Full graph has no break. Attribute entry -> model to metadata.
        t[3:7] = [t[2]] * 4
    check(t[0] > 0 and t == sorted(t), f"首尾缺失或逆序 {t}")
    check(
        0 < raw["begin_ns"] <= raw["end_ns"]
        and 0 <= (raw["wait_ns"] if scout else 0) <= raw["end_ns"] - raw["begin_ns"],
        "主机时间戳异常",
    )
    return route, t


def edge_period(t, nxt):
    """One main stream, one device, two adjacent replays. Subtract before casting."""
    check(t[13] <= nxt[0], "相邻回放时间戳重叠")
    head = (t[8] - t[1]) - (t[5] - t[4])
    tail = t[13] - t[9]
    ns = {
        "matched_gpu_period_ms": nxt[1] - t[1],
        "replay_ms": t[13] - t[1],
        "head_ms": head,
        "entry_ms": t[2] - t[1],
        "metadata_ms": (t[3] - t[2]) + (t[7] - t[6]),
        "to_callback_ms": t[4] - t[3],
        "resume_ms": t[6] - t[5],
        "pre_csa_ms": t[8] - t[7],
        "callback_ms": t[5] - t[4],
        "csa_span_ms": t[9] - t[8],
        "tail_ms": tail,
        "post_csa_ms": t[10] - t[9],
        "logits_ms": t[11] - t[10],
        "graph_tail_ms": t[12] - t[11],
        "return_ms": t[13] - t[12],
        "edges_ms": head + tail,
        "between_replays_ms": nxt[1] - t[13],
        "post_to_load_ms": nxt[0] - t[13],
        "next_load_ms": nxt[1] - nxt[0],
    }
    check(
        sum(ns[k] for k in EDGE_PARTS) == ns["replay_ms"]
        and ns["replay_ms"] + ns["between_replays_ms"] == ns["matched_gpu_period_ms"],
        "连续周期分解未闭合",
    )
    return {k: v * 1e-6 for k, v in ns.items()}


def edge_samples(folder, graphs, kind, bs, seed, bucket):
    # Exactly the same 128 intervals as trial()'s center_step_ms. Never
    # interpolate a missing row or bridge two non-consecutive replays.
    start = (len(graphs) - 129) // 2
    center = graphs[start : start + 129]
    fids = [g["model_forward"] for g in center]
    check(
        len(fids) == 129
        and all(type(fid) is int for fid in fids)
        and all(b == a + 1 for a, b in itertools.pairwise(fids)),
        "需要连续的 129 次回放",
    )
    events = read_events(folder, set(fids))
    check(
        len(events) == 129 * 4,
        f"{folder} 居中窗口缺少 TP4 记录，实得 {len(events)}/516",
    )
    stamps, routes = {}, set()
    for key, r in events.items():
        route, stamps[key] = edge_stamps(r, kind, bs, bucket)
        routes.add(route)
    check(len(routes) == 1, "居中窗口 CSA 分支发生变化")
    case = {
        "kind": kind,
        "bs": bs,
        "seed": seed,
        "bucket": bucket,
        "route": routes.pop(),
    }
    by_rank, steps = [], []
    for fid, after in itertools.pairwise(fids):
        peers = []
        for rank in range(4):
            r, nxt = events[fid, rank], events[after, rank]
            values = edge_period(stamps[fid, rank], stamps[after, rank])
            check(r["end_ns"] <= nxt["begin_ns"], "主机回放逆序")
            values.update(
                host_wait_ms=r.get("wait_ns", 0) * 1e-6,
                host_replay_ms=(r["end_ns"] - r["begin_ns"]) * 1e-6,
                host_between_ms=(nxt["begin_ns"] - r["end_ns"]) * 1e-6,
            )
            peers.append(
                {
                    **case,
                    "forward": fid,
                    "rank": rank,
                    "log_io": int(r["copied"] or nxt["logged"]),
                    **values,
                }
            )
        by_rank.extend(peers)
        step = {**case, "forward": fid, "log_ranks": sum(p["log_io"] for p in peers)}
        for k in values:
            step[k] = mean(p[k] for p in peers)
        # Only host monotonic timestamps have a common epoch across local TP ranks.
        for key in ("begin", "end"):
            times = [events[fid, i][key + "_ns"] for i in range(4)]
            step[f"host_{key}_spread_ms"] = (max(times) - min(times)) * 1e-6
        steps.append(step)
    trial = {
        **case,
        "complete": len(steps),
        "log_steps": sum(s["log_ranks"] > 0 for s in steps),
    }
    for k in steps[0]:
        if k.endswith("_ms"):
            vals = [s[k] for s in steps]
            trial[k] = mean(vals)
            trial[k + "_p50"] = median(vals)
            trial[k + "_p95"] = pct95(vals)
    return trial, by_rank, steps


def interval_summary(details):
    """Average complete TP4 samples within each seed before pairing the two versions."""
    valid = [r for r in details if r["prev_layer"] is not None]
    result = []
    for (bs, prev, layer), batch in groups(valid, "bs", "prev_layer", "layer").items():
        seeds = groups(batch, "seed")
        check(len(seeds) == 3, "相邻 CSA 区间缺少配对")
        for metric in ("between_csa_ms", "window_ms", "csa_finish_interval_ms"):
            row = {"bs": bs, "from_layer": prev, "to_layer": layer, "metric": metric}
            deltas = []
            for (seed,), pair in seeds.items():
                by_kind = {
                    kind: mean(r[metric] for r in samples)
                    for (kind,), samples in groups(pair, "kind").items()
                }
                check(set(by_kind) == set(BACKENDS), "相邻 CSA 区间缺少对照组")
                delta = by_kind["scout"] - by_kind["orig"]
                row[f"delta_{seed}"] = delta
                deltas.append(delta)
            row.update(
                delta_mean=mean(deltas),
                delta_median=median(deltas),
                positive=sum(x > 0 for x in deltas),
            )
            result.append(row)
    return result


def report(m, root):
    cfg = m.g.read(root / "config.json")
    check(
        cfg.get("probe") in ("window-v1", "edges-v1")
        and cfg["seed_order"] == [64, 96]
        and cfg["order"] in (["orig", "scout"], ["scout", "orig"]),
        "需要窗口诊断输出目录",
    )
    edges = cfg["probe"] == "edges-v1"
    samples = edge_samples if edges else complete_samples
    trials, ranks, details = [], [], []
    plans = {}
    for kind, backend in BACKENDS.items():
        parent = root / kind
        plan = m.g.read(parent / "plan.json")
        m.verify_plan(plan, cfg, kind, False)
        plans[kind] = plan
        for j in plan["jobs"]:
            r, graphs = m.trial(parent, plan, j, kind)
            check(
                r["status"] == "ok" and r["backend"] == backend,
                f"无合格主窗口 {r}",
            )
            sample, by_rank, extra = samples(
                parent / j["case"], graphs, kind, r["bs"], r["seed"], r["bucket"]
            )
            if edges:
                sample["matched_dispatch_period_ms"] = r["center_step_ms"]
            for k in ("step_ms", "center_step_ms", "tpot_mean_ms", "tpot_p95_ms"):
                sample["diagnostic_" + k] = r[k]
            trials.append(sample)
            ranks.extend(by_rank)
            details.extend(extra)

    def normalized(plan):
        jobs = []
        for j in plan["jobs"]:
            cmd = list(j["cmd"])
            cmd[cmd.index("--output-file") + 1] = "bench.jsonl"
            jobs.append({**j, "cmd": cmd})
        return plan["services"][0]["cmd"], jobs

    check(normalized(plans["orig"]) == normalized(plans["scout"]), "启动参数或请求不同")
    if edges:
        save(root / "steps.csv", details)
    else:
        sets = {
            kind: {r["layer"] for r in details if r["kind"] == kind}
            for kind in BACKENDS
        }
        check(
            sets["orig"] == sets["scout"] and len(sets["orig"]) == 21,
            "两版 CSA 层号不匹配",
        )
        save(root / "layers.csv", details)
        save(root / "intervals.csv", interval_summary(details))
    save(root / "trials.csv", trials)
    save(root / "ranks.csv", ranks)
    metrics = [k for k in trials[0] if k.endswith("_ms")]
    paired = []
    for (bs, seed), batch in groups(trials, "bs", "seed").items():
        check([x["kind"] for x in batch] == ["orig", "scout"], f"配对不完整 {seed}")
        x, y = batch
        check(x["bucket"] == y["bucket"], "同 seed 的图大小不同")
        rec = {
            "bs": bs,
            "seed": seed,
            "orig_route": x["route"],
            "scout_route": y["route"],
            "orig_n": x["complete"],
            "scout_n": y["complete"],
        }
        for k in metrics:
            rec[k] = y[k] - x[k]
        if edges:
            check(
                abs(
                    sum(rec[k] for k in EDGE_PARTS)
                    + rec["between_replays_ms"]
                    - rec["matched_gpu_period_ms"]
                )
                < 1e-5,
                "首尾配对分解未闭合",
            )
        else:
            check(
                abs(sum(rec[k] for k in GRAPH_PARTS) - rec["graph_ms"]) < 1e-5
                and abs(sum(rec[k] for k in PARTS) - rec["later_ms"]) < 1e-5,
                "分解未闭合",
            )
        paired.append(rec)
    save(root / "paired.csv", paired)
    print("仅作含标记的同批量诊断。差值为 ScoutIndex 减原版，单位 ms。")
    summary = []
    for (bs,), pairs in groups(paired, "bs").items():
        check(len(pairs) == 3, "缺少配对")
        routes = {(r["orig_route"], r["scout_route"]) for r in pairs}
        check(len(routes) == 1, "不同 seed 的执行分支变化")
        a, b = routes.pop()
        print(f"BS={bs} orig={a}, scout={b}")
        if edges:
            print(
                "居中 128 个连续间隔，依次核对图头、回调、A2 至 F42、图尾和回放间隔。"
            )
        elif (a, b) != ("multi", "multi"):
            print(
                "先比较完整窗口。用各版的 select_clipped_ms、swap_clipped_ms 核查 B 点裁剪，不能仅凭路线推断重叠。"
            )
        for k in metrics:
            d = [p[k] for p in pairs]
            row = {
                "bs": bs,
                "metric": k,
                "orig_route": a,
                "scout_route": b,
                "orig_mean": mean(
                    t[k] for t in trials if t["bs"] == bs and t["kind"] == "orig"
                ),
                "scout_mean": mean(
                    t[k] for t in trials if t["bs"] == bs and t["kind"] == "scout"
                ),
                "delta_mean": mean(d),
                "delta_median": median(d),
                "positive": sum(v > 0 for v in d),
            }
            summary.append(row)
            print(
                f"  {k:25s} 均值差 {mean(d):+.4f}  配对中位数 {median(d):+.4f}  正向 {row['positive']}/3"
            )
    save(root / "summary.csv", summary)
    print(
        "只有 delta_mean 的互斥分项可相加。host_wait_ms 是主机阻塞，不能计入 GPU 分解。"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    audit_p = sub.add_parser("audit", help="离线核查旧的 g-match-offline/ranks.csv")
    audit_p.add_argument("folder", type=Path)
    audit_p.add_argument(
        "--diag",
        type=Path,
        help="原始 g-match-diag 目录，可额外按同一步同层检查 Gather",
    )
    audit_p.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("folder", type=Path)
    for name in ("check", "run"):
        p = sub.add_parser(name)
        p.add_argument("--orig-repo", type=Path, default=Path.cwd())
        p.add_argument(
            "--edges", action="store_true", help="连续测量图头、图尾和回放间隔"
        )
        if name == "run":
            p.add_argument("--model", default=os.getenv("MODEL_PATH"))
            p.add_argument("--bs", type=int, choices=(64, 96), default=96)
            p.add_argument("--out", required=True, type=Path)
            p.add_argument("--node-map", default="0,0,1,1")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.action == "audit":
        return audit(args.folder, args.out, args.diag)
    m = setup(getattr(args, "edges", False))
    if args.action == "report":
        return report(m, args.folder)
    if args.action == "check":
        for kind, rev in m.REF.items():
            with tempfile.TemporaryDirectory(prefix="window-check-") as d:
                m.snapshot(Path(d), kind, args.orig_repo)
                print(kind, rev, "临时源码插桩和语法检查通过")
        return
    check(args.model, "需要 MODEL_PATH 或 --model")
    check(
        len(args.node_map.split(",")) == 4
        and all(n.isdigit() for n in args.node_map.split(",")),
        "NUMA 映射需要四项",
    )
    args.out = args.out.resolve()
    cfg = {
        "mode": "windows",
        "probe": "edges-v1" if args.edges else "window-v1",
        "model": args.model,
        "node_map": args.node_map,
        "bs": [args.bs],
        "seed_order": [64, 96],
        "allocation": m.g.allocation(),
        "order": ["scout", "orig"] if args.reverse else ["orig", "scout"],
    }
    if not args.dry_run:
        cfg["devices"] = m.device_info()
        args.out.mkdir(parents=True, exist_ok=False)
        m.g.dump(args.out / "config.json", cfg)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    for kind in cfg["order"]:
        m.execute(args, cfg, kind)
    if not args.dry_run:
        report(m, args.out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"诊断失败 {exc}")
