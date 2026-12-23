#!/usr/bin/env python3
"""Stage G matched BS, original HiSparse vs ScoutIndex P1 with prefetch disabled.

Run from the repository root. Uses only the standard library and
the existing Stage G driver. No checkout, no changes to tracked files.
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from statistics import median

ROOT = Path.cwd()
KERNELS = ROOT / "benchmark/kernels"
if not (KERNELS / "scoutindex_p1_g.py").is_file():
    sys.exit("请在含 benchmark/kernels/scoutindex_p1_g.py 的仓库根目录运行")
sys.path.insert(0, str(KERNELS))
import analyze_c4_timing as timing
import scoutindex_p1_g as g

REF = {
    "orig": "36ab1bb121226396dcf2055f35d8c3e1b4e8d213",
    "scout": "f233fde997b0890fe8724cbaea44d355efd726c4",
}
HERE = Path(__file__).resolve()
OL, CAP, SEED, REPEATS = 512, 290, 11000, 3
KEYS = ("tpot_mean_ms", "tpot_p95_ms", "step_ms", "step_p95_ms", "d_tok_s")
TRACE = "sglang.srt.managers.scheduler_components.c4_decode_stats"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def insert(path, anchor, extra):
    s = path.read_text()
    require(s.count(anchor) == 1, f"找不到唯一的统计插入点 {path} {anchor!r}")
    path.write_text(s.replace(anchor, anchor + extra))


def snapshot(dst, kind, orig_repo):
    """Extract the pinned server source and install the same host trace on both."""
    repo = orig_repo if kind == "orig" else ROOT
    rev = REF[kind]
    archive = dst / "server.tar"
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "--format=tar",
            "--output",
            str(archive),
            rev,
            "python/sglang",
        ],
        check=True,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(dst)], check=True)
    srt = dst / "python/sglang/srt"
    sched = srt / "managers/scheduler.py"
    decode = srt / "disaggregation/decode.py"
    runner = srt / "model_executor/runner/decode_cuda_graph_runner.py"
    tracer = srt / "managers/scheduler_components/c4_decode_stats.py"
    if kind == "orig":
        insert(
            sched,
            "        self.disaggregation_mode = DisaggregationMode(get_disagg().disaggregation_mode)\n",
            f"        from {TRACE} import C4DecodeStats\n"
            "        self.c4_decode_stats = C4DecodeStats.maybe_create()\n",
        )
        insert(
            sched,
            "        batch.after_idle_gap = self._sched_idled\n        self._sched_idled = False\n",
            "        stats = getattr(self, 'c4_decode_stats', None)\n"
            "        if stats is not None and batch.forward_mode.is_decode():\n"
            "            stats.launch(self, batch)\n",
        )
        insert(
            decode,
            '        set_time_batch(can_run_list, "set_forward_entry_time")\n',
            "        stats = getattr(self, 'c4_decode_stats', None)\n"
            "        if stats is not None:\n"
            "            stats.admitted(can_run_list)\n",
        )
    # Reuse identical trace/wait definitions. The original allocator does not
    # have shared_blocks, and neither run needs allocator sampling here.
    src = git(
        ROOT,
        "show",
        REF["scout"]
        + ":python/sglang/srt/managers/scheduler_components/c4_decode_stats.py",
    ).decode()
    prefix, sep, _ = src.partition(
        "        coordinator = scheduler.hisparse_coordinator"
    )
    require(sep, "统计源码版本不符")
    src = prefix.replace(
        "from sglang.srt.layers.attention.dsv4.decode_config import c4_decode_stats_dir",
        """from sglang.srt.runtime_context import get_disagg

_step = None

def c4_decode_stats_dir():
    if get_disagg().disaggregation_mode == "decode":
        return os.environ.get("MATCH_DECODE_DIR")
""",
    )
    src += """
        global _step
        _step = (self, batch.forward_iter)
        self._write(record)


def record_replay(key, fb, backend, runner):
    global _step
    if _step is None or not fb.forward_mode.is_decode():
        return
    stats, forward = _step
    _step = None
    stats._write(dict(event="graph", scheduler_forward=forward, raw_bs=fb.batch_size,
                      bucket=key.size, backend=type(backend).__name__,
                      model_forward=getattr(runner, "forward_pass_id", None),
                      revision=REVISION))
"""
    tracer.write_text(src + "\nREVISION = " + repr(rev) + "\n")
    insert(
        runner,
        "            if not self.backend.prepare_replay(forward_batch):\n"
        "                self.load_batch(forward_batch, pp_proxy_tensors)\n",
        f"            from {TRACE} import record_replay\n"
        "            record_replay(self._replay_graph_key, forward_batch, self.backend, self.model_runner)\n",
    )
    for path in (sched, decode, runner, tracer):
        compile(path.read_text(), str(path), "exec")
    return dst / "python"


def client():
    """Same client code on both sides. The fake handoff token is RID-dependent."""
    from sglang.benchmark import serving

    sys.argv.pop(1)
    require("--fake-prefill" in sys.argv, "仅用于阶段 G")
    n = int(sys.argv[sys.argv.index("--num-prompts") + 1])
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    get_data, send = serving.get_dataset, serving.ASYNC_REQUEST_FUNCS["sglang"]

    def rid(i):
        return f"47504731{seed:08x}{i:016x}"

    expected = {rid(i) for i in range(n + 1)}
    seen = set()

    def dataset(*args, **kwargs):
        rows = get_data(*args, **kwargs)
        require(len(rows) == n, "工作负载行数有误")
        return [
            replace(
                r, extra_request_body={**(r.extra_request_body or {}), "rid": rid(i)}
            )
            for i, r in enumerate(rows, 1)
        ]

    async def request(request_func_input, pbar=None):
        body = dict(request_func_input.extra_request_body or {})
        if not seen and request_func_input.output_len == 32:
            body["rid"] = rid(0)
        require(
            body.get("rid") in expected and body["rid"] not in seen,
            "请求 RID 缺失或重复",
        )
        seen.add(body["rid"])
        return await send(
            request_func_input=replace(request_func_input, extra_request_body=body),
            pbar=pbar,
        )

    serving.get_dataset = dataset
    serving.ASYNC_REQUEST_FUNCS["sglang"] = request
    serving.cli_main()
    require(seen == expected, "未提交预热和全部固定请求 ID")


def make_plan(cfg, kind, out, python_path, layers=False):
    a = argparse.Namespace(
        model=cfg["model"],
        out=out,
        cap=CAP,
        bs=cfg["bs"],
        stage="G",
        action="run",
        fixed_rids=False,
        common=32512,
        ol=[OL],
        trace="layers" if layers else "scheduler",
        repeat=REPEATS,
        seed=SEED,
        variant="p1",
        model_timing=False,  # C4 handoff timers only. No per-model GPU marks.
        kv_prefetch=0,
        prefetch_mode="legacy",
        threads=20,
        node_map=cfg["node_map"],
        every=17,
        trim=32,
        window=128,
        timeout=3600,
        startup_timeout=2400,
    )
    p = g.make_plan(a)
    p["revision"] = REF[kind]
    p["variant"] = "orig" if kind == "orig" else "p1"
    p["probe_rid"] = "47504731-seed-row-v1"
    (spec,) = p["services"]
    env = spec["env"]
    if kind == "orig":
        # No CPU indexing environment for orig. Its original pool ignores
        # unrecognized shared sizing fields in the common HiSparse config.
        spec["env"] = env = {
            "CUDA_VISIBLE_DEVICES": env["CUDA_VISIBLE_DEVICES"],
            "SGLANG_AUTO_NUMA_BIND": "0",
            "SGLANG_DEBUG_HISPARSE_SKIP_IO": "0",
        }
    env["MATCH_DECODE_DIR"] = str(a.d_logs)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(python_path), os.getenv("PYTHONPATH")])
    )
    spec["cmd"] += ["--random-seed", "11000"]
    require(env["CUDA_VISIBLE_DEVICES"] == cfg["allocation"], "gpuq 分配发生变化")
    for job in p["jobs"]:
        require(
            job["cmd"][1:3] == ["-m", "sglang.benchmark.serving"],
            "请检查 P1 客户端版本",
        )
        job["cmd"][1:3] = [str(HERE), "_client"]
        # Preserve seed pairing if a diagnostic run keeps only one BS.
        idx = cfg.get("seed_order", cfg["bs"]).index(job["target"])
        job["seed"] = (
            SEED + (job["rep"] - 1) * len(cfg.get("seed_order", cfg["bs"])) + idx
        )
        job["cmd"][job["cmd"].index("--seed") + 1] = str(job["seed"])
    return a, p


def device_info():
    probe = """import json,torch
if torch.cuda.device_count()!=4:
    raise RuntimeError('Expected exactly 4 visible GPUs')
print(json.dumps([dict(name=d.name,uuid=str(getattr(d,'uuid',''))) for d in
                  [torch.cuda.get_device_properties(i) for i in range(4)]]))"""
    return json.loads(subprocess.check_output([sys.executable, "-c", probe], text=True))


def execute(args, cfg, kind, layers=False):
    folder = args.out / kind
    with tempfile.TemporaryDirectory(prefix="g-match-") as tmp:
        src = snapshot(Path(tmp), kind, args.orig_repo)
        a, plan = make_plan(cfg, kind, folder, src, layers)
        (spec,) = plan["services"]
        print(kind, REF[kind][:10], a.trace, cfg["allocation"], flush=True)
        if args.dry_run:
            print(
                spec["cmd"], {k: v for k, v in spec["env"].items() if k != "PYTHONPATH"}
            )
            print([(j["target"], j["seed"]) for j in plan["jobs"]])
            return
        g.preflight([spec])
        a.d_logs.mkdir(parents=True)
        g.dump(folder / "plan.json", plan)
        children = []
        try:
            g.start(spec, a, children)
            for job in plan["jobs"]:
                g.healthy(children)
                g.run_trial(a, plan, job, children)
        finally:
            g.stop(children)


def verify_plan(p, cfg, kind, layers):
    (spec,) = p["services"]
    env = spec["env"]
    cmd = spec["cmd"]
    require(
        p["revision"] == REF[kind]
        and p["stage"] == "G"
        and p["cap"] == CAP
        and p["trace"] == ("layers" if layers else "scheduler")
        and p["variant"] == ("orig" if kind == "orig" else "p1")
        and p["model"] == cfg["model"]
        and p["probe_rid"] == "47504731-seed-row-v1"
        and not p["kv_prefetch"]
        and p["window"] == 128
        and p["trim"] == 32
        and spec["name"] == "D"
        and env["CUDA_VISIBLE_DEVICES"] == cfg["allocation"]
        and env["SGLANG_DEBUG_HISPARSE_SKIP_IO"] == "0",
        f"{kind} 参数或设备分配不符",
    )
    for k, v in (
        ("--tp-size", "4"),
        ("--disaggregation-mode", "decode"),
        ("--disaggregation-transfer-backend", "fake"),
        ("--random-seed", "11000"),
        ("--model-path", cfg["model"]),
        ("--max-running-requests", str(CAP)),
    ):
        require(cmd[cmd.index(k) + 1] == v, f"{kind} {k} 配置不符")
    if kind == "scout":
        for k, v in (
            ("C4_KV_PREFETCH", "0"),
            ("C4_MODEL_TIMING", "0"),
            ("C4_INDEX_GRAPH_MODE", "in_graph"),
            ("C4_FIRST_CSA_GPU", "1"),
            ("C4_LOCAL_PREDICTION", "1"),
            ("CPU_INDEXER_AMX", "1"),
            ("CPU_INDEXER_SHORT_LUT", "1"),
            ("CPU_INDEXER_PIPELINE", "1"),
            ("CPU_INDEXER_FUSED_QUERY", "1"),
            ("CPU_INDEXER_THREADS", "20"),
            ("CPU_INDEXER_NUMA_NODES", cfg["node_map"]),
        ):
            require(env["SGLANG_DSV4_" + k] == v, f"{kind} {k} 配置不符")
        require(
            env["SGLANG_INDEX_LAYER_AHEAD"] == "1"
            and env["SGLANG_DISABLE_DSV4_C4_INDEX_OFFLOAD"] == "0",
            "ScoutIndex 配置有误",
        )
    order = cfg.get("seed_order", cfg["bs"])
    expected = [
        (b, SEED + r * len(order) + order.index(b))
        for r in range(REPEATS)
        for b in cfg["bs"]
    ]
    require([(j["target"], j["seed"]) for j in p["jobs"]] == expected, "种子或档位不符")
    for j in p["jobs"]:
        require(
            j["ol"] == OL
            and j["clients"] == j["requests"] == j["target"]
            and j["case"] == f"wave-o{OL}-c{j['target']}-r{j['rep']}"
            and "_client" in j["cmd"]
            and "--fake-prefill" in j["cmd"]
            and j["cmd"][j["cmd"].index("--seed") + 1] == str(j["seed"]),
            "客户端计划不符",
        )


def trial(parent, p, j, kind):
    folder = parent / j["case"]
    result = g.analyze(folder, p, j)
    d = result["D"]
    r = dict(
        kind=kind, bs=j["target"], seed=j["seed"], case=j["case"], **g.compact(result)
    )
    require(d["trace_matched"], f"{folder} 准入数不匹配")
    require(
        all(math.isfinite(float(r[k])) and float(r[k]) > 0 for k in KEYS[:2]),
        f"{folder} 客户端缺少 TPOT 数据",
    )
    q = d["quiet_dispatch_estimate"]
    if not q:
        r["status"] = "no_stable_window"
        return r, []
    (log,) = folder.glob("decode-pid*.jsonl")
    with log.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = range(q["first_forward"], q["last_forward"] + 1)
    graphs = [
        x for x in rows if x["event"] == "graph" and x["scheduler_forward"] in ids
    ]
    launches = [
        x for x in rows if x["event"] == "decode" and x["scheduler_forward"] in ids
    ]
    require(
        [x["scheduler_forward"] for x in launches] == list(ids)
        and len(ids) >= 129
        and all(x["decode_bs"] == j["target"] for x in launches),
        "连续稳定窗口错误",
    )
    if [x["scheduler_forward"] for x in graphs] != list(ids):
        r["status"] = "missing_graph_replays"
        return r, []
    require(
        all(x["revision"] == REF[kind] and x["raw_bs"] == j["target"] for x in graphs),
        f"{folder} 运行版本或实际批量不符",
    )
    buckets = {x["bucket"] for x in graphs}
    backends = {x["backend"] for x in graphs}
    if len(buckets) != 1 or len(backends) != 1:
        r["status"] = "changing_graph"
        return r, []
    r.update(bucket=buckets.pop(), backend=backends.pop(), status="ok")
    # In addition to the original longest window, report an equal-duration
    # (in tokens) test on the central 128 intervals of each stable window.
    start = (len(ids) - 129) // 2
    r["center_step_ms"] = (
        launches[start + 128]["time_ns"] - launches[start]["time_ns"]
    ) / 128e6
    return r, graphs


def read_trials(root, cfg, kind, layers=False):
    parent = root / kind
    plan = g.read(parent / "plan.json")
    verify_plan(plan, cfg, kind, layers)
    rows = {}
    for j in plan["jobs"]:
        r, graphs = trial(parent, plan, j, kind)
        rows[(r["bs"], r["seed"])] = r
        if layers:
            require(r["status"] == "ok", f"诊断未跑满 {r}")
            diagnose_steps(parent, plan, j, graphs, r)
    g.write_csv(parent / "trials.csv", list(rows.values()))
    return plan, rows


def report(root):
    cfg = g.read(root / "config.json")
    require(cfg["mode"] == "main", "需要主测目录")
    a, orig = read_trials(root, cfg, "orig")
    b, scout = read_trials(root, cfg, "scout")

    def jobs(plan):
        for j in plan["jobs"]:
            c = j["cmd"].copy()
            c[c.index("--output-file") + 1] = "bench.jsonl"
            yield {**j, "cmd": c}

    require(
        a["services"][0]["cmd"] == b["services"][0]["cmd"]
        and list(jobs(a)) == list(jobs(b))
        and orig.keys() == scout.keys(),
        "两组启动参数、请求计划或种子不一致",
    )
    pairs = []
    groups = []
    for key, x in orig.items():
        y = scout[key]
        status = "ok"
        if x["status"] != "ok" or y["status"] != "ok":
            status = x["status"] + "/" + y["status"]
        elif x["bucket"] != y["bucket"]:
            status = "bucket_mismatch"
        z = {"bs": key[0], "seed": key[1], "status": status}
        for name, r in (("orig", x), ("scout", y)):
            for k in (
                "quiet_n",
                "at_target_pct",
                "bs_p50",
                "bs_peak",
                "limit",
                "bucket",
                "backend",
                *KEYS,
                "center_step_ms",
            ):
                z[name + "_" + k] = r.get(k)
        if status == "ok":
            for k in (*KEYS, "center_step_ms"):
                z["delta_" + k] = round(y[k] - x[k], 6)
            z["delta_tpot_pct"] = round(
                100 * (y["tpot_mean_ms"] / x["tpot_mean_ms"] - 1), 4
            )
        pairs.append(z)
    g.write_csv(root / "paired.csv", pairs)
    for bs in cfg["bs"]:
        rs = [r for r in pairs if r["bs"] == bs and r["status"] == "ok"]
        summary = {
            "bs": bs,
            "valid": len(rs),
            "planned": REPEATS,
            "decision": "incomplete",
        }
        if len(rs) == REPEATS:
            for k in (
                "orig_tpot_mean_ms",
                "scout_tpot_mean_ms",
                "delta_tpot_mean_ms",
                "delta_tpot_pct",
                "orig_tpot_p95_ms",
                "scout_tpot_p95_ms",
                "delta_tpot_p95_ms",
                "orig_step_ms",
                "scout_step_ms",
                "delta_step_ms",
                "delta_step_p95_ms",
                "delta_center_step_ms",
                "delta_d_tok_s",
            ):
                summary[k] = round(median(r[k] for r in rs), 5)
            positive = sum(
                r["delta_tpot_mean_ms"] > 0
                and r["delta_step_ms"] > 0
                and r["delta_center_step_ms"] > 0
                for r in rs
            )
            summary["joint_slower"] = positive
            if positive >= 2:
                summary["decision"] = "check_handoff"
            elif summary["delta_tpot_mean_ms"] > 0:
                summary["decision"] = "check_wave_or_noise"
            else:
                summary["decision"] = "no_consistent_mean_gap"
        groups.append(summary)
        print(json.dumps(summary, ensure_ascii=False))
    g.write_csv(root / "summary.csv", groups)
    print(
        "差值为 ScoutIndex 减原版，每轮配对后取中位数。仅 check_handoff 进入诊断，不能据此断言因果。"
    )
    return [r["bs"] for r in groups if r["decision"] == "check_handoff"]


def diagnose_steps(parent, plan, j, graphs, trial_row):
    folder = parent / j["case"]
    bs = j["target"]
    g.check_layers(timing, folder, plan, bs)
    groups, _ = timing.read_groups(folder, bs, 4, 3)
    forwards = {x["model_forward"] for x in graphs}
    chosen = [rs for rs in groups if rs[0]["forward"] in forwards]
    require(len(chosen) >= 5, f"{folder} 稳定窗口内不足 5 个完整 TP4 样本")
    events = []
    ranks = []
    values = []
    for rows in chosen:
        require(
            [x["rank"] for x in rows] == list(range(4))
            and rows[0]["bucket"] == trial_row["bucket"],
            "TP rank 或图大小不匹配",
        )
        values.append(timing.step_metrics(rows))
        for peers in zip(*(r["layers"][1:] for r in rows), strict=True):
            require(
                all(
                    x["amx"]
                    and x["predicted"]
                    and not x.get("prefetch_probe")
                    and x["short_lut"]
                    and x["pipelined"]
                    and x["fused_query"]
                    for x in peers
                ),
                "未走预期 P1 关闭预取路径",
            )
            event = {"forward": rows[0]["forward"], "layer": peers[0]["layer"]}
            for rank, x in enumerate(peers):
                entry = dict(
                    **event,
                    rank=rank,
                    service_ms=max(0.0, x["cpu_ms"] - x["q_wait_ms"]),
                )
                for field in (
                    "rows",
                    "slots",
                    "cpu_ms",
                    "q_wait_ms",
                    "score_ms",
                    "select_ms",
                    "d2h_ms",
                    "d2h_wait_ms",
                    "q_to_consumer_ms",
                    "gap_ms",
                    "tail_merge_ms",
                    "tp_gather_ms",
                    "swap_ms",
                ):
                    entry[field] = x[field]
                ranks.append(entry)
            for name in (
                "gap_ms",
                "d2h_wait_ms",
                "q_to_consumer_ms",
                "tail_merge_ms",
                "tp_gather_ms",
                "swap_ms",
            ):
                vals = [x[name] for x in peers]
                event["min_" + name] = min(vals)
                event["max_" + name] = max(vals)
            event["slow_service_rank"] = max(
                range(4), key=lambda k: peers[k]["cpu_ms"] - peers[k]["q_wait_ms"]
            )
            event["max_gap_rank"] = max(range(4), key=lambda k: peers[k]["gap_ms"])
            events.append(event)
    g.write_csv(folder / "handoff.csv", events)
    g.write_csv(folder / "ranks.csv", ranks)
    trial_row["stable_samples"] = len(chosen)
    for name in (
        "sum_layer_max_gap_ms",
        "max_rank_d2h_wait_ms",
        "max_rank_service_ms",
        "service_spread_ms",
        "max_rank_score_ms",
        "q_wait_ms",
        "select_ms",
        "d2h_ms",
        "max_rank_tail_merge_ms",
        "max_rank_tp_gather_ms",
        "max_rank_swap_ms",
        "max_rank_q_to_consumer_ms",
        "prepare_gap_ms",
    ):
        vals = [x[name] for x in values]
        trial_row[name + "_p50"] = round(median(vals), 6)
        trial_row[name + "_p95"] = round(g.quantile(vals, 0.95), 6)


def diagnostic_report(root):
    cfg = g.read(root / "config.json")
    require(cfg["mode"] == "layers", "需要诊断目录")
    _, trials = read_trials(root, cfg, "scout", True)
    summary = []
    for bs in cfg["bs"]:
        rs = [r for r in trials.values() if r["bs"] == bs]
        row = {"bs": bs}
        for k in rs[0]:
            if k.endswith(("_ms_p50", "_ms_p95")) and all(
                r.get(k) is not None for r in rs
            ):
                row[k] = round(median(r[k] for r in rs), 6)
        summary.append(row)
        print(json.dumps(row))
    g.write_csv(root / "handoff_summary.csv", summary)


def configure():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    for name in ("run", "diagnose", "check"):
        sub = modes.add_parser(name)
        sub.add_argument(
            "--orig-repo",
            type=Path,
            default=ROOT,
            help="若当前仓库没有 36ab1bb121，可指定包含该提交的原版仓库",
        )
        if name == "check":
            continue
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--dry-run", action="store_true")
        if name == "diagnose":
            sub.add_argument("main", type=Path, help="已完成的主测目录")
        else:
            sub.add_argument("--model", default=os.getenv("MODEL_PATH"))
            sub.add_argument("--bs", type=int, nargs="+", default=[64, 96])
            sub.add_argument("--node-map", default="0,0,1,1")
            sub.add_argument("--reverse", action="store_true")
    modes.add_parser("report").add_argument("root", type=Path)
    return p.parse_args()


def main():
    if sys.argv[1:2] == ["_client"]:
        return client()
    args = configure()
    if args.action == "report":
        if g.read(args.root / "config.json")["mode"] == "layers":
            diagnostic_report(args.root)
        else:
            report(args.root)
        return
    if args.action == "check":
        for kind, revision in REF.items():
            with tempfile.TemporaryDirectory(prefix="check-match-") as tmp:
                snapshot(Path(tmp), kind, args.orig_repo)
                print(kind, revision, "ready")
        return
    args.out = args.out.resolve()
    diag = args.action == "diagnose"
    if diag:
        bs = report(args.main)
        if not bs:
            print("没有同时出现客户端 TPOT 与稳定步时劣化的合格档位，跳过逐层诊断。")
            return
        old = g.read(args.main / "config.json")
        cfg = {
            "mode": "layers",
            "model": old["model"],
            "node_map": old["node_map"],
            "seed_order": old["bs"],
            "bs": bs,
            "main": str(args.main.resolve()),
            "order": ["scout"],
        }
    else:
        require(args.model, "请指定 --model 或 MODEL_PATH")
        require(
            len(args.bs) == len(set(args.bs))
            and min(args.bs) > 0
            and max(args.bs) <= CAP,
            "BS 不合法",
        )
        require(
            len(args.node_map.split(",")) == 4
            and all(n.isdigit() for n in args.node_map.split(",")),
            "NUMA 映射不合法",
        )
        cfg = {
            "mode": "main",
            "model": args.model,
            "node_map": args.node_map,
            "bs": args.bs,
            "order": ["scout", "orig"] if args.reverse else ["orig", "scout"],
        }
    cfg["allocation"] = g.allocation()
    if not args.dry_run:
        cfg["devices"] = device_info()
        if diag and cfg["devices"] != old.get("devices"):
            print(
                "注意，诊断分配与主测不同，请复核 NUMA 映射。诊断耗时不能直接与主测相减。"
            )
        args.out.mkdir(parents=True, exist_ok=False)
        g.dump(args.out / "config.json", cfg)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    for name in cfg["order"]:
        execute(args, cfg, name, diag)
    if not args.dry_run:
        if diag:
            diagnostic_report(args.out)
        else:
            report(args.out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as e:
        sys.exit(str(e))
