#!/usr/bin/env python3
"""Stage G, P1 off vs P2 oneshot vs P2 delta. Run inside one gpuq allocation."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

from scoutindex_p1_g import allocation, plan_ahead, write_csv

RUNNER = Path(__file__).resolve().with_name("scoutindex_p1_g.py")
SEEDS = (11000, 11001, 11002)
MODES = ("off", "oneshot", "delta")
METRICS = ("step_ms", "step_p95_ms", "tpot_mean_ms", "tpot_p95_ms", "d_tok_s")
COUNTERS = (
    "prefetch_probe",
    "prefetch_ready",
    "prefetch_candidates",
    "prefetch_eligible",
    "delta_rows",
    "delta_tail",
    "delta_staged",
    "delta_used",
    "delta_residual",
)


def bind_client(serving, seed):
    # Keep the IDs stable by dataset row, independent of async completion order.
    def rid(i):
        return f"47504731{seed:08x}{i:016x}"

    get_data = serving.get_dataset
    send = serving.ASYNC_REQUEST_FUNCS["sglang"]
    expected = {rid(i) for i in range(289)}
    seen = set()

    def dataset(*args, **kwargs):
        rows = get_data(*args, **kwargs)
        if len(rows) != 288:
            raise ValueError("期望 288 个请求")
        return [
            replace(
                row,
                extra_request_body={**(row.extra_request_body or {}), "rid": rid(i)},
            )
            for i, row in enumerate(rows, start=1)
        ]

    async def request(request_func_input, pbar=None):
        body = dict(request_func_input.extra_request_body)
        if not seen and request_func_input.output_len == 32:
            body["rid"] = rid(0)  # one warmup per client process
        if body.get("rid") not in expected or body["rid"] in seen:
            raise ValueError("请求 ID 丢失或重复")
        seen.add(body["rid"])
        return await send(
            request_func_input=replace(request_func_input, extra_request_body=body),
            pbar=pbar,
        )

    serving.get_dataset = dataset
    serving.ASYNC_REQUEST_FUNCS["sglang"] = request
    return seen, expected


def client():
    from sglang.benchmark import serving

    sys.argv = [sys.argv[0], *sys.argv[2:]]
    if "--fake-prefill" not in sys.argv:
        raise ValueError("仅用于 fake-prefill")
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    seen, expected = bind_client(serving, seed)
    serving.cli_main()
    if seen != expected:
        raise ValueError("本次压测未提交预期的 1+288 个固定 ID")


def trials(root, mode, config):
    folder = root / mode
    plan = json.loads((folder / "plan.json").read_text())
    expected = dict(
        stage="G",
        variant="p1",
        threads=20,
        node_map=config["node_map"],
        model=config["model"],
        common=32512,
        cap=290,
        repeat=3,
        trace=config["trace"],
        model_timing=config["trace"] == "layers",
        kv_prefetch=int(mode != "off"),
        prefetch_mode=mode,
        probe_rid="47504731-seed-row-v1",
    )
    (service,) = plan["services"]
    env = service["env"]
    if (
        any(plan.get(k) != v for k, v in expected.items())
        or plan_ahead(plan) != 1
        or service["name"] != "D"
        or "fake" not in service["cmd"]
        or env["CUDA_VISIBLE_DEVICES"] != config["allocation"]
        or env["SGLANG_DSV4_C4_KV_PREFETCH"] != str(expected["kv_prefetch"])
        or env["SGLANG_DSV4_C4_PREFETCH_MODE"] != ("legacy" if mode == "off" else mode)
        or env["SGLANG_DEBUG_HISPARSE_SKIP_IO"] != "0"
    ):
        raise ValueError(f"{folder} 启动配置或设备顺序不匹配")
    result = {}
    with (folder / "trials.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            if (
                seed in result
                or row["status"] != "ok"
                or row.get("layer_ahead", "1") != "1"
                or row["trace"] != config["trace"]
                or row["prefetch_mode"] != mode
                or int(row["target"]) != 288
                or int(row["completed"]) != 288
                or int(row["ol"]) != 512
                or int(row["quiet_n"]) < 129
                or row["case"] != f"wave-o512-c288-r{seed - 10999}"
                or not all(0 < float(row[key]) < math.inf for key in METRICS)
            ):
                raise ValueError(f"{folder} seed={seed} 未获得合格稳定窗口或配对不符")
            result[seed] = row
    if sorted(result) != list(SEEDS):
        raise ValueError(f"{folder} seed 不完整")
    return result


def report(root):
    config = json.loads((root / "config.json").read_text())
    data = {mode: trials(root, mode, config) for mode in MODES}
    rows = []
    for mode, baseline in (("oneshot", "off"), ("delta", "off"), ("delta", "oneshot")):
        group = []
        for seed in SEEDS:
            r = dict(mode=mode, baseline=baseline, seed=seed, trace=config["trace"])
            for key in METRICS:
                a = float(data[baseline][seed][key])
                b = float(data[mode][seed][key])
                r["baseline_" + key] = a
                r[key] = b
                if key == "d_tok_s":
                    r["throughput_gain_pct"] = round((b / a - 1) * 100, 5)
                else:
                    r["saved_" + key] = round(a - b, 5)
            if config["trace"] == "layers":
                for key in COUNTERS:
                    r[key] = int(data[mode][seed][key])
            group.append(r)
        print(f"{mode} vs {baseline} ({config['trace']})")
        for field in [*("saved_" + k for k in METRICS[:-1]), "throughput_gain_pct"]:
            values = [r[field] for r in group]
            print(f"  {field:<25} {values}  median={median(values):+.4f}")
        rows.extend(group)
    write_csv(root / "paired.csv", rows)
    if config["trace"] == "layers":
        for mode in MODES[1:]:
            totals = {k: sum(int(r[k]) for r in data[mode].values()) for k in COUNTERS}
            print(mode, totals)
            if not totals["prefetch_eligible"] or (
                mode == "delta" and not totals["delta_rows"]
            ):
                print(f"WARNING {mode} 全部回退，不能认定优化路径生效", file=sys.stderr)
    print(root / "paired.csv")


def run(args):
    mask = allocation()
    trace = "layers" if args.layers else "scheduler"
    config = dict(
        allocation=mask, model=args.model, node_map=args.node_map, trace=trace
    )
    if not args.dry_run:
        # Query CUDA only after validating gpuq's mask. A short-lived process
        # leaves no CUDA context competing for memory with the Decode server.
        probe = """import json, torch
if torch.cuda.device_count() != 4:
    raise RuntimeError('Expected four CUDA-visible devices')
props = [torch.cuda.get_device_properties(i) for i in range(4)]
print(json.dumps([dict(name=p.name, uuid=str(getattr(p, 'uuid', '')), pci_bus_id=str(getattr(p, 'pci_bus_id', ''))) for p in props]))"""
        config["devices"] = json.loads(
            subprocess.check_output([sys.executable, "-c", probe], text=True)
        )
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "config.json").write_text(json.dumps(config, indent=2))
    for mode in MODES:
        cmd = [
            sys.executable,
            str(RUNNER),
            "run",
            "G",
            "--out",
            str(args.out / mode),
            "--model",
            args.model,
            "--variant",
            "p1",
            "--layer-ahead",
            "1",
            "--fixed-rids",
            "--kv-prefetch",
            str(int(mode != "off")),
            "--prefetch-mode",
            "legacy" if mode == "off" else mode,
            "--trace",
            trace,
            "--node-map",
            args.node_map,
            "--threads",
            "20",
            "--bs",
            "288",
            "--cap",
            "290",
            "--ol",
            "512",
            "--repeat",
            str(len(SEEDS)),
            "--seed",
            str(SEEDS[0]),
        ]
        if args.layers:
            cmd += ["--model-timing", "--every", "17"]
        if args.dry_run:
            cmd.append("--dry-run")
        subprocess.run(cmd, check=True)
    if not args.dry_run:
        report(args.out)


def main():
    if sys.argv[1:2] == ["_client"]:
        return client()
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    start = modes.add_parser("run")
    start.add_argument("--model", default=os.getenv("MODEL_PATH"))
    start.add_argument("--out", required=True, type=Path)
    start.add_argument("--node-map", default="0,0,1,1")
    start.add_argument("--dry-run", action="store_true")
    start.add_argument("--layers", action="store_true")
    modes.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        return report(args.out)
    if not args.model:
        parser.error("Set MODEL_PATH or --model")
    return run(args)


if __name__ == "__main__":
    main()
