r"""Summarize a single TP group's unmerged HiSparse decode profiler traces.

During steady decode, use a fresh server-side output directory for each capture.
For example, with TP4 and 21 indexing layers:

    curl -fsS http://127.0.0.1:31000/start_profile -H 'Content-Type: application/json' \
        -d '{"output_dir":"/tmp/c4-a22","num_steps":24,"activities":["CPU","GPU"],
        "detailed_annotations":true,"with_stack":false,"record_shapes":false}'
    python -m sglang.benchmark.c4_indexer_profile /tmp/c4-a22 --tp-size 4 --layers 21

Durations are summed within a forward on each rank. Each distribution uses
the maximum across ranks for the same forward ID, grouped by actual batch size.
scored_rows counts request-layer pairs. score_calls also counts split ranges.
other_local_host includes result allocation, row slicing, event polling and
merging partial scores. outside_c4_host covers the rest of the host forward.
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

_STEP = re.compile(r"step\[DECODE bs=(\d+)\b.*?\bforward_id=(\d+)\]")
_TP = re.compile(r"(?:^|-)TP-(\d+)(?=[.-])")
_COUNTS = ("layers", "scored_rows", "score_calls", "scanned_slots")
_LOCAL_STAGES = (
    "wait_query",
    "prepare_inputs",
    "score",
    "wait_key_writes",
    "select",
    "submit_indices",
)
_STAGES = (
    "forward",
    "outside_c4_host",
    "c4_callbacks",
    "prepare_metadata",
    "stage_query",
    "submit_query",
    "local_topk",
    *_LOCAL_STAGES,
    "other_local_host",
)
_COPY = {"submit_query": "DtoH", "submit_indices": "HtoD"}


def read_steps(events):
    """Use host scopes for attribution, CUPTI correlation IDs for device copies."""
    threads = defaultdict(list)
    copies = defaultdict(Counter)
    for event in events:
        if event.get("ph") != "X":
            continue
        name, cat = event["name"], event.get("cat")
        if cat == "gpu_memcpy":
            correlation = event.get("args", {}).get("correlation")
            if correlation is None:
                continue
            for direction in _COPY.values():
                if name.startswith(f"Memcpy {direction}"):
                    copies[correlation][direction] += event["dur"]
        elif (
            cat == "user_annotation" and name.startswith(("step[DECODE ", "c4_index."))
        ) or (
            cat == "cuda_runtime" and name.startswith(("cudaMemcpy", "cudaGraphLaunch"))
        ):
            threads[event["pid"], event["tid"]].append(event)

    steps = {}
    for thread in threads.values():
        metrics = None
        copy_scope = None
        for event in sorted(thread, key=lambda e: (e["ts"], -e["dur"])):
            name, duration = event["name"], event["dur"]
            end = event["ts"] + duration
            if name.startswith("step["):
                match = _STEP.fullmatch(name)
                if not match:
                    raise ValueError(
                        "Capture with detailed_annotations=true for forward IDs"
                    )
                batch, forward_id = map(int, match.groups())
                if forward_id in steps:
                    raise ValueError(
                        f"Duplicate decode forward_id={forward_id} in a TP trace"
                    )
                metrics = Counter(forward=duration)
                steps[forward_id] = batch, metrics
                step_end, copy_scope = end, None
            elif metrics is not None and end <= step_end:
                if name.startswith("c4_index."):
                    stage, _, detail = name.removeprefix("c4_index.").partition(" ")
                    metrics[stage] += duration
                    if stage in ("prepare_metadata", "stage_query", "local_topk"):
                        metrics["c4_callbacks"] += duration
                    if stage in _COPY:
                        copy_scope = end, _COPY[stage]
                    if stage == "local_topk":
                        metrics["layers"] += 1
                    elif stage == "select":
                        metrics["scored_rows"] += 1
                    elif stage == "score":
                        metrics["score_calls"] += 1
                        metrics["scanned_slots"] += int(detail.removeprefix("slots="))
                elif name.startswith("cudaGraphLaunch"):
                    metrics["graph_launch"] += duration
                elif copy_scope and end <= copy_scope[0]:
                    direction = copy_scope[1]
                    key = f"gpu_{direction}"
                    correlation = event.get("args", {}).get("correlation")
                    if direction in copies.get(correlation, {}):
                        metrics[key] += copies[correlation][direction]
                    else:
                        metrics[f"{key}_unmatched"] += 1
    for _, metrics in steps.values():
        metrics["other_local_host"] = metrics["local_topk"] - sum(
            metrics[k] for k in _LOCAL_STAGES
        )
        metrics["outside_c4_host"] = metrics["forward"] - metrics["c4_callbacks"]
    return steps


def load_ranks(directory, tp_size):
    ranks = {}
    capture_ids = set()
    for path in sorted(directory.glob("*.trace.json*")):
        match = _TP.search(path.name)
        if not match or not path.name.endswith((".trace.json", ".trace.json.gz")):
            continue
        rank = int(match[1])
        if rank in ranks:
            raise ValueError(
                f"Multiple traces for TP-{rank}. Use one capture and TP group"
            )
        capture_ids.add(path.name[: match.start()])
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as trace:
            ranks[rank] = read_steps(json.load(trace)["traceEvents"])
    if len(capture_ids) != 1 or set(ranks) != set(range(tp_size)):
        raise ValueError(
            f"Expected one capture of TP 0..{tp_size - 1}, found {sorted(ranks)}"
        )
    return ranks


def group_steps(ranks, layers, batch_size):
    groups = defaultdict(list)
    skipped = 0
    for step in sorted(set().union(*(rank.keys() for rank in ranks.values()))):
        rows = [rank[step] for rank in ranks.values() if step in rank]
        if batch_size is not None and all(batch != batch_size for batch, _ in rows):
            continue
        batch = rows[0][0]
        expected_layers = rows[0][1]["layers"] if layers is None else layers
        if (
            len(rows) != len(ranks)
            or expected_layers <= 0
            or any(b != batch or m["layers"] != expected_layers for b, m in rows)
        ):
            skipped += 1
            continue
        groups[batch].append([metrics for _, metrics in rows])
    return groups, skipped


def percentiles(steps, metric, *, optional=False):
    values = sorted(
        max(rank[metric] for rank in ranks)
        for ranks in steps
        if not optional
        or all(metric in rank and not rank[f"{metric}_unmatched"] for rank in ranks)
    )
    if not values:
        return None

    def quantile(q):
        pos = (len(values) - 1) * q
        i = int(pos)
        return values[i] + (pos - i) * (values[min(i + 1, len(values) - 1)] - values[i])

    return quantile(0.50), quantile(0.95), len(values)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path, help="One profiler output directory")
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument(
        "--batch-size", type=int, help="Filter by active decode batch size"
    )
    parser.add_argument(
        "--layers", type=int, help="Require this many C4 callbacks per rank and step"
    )
    args = parser.parse_args()
    try:
        ranks = load_ranks(args.directory, args.tp_size)
        groups, skipped = group_steps(ranks, args.layers, args.batch_size)
        if not groups:
            raise ValueError(
                f"No matching HiSparse decode steps ({skipped} incomplete)"
            )
    except ValueError as error:
        parser.error(str(error))

    print(
        f"Matched all {args.tp_size} ranks by forward ID. Skipped {skipped} incomplete steps."
    )
    for batch, steps in sorted(groups.items()):
        print(f"\nbatch={batch}, {len(steps)} steps. Maximum rank per metric per step.")
        print(f"{'metric':22} {'unit':6} {'P50':>12} {'P95':>12} {'steps':>6}")
        for metric in (*_COUNTS, *_STAGES, "graph_launch", "gpu_DtoH", "gpu_HtoD"):
            result = percentiles(
                steps, metric, optional=metric not in (*_COUNTS, *_STAGES)
            )
            if result is None:
                continue
            p50, p95, n = result
            unit, scale = ("count", 1) if metric in _COUNTS else ("ms", 1000)
            print(f"{metric:22} {unit:6} {p50 / scale:12.3f} {p95 / scale:12.3f} {n:6}")
    print(
        "\nHost durations are inclusive. gpu_DtoH/HtoD sum correlated copy durations."
    )
    print(
        "Inspect replayed kernels and NCCL on the GPU timeline. Stage maxima can overlap."
    )


if __name__ == "__main__":
    main()
