"""Compare per-call C4 timing JSONL from two steady-state decode runs.

Pass one file per rank or one combined file per mode. Plain JSONL, prefixed
server log lines and gzip files are supported. ``other`` is total minus loop
and finish. ``p99_total_minus_finish_ms`` takes the percentile after removing
each observed finish duration. All reported durations are per rank call.
"""

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import NamedTuple


class Sample(NamedTuple):
    total: float
    loop: float
    finish: float
    waited: bool
    rows: int
    slots: int


def timing_rows(paths):
    decoder = json.JSONDecoder()
    for path in paths:
        count = 0
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as log:
            for number, line in enumerate(log, 1):
                if '"total_ms"' not in line or '"loop_ms"' not in line:
                    continue
                try:
                    record, _ = decoder.raw_decode(line[line.index("{") :])
                    if not isinstance(record["waited"], bool):
                        raise ValueError("waited must be a JSON boolean")
                    times = [record[k] for k in ("total_ms", "loop_ms", "finish_ms")]
                    if any(t < 0 or not math.isfinite(t) for t in times):
                        raise ValueError("invalid duration")
                    rows, slots, deferred = (
                        record[k] for k in ("rows", "slots", "deferred")
                    )
                    if any(
                        type(value) is not int or value < 0
                        for value in (rows, slots, deferred)
                    ):
                        raise ValueError("invalid row or slot count")
                    yield Sample(*times, record["waited"], rows, slots), deferred
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                count += 1
        if not count:
            raise ValueError(f"{path}: no C4 timing records")


def p99(ordered):
    return ordered[math.ceil(0.99 * len(ordered)) - 1]


def mean_phases(samples):
    n = len(samples)
    total = math.fsum(s.total for s in samples) / n
    loop = math.fsum(s.loop for s in samples) / n
    finish = math.fsum(s.finish for s in samples) / n
    return dict(total=total, loop=loop, finish=finish, other=total - loop - finish)


def group_stats(samples):
    return dict(
        calls=len(samples),
        mean_rows=sum(s.rows for s in samples) / len(samples),
        mean_slots=sum(s.slots for s in samples) / len(samples),
        mean_ms=mean_phases(samples),
    )


def summarize(paths):
    samples = []
    rows = slots = deferred_calls = waited_zero_deferred = nonadditive_calls = 0
    for sample, deferred in timing_rows(paths):
        samples.append(sample)
        rows += sample.rows
        slots += sample.slots
        deferred_calls += deferred > 0
        waited_zero_deferred += sample.waited and deferred == 0
        # Allow rounding of three timestamps to microseconds in the original log.
        nonadditive_calls += sample.loop + sample.finish - sample.total > 0.002

    samples.sort(key=lambda s: s.total)
    threshold = p99(samples).total
    # Include all ties at the threshold, including when times were rounded in the log.
    tail = [s for s in samples if s.total >= threshold]
    by_wait = {}
    for waited in (False, True):
        group = [s for s in samples if s.waited == waited]
        if group:
            by_wait[str(waited).lower()] = dict(
                **group_stats(group),
                p99_total_ms=p99(group).total,
            )

    return dict(
        calls=len(samples),
        rows=rows,
        slots=slots,
        deferred_calls=deferred_calls,
        waited_with_logged_deferred_zero=waited_zero_deferred,
        nonadditive_calls=nonadditive_calls,
        mean_ms=mean_phases(samples),
        p99_total_ms=threshold,
        p99_total_minus_finish_ms=p99(sorted(s.total - s.finish for s in samples)),
        at_or_above_p99=dict(
            **group_stats(tail),
            waited_pct=100 * sum(s.waited for s in tail) / len(tail),
        ),
        by_waited=by_wait,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--ahead", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    baseline, ahead = summarize(args.baseline), summarize(args.ahead)
    delta = {p: ahead["mean_ms"][p] - t for p, t in baseline["mean_ms"].items()}
    print(
        json.dumps(dict(baseline=baseline, ahead=ahead, delta_mean_ms=delta), indent=2)
    )


if __name__ == "__main__":
    main()
