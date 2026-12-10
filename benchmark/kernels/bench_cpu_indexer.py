"""Compare paged decode scoring to a git revision using identical CPU inputs."""

import argparse
import hashlib
import random
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel, _value_table


def load_baseline(ref):
    source = "python/sglang/srt/layers/attention/dsv4/cpu_indexer.cpp"
    repo = Path(__file__).resolve().parents[2]
    code = subprocess.check_output(
        ["git", "-C", repo, "cat-file", "blob", f"{ref}:{source}"]
    )
    return load_inline(
        "index_baseline_" + hashlib.sha256(code).hexdigest()[:16],
        cpp_sources=code.decode(),
        extra_cflags=["-O3", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        with_cuda=False,
        no_implicit_headers=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-ref", required=True, help="Git revision of the reference kernel"
    )
    parser.add_argument(
        "--threads", type=int, required=True, help="OpenMP threads in each kernel"
    )
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument(
        "--fp4", action="store_true", help="Use packed FP4 keys (default FP8)"
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1:
        parser.error("rounds and threads must be positive")

    torch.manual_seed(5136)
    torch.set_num_threads(1)
    baseline, current = load_baseline(args.baseline_ref), _cpu_kernel()
    score = [k.fp4_scores if args.fp4 else k.fp8_scores for k in (baseline, current)]

    # A single rank's share of a batch of 32 at TP4, with 69,224 compressed slots.
    rows, length, page, layers, heads = 8, 8653, 64, 21, 64
    num_pages = rows * ((length + page - 1) // page)
    table = torch.randperm(num_pages, dtype=torch.int32).reshape(rows, -1)
    dtype = torch.float8_e4m3fn
    lut = _value_table(None if args.fp4 else dtype)
    q = torch.randn(layers, rows, heads, 128).to(dtype).float()
    weights = torch.randn(layers, rows, heads)
    cache = []
    for _ in range(layers):
        if args.fp4:
            payload = torch.randint(256, (num_pages, 64 * page), dtype=torch.uint8)
            scales = torch.randint(123, 131, (num_pages, 4 * page), dtype=torch.uint8)
        else:
            payload = torch.randn(num_pages, 128 * page).to(dtype).view(torch.uint8)
            scales = torch.rand(num_pages, page).view(torch.uint8)
        cache.append(
            index_key_views(
                torch.cat((payload, scales), dim=1), None, page, args.fp4, False
            )
        )

    # Rotate layer working sets and balance which implementation reads them first.
    order = [0, 1] * ((args.rounds + 1) // 2)
    random.Random(5327).shuffle(order)
    warmup = [0, 1] * 3
    times = [[], []]
    for step, first in enumerate(warmup + order[: args.rounds]):
        layer = step % layers
        keys, scales = cache[layer]
        logits = {}
        for mode in (first, 1 - first):
            start = perf_counter_ns()
            scores = [
                score[mode](
                    q[layer, row],
                    weights[layer, row],
                    keys,
                    scales,
                    table[row],
                    length,
                    lut,
                    args.threads,
                )
                for row in range(rows)
            ]
            elapsed = (perf_counter_ns() - start) / 1e6
            logits[mode] = torch.stack(scores)
            if step >= len(warmup):
                times[mode].append(elapsed)
        torch.testing.assert_close(
            logits[0].view(torch.int32), logits[1].view(torch.int32), rtol=0, atol=0
        )

    paired = median(new / old for old, new in zip(*times))
    print(
        f"{'FP4' if args.fp4 else 'FP8'} | {args.threads} threads | {args.rounds} measured pairs"
    )
    print(
        f"Median score time (8 rows): {median(times[0]):.3f} ms baseline, {median(times[1]):.3f} ms current"
    )
    print(f"Median paired change: {(paired - 1) * 100:+.1f}%")
    print(f"{rows * length * (args.rounds + len(warmup)):,} logits matched bit for bit")


if __name__ == "__main__":
    main()
