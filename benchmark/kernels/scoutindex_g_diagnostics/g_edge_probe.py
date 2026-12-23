"""Decode-only replay boundaries. Copied into the two temporary Stage G snapshots."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import triton
import triton.language as tl
from sglang.srt.g_window_probe import _stamp
from triton.language.extra.cuda import globaltimer

_probe = None


@triton.jit
def _reset(table):
    i = tl.arange(0, 16)
    tl.store(table + i, tl.where(i == 0, globaltimer().to(tl.int64), 0))


@triton.jit
def _close(table, slot):
    i = tl.arange(0, 16)
    tl.store(
        slot + i, tl.where(i == 13, globaltimer().to(tl.int64), tl.load(table + i))
    )


def init(runner):
    global _probe
    from sglang.srt.runtime_context import get_disagg

    if (
        os.getenv("MATCH_DECODE_DIR")
        and get_disagg().disaggregation_mode == "decode"
        and not runner.is_draft_worker
        and _probe is None
    ):
        _probe = _Probe()


def tick(index):
    # The graph captures these stores even though no row is active at capture.
    if _probe is not None:
        _stamp[(1,)](_probe.table, index, num_warps=1)


def load(batch):
    if _probe is not None and batch.forward_mode.is_decode():
        _probe.load(batch.batch_size)


def begin(backend, key, batch, fid):
    if _probe is not None and _probe.active:
        name = type(backend).__name__
        graph = backend._graphs[key] if name == "BreakableCudaGraphBackend" else None
        _probe.row.update(
            forward=fid,
            bs=batch.batch_size,
            bucket=key.size,
            backend=name,
            breaks=len(graph._break_fns) if graph is not None else 0,
        )
        tick(1)
        _probe.row["begin_ns"] = perf_counter_ns()


def event(name):
    if _probe is None or not _probe.active:
        return
    _probe.row["hits"].append(name)
    if name == "enter":
        tick(4)
    elif name == "exit":
        tick(5)
    elif name == "copy":
        _probe.wait_start = perf_counter_ns()


def wait_done():
    if _probe is not None and _probe.active:
        _probe.row["wait_ns"] = perf_counter_ns() - _probe.wait_start


def finish():
    if _probe is not None and _probe.active:
        _probe.row["end_ns"] = perf_counter_ns()
        _probe.finish()


class _Probe:
    def __init__(self):
        self.rank = torch.distributed.get_rank()
        self.path = Path(os.environ["MATCH_DECODE_DIR"]) / (
            f"window-rank{self.rank}-pid{os.getpid()}.jsonl"
        )
        self.table = torch.empty(16, device="cuda", dtype=torch.int64)
        self.block = torch.empty((8, 16), device="cuda", dtype=torch.int64)
        self.slots = self.block.unbind()
        self.host = torch.empty_like(self.block, device="cpu", pin_memory=True)
        self.copied = torch.cuda.Event()
        self.active = False
        self.rows = []
        self.pending = []
        # Compile the external markers and the captured scalar store up front.
        _reset[(1,)](self.table, num_warps=1)
        _stamp[(1,)](self.table, 1, num_warps=1)
        _close[(1,)](self.table, self.slots[0], num_warps=1)
        self.copied.record()

    def load(self, bs):
        logged = False
        if self.pending and self.copied.query():
            with self.path.open("a", encoding="utf8") as out:
                for row, stamps in zip(self.pending, self.host.tolist(), strict=True):
                    row["stamps"] = stamps
                    out.write(json.dumps(row) + "\n")
            self.pending = []
            logged = True
        self.active = bs in (64, 96)
        if self.active:
            self.row = {"rank": self.rank, "hits": [], "logged": logged}
            _reset[(1,)](self.table, num_warps=1)

    def finish(self):
        _close[(1,)](self.table, self.slots[len(self.rows)], num_warps=1)
        self.active = False
        self.rows.append(self.row)
        self.row["copied"] = len(self.rows) == len(self.slots)
        if self.row["copied"]:
            # Never reuse pinned storage before its copy completes. The stable
            # window is trimmed by 32 steps on each side, so no final drain is needed.
            if self.pending:
                raise RuntimeError("Stage G edge log has fallen behind by a full block")
            self.host.copy_(self.block, non_blocking=True)
            self.copied.record()
            self.pending, self.rows = self.rows, []
