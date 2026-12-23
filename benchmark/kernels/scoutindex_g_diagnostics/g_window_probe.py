"""Copied into the temporary SGLang module only for the Stage G diagnostic."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer

_probe = None


@triton.jit(do_not_specialize=["index"])
def _stamp(ptr, index):
    tl.store(ptr + index, globaltimer().to(tl.int64))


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


def mark(layer, column):
    # The pointer is stable throughout capture and all replays. Every CSA gets
    # exactly six writes, including when the original path uses a single stream.
    if _probe is not None:
        _stamp[(1,)](_probe.table, layer * 8 + column, num_warps=1)


def event(name):
    if _probe is not None and _probe.active:
        _probe.events[name].record()
        if name == "copy":
            _probe.begin_wait = perf_counter_ns()
        _probe.hits.append(name)


def wait_done():
    if _probe is not None and _probe.active:
        _probe.row["host_wait_ms"] = (perf_counter_ns() - _probe.begin_wait) * 1e-6


def begin(backend, key, batch, fid):
    if _probe is not None and batch.forward_mode.is_decode():
        _probe.begin(backend, key, batch.batch_size, fid)


def finish():
    if _probe is not None and _probe.active:
        _probe.finish()


class _Probe:
    def __init__(self):
        self.rank = torch.distributed.get_rank()
        self.path = Path(os.environ["MATCH_DECODE_DIR"]) / (
            f"window-rank{self.rank}-pid{os.getpid()}.jsonl"
        )
        self.table = torch.zeros((64, 8), device="cuda", dtype=torch.int64)
        self.host = torch.empty_like(self.table, device="cpu", pin_memory=True)
        self.events = {
            name: torch.cuda.Event(enable_timing=True)
            for name in ("start", "enter", "copy", "ready", "exit", "end")
        }
        self.copied = torch.cuda.Event()
        self.active = self.pending = False
        # Compile the marker before graph capture. Initialise the reusable events.
        _stamp[(1,)](self.table, 0, num_warps=1)
        for ev in self.events.values():
            ev.record()
        self.copied.record()

    def begin(self, backend, key, bs, fid):
        self.active = False
        if self.pending:
            if not self.copied.query():
                return
            self.flush()
        if bs not in (64, 96) or fid % 17 != 2:
            return
        name = type(backend).__name__
        graph = backend._graphs[key] if name == "BreakableCudaGraphBackend" else None
        self.row = {
            "rank": self.rank,
            "forward": fid,
            "bs": bs,
            "bucket": key.size,
            "backend": name,
            "breaks": len(graph._break_fns) if graph is not None else 0,
        }
        self.hits = []
        self.active = True
        # Never reuse markers from a different bucket or an earlier replay.
        self.table.zero_()
        self.events["start"].record()

    def finish(self):
        self.events["end"].record()
        self.active = False
        self.host.copy_(self.table, non_blocking=True)
        self.copied.record()
        self.pending = True

    def flush(self):
        # Both the replay and the one asynchronous copy have completed.
        def elapsed(a, b):
            return self.events[a].elapsed_time(self.events[b])

        self.row.update(graph_ms=elapsed("start", "end"), hits=self.hits)
        if self.hits == ["enter", "copy", "ready", "exit"]:
            self.row.update(
                callback_ms=elapsed("enter", "exit"),
                to_copy_ms=elapsed("enter", "copy"),
                after_copy_ms=elapsed("copy", "ready"),
                kick_ms=elapsed("ready", "exit"),
            )
        self.row["layers"] = {
            str(i): v for i, v in enumerate(self.host.tolist()) if any(v)
        }
        with self.path.open("a", encoding="utf8") as out:
            out.write(json.dumps(self.row) + "\n")
        self.pending = False
