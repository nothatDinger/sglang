from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.benchmark.c4_indexer_profile import (
    group_steps,
    load_ranks,
    percentiles,
    read_steps,
)
from sglang.srt.layers.attention.dsv4.cpu_indexer import CPUDecodeIndexer
from sglang.srt.model_executor import step_span_utils
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.utils.nvtx_utils import forward_nvtx_range
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_profile_of_replayed_cpu_callbacks(tmp_path):
    indexer = CPUDecodeIndexer(page_size=64)
    q = torch.zeros(3, 2, 128).to(torch.float8_e4m3fn)
    weights = torch.ones(3, 2)
    table = torch.zeros(3, 2, dtype=torch.int32)
    lengths = torch.tensor([72, 4, 0], dtype=torch.int32)
    payload = torch.zeros(1, 64 * 132, dtype=torch.uint8)
    pool = SimpleNamespace(get_host_index_k_buffers=lambda layer: (payload, None))
    out = torch.empty(3, 4, dtype=torch.int32)
    graph = bcg.BreakableCUDAGraph()
    recorder = Mock(
        retain_for_replay=bcg._weak_ref_if_tensor,
        register_eager_call=graph._break_fns.append,
        end_current_segment=lambda: graph._segments.append(Mock()),
    )
    with bcg.use_breakable_capture_recorder(recorder):
        indexer.prepare(table, lengths, None)
        for layer in range(2):
            indexer.stage_query(q, weights, pool, layer, 3, out.shape)
            indexer.write_topk(out, fp8_dtype=q.dtype, preshuffle=False, weight_scale=1)
    recorder.end_current_segment()

    with patch.object(bcg, "get_device_module", return_value=torch.cpu):
        graph.replay()
        with (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile,
            patch.object(step_span_utils, "_DETAILED_ANNOTATIONS_ENABLED", True),
            forward_nvtx_range("step[DECODE bs=3 forward_id=17]"),
        ):
            graph.replay()
    profile.export_chrome_trace(str(tmp_path / "run-TP-0.trace.json.gz"))
    ranks = load_ranks(tmp_path, 1)
    groups, skipped = group_steps(ranks, layers=2, batch_size=3)
    assert skipped == 0
    metrics = groups[3][0][0]
    assert metrics["layers"] == metrics["scored_rows"] == metrics["score_calls"] == 2
    assert metrics["scanned_slots"] == 2 * 72
    assert (
        0
        < metrics["score"]
        <= metrics["local_topk"]
        <= metrics["c4_callbacks"]
        <= metrics["forward"]
    )
    assert "gpu_HtoD" not in metrics
    with pytest.raises(ValueError, match="TP 0..1"):
        load_ranks(tmp_path, 2)


def test_async_copy_attribution():
    def span(name, ts, dur, cat="user_annotation", tid=1, args=None):
        return dict(
            ph="X", cat=cat, name=name, pid=1, tid=tid, ts=ts, dur=dur, args=args or {}
        )

    steps = read_steps(
        [
            span("step[DECODE bs=2 forward_id=7]", 0, 80),
            span("c4_index.stage_query", 1, 16),
            span("c4_index.submit_query", 1, 15),
            span("cudaMemcpyAsync", 2, 2, "cuda_runtime", args={"correlation": 1}),
            span(
                "cudaMemcpyAsync", 3, 2, "cuda_runtime", tid=9, args={"correlation": 2}
            ),
            span("c4_index.local_topk", 20, 41),
            span("c4_index.score slots=64", 21, 3),
            span("c4_index.wait_key_writes", 26, 2),
            span("c4_index.score slots=8", 31, 1),
            span("c4_index.select", 33, 2),
            span("c4_index.submit_indices", 50, 10),
            span("cudaMemcpyAsync", 51, 2, "cuda_runtime", args={"correlation": 3}),
            span("cudaGraphLaunch", 70, 4, "cuda_runtime"),
            span("step[DECODE bs=2 forward_id=8]", 80, 80),
            # Device copies can finish in a later host step.
            span(
                "Memcpy DtoH (Device -> Pinned)",
                81,
                4,
                "gpu_memcpy",
                7,
                {"correlation": 1},
            ),
            span(
                "Memcpy DtoH (Device -> Pinned)",
                89,
                9,
                "gpu_memcpy",
                9,
                {"correlation": 2},
            ),
            span(
                "Memcpy HtoD (Pinned -> Device)",
                95,
                7,
                "gpu_memcpy",
                7,
                {"correlation": 3},
            ),
            span("step[DECODE bs=2 forward_id=7]", 10, 80, "gpu_user_annotation", 7),
        ]
    )
    metrics = steps[7][1]
    assert (
        metrics["score_calls"],
        metrics["scanned_slots"],
        metrics["scored_rows"],
    ) == (2, 72, 1)
    assert (metrics["other_local_host"], metrics["outside_c4_host"]) == (23, 23)
    assert (metrics["gpu_DtoH"], metrics["gpu_HtoD"], metrics["graph_launch"]) == (
        4,
        7,
        4,
    )
    assert "gpu_DtoH" not in steps[8][1]


def test_max_rank_per_matched_forward_before_percentiles():
    def step(score, layers=2):
        return 69, Counter(score=score, layers=layers)

    ranks = {
        0: {10: step(1), 11: step(9), 12: step(100), 13: step(101, 1)},
        1: {10: step(6), 11: step(2), 13: step(200)},
    }
    groups, skipped = group_steps(ranks, layers=2, batch_size=69)
    assert skipped == 2
    p50, p95, n = percentiles(groups[69], "score")
    assert (p50, n) == (7.5, 2)
    assert p95 == pytest.approx(8.85)
