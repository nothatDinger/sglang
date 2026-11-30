"""Exercise the eager host TopK and its captured collective on real process groups."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    CPUDecodeIndexer,
    cpu_index_topk,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="2-gpu-large")


def _check_rank(rank, device, indexer):
    torch.manual_seed(67)
    dtype = torch.float8_e4m3fn
    table = torch.randint(16, (5, 9), dtype=torch.int32)
    weights = torch.randn(5, 3)
    device_weights = weights.to(device)
    opts = dict(fp8_dtype=dtype, preshuffle=False, weight_scale=1.0)
    for fp4 in (False, True):
        if fp4:
            q = (
                torch.randint(256, (5, 3, 64), dtype=torch.uint8),
                torch.randint(124, 130, (5, 3, 4), dtype=torch.uint8),
            )
            device_q = tuple(t.to(device) for t in q)
            keys = torch.randint(256, (16, 64 * 64), dtype=torch.uint8)
            scales = torch.randint(124, 130, (16, 64 * 4), dtype=torch.uint8)
        else:
            q = torch.randn(5, 3, 128).to(dtype)
            device_q = q.to(device)
            keys = torch.randn(16, 64 * 128).to(dtype).view(torch.uint8)
            scales = torch.rand(16, 64).view(torch.uint8)
        buffers = (torch.cat((keys, scales), dim=1), None)
        pool = SimpleNamespace(get_host_index_k_buffers=lambda layer: buffers)

        for rows in (1, 4, 5):
            device_table = table[:rows].to(device)
            lens = torch.full((rows,), 517, dtype=torch.int32, device=device)
            out = torch.empty((rows, 4), dtype=torch.int32, device=device)

            def step():
                indexer.prepare(device_table, lens.clone(), None)
                indexer.stage_query(device_q, device_weights, pool, 0, rows, out.shape)
                indexer.write_topk(out, **opts)

            step()
            per_rank = (rows + 1) // 2
            assert indexer.row_slice.start == (rank * per_rank if rows > 1 else 0)
            graph = None
            if device.type == "cuda":
                torch.cuda.synchronize()
                graph = bcg.BreakableCUDAGraph()
                with bcg.BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
                    step()

            # Rank 1 starts with only padding, then scores long rows on replay.
            for lengths in ([513, 1, 0, 0, 0][:rows], [4, 517, 0, 295, 511][:rows]):
                lens.copy_(torch.tensor(lengths, dtype=lens.dtype))
                if graph is None:
                    step()
                else:
                    graph.replay()
                expected = cpu_index_topk(
                    q, weights, buffers, table, lengths, out.shape, page_size=64, **opts
                )
                torch.testing.assert_close(out.cpu(), expected)


def _run_rank(rank, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    group = SimpleNamespace(world_size=2, all_gather_into_tensor=all_gather_single)
    try:
        with get_parallel().override(
            launch_world_size=2,
            dp_size=1,
            nnodes=1,
            attn_tp_rank=rank,
            attn_tp_size=2,
            attn_cp_size=1,
            attn_tp_group=group,
        ):
            with (
                patch(
                    "sglang.srt.layers.attention.dsv4.cpu_indexer._available_cpus",
                    return_value=8,
                ),
                envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(0),
            ):
                assert CPUDecodeIndexer(64).num_threads == 4
            with envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(2):
                indexer = CPUDecodeIndexer(64)
            assert indexer.num_threads == 2
            _check_rank(rank, device, indexer)
            assert torch.get_num_threads() == 1
    finally:
        dist.destroy_process_group()


def test_eager_tp_topk(tmp_path):
    mp.spawn(_run_rank, args=(str(tmp_path / "gloo"), "gloo"), nprocs=2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_breakable_graph_tp_topk(tmp_path):
    mp.spawn(_run_rank, args=(str(tmp_path / "nccl"), "nccl"), nprocs=2)
