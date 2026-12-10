"""Compare sharded HiSparse prefill and decode TopK on real process groups."""

from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4 import indexer as c4
from sglang.srt.layers.attention.dsv4.cpu_indexer import (
    CPUDecodeIndexer,
    IndexPrediction,
    cpu_index_topk,
)
from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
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
            predicted = torch.empty_like(out)
            batch = SimpleNamespace(req_pool_indices=torch.arange(rows, device=device))

            def step():
                indexer.prepare(device_table, lens.clone(), device_table.new_empty(0))
                indexer.stage_query(device_q, device_weights, pool, 0, rows, out.shape)
                indexer.write_topk(out, **opts)
                indexer.predict(
                    batch, 1, device_q, device_weights, pool, out.shape, **opts
                )
                indexer.write_topk(
                    predicted, prediction=IndexPrediction.take(batch, 1), **opts
                )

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
                torch.testing.assert_close(predicted.cpu(), expected)


def _check_prefill_rank(rank, device, batch_sizes=(512, 513)):
    # Give every rank identical logical keys at different physical addresses.
    # An all-gather of physical slot IDs would return incorrect attention inputs.
    native = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] in (
        9,
        10,
    )
    page, pages_per_req, topk = 64, 10, 512
    heads = 64 if native else 2
    num_pages = 2 * pages_per_req
    payload = torch.zeros(num_pages, page * 132, dtype=torch.uint8)
    keys = payload[:, : page * 128].view(c4.FP8_DTYPE).view(num_pages, page, 128)
    keys[..., 0] = 1
    keys[..., 1] = ((torch.arange(page) % 2) * 2 - 1).float().to(c4.FP8_DTYPE)
    scales = payload[:, page * 128 :].view(torch.float32)
    scales.copy_(
        1 + torch.arange(num_pages * page).view_as(scales) / (num_pages * page)
    )
    perm = (torch.arange(num_pages) + 3 * rank + 1) % num_pages
    if device.type == "cuda":
        from sglang.srt.mem_cache.pool_host.common import alloc_mapped_host_buffer

        host, mapped = alloc_mapped_host_buffer(payload.shape, payload.dtype, device)
    else:
        host = mapped = torch.empty_like(payload)
    host.index_copy_(0, perm, payload)
    backend = c4.C4IndexerBackendMixin()
    backend.hisparse_coordinator = object()
    backend.token_to_kv_pool = SimpleNamespace(
        offload_c4_indexer=True, get_index_k_with_scale_buffer=lambda layer_id: mapped
    )
    backend.dsa_topk_backend = (
        DSATopKBackend.SGL_KERNEL if native else DSATopKBackend.TORCH
    )
    layer = SimpleNamespace(use_fp4_indexer=False, layer_id=0, index_topk=topk)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        _original_forward_mode=None,
        eager_mixed_as_extend=False,
        tbo_parent_token_range=None,
    )

    def map_slots(indices, table, row_batch, page_size):
        safe = indices.clamp_min(0)
        slots = (
            table[row_batch.long()[:, None], safe.long() // page_size] * page_size
            + safe % page_size
        )
        return indices.copy_(torch.where(indices >= 0, slots, -1))

    with ExitStack() as stack:
        stack.enter_context(envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(not native))
        if device.type == "cpu":
            stack.enter_context(patch.object(c4, "is_cuda", return_value=True))
            stack.enter_context(
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                )
            )
            stack.enter_context(
                patch.object(c4, "topk_page_table_transform_", side_effect=map_slots)
            )
        for rows in batch_sizes:
            row = torch.arange(rows)
            table = (
                perm[(row % 2)[:, None] * pages_per_req + torch.arange(pages_per_req)]
                .int()
                .to(device)
            )
            lens = (row * 13 % (pages_per_req * page + 1)).int().to(device)
            meta = PagedIndexerMetadata(
                256, page, table, lens, backend.dsa_topk_backend.should_use_topk_v2()
            )
            backend.forward_metadata = SimpleNamespace(indexer_metadata=meta)
            q = torch.zeros(rows, heads, 128)
            q[:, :, 0] = 1
            q[:, :, 1] = (row % 3 - 1)[:, None].float() * 0.5
            q = q.to(device, c4.FP8_DTYPE)
            weights = torch.full((rows, heads, 1), 1.0 / heads, device=device)
            physical = torch.empty((rows, topk), dtype=torch.int32, device=device)
            ref_physical, ref_raw = (
                torch.empty_like(physical),
                torch.empty_like(physical),
            )
            with envs.SGLANG_DSV4_HISPARSE_PREFILL_TP_SHARD.override(False):
                backend._score_c4_indexer_on_device(
                    layer, batch, q, weights, ref_physical, ref_raw
                )
                assert meta.hisparse_prefill_shard is None
            # The prefill score kernel indexes device-local pages. Its TopK
            # must still address this rank's differently ordered physical KV.
            local_keys = payload.to(device).clone()
            meta.prefill_index = SimpleNamespace(
                page_table=(
                    (row % 2)[:, None] * pages_per_req + torch.arange(pages_per_req)
                )
                .int()
                .to(device),
                take_for_scoring=lambda layer_key: (local_keys,),
            )
            with envs.SGLANG_DSV4_HISPARSE_PREFILL_TP_SHARD.override(False):
                backend._score_c4_indexer_on_device(
                    layer, batch, q, weights, physical, None
                )
                torch.testing.assert_close(
                    physical.sort().values, ref_physical.sort().values
                )
            with (
                envs.SGLANG_DSV4_HISPARSE_PREFILL_TP_SHARD.override(True),
                patch.object(
                    backend.token_to_kv_pool,
                    "get_index_k_with_scale_buffer",
                    side_effect=AssertionError("prefill scored the host pool"),
                ),
                patch.object(
                    backend, "_score_c4_rows", wraps=backend._score_c4_rows
                ) as score,
            ):
                for obj, field, value in (
                    (batch, "forward_mode", ForwardMode.DECODE),
                    (batch, "eager_mixed_as_extend", True),
                    (meta, "use_prefill_cuda_graph", True),
                    (layer, "use_fp4_indexer", True),
                    (backend.token_to_kv_pool, "offload_c4_indexer", False),
                ):
                    with patch.object(obj, field, value):
                        assert (
                            backend._hisparse_prefill_shard(
                                batch, layer, meta, rows, topk
                            )
                            is None
                        )
                for raw in (None, torch.empty_like(physical)):
                    backend._score_c4_indexer_on_device(
                        layer, batch, q, weights, physical, raw
                    )
                    assert meta.hisparse_prefill_shard is not None
                    owned = meta.hisparse_prefill_shard.rows
                    assert (
                        0
                        < score.call_args.args[2].shape[0]
                        == owned.stop - owned.start
                        < rows
                    )
                    torch.testing.assert_close(
                        physical.sort().values, ref_physical.sort().values
                    )
                    if raw is not None:
                        torch.testing.assert_close(
                            raw.sort().values, ref_raw.sort().values
                        )
                        torch.testing.assert_close(
                            physical,
                            map_slots(raw.clone(), table, row.to(device), page),
                        )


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
                    side_effect=lambda *, physical_cores: 4 if physical_cores else 8,
                ),
                envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(0),
            ):
                with envs.SGLANG_INDEX_LAYER_AHEAD.override(False):
                    assert CPUDecodeIndexer(64).num_threads == 4
                with envs.SGLANG_INDEX_LAYER_AHEAD.override(True):
                    assert CPUDecodeIndexer(64).num_threads == 2
            with envs.SGLANG_DSV4_CPU_INDEXER_THREADS.override(2):
                indexer = CPUDecodeIndexer(64)
            assert indexer.num_threads == 2
            _check_rank(rank, device, indexer)
            _check_prefill_rank(rank, device)
            assert torch.get_num_threads() == 1
    finally:
        dist.destroy_process_group()


def test_eager_tp_topk(tmp_path):
    mp.spawn(_run_rank, args=(str(tmp_path / "gloo"), "gloo"), nprocs=2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_breakable_graph_tp_topk(tmp_path):
    mp.spawn(_run_rank, args=(str(tmp_path / "nccl"), "nccl"), nprocs=2)
