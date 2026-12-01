"""HiSparse C4 index keys stay in HBM across prefill chunks and survive on the host."""

import gc
import pickle
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.kvcache import dsv4_index_k_cache as copy_kernel
from sglang.kernels.ops.kvcache.dsv4_index_k_cache import index_key_views
from sglang.srt.layers.attention.dsv4.compressor_v2 import CompressorBackendMixin
from sglang.srt.layers.attention.dsv4.cpu_indexer import cpu_index_topk
from sglang.srt.layers.attention.dsv4.indexer import FP8_DTYPE, C4IndexerBackendMixin
from sglang.srt.layers.attention.dsv4.prefill_index_cache import request_index_caches
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")
register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")
register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.fixture(params=["cpu", "accelerator"])
def device(request):
    if request.param == "cpu":
        # Exercise the same strided copies and sentinel masks on CPU CI.
        with patch.object(
            copy_kernel,
            "_copy_index_rows",
            InterpretedFunction(copy_kernel._copy_index_rows.fn),
        ):
            yield torch.device("cpu")
        return
    for kind in ("cuda", "xpu"):
        module = getattr(torch, kind, None)
        if module is not None and module.is_available():
            yield torch.device(kind, module.current_device())
            return
    pytest.skip("requires a CUDA, ROCm or XPU accelerator")


class IndexFixture:
    page = 64
    layer = (1, 3)
    physical = [[7, 2, 11, 4, 8, 1], [9, 6, 12, 3, 10, 5]]

    def __init__(self, device, fp4=False, shuffle=False, split=False):
        self.device, self.fp4, self.shuffle = device, fp4, shuffle
        self.requests = [
            SimpleNamespace(kv=ReqKvInfo()),
            SimpleNamespace(kv=ReqKvInfo()),
        ]
        full_page = 4 * self.page
        self.req_to_token = (
            torch.tensor(self.physical, device=device)[:, :, None] * full_page
            + torch.arange(full_page, device=device)
        ).flatten(1)
        shapes = (
            [(13, 1, 4, self.page, 16), (13, 1, 4, self.page)]
            if split
            else [(13, self.page * (68 if fp4 else 132))]
        )
        host, mapped = [], []
        for shape in shapes:
            if device.type == "cpu":
                cpu = view = torch.zeros(shape, dtype=torch.uint8)
            else:
                from sglang.srt.mem_cache.pool_host.common import (
                    alloc_mapped_host_buffer,
                )

                cpu, view = alloc_mapped_host_buffer(shape, torch.uint8, device)
            host.append(cpu)
            mapped.append(view)
        if split:
            mapped[0] = mapped[0].view(torch.float4_e2m1fn_x2)
        self.host, self.mapped = tuple(host), tuple(mapped)

    def batch(self, ids, ends, extends, finals, *, padding=0, query_index=None):
        owners = request_index_caches([self.requests[i] for i in ids], finals)
        indices = torch.tensor(ids, device=self.device)
        locs, lengths = [], []
        for req, end, extend in zip(ids, ends, extends):
            pos = torch.arange(end - extend, end, device=self.device)
            lengths.append(pos + 1)
            locs.append(torch.where(pos % 4 == 3, self.req_to_token[req, pos] // 4, 0))
        locs.append(torch.zeros(padding, device=self.device, dtype=torch.int64))
        lengths.append(locs[-1])
        out_loc = torch.cat(locs)
        backend = C4IndexerBackendMixin()
        backend.req_to_token = self.req_to_token
        backend.token_to_kv_pool = SimpleNamespace(offload_c4_indexer=True)
        metadata = SimpleNamespace(
            compressed_page_size=self.page, page_table=self.req_to_token[:, ::256]
        )
        backend._prepare_prefill_index_cache(
            SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                hisparse_prefill_caches=owners,
                extend_is_final_cpu=finals,
            ),
            metadata,
            physical_out_loc=out_loc,
            seq_lens=ends,
            extend_lens=extends,
            req_pool_indices=indices,
            causal_seq_lens=torch.cat(lengths),
            query_index=query_index,
        )
        return metadata.prefill_index

    def views(self, buffers):
        return index_key_views(
            buffers[0].view(torch.uint8),
            buffers[1] if len(buffers) == 2 else None,
            self.page,
            self.fp4,
            self.shuffle,
        )

    def rows(self, buffers, slots):
        return [
            v[slots // self.page, slots % self.page // 16, slots % 16].cpu()
            for v in self.views(buffers)
        ]

    def write(self, buffers, slots, values):
        for view in self.views(buffers):
            cols = torch.arange(view[0, 0, 0].numel(), device=view.device)
            data = (values.to(view.device)[:, None] * 3 + cols) % 251 + 1
            view[slots // self.page, slots % self.page // 16, slots % 16] = (
                data.reshape(-1, *view.shape[3:]).to(view.dtype)
            )

    def append(self, batch):
        buffers = batch.begin_layer(self.layer, self.mapped)
        new = batch.out_loc > 0
        self.write(buffers, batch.out_loc[new], batch.host_out_loc[new])
        batch.publish(self.layer, self.mapped, fp4=self.fp4, preshuffle=self.shuffle)
        scoring = batch.take_for_scoring(self.layer)
        assert buffers is scoring
        batch.finish_layer(self.layer)
        if self.device.type != "cpu":
            # Only the scoring stream is synchronized, to check the backup join.
            torch.get_device_module(self.device).current_stream(
                self.device
            ).synchronize()
        return scoring


@pytest.mark.parametrize(
    "fp4,shuffle,split",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, False, True),
    ],
)
def test_chunked_prefill_two_copies_and_independent_eviction(
    device, fp4, shuffle, split
):
    f = IndexFixture(device, fp4, shuffle, split)
    a, b = f.requests
    first = f.batch([0], [1030], [1030], [False])
    gpu = f.append(first)
    assert gpu[0].data_ptr() != f.mapped[0].data_ptr()
    positive = first.out_loc > 0
    first_host = first.host_out_loc[positive].cpu()
    first_gpu = first.out_loc[positive]
    saved = f.rows(gpu, first_gpu)
    for cpu, dev in zip(f.rows(f.host, first_host), saved):
        torch.testing.assert_close(cpu, dev)

    # Poison one old host key. Reading it back for the next chunk would spoil
    # HBM history; backing up a whole shared page would overwrite it on CPU.
    f.write(f.host, first_host[-1:], torch.tensor([999]))
    poisoned = f.rows(f.host, first_host[-1:])
    second = f.batch([0], [1311], [281], [False])
    continued = f.append(second)
    assert continued[0].data_ptr() == gpu[0].data_ptr()
    for actual, expected in zip(f.rows(continued, first_gpu), saved):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(f.rows(f.host, first_host[-1:]), poisoned):
        torch.testing.assert_close(actual, expected)
    f.write(f.host, first_host[-1:], first_host[-1:])

    # B starts from a host-cached prefix, in the same forward as A's last chunk.
    b_prefix = torch.arange(64) + f.physical[1][0] * f.page
    f.write(f.host, b_prefix, b_prefix)
    batch = f.batch(
        [0, 1],
        [1317, 268],
        [6, 11],
        [True, False],
        padding=3,
        query_index=slice(1, None, 2),
    )
    assert a.kv.prefill_index_cache is None
    assert b.kv.prefill_index_cache is batch.caches[1]
    scoring = f.append(batch)
    assert batch.caches[0].layers == {}
    assert not batch.active_layers and not batch.backups
    assert batch.page_table[:, 0].tolist() == [1] * 3 + [batch.starts[1]] * 5 + [0] * 2
    for actual, expected in zip(f.rows(scoring, first_gpu), saved):
        torch.testing.assert_close(actual, expected)
    b_slots = torch.arange(64, device=device) + batch.starts[1] * f.page
    for actual, expected in zip(f.rows(scoring, b_slots), f.rows(f.host, b_prefix)):
        torch.testing.assert_close(actual, expected)
    retained = b.kv.prefill_index_cache.layers[f.layer][1]
    assert retained[0].size(0) == 1 + batch.pages[1]
    assert retained[0].data_ptr() != scoring[0].data_ptr()
    old = weakref.ref(scoring[0])
    del scoring
    gc.collect()
    assert old() is not None
    ForwardBatch.release_finished_prefill_index_pages(
        SimpleNamespace(
            hisparse_prefill_caches=batch.caches, extend_is_final_cpu=batch.finals
        )
    )
    assert old() is None

    # A final chunk that does not complete another group of four still scores
    # its retained prefix and releases the last request's pages.
    host_before = [buf.clone() for buf in f.host]
    last = f.batch([1], [270], [2], [True])
    scoring = f.append(last)
    assert b.kv.prefill_index_cache is None and last.caches[0].layers == {}
    assert scoring[0].data_ptr() == retained[0].data_ptr()
    assert last.caches[0].final_layers[0] is scoring
    for after, before in zip(f.host, host_before):
        torch.testing.assert_close(after, before)


def test_retract_and_request_row_reuse(device):
    f = IndexFixture(device)
    batch = f.batch([0], [256], [256], [False])
    gpu = f.append(batch)
    owner = batch.caches[0]
    assert pickle.loads(pickle.dumps(owner)).layers == {}
    old = weakref.ref(gpu[0])
    del gpu
    f.requests[0].kv.reset_for_retract()
    gc.collect()
    assert not owner.layers and old() is None
    next_req = f.batch([0], [3], [3], [True])
    assert next_req.caches[0] is not owner
    assert torch.count_nonzero(f.append(next_req)[0][0]) == 0


def test_all_layers_live_until_final_prefill_and_cpu_decode_uses_their_backups(device):
    pools = [IndexFixture(device), IndexFixture(device)]
    refs = []
    for end, size, final in ((253, 253, False), (264, 11, True)):
        batch = pools[0].batch([0], [end], [size], [final])
        for index, pool in enumerate(pools):
            layer = (0, index)
            hbm = batch.begin_layer(layer, pool.mapped)
            slots = batch.out_loc[batch.out_loc > 0]
            row = (slots // pool.page, slots % pool.page // 16, slots % 16)
            logical = slots - pool.page
            keys, scales = pool.views(hbm)
            values = torch.zeros((len(slots), 8, 16), device=device)
            values[:, 0, 0] = 1
            keys[row] = values.to(FP8_DTYPE).view(torch.uint8)
            scales[row] = (logical + 1 if index == 0 else 66 - logical).float()[:, None]
            batch.publish(layer, pool.mapped, fp4=False, preshuffle=False)
            assert batch.take_for_scoring(layer) is hbm
            batch.finish_layer(layer)
            if final:
                refs.append(weakref.ref(hbm[0]))
            del keys, scales, hbm
    assert all(ref() is not None for ref in refs)
    ForwardBatch.release_finished_prefill_index_pages(
        SimpleNamespace(
            hisparse_prefill_caches=batch.caches, extend_is_final_cpu=[True]
        )
    )
    assert all(ref() is None for ref in refs)
    if device.type != "cpu":
        torch.get_device_module(device).current_stream(device).synchronize()
    q = torch.zeros(1, 1, 128)
    q[0, 0, 0] = 1
    for pool, expected in zip(pools, ([62, 63, 64, 65], [0, 1, 2, 3])):
        positions = cpu_index_topk(
            q.to(FP8_DTYPE),
            torch.ones(1, 1),
            (pool.host[0], None),
            torch.tensor([pool.physical[0]], dtype=torch.int32),
            [66],
            (1, 4),
            page_size=pool.page,
            fp8_dtype=FP8_DTYPE,
            preshuffle=False,
            weight_scale=1,
        )
        assert positions[0].sort().values.tolist() == expected


def test_prefill_compressor_writes_device_decode_writes_host(device):
    f = IndexFixture(device)
    batch = f.batch([0], [12], [12], [True])
    compressor = Mock(is_in_indexer=True, ratio=4)
    backend = CompressorBackendMixin()
    backend.token_to_kv_pool = Mock(offload_c4_indexer=True, uniform_fp8=False)
    backend.token_to_kv_pool.get_index_k_page_size.return_value = f.page
    backend.token_to_kv_pool.get_index_k_with_scale_buffer.return_value = f.mapped[0]
    backend.enable_deepseek_v4_fp4_indexer = False
    backend.forward_metadata = SimpleNamespace(
        core_metadata=SimpleNamespace(c4_out_loc=batch.host_out_loc),
        indexer_metadata=SimpleNamespace(prefill_index=batch),
    )

    def compress(**kwargs):
        dest = kwargs["out_loc"]
        mask = dest > 0
        f.write((kwargs["kv_cache"],), dest[mask], batch.host_out_loc[mask])

    backend._forward_compress_all_in_one = Mock(side_effect=compress)
    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
        backend.forward_indexer_compressor(
            torch.empty(0), SimpleNamespace(forward_mode=mode), 3, compressor
        )
        written = backend._forward_compress_all_in_one.call_args.kwargs
        if mode.is_decode():
            assert written["out_loc"] is batch.host_out_loc
            assert written["kv_cache"].data_ptr() == f.mapped[0].data_ptr()
        else:
            layer = (id(backend.token_to_kv_pool), 3)
            scored = batch.take_for_scoring(layer)
            assert written["out_loc"] is batch.out_loc
            assert (
                written["kv_cache"].data_ptr()
                == scored[0].data_ptr()
                != f.mapped[0].data_ptr()
            )
            batch.finish_layer(layer)
            backend.forward_metadata.indexer_metadata.prefill_index = None
