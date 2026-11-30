"""A model's logits dataclass must survive capture and replay for every bucket."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as impl,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=8, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@contextmanager
def _cpu_capture(cuda_graph, **kwargs):
    recorder = Mock(
        retain_for_replay=bcg._weak_ref_if_tensor,
        register_eager_call=cuda_graph._break_fns.append,
        end_current_segment=lambda: cuda_graph._segments.append(Mock()),
    )
    with bcg.use_breakable_capture_recorder(recorder):
        yield
    recorder.end_current_segment()


@pytest.mark.parametrize("debug_eager", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA graph capture"
            ),
        ),
    ],
)
def test_structured_decode_output(device, debug_eager):
    module = torch.get_device_module(device)
    group = SimpleNamespace(barrier=lambda: None, world_size=1)
    runner = SimpleNamespace(device_module=module, model_runner=Mock())
    with ExitStack() as stack:
        stack.enter_context(get_parallel().override(tp_group=group))
        stack.enter_context(envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE.override(False))
        backend = impl.BreakableCudaGraphBackend(runner, debug_eager=debug_eager)
        if device == "cpu":
            stack.enter_context(
                patch.object(impl, "BreakableCUDAGraphCapture", _cpu_capture)
            )
            stack.enter_context(
                patch.object(bcg, "get_device_module", return_value=module)
            )
        else:
            backend._pool = module.graph_pool_handle()
            backend._capture_stream = module.Stream()
        backing = torch.zeros(8, 3, device=device)
        logits = torch.zeros_like(backing)
        stamp = 0

        def make_forward(rows):
            def forward():
                # The decode runner owns this shared logits buffer. Other leaves
                # have independent token dimensions and non-tensor metadata.
                if device == "cuda" or debug_eager:
                    logits[:rows].copy_(backing[:rows] + 1)
                return LogitsProcessorOutput(
                    next_token_logits=logits[:rows],
                    hidden_states=backing[: 2 * rows],
                    next_token_sampling_mask_status=[rows, None],
                    customized_info={"stamp": [stamp], "scalar": backing[0, 0]},
                )

            return forward

        for rows in (4, 2):
            backend.capture_one(ShapeKey(size=rows), make_forward(rows))
        for stamp, rows in enumerate((2, 4, 2), 1):
            backing.fill_(10 * stamp)
            if device == "cpu" and not debug_eager:
                # A CPU segment has no graph writer; update the shared storage.
                logits[:rows].copy_(backing[:rows] + 1)
            out = backend.replay(ShapeKey(size=rows), None)
            assert isinstance(out, LogitsProcessorOutput)
            assert out.next_token_logits.data_ptr() == logits.data_ptr()
            torch.testing.assert_close(out.next_token_logits, backing[:rows] + 1)
            torch.testing.assert_close(out.hidden_states, backing[: 2 * rows])
            assert out.next_token_sampling_mask_status == [rows, None]
            assert out.customized_info["stamp"] == [stamp if debug_eager else 0]
            assert out.customized_info["scalar"].item() == 10 * stamp
