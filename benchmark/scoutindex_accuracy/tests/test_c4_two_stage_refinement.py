"""Unit tests for ScoutIndex two-stage refinement, hot-switch control, metrics, and pipeline.

Pure-Python tests run anywhere (including CPU-only CI without PyTorch).
PyTorch + C++ JIT extension tests automatically run whenever ``torch`` is installed
(e.g. on the downstream GPU/Xeon server) to verify FP8/FP4 Stage-1/Stage-2 exactness,
preshuffled layouts, dirty tail merge, and async C4MailboxWorker two-stage handshake.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "benchmark" / "scoutindex_accuracy" / "scripts"
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(SCRIPTS_DIR))

import aggregate_fidelity_logs as agg  # noqa: E402
import metrics  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure-Python tests (zero torch / GPU requirement)
# ---------------------------------------------------------------------------


def test_metrics_scorers_and_kl():
    assert metrics.score_sample("qa_f1", "The quick brown fox", ["quick brown fox"]) == 100.0
    assert metrics.score_sample("rouge_l", "ScoutIndex refines top 2k in L2", ["ScoutIndex refines top 2k in L2"]) == 100.0
    assert metrics.score_sample("rouge_zh", "深度求索模型使用稀疏注意力", ["深度求索模型使用稀疏注意力"]) == 100.0
    assert metrics.score_sample("count", "There are 7 paragraphs", ["7"]) == 100.0
    assert metrics.score_sample("retrieval_en", "Paragraph 12", ["Paragraph 12"]) == 100.0
    assert metrics.score_sample("code_sim", "return x + 1", ["return x + 1"]) == 100.0
    assert metrics.score_sample("ruler_all", "Magic numbers: 1234567 and 7654321", ["1234567", "7654321"]) == 100.0
    assert metrics.score_sample("ruler_all", "Only 1234567 found", ["1234567", "7654321"]) == 50.0
    assert metrics.score_sample("ruler_part", "The answer is Veridia-001.", ["Veridia-001", "Veridia"]) == 100.0

    ag_eq = metrics.compute_output_agreement(["a", "b", "c"], ["a", "b", "c"], "a b c", "a b c")
    assert ag_eq["token_exact_match_rate"] == 1.0
    assert ag_eq["first_diverge_step"] is None
    assert ag_eq["string_exact_match"] is True

    ag_diff = metrics.compute_output_agreement(["a", "x", "c"], ["a", "b", "c"], "a x c", "a b c")
    assert ag_diff["first_diverge_step"] == 1
    assert abs(ag_diff["token_exact_match_rate"] - 2.0 / 3.0) < 1e-6

    lp_ref = [{"a": -0.1, "b": -2.5}, {"c": -0.2, "d": -2.0}]
    kl_zero = metrics.compute_next_token_kl(lp_ref, lp_ref)
    assert kl_zero["mean_kl"] < 1e-9
    lp_shifted = [{"a": -2.5, "b": -0.1}, {"c": -0.2, "d": -2.0}]
    kl_pos = metrics.compute_next_token_kl(lp_shifted, lp_ref)
    assert kl_pos["mean_kl"] > 0.5


def test_parse_refine_layers_spec_pure_python(tmp_path: Path):
    import importlib.util
    import types

    try:
        from sglang.srt.layers.attention.dsv4 import c4_fidelity_recorder as rec_mod
    except ImportError:
        # Load module cleanly in torch-less CPU CI with lightweight env stubs.
        class _EnvVal:
            def __init__(self, val):
                self._val = val

            def get(self):
                return self._val

        fake_envs = types.SimpleNamespace(
            SGLANG_DSV4_C4_REFINE_ALPHA=_EnvVal(1.0),
            SGLANG_DSV4_C4_REFINE_LAYERS=_EnvVal("all"),
            SGLANG_DEBUG_C4_INDEX_FIDELITY_DIR=_EnvVal(None),
            SGLANG_DEBUG_C4_INDEX_FIDELITY_EVERY=_EnvVal(16),
            SGLANG_DEBUG_C4_INDEX_FIDELITY_ALPHAS=_EnvVal(("1.0", "2.0")),
            SGLANG_DEBUG_C4_REFINE_CONTROL_FILE=_EnvVal(None),
        )
        fake_env_mod = types.ModuleType("sglang.srt.environ")
        fake_env_mod.envs = fake_envs  # type: ignore[attr-defined]
        sys.modules.setdefault("sglang", types.ModuleType("sglang"))
        sys.modules.setdefault("sglang.srt", types.ModuleType("sglang.srt"))
        sys.modules["sglang.srt.environ"] = fake_env_mod
        mod_path = (
            REPO_ROOT / "python/sglang/srt/layers/attention/dsv4/c4_fidelity_recorder.py"
        )
        spec = importlib.util.spec_from_file_location("c4_fidelity_recorder_ut", mod_path)
        assert spec is not None and spec.loader is not None
        rec_mod = importlib.util.module_from_spec(spec)
        sys.modules["c4_fidelity_recorder_ut"] = rec_mod
        spec.loader.exec_module(rec_mod)

    parse_refine_layers = rec_mod.parse_refine_layers
    ActiveRefinePolicy = rec_mod.ActiveRefinePolicy

    all_spec = parse_refine_layers("all")
    assert all_spec.matches(layer_id=3, csa_idx=1) is True
    assert all_spec.matches(layer_id=1, csa_idx=0) is False  # l0 never refined

    none_spec = parse_refine_layers("none")
    assert none_spec.matches(layer_id=3, csa_idx=1) is False

    csa_spec = parse_refine_layers("csa:1,3,5-7,20")
    assert csa_spec.matches(layer_id=3, csa_idx=1) is True
    assert csa_spec.matches(layer_id=5, csa_idx=2) is False
    assert csa_spec.matches(layer_id=13, csa_idx=6) is True
    assert csa_spec.matches(layer_id=41, csa_idx=20) is True
    assert csa_spec.matches(layer_id=1, csa_idx=0) is False

    raw_spec = parse_refine_layers("3,19,41")
    assert raw_spec.matches(layer_id=19, csa_idx=9) is True
    assert raw_spec.matches(layer_id=17, csa_idx=8) is False

    pol = ActiveRefinePolicy(mode="refine", alpha=2.0, layers=csa_spec, tag="test")
    assert pol.alpha_for_layer(3, 1) == 2.0
    assert pol.alpha_for_layer(5, 2) == 1.0
    assert pol.alpha_for_layer(1, 0) == 1.0

    # Verify HotRefineController JSON hot-reload
    ctrl_path = tmp_path / "ctrl.json"
    ctrl_path.write_text(
        json.dumps({"mode": "refine", "alpha": 2.5, "refine_layers": "csa:4,9", "tag": "loi"}),
        encoding="utf-8",
    )
    rec_mod.envs.SGLANG_DEBUG_C4_REFINE_CONTROL_FILE = type(
        "_E", (), {"get": staticmethod(lambda: str(ctrl_path))}
    )()
    ctl = rec_mod.HotRefineController()
    p1 = ctl.refresh_step()
    assert p1.mode == "refine" and p1.alpha == 2.5 and p1.tag == "loi"
    assert p1.alpha_for_layer(9, 4) == 2.5 and p1.alpha_for_layer(11, 5) == 1.0


def test_prepare_eval_aggregate_smoke_e2e(tmp_path: Path):
    ds_dir = tmp_path / "datasets"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "prepare_datasets.py"),
            "--output-dir",
            str(ds_dir),
            "--ruler-lengths",
            "2048",
            "4096",
            "--synthetic-smoke",
            "--verify",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Verification PASSED" in res.stdout

    # Run mock exact evaluation & mock candidate evaluation with hot-control & KL comparison
    ctrl_file = tmp_path / "hot_control.json"
    exact_out = tmp_path / "out_exact"
    cand_out = tmp_path / "out_cand"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "eval_accuracy_suite.py"),
            "--mock-server",
            "--datasets-dir",
            str(ds_dir),
            "--suites",
            "longbench",
            "leval",
            "ruler",
            "--ruler-lengths",
            "2048",
            "4096",
            "--max-samples-per-task",
            "2",
            "--concurrency",
            "2",
            "--logprobs",
            "--control-file",
            str(ctrl_file),
            "--control-json",
            '{"mode":"exact","alpha":1.0,"refine_layers":"none","tag":"exact"}',
            "--tag",
            "exact",
            "--output-dir",
            str(exact_out),
        ],
        check=True,
    )
    assert ctrl_file.is_file()
    exact_sum = json.loads((exact_out / "summary.json").read_text(encoding="utf-8"))
    assert len(exact_sum["tasks"]) == 14 + 13 + 13 * 2  # 53 task-length slices

    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "eval_accuracy_suite.py"),
            "--mock-server",
            "--datasets-dir",
            str(ds_dir),
            "--suites",
            "ruler",
            "--ruler-lengths",
            "2048",
            "--tasks",
            "niah_single_1",
            "vt",
            "qa_1",
            "--max-samples-per-task",
            "2",
            "--logprobs",
            "--ref-predictions-dir",
            str(exact_out),
            "--resume",
            "--tag",
            "refine_alpha2",
            "--output-dir",
            str(cand_out),
        ],
        check=True,
    )
    cand_sum = json.loads((cand_out / "summary.json").read_text(encoding="utf-8"))
    assert cand_sum["overall_token_exact_match_rate"] == 1.0
    assert cand_sum["overall_mean_next_token_kl"] < 1e-8

    # Synthetic smoke test for aggregator & sensitivity ranking
    smoke_res = agg.run_synthetic_smoke()
    assert smoke_res["per_layer_count"] == 21


# ---------------------------------------------------------------------------
# 2. PyTorch + C++ JIT extension tests (runs on GPU/Xeon server with torch)
# ---------------------------------------------------------------------------


def _brute_force_scores_fp8(q_f32, w_f32, keys_u8, scales_f32, pt_row, length, lut):
    import torch

    page_size = keys_u8.size(1) * 16
    out = torch.empty((length,), dtype=torch.float32)
    for pos in range(length):
        pg = int(pt_row[pos // page_size].item())
        slot = pos % page_size
        k_bytes = keys_u8[pg, slot // 16, slot % 16].reshape(-1).long()
        k_vec = lut[k_bytes]
        sc = float(scales_f32[pg, slot // 16, slot % 16, 0].item())
        dots = torch.relu(q_f32 @ k_vec)
        out[pos] = float((dots * w_f32).sum().item()) * sc
    return out


@pytest.mark.parametrize("preshuffle", [False, True])
@pytest.mark.parametrize("compact_tail", [False, True])
def test_cpp_two_stage_fp8_exactness_and_dirty_tail(preshuffle: bool, compact_tail: bool):
    torch = pytest.importorskip("torch")
    from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel, _value_table

    kernel = _cpu_kernel(amx=False)
    fp8_dtype = torch.float8_e4m3fn
    lut = _value_table(fp8_dtype)

    rng = torch.Generator(device="cpu").manual_seed(1234)
    bs, heads, topk, page_size = 3, 32, 16, 64
    alpha = 2.0
    max_cand = int(math.ceil(alpha * topk))  # 32
    num_pages = 12
    lengths = [10, 80, 145]  # includes short row (<=topk) + normal + non-tile-multiple

    raw_keys = torch.randint(0, 256, (num_pages, page_size // 16, 16, 8, 16), dtype=torch.uint8, generator=rng)
    if preshuffle:
        # Non-contiguous tile stride mimicking preshuffled paged layout
        keys = raw_keys.permute(0, 1, 3, 2, 4).contiguous().permute(0, 1, 3, 2, 4)
    else:
        keys = raw_keys
    scales = torch.rand((num_pages, page_size // 16, 16, 1), dtype=torch.float32, generator=rng) * 0.5 + 0.5
    pt = torch.tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.int32
    )
    # Mark tail slot of row 2 as dirty
    write_locs = torch.tensor([10 * page_size + (144 % page_size)], dtype=torch.int32)
    dirty_meta = torch.zeros((bs, 4 + 16), dtype=torch.int32)
    kernel.build_dirty_meta(
        pt, torch.tensor(lengths, dtype=torch.int32), write_locs, page_size, topk, 0, bs, dirty_meta, compact_tail
    )

    q_pred = torch.randn((bs, heads, 128), dtype=torch.float32, generator=rng)
    w_pred = torch.rand((bs, heads), dtype=torch.float32, generator=rng)
    q_exact = q_pred + 0.4 * torch.randn((bs, heads, 128), dtype=torch.float32, generator=rng)
    w_exact = w_pred + 0.1 * torch.rand((bs, heads), dtype=torch.float32, generator=rng)

    max_tiles = (max_cand + 15) // 16
    pk = torch.empty((bs, max_tiles, 16, 8, 16), dtype=torch.uint8)
    ps = torch.empty((bs, max_tiles, 16, 1), dtype=torch.float32)
    cand_pos = torch.empty((bs, max_cand), dtype=torch.int32)
    cand_counts = torch.zeros((bs,), dtype=torch.int32)
    out_idx = torch.full((bs, topk), -1, dtype=torch.int32)
    out_scores = torch.zeros((bs, topk), dtype=torch.float32)

    m1 = kernel.fp8_stage1_shortlist_prepack(
        q_pred, w_pred, keys, scales, pt, dirty_meta, lut, 2, max_cand,
        pk, ps, cand_pos, cand_counts, out_idx, False, True, True, 0, 0, True
    )
    m2 = kernel.fp8_stage2_refine_prepacked(
        q_exact, w_exact, pk, ps, cand_pos, cand_counts, dirty_meta, lut, 2,
        out_idx, out_scores, False, True, 0, 0, True
    )
    assert m1["score_ms"] >= 0.0 and m2["score_ms"] >= 0.0

    final_idx = torch.empty_like(out_idx)
    kernel.fp8_tail_merge(
        out_idx, out_scores, dirty_meta, q_exact, w_exact, keys, scales, lut, 0, 0, final_idx
    )

    # Row 0: short row length=10 <= topk=16
    assert final_idx[0, :10].tolist() == list(range(10))
    assert all(x == -1 for x in final_idx[0, 10:].tolist())

    # Row 1 (clean) & Row 2 (dirty tail): verify refined set == exact top-k restricted to shortlist + tail
    for r in (1, 2):
        s_pred = _brute_force_scores_fp8(q_pred[r], w_pred[r], keys, scales, pt[r], lengths[r], lut)
        s_ex = _brute_force_scores_fp8(q_exact[r], w_exact[r], keys, scales, pt[r], lengths[r], lut)
        clean_len = lengths[r] - (1 if r == 2 else 0)
        shortlist = set(torch.topk(s_pred[:clean_len], max_cand).indices.tolist())
        assert set(cand_pos[r, : cand_counts[r]].tolist()) == shortlist
        cand_with_tail = sorted(shortlist | ({lengths[r] - 1} if r == 2 else set()))
        cand_scores = torch.tensor([s_ex[p].item() for p in cand_with_tail])
        expected = {cand_with_tail[i] for i in torch.topk(cand_scores, topk).indices.tolist()}
        got = set(final_idx[r].tolist())
        assert got == expected, f"Row {r} mismatch: diff={got ^ expected}"

        # Mathematical identity check: |Refined ∩ TrueTopK| == |Shortlist_with_tail ∩ TrueTopK|
        true_topk = set(torch.topk(s_ex, topk).indices.tolist())
        assert len(got & true_topk) == len(set(cand_with_tail) & true_topk)


def test_cpp_mailbox_worker_two_stage_async_handshake():
    torch = pytest.importorskip("torch")
    from sglang.srt.layers.attention.dsv4.cpu_indexer import _cpu_kernel, _value_table

    kernel = _cpu_kernel(amx=False)
    fp8_dtype = torch.float8_e4m3fn
    lut = _value_table(fp8_dtype)

    num_layers, local_rows, topk, heads, page_size = 3, 2, 16, 32, 64
    num_pages = 8
    rng = torch.Generator(device="cpu").manual_seed(99)
    keys = torch.randint(0, 256, (num_pages, page_size // 16, 16, 8, 16), dtype=torch.uint8, generator=rng)
    scales = torch.rand((num_pages, page_size // 16, 16, 1), dtype=torch.float32, generator=rng) * 0.5 + 0.5
    pt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32)
    lengths = torch.tensor([110, 140], dtype=torch.int32)

    step_ctrl = torch.zeros((8,), dtype=torch.int64)
    mailbox_sync = torch.zeros((num_layers, 16), dtype=torch.int64)
    dirty_meta = torch.zeros((local_rows, 4 + 16), dtype=torch.int32)
    kernel.build_dirty_meta(pt, lengths, None, page_size, topk, 0, local_rows, dirty_meta, False)

    plan = kernel.C4MailboxPlan(num_layers, local_rows, topk, heads, page_size, False)
    plan.bind_control(step_ctrl, mailbox_sync, dirty_meta)

    alphas = [1.0, 2.0, 3.0]
    outs = []
    for p, alpha in enumerate(alphas):
        in_q = torch.randint(0, 200, (local_rows, heads, 128), dtype=torch.uint8, generator=rng)
        in_w = torch.rand((local_rows, heads), dtype=torch.float32, generator=rng)
        out_i = torch.full((local_rows, topk), -1, dtype=torch.int32)
        out_s = torch.zeros((local_rows, topk), dtype=torch.float32)
        plan.configure_layer(p, 3 + 2 * p, keys, scales, lut, 1.0, False, in_q, None, in_w, out_i, out_s)
        if alpha > 1.0:
            in_q_ex = torch.randint(0, 200, (local_rows, heads, 128), dtype=torch.uint8, generator=rng)
            in_w_ex = torch.rand((local_rows, heads), dtype=torch.float32, generator=rng)
            plan.configure_layer_refine(p, alpha, in_q_ex, None, in_w_ex)
        outs.append((out_i, out_s))

    worker = kernel.C4MailboxWorker()
    try:
        seq = worker.allocate_step_seq()
        step_ctrl[0] = seq
        step_ctrl[1] = 1
        step_ctrl[2] = 1
        worker.kick_plan(plan, seq, pt, 2, False, True, True, 0, 0, True)

        # Simulate GPU releasing predicted Q (slot 0) and exact refine Q (slot 3) layer by layer
        def sim_gpu():
            for p, alpha in enumerate(alphas):
                mailbox_sync[p, 0] = seq  # kQReadyIdx
                if alpha > 1.0:
                    # Wait briefly then release exact query for Stage 2
                    t0 = time.monotonic()
                    while int(mailbox_sync[p, 13].item()) < seq and (time.monotonic() - t0) < 5.0:
                        time.sleep(0.001)
                    assert int(mailbox_sync[p, 13].item()) >= seq, f"Layer {p} Stage 1 did not publish kStage1DoneIdx"
                    mailbox_sync[p, 3] = seq  # kRefineQReadyIdx
                t0 = time.monotonic()
                while int(mailbox_sync[p, 8].item()) < seq and (time.monotonic() - t0) < 5.0:
                    time.sleep(0.001)
                assert int(mailbox_sync[p, 8].item()) >= seq, f"Layer {p} did not publish kTopkReadyIdx"

        th = threading.Thread(target=sim_gpu)
        th.start()
        th.join(timeout=15.0)
        assert not th.is_alive(), "Simulated GPU handshake timed out (deadlock!)"
        worker.wait_step(seq)

        stats = plan.layer_stats()
        assert len(stats) == 3
        assert stats[0]["refine_alpha"] == 1.0
        assert stats[1]["refine_alpha"] == 2.0 and stats[1]["refine_score_ms"] >= 0.0
        assert stats[2]["refine_alpha"] == 3.0 and stats[2]["prepack_ms"] >= 0.0
        for p in range(num_layers):
            assert (outs[p][0] >= 0).all()
    finally:
        worker.close()
