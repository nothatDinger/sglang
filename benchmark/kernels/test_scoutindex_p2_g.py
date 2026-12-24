"""Offline checks, no CUDA context or server is created."""

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import scoutindex_p1_g as runner
import scoutindex_p2_g as p2


class TestStageG(unittest.TestCase):
    def test_gpuq_mask(self):
        masks = [
            ",".join(str(i) for i in reversed(range(4))),
            ",".join("GPU-" + str(uuid.uuid4()) for _ in range(4)),
        ]
        for mask in masks:
            with patch.dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=mask,
                D_GPUS="invalid",
                DECODE_GPUS="invalid",
            ):
                self.assertEqual(runner.allocation(), mask)
        for bad in ("", "1,2", "1,2,2,3", "-1,2,3,4", "1,2,3,4,5", "1,2,3,"):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=bad),
                self.assertRaises(ValueError),
            ):
                runner.allocation()

    def test_p2_probe_requires_a_predicted_query(self):
        args = ["run", "G", "--variant", "p1", "--out", "unused", "--model", "fake"]
        for mode in ("oneshot", "delta"):
            flags = [*args, "--kv-prefetch", "1", "--prefetch-mode", mode]
            with self.subTest(mode=mode):
                with (
                    redirect_stderr(io.StringIO()) as err,
                    self.assertRaises(SystemExit),
                ):
                    runner.options([*flags, "--layer-ahead", "0"])
                self.assertIn("--layer-ahead 1", err.getvalue())
                self.assertEqual(
                    runner.options([*flags, "--layer-ahead", "1"]).prefetch_mode, mode
                )

    def test_three_modes_and_paired_report(self):
        mask = ",".join("GPU-" + str(uuid.uuid4()) for _ in range(4))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=mask,
                D_GPUS="invalid",
                MODEL_PATH="fake-test-model",
            ),
        ):
            root = Path(tmp)
            for trace in ("scheduler", "layers"):
                out = root / trace
                cmd = [
                    sys.executable,
                    p2.__file__,
                    "run",
                    "--out",
                    str(out),
                    "--dry-run",
                ]
                if trace == "layers":
                    cmd.append("--layers")
                dry = subprocess.check_output(cmd, text=True)
                self.assertEqual(dry.count("CUDA_VISIBLE_DEVICES=" + mask), 3)
                self.assertEqual(dry.count("--disaggregation-mode decode"), 3)
                self.assertEqual(dry.count("--fake-prefill"), 9)
                self.assertEqual(dry.count("SGLANG_INDEX_LAYER_AHEAD=1"), 3)
                self.assertEqual(dry.count("SGLANG_DSV4_C4_KV_PREFETCH=0"), 1)
                self.assertEqual(
                    dry.count("SGLANG_DSV4_C4_MODEL_TIMING=1"),
                    3 if trace == "layers" else 0,
                )
                self.assertFalse(out.exists())

            cfg = dict(
                model="fake-test-model",
                node_map="0,0,1,1",
                trace="scheduler",
                allocation=mask,
            )
            (root / "config.json").write_text(json.dumps(cfg))
            for idx, mode in enumerate(p2.MODES):
                folder = root / mode
                folder.mkdir()
                with patch.object(
                    sys,
                    "argv",
                    [
                        "runner",
                        "run",
                        "G",
                        "--variant",
                        "p1",
                        "--layer-ahead",
                        "1",
                        "--out",
                        str(folder),
                        "--bs",
                        "288",
                        "--fixed-rids",
                        "--kv-prefetch",
                        str(int(idx > 0)),
                        "--prefetch-mode",
                        mode if idx else "legacy",
                    ],
                ):
                    plan = runner.make_plan(runner.options())
                runner.dump(folder / "plan.json", plan)
                rows = []
                for j in reversed(plan["jobs"]):
                    rows.append(
                        dict(
                            status="ok",
                            seed=j["seed"],
                            case=j["case"],
                            target=288,
                            quiet_n=130,
                            completed=288,
                            ol=512,
                            prefetch_mode=mode,
                            trace="scheduler",
                            step_ms=45 - idx,
                            step_p95_ms=47 - idx,
                            tpot_mean_ms=44 - idx,
                            tpot_p95_ms=46 - idx,
                            d_tok_s=6000 + idx * 600,
                        )
                    )
                runner.write_csv(folder / "trials.csv", rows)
            p2.report(root)
            with (root / "paired.csv").open(encoding="utf-8-sig") as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs), 9)
            self.assertEqual(float(pairs[3]["saved_step_ms"]), 2)
            self.assertEqual(float(pairs[3]["throughput_gain_pct"]), 20)
            rows[0]["seed"] = rows[1]["seed"]
            runner.write_csv(folder / "trials.csv", rows)
            with self.assertRaises(ValueError):
                p2.report(root)
