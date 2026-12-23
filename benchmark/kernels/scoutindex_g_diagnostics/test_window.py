"""Offline checks. The GPU mask below uses randomly generated, fictional UUIDs."""

import io
import json
import math
import os
import tempfile
import unittest
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import scoutindex_g_window as w


def fake_layer(i, scout, single, base_ns=0):
    a = base_ns + 10_000_000 + i * (1_050_000 if scout else 1_000_000)
    b = a + 100_000
    c = a + (120_000 if scout or single else 25_000)
    d, e, f = c + 60_000, c + 35_000 + 60_000, a + 250_000
    first = i == 0 and scout
    return [
        a,
        0 if single else b,
        0 if first else c,
        d,
        e,
        f,
        b if single else 0,
        c if first else 0,
    ]


def fake_edge(kind, rank, fwd):
    scout = kind == "scout"
    period = 29_000_000 if scout else 26_000_000
    # The four device clocks have unrelated epochs, also above float precision.
    base = 2**57 + rank * 10**12 + period * fwd
    if scout:
        offsets = [
            -500,
            0,
            100,
            200,
            250,
            650,
            850,
            950,
            3000,
            24000,
            25000,
            26000,
            26100,
            26250,
            None,
            None,
        ]
    else:
        offsets = [
            -250,
            0,
            50,
            None,
            None,
            None,
            None,
            200,
            None,
            None,
            24000,
            24900,
            24950,
            25000,
            1400,
            23400,
        ]
    begin = fwd * period + rank * 1000
    return {
        "rank": rank,
        "forward": fwd,
        "bs": 96,
        "bucket": 96,
        "backend": w.BACKENDS[kind],
        "breaks": int(scout),
        "hits": ["enter", "copy", "ready", "exit"] if scout else [],
        "stamps": [base + dt * 1000 if dt is not None else 0 for dt in offsets],
        "begin_ns": begin,
        "end_ns": begin + (2_500_000 if scout else 100_000),
        "wait_ns": 2_000_000 if scout else 0,
        "copied": fwd % 8 == 0,
        "logged": fwd % 8 == 1,
    }


def fake_case(job, kind, folder, revision, single, edges=False):
    bs = job["target"]
    scout = kind == "scout"
    folder.mkdir()
    (folder / "client.ok").touch()
    (folder / "bench.jsonl").write_text(
        json.dumps(
            {
                "completed": bs,
                "total_input_tokens": 32768 * bs,
                "total_output_tokens": 512 * bs,
                "duration": 14,
                "output_throughput": 3510,
                "concurrency": bs,
                "mean_ttft_ms": 500,
                "mean_tpot_ms": 29 if scout else 26,
                "p95_tpot_ms": 30 if scout else 27,
            }
        )
    )
    with (folder / "decode-pid1.jsonl").open("w") as f:

        def emit(**kw):
            print(json.dumps(kw), file=f)

        emit(event="admit", time_ns=1, waits=[{}])
        emit(event="admit", time_ns=2, waits=[{}] * bs)
        for fid in range(1, 243):
            emit(
                event="decode",
                scheduler_forward=fid,
                decode_bs=bs,
                limit=290,
                time_ns=fid * (29000000 if scout else 26000000),
                waiting=0,
                prealloc=0,
                transferring=0,
                retracted=0,
            )
            emit(
                event="graph",
                scheduler_forward=fid,
                model_forward=fid + 101,
                backend=w.BACKENDS[kind],
                raw_bs=bs,
                bucket=bs,
                revision=revision,
            )
    for rank in range(4):
        with (folder / f"window-rank{rank}-pid1.jsonl").open("w") as out:
            for fwd in range(102, 344):
                if edges:
                    print(json.dumps(fake_edge(kind, rank, fwd)), file=out)
                    continue
                if fwd % 17 != 2:
                    continue
                # Device epochs differ across ranks. Only same-device differences
                # are meaningful, including for a missing intermediate probe.
                if rank == 2 and fwd == 172:
                    continue
                base_ns = (
                    2**56 + rank * 10**12 + fwd * (29_000_000 if scout else 26_000_000)
                )
                data = {
                    "rank": rank,
                    "bs": bs,
                    "bucket": bs,
                    "forward": fwd,
                    "backend": w.BACKENDS[kind],
                    "graph_ms": 28.0 if scout else 25.0,
                    "breaks": int(scout),
                    "hits": [],
                    "layers": {
                        str(2 + 2 * i): fake_layer(i, scout, single, base_ns)
                        for i in range(21)
                    },
                }
                if scout:
                    data.update(
                        hits=["enter", "copy", "ready", "exit"],
                        host_wait_ms=2.8,
                        callback_ms=0.4,
                        to_copy_ms=0.1,
                        after_copy_ms=0.2,
                        kick_ms=0.1,
                    )
                print(json.dumps(data), file=out)


class WindowTest(unittest.TestCase):
    def test_intersections(self):
        for f in (True, False):
            for scout in (True, False):
                for single in (True, False):
                    mode, t = w.partition(
                        fake_layer(0 if f else 1, scout, single), f, scout
                    )
                    self.assertEqual(mode, "single" if single else "multi")
                    self.assertAlmostEqual(sum(t[k] for k in w.PARTS), 0.25)
                    self.assertAlmostEqual(
                        t["select_exposed_ms"], 0.06 if scout or single else 0
                    )
                    self.assertAlmostEqual(
                        t["swap_exposed_ms"], 0.035 if scout or single else 0.02
                    )
                    self.assertAlmostEqual(t["select_swap_span_ms"], 0.095)
                    self.assertAlmostEqual(t["window_except_swap_ms"], 0.215)
                    for name in ("select", "swap"):
                        self.assertAlmostEqual(
                            t[name + "_exposed_ms"] + t[name + "_clipped_ms"],
                            t[name + "_span_ms"],
                        )
        with self.assertRaises(ValueError):
            w.partition([0] * 8, False, True)
        with self.assertRaises(ValueError):
            w.partition(fake_layer(1, True, False), True, True)
        with self.assertRaises(ValueError):
            w.partition([1, 2, 3, 8, 5, 6, 0, 0], False, True)

    def test_mixed_routes(self):
        # Original single stream and ScoutIndex multi with CPU handoff both
        # have B <= C. Neither select nor swap should be clipped.
        for scout in (False, True):
            raw = {
                "backend": w.BACKENDS["scout" if scout else "orig"],
                "bs": 96,
                "bucket": 96,
                "rank": 0,
                "forward": 172,
                "breaks": int(scout),
                "hits": ["enter", "copy", "ready", "exit"] if scout else [],
                "graph_ms": 28.0 if scout else 25.0,
                "callback_ms": 0.4,
                "to_copy_ms": 0.05,
                "after_copy_ms": 0.25,
                "kick_ms": 0.1,
                "host_wait_ms": 2.0,
                "layers": {
                    str(i * 2 + 2): fake_layer(i, scout, not scout, 2**58)
                    for i in range(21)
                },
            }
            kind = "scout" if scout else "orig"
            result, layers = w.analyze_sample(raw, kind, 96, 11001, 96)
            self.assertEqual(result["route"], "multi" if scout else "single")
            self.assertEqual(result["select_clipped_ms"], 0)
            self.assertEqual(result["swap_clipped_ms"], 0)
            self.assertIsNone(layers[0]["between_csa_ms"])
            self.assertAlmostEqual(result["between_csa_ms"], 16 if scout else 15)
            self.assertAlmostEqual(result["edges_ms"], 6.35 if scout else 4.75)
            self.assertAlmostEqual(
                result["csa_finish_interval_ms"], 21 if scout else 20
            )

    def test_old_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = [
                {
                    "bs": 96,
                    "seed": 11001,
                    "forward": 17,
                    "rank": r,
                    "prepare_gap_ms": g,
                    "metadata_wait_ms": h,
                    "prepare_ms": h + 0.5,
                }
                for r, (g, h) in enumerate(((0.2, 3), (0.3, 2), (0.4, 4), (0.5, 0.1)))
            ]
            w.save(root / "ranks.csv", data)
            with redirect_stdout(io.StringIO()):
                w.audit(root, root / "done")
            got = w.rows(root / "done/by_seed.csv")[0]
            self.assertAlmostEqual(float(got["before_start_lower_ms_p50"]), 2.25)
            w.save(root / "ranks.csv", data[1:])
            with self.assertRaises(ValueError):
                w.audit(root, root / "missing")

    def test_gather(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            case = root / "scout/wave-test"
            case.mkdir(parents=True)
            w.save(
                root / "scout/trials.csv",
                [{"bs": 96, "seed": 1, "case": case.name, "status": "ok"}],
            )
            data = [
                {
                    "forward": 100,
                    "layer": layer,
                    "rank": r,
                    "service_ms": r * 0.01,
                    "gap_ms": 0.001,
                    "d2h_wait_ms": 0.002,
                    "tail_merge_ms": 0.01 * (r + 1),
                    "tp_gather_ms": 0.01 * (4 - r),
                }
                for layer in range(20)
                for r in range(4)
            ]
            w.save(case / "ranks.csv", data)
            aligned = [
                {"bs": 96, "seed": 1, "forward": 100, "rank": r} for r in range(4)
            ]
            step, counts = w.audit_peers(root, aligned)
            self.assertAlmostEqual(step[0]["gather_range_ms"], 0.6)
            self.assertAlmostEqual(step[0]["merge_gather_range_ms"], 0)
            self.assertEqual(step[0]["opposite_layers"], 20)
            self.assertEqual(counts[0]["max_gather"], 20)
            self.assertEqual(counts[3]["slow_cpu_and_min_gather"], 20)
            self.assertEqual(counts[0]["max_gap"], 0)
            w.save(case / "ranks.csv", data[1:])
            with self.assertRaises(ValueError):
                w.audit_peers(root, aligned)

    def test_edge_timestamps(self):
        for kind in w.BACKENDS:
            r = fake_edge(kind, 2, 180)
            route, t = w.edge_stamps(r, kind, 96, 96)
            self.assertEqual(route, "multi" if kind == "scout" else "single")
            _, nxt = w.edge_stamps(fake_edge(kind, 2, 181), kind, 96, 96)
            nxt[0] += 1
            delta = w.edge_period(t, nxt)
            self.assertAlmostEqual(
                delta["next_load_ms"], 0.499999 if kind == "scout" else 0.249999
            )
            self.assertAlmostEqual(
                sum(
                    delta[k]
                    for k in (
                        "entry_ms",
                        "metadata_ms",
                        "to_callback_ms",
                        "resume_ms",
                        "pre_csa_ms",
                    )
                ),
                delta["head_ms"],
            )
            self.assertAlmostEqual(
                sum(
                    delta[k]
                    for k in ("post_csa_ms", "logits_ms", "graph_tail_ms", "return_ms")
                ),
                delta["tail_ms"],
            )
            self.assertAlmostEqual(
                delta["post_to_load_ms"] + delta["next_load_ms"],
                delta["between_replays_ms"],
            )
            with self.assertRaises(ValueError):
                w.edge_period(nxt, t)
            for i in range(16):
                bad = r["stamps"].copy()
                bad[i] = 0 if bad[i] else t[2]
                with self.assertRaises(ValueError):
                    w.edge_stamps({**r, "stamps": bad}, kind, 96, 96)
            with self.assertRaises(ValueError):
                w.edge_stamps({**r, "breaks": 2}, kind, 96, 96)

    def test_end_to_end(self):
        self.check_report(False)

    def test_edge_report(self):
        self.check_report(True)

    def check_report(self, edges):
        m = w.setup(edges)
        mask = ",".join(f"GPU-{uuid.uuid4()}" for _ in range(4))
        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask),
        ):
            root = Path(td)
            cfg = {
                "mode": "windows",
                "probe": "edges-v1" if edges else "window-v1",
                "model": "fake",
                "node_map": "0,0,1,1",
                "bs": [96],
                "seed_order": [64, 96],
                "allocation": mask,
                "order": ["orig", "scout"],
            }
            m.g.dump(root / "config.json", cfg)
            for kind in cfg["order"]:
                parent = root / kind
                parent.mkdir()
                _a, plan = m.make_plan(cfg, kind, parent, root / "python")
                self.assertEqual(
                    [j["seed"] for j in plan["jobs"]], [11001, 11003, 11005]
                )
                self.assertEqual(
                    plan["services"][0]["env"]["CUDA_VISIBLE_DEVICES"], mask
                )
                m.g.dump(parent / "plan.json", plan)
                for j in plan["jobs"]:
                    fake_case(j, kind, parent / j["case"], m.REF[kind], False, edges)
            with redirect_stdout(io.StringIO()):
                w.report(m, root)
                w.report(m, root)
            pairs = w.rows(root / "paired.csv")
            self.assertEqual(len(pairs), 3)
            if edges:
                for pair in pairs:
                    self.assertEqual(pair["orig_n"], "128")
                    self.assertEqual(pair["scout_n"], "128")
                    for k, expected in (
                        ("matched_gpu_period_ms", 3.0),
                        ("matched_dispatch_period_ms", 3.0),
                        ("replay_ms", 1.25),
                        ("head_ms", 1.2),
                        ("callback_ms", 0.4),
                        ("resume_ms", 0.2),
                        ("csa_span_ms", -1.0),
                        ("tail_ms", 0.65),
                        ("edges_ms", 1.85),
                        ("between_replays_ms", 1.75),
                        ("next_load_ms", 0.25),
                        ("host_wait_ms", 2.0),
                    ):
                        self.assertAlmostEqual(float(pair[k]), expected, msg=k)
                steps = w.rows(root / "steps.csv")
                self.assertEqual(len(steps), 128 * 6)
                self.assertAlmostEqual(float(steps[0]["host_end_spread_ms"]), 0.003)
                self.assertEqual(len(w.rows(root / "ranks.csv")), 128 * 6 * 4)
                first = next((root / "scout").glob("wave-*/window-rank3-*.jsonl"))
                lines = first.read_text().splitlines(keepends=True)
                lines.pop(len(lines) // 2)
                first.write_text("".join(lines))
                with self.assertRaisesRegex(ValueError, "缺少 TP4"):
                    w.report(m, root)
                return
            for pair in pairs:
                for k, expected in (
                    ("graph_ms", 3),
                    ("select_exposed_ms", 1.2),
                    ("callback_ms", 0.4),
                    ("other_ms", 2.6),
                    ("later_ms", 0),
                    ("between_csa_ms", 1.0),
                    ("edges_ms", 1.6),
                    ("csa_finish_interval_ms", 1.0),
                    ("matched_gpu_period_ms", 3.0),
                    ("matched_dispatch_period_ms", 3.0),
                ):
                    self.assertTrue(
                        math.isclose(float(pair[k]), expected, abs_tol=1e-7), k
                    )
            intervals = w.rows(root / "intervals.csv")
            self.assertEqual(len(intervals), 60)
            self.assertEqual(
                (intervals[0]["from_layer"], intervals[0]["to_layer"]), ("2", "4")
            )
            for row in intervals:
                expected = 0.0 if row["metric"] == "window_ms" else 0.05
                self.assertAlmostEqual(float(row["delta_mean"]), expected)
                self.assertEqual(int(row["positive"]), 3 if expected else 0)
            first = next((root / "scout").glob("wave-*/window-rank3-*.jsonl"))
            first.rename(first.with_suffix(".unused"))
            with self.assertRaises(ValueError):
                w.report(m, root)


if __name__ == "__main__":
    unittest.main()
