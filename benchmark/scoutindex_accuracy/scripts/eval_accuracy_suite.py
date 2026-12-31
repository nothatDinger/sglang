#!/usr/bin/env python3
"""Deterministic OpenAI-API evaluation harness for ScoutIndex DeepSeek-V4 accuracy suites.

Supports:
  - LongBench (14 tasks), L-Eval (13 open-ended tasks), RULER (13 tasks x multi-length)
  - Greedy deterministic decoding (temperature=0.0, top_p=1.0, seed=42)
  - Zero-restart hot-switch control file atomic updates (for Exp 2 & Exp 3)
  - Optional logprobs capture (top_logprobs=20) & Exact-GPU reference comparison
    (Token Exact-Match Rate, First-Diverge Step, Next-Token Logprob KL Divergence)
  - Per-sample JSONL checkpointing & seamless ``--resume``
  - Built-in ``--mock-server`` offline mode for CI/devbox end-to-end smoke testing
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from metrics import compute_next_token_kl, compute_output_agreement, score_sample  # noqa: E402
from prepare_datasets import LEVAL_TASKS, LONGBENCH_TASKS, RULER_TASKS  # noqa: E402


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _http_post_json(
    url: str, body: dict[str, Any], timeout: float = 600.0, retries: int = 3
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"POST {url} failed after {retries} attempts: {last_exc}")


def _detect_model_name(base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data", [])
            if models:
                return str(models[0]["id"])
    except Exception as exc:
        raise RuntimeError(f"Could not query {url} to auto-detect model name: {exc}") from exc
    raise RuntimeError(f"No models returned by {url}")


def _mock_generate(sample: dict[str, Any], capture_logprobs: bool) -> dict[str, Any]:
    """Deterministic offline generator for smoke testing without a GPU server."""
    answers = sample.get("answers", [])
    if sample.get("metric") == "ruler_all":
        text = " ".join(str(a) for a in answers)
    elif answers:
        text = str(answers[0])
    else:
        text = "ok"
    tokens = text.split()
    top_lps = (
        [{tok: -0.05, "<alt>": -3.2} for tok in tokens]
        if capture_logprobs
        else []
    )
    return {
        "prediction": text,
        "tokens": tokens,
        "top_logprobs": top_lps,
        "latency_s": 0.001,
        "prompt_tokens": max(1, len(sample.get("prompt", "").split())),
        "completion_tokens": len(tokens),
    }


def _call_sglang_completion(
    *,
    base_url: str,
    model: str,
    sample: dict[str, Any],
    endpoint: str,
    seed: int,
    capture_logprobs: bool,
    top_logprobs: int,
    timeout: float,
    max_new_tokens_override: int | None,
) -> dict[str, Any]:
    max_toks = int(max_new_tokens_override or sample.get("max_new_tokens", 64))
    t0 = time.perf_counter()
    if endpoint == "chat":
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": sample["prompt"]}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_toks,
            "seed": seed,
        }
        if capture_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        resp = _http_post_json(url, body, timeout=timeout)
        choice = resp["choices"][0]
        text = str(choice.get("message", {}).get("content", "") or "")
        tokens: list[str] = []
        step_top_lps: list[dict[str, float]] = []
        lp_obj = choice.get("logprobs") or {}
        for item in lp_obj.get("content") or []:
            tok = str(item.get("token", ""))
            tokens.append(tok)
            tmap: dict[str, float] = {}
            for cand in item.get("top_logprobs") or []:
                tmap[str(cand["token"])] = float(cand["logprob"])
            if tok and tok not in tmap and item.get("logprob") is not None:
                tmap[tok] = float(item["logprob"])
            step_top_lps.append(tmap)
    else:
        url = f"{base_url.rstrip('/')}/v1/completions"
        body = {
            "model": model,
            "prompt": sample["prompt"],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_toks,
            "seed": seed,
        }
        if capture_logprobs:
            body["logprobs"] = top_logprobs
        resp = _http_post_json(url, body, timeout=timeout)
        choice = resp["choices"][0]
        text = str(choice.get("text", "") or "")
        tokens = []
        step_top_lps = []
        lp_obj = choice.get("logprobs") or {}
        raw_toks = lp_obj.get("tokens") or []
        raw_top = lp_obj.get("top_logprobs") or []
        for idx, tok in enumerate(raw_toks):
            tokens.append(str(tok))
            tmap = {}
            if idx < len(raw_top) and isinstance(raw_top[idx], dict):
                tmap = {str(k): float(v) for k, v in raw_top[idx].items()}
            step_top_lps.append(tmap)

    usage = resp.get("usage") or {}
    return {
        "prediction": text,
        "tokens": tokens,
        "top_logprobs": step_top_lps,
        "latency_s": round(time.perf_counter() - t0, 4),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", len(tokens))),
    }


def _discover_task_files(
    datasets_dir: Path,
    suites: list[str],
    ruler_lengths: list[int],
    task_filter: set[str] | None,
) -> list[tuple[str, str, str, Path]]:
    """Return list of (suite, length_bucket, task, jsonl_path)."""
    found: list[tuple[str, str, str, Path]] = []
    if "longbench" in suites:
        for task in LONGBENCH_TASKS:
            if task_filter and task not in task_filter:
                continue
            p = datasets_dir / "longbench" / f"{task}.jsonl"
            if p.is_file():
                found.append(("longbench", "native", task, p))
    if "leval" in suites:
        for task in LEVAL_TASKS:
            if task_filter and task not in task_filter:
                continue
            p = datasets_dir / "leval" / f"{task}.jsonl"
            if p.is_file():
                found.append(("leval", "native", task, p))
    if "ruler" in suites:
        for length in ruler_lengths:
            for task in RULER_TASKS:
                if task_filter and task not in task_filter:
                    continue
                p = datasets_dir / "ruler" / f"len_{length}" / f"{task}.jsonl"
                if p.is_file():
                    found.append(("ruler", str(length), task, p))
    return found


def _load_existing_predictions(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec:
                    done[str(rec["id"])] = rec
            except Exception:
                continue
    return done


def evaluate_suite(args: argparse.Namespace) -> dict[str, Any]:
    if args.control_file and args.control_json:
        ctrl_payload = json.loads(args.control_json)
        _atomic_write_json(args.control_file, ctrl_payload)
        print(f"[eval] Updated hot-switch control file {args.control_file}: {ctrl_payload}")
        # Brief pause so filesystem mtime settles cleanly before first request
        time.sleep(0.15)

    model_name = args.model
    if not args.mock_server and not model_name:
        model_name = _detect_model_name(args.base_url)
    elif args.mock_server and not model_name:
        model_name = "mock-deepseek-v4-flash"

    task_filter = set(args.tasks) if args.tasks else None
    task_files = _discover_task_files(
        args.datasets_dir, args.suites, args.ruler_lengths, task_filter
    )
    if not task_files:
        raise FileNotFoundError(
            f"No prepared dataset files found under {args.datasets_dir} "
            f"for suites={args.suites}, ruler_lengths={args.ruler_lengths}. "
            "Run prepare_datasets.py first."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_root = args.output_dir / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    task_summaries: dict[str, dict[str, Any]] = {}
    suite_buckets: dict[str, list[float]] = {}
    all_agree_rates: list[float] = []
    all_kls: list[float] = []

    print(
        f"[eval] Tag='{args.tag}' | model='{model_name}' | tasks={len(task_files)} "
        f"| concurrency={args.concurrency} | logprobs={args.logprobs}"
    )

    for suite, bucket, task, src_path in task_files:
        task_key = f"{suite}/{bucket}/{task}" if suite == "ruler" else f"{suite}/{task}"
        out_file = (
            pred_root / suite / f"len_{bucket}" / f"{task}.jsonl"
            if suite == "ruler"
            else pred_root / suite / f"{task}.jsonl"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)

        samples = [
            json.loads(line)
            for line in src_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.max_samples_per_task is not None:
            samples = samples[: args.max_samples_per_task]

        existing = _load_existing_predictions(out_file) if args.resume else {}
        ref_map: dict[str, dict[str, Any]] = {}
        if args.ref_predictions_dir is not None:
            ref_file = (
                args.ref_predictions_dir / "predictions" / suite / f"len_{bucket}" / f"{task}.jsonl"
                if suite == "ruler"
                else args.ref_predictions_dir / "predictions" / suite / f"{task}.jsonl"
            )
            if not ref_file.is_file():
                ref_file = (
                    args.ref_predictions_dir / suite / f"len_{bucket}" / f"{task}.jsonl"
                    if suite == "ruler"
                    else args.ref_predictions_dir / suite / f"{task}.jsonl"
                )
            ref_map = _load_existing_predictions(ref_file)

        todo = [s for s in samples if str(s["id"]) not in existing]
        results_by_id = dict(existing)

        def _eval_one(sample: dict[str, Any]) -> dict[str, Any]:
            if args.mock_server:
                gen = _mock_generate(sample, args.logprobs)
            else:
                gen = _call_sglang_completion(
                    base_url=args.base_url,
                    model=model_name,
                    sample=sample,
                    endpoint=args.endpoint,
                    seed=args.seed,
                    capture_logprobs=args.logprobs,
                    top_logprobs=args.top_logprobs,
                    timeout=args.timeout,
                    max_new_tokens_override=args.max_new_tokens,
                )
            sc = score_sample(sample["metric"], gen["prediction"], sample["answers"])
            rec: dict[str, Any] = {
                "id": sample["id"],
                "suite": suite,
                "task": task,
                "category": sample.get("category", ""),
                "length_bucket": bucket,
                "metric": sample["metric"],
                "answers": sample["answers"],
                "prediction": gen["prediction"],
                "score": round(sc, 4),
                "latency_s": gen["latency_s"],
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
            }
            if args.logprobs:
                rec["tokens"] = gen["tokens"]
                rec["top_logprobs"] = gen["top_logprobs"]
            return rec

        if todo:
            with out_file.open("a" if args.resume else "w", encoding="utf-8") as fout:
                if args.concurrency <= 1:
                    for sample in todo:
                        rec = _eval_one(sample)
                        results_by_id[str(rec["id"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                else:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=args.concurrency
                    ) as ex:
                        futs = [ex.submit(_eval_one, s) for s in todo]
                        for fut in concurrent.futures.as_completed(futs):
                            rec = fut.result()
                            results_by_id[str(rec["id"])] = rec
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()

        ordered = [results_by_id[str(s["id"])] for s in samples if str(s["id"]) in results_by_id]
        mean_score = sum(r["score"] for r in ordered) / max(1, len(ordered))

        # Optional comparison against Exact GPU reference predictions
        agree_rates: list[float] = []
        str_matches: list[float] = []
        first_divs: list[int] = []
        kl_vals: list[float] = []
        if ref_map:
            for r in ordered:
                ref = ref_map.get(str(r["id"]))
                if ref is None:
                    continue
                ag = compute_output_agreement(
                    r.get("tokens", r["prediction"].split()),
                    ref.get("tokens", ref["prediction"].split()),
                    pred_text=r["prediction"],
                    ref_text=ref["prediction"],
                )
                agree_rates.append(ag["token_exact_match_rate"])
                str_matches.append(1.0 if ag["string_exact_match"] else 0.0)
                if ag["first_diverge_step"] is not None:
                    first_divs.append(ag["first_diverge_step"])
                if r.get("top_logprobs") and ref.get("top_logprobs"):
                    kl = compute_next_token_kl(r["top_logprobs"], ref["top_logprobs"])
                    if kl["steps"] > 0:
                        kl_vals.append(kl["mean_kl"])

        tsum: dict[str, Any] = {
            "suite": suite,
            "length_bucket": bucket,
            "task": task,
            "category": ordered[0]["category"] if ordered else "",
            "metric": ordered[0]["metric"] if ordered else "",
            "num_samples": len(ordered),
            "mean_score": round(mean_score, 4),
        }
        if agree_rates:
            tsum["token_exact_match_rate"] = round(sum(agree_rates) / len(agree_rates), 5)
            tsum["string_exact_match_rate"] = round(sum(str_matches) / len(str_matches), 5)
            tsum["mean_first_diverge_step"] = (
                round(sum(first_divs) / len(first_divs), 2) if first_divs else None
            )
            all_agree_rates.extend(agree_rates)
        if kl_vals:
            tsum["mean_next_token_kl"] = round(sum(kl_vals) / len(kl_vals), 6)
            all_kls.extend(kl_vals)

        task_summaries[task_key] = tsum
        sb_key = f"{suite}_{bucket}" if suite == "ruler" else suite
        suite_buckets.setdefault(sb_key, []).append(mean_score)

        extra_str = ""
        if agree_rates:
            extra_str += f" | tok_em={tsum['token_exact_match_rate']*100:.2f}%"
        if kl_vals:
            extra_str += f" | kl={tsum['mean_next_token_kl']:.5f}"
        print(f"  {task_key:<32s} n={len(ordered):>3d} | score={mean_score:6.2f}{extra_str}")

    suite_avgs = {
        k: round(sum(v) / len(v), 4) for k, v in sorted(suite_buckets.items()) if v
    }
    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tag": args.tag,
            "model": model_name,
            "endpoint": args.endpoint,
            "seed": args.seed,
            "logprobs": args.logprobs,
            "control_json": json.loads(args.control_json) if args.control_json else None,
        },
        "suite_averages": suite_avgs,
        "overall_token_exact_match_rate": (
            round(sum(all_agree_rates) / len(all_agree_rates), 5)
            if all_agree_rates
            else None
        ),
        "overall_mean_next_token_kl": (
            round(sum(all_kls) / len(all_kls), 6) if all_kls else None
        ),
        "tasks": task_summaries,
    }
    sum_path = args.output_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[eval] Suite averages: {suite_avgs}")
    print(f"[eval] Saved summary -> {sum_path}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description="ScoutIndex DeepSeek-V4 deterministic accuracy evaluation harness."
    )
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:30000")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--endpoint", choices=["completions", "chat"], default="completions")
    ap.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path("benchmark/scoutindex_accuracy/datasets"),
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["longbench", "leval", "ruler"],
        choices=["longbench", "leval", "ruler"],
    )
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument(
        "--ruler-lengths",
        nargs="+",
        type=int,
        default=[16384, 32768, 65536, 131072, 262144],
    )
    ap.add_argument("--max-samples-per-task", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--top-logprobs", type=int, default=20)
    ap.add_argument("--control-file", type=Path, default=None)
    ap.add_argument("--control-json", type=str, default=None)
    ap.add_argument("--ref-predictions-dir", type=Path, default=None)
    ap.add_argument("--tag", type=str, default="default")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mock-server", action="store_true")
    args = ap.parse_args()

    evaluate_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
