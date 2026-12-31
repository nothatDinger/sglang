#!/usr/bin/env python3
"""Zero-HuggingFace dataset preparation for ScoutIndex DeepSeek-V4 accuracy evaluation.

Prepares a unified JSONL layout for all 40 paper evaluation tasks without ever
contacting huggingface.co:
  1. LongBench (14 non-overlapping tasks):
       ModelScope ``ZhipuAI/LongBench`` (fallback: OpenCompass Aliyun OSS mirror).
  2. RULER (13 tasks x {16K, 32K, 64K, 128K, 256K}):
       Programmatic NVIDIA RULER templates backed by 100% ModelScope corpora
       (``AI-ModelScope/Needle-in-a-Haystack-Corpus``, ``modelscope/squad``,
       ``Melmaphother/Agent-R1-data`` / LongBench HotpotQA) + OpenCompass OSS fallback.
  3. L-Eval (13 open-ended tasks):
       Official GitHub repo ``https://github.com/OpenLMLab/LEval`` (or ``--leval-local-dir``).
  4. Optional extra ModelScope ultra-long datasets (``--suites extra_ms``):
       ``ZhipuAI/LongBench-v2``, ``InfiniAI/LVEval``, ``AI-ModelScope/mrcr``,
       ``evalscope/AA-LCR``, ``iic/ruler-128k-subset``.

Usage examples:
  # Full 40-task preparation with DeepSeek-V4 tokenizer calibration:
  python3 benchmark/scoutindex_accuracy/scripts/prepare_datasets.py \\
      --output-dir benchmark/scoutindex_accuracy/datasets \\
      --suites longbench ruler leval \\
      --ruler-lengths 16384 32768 65536 131072 262144 \\
      --ruler-num-samples 50 \\
      --tokenizer /path/to/DeepSeek-V4-Flash

  # Verify dataset completeness:
  python3 benchmark/scoutindex_accuracy/scripts/prepare_datasets.py \\
      --output-dir benchmark/scoutindex_accuracy/datasets --verify

  # Offline synthetic smoke fixtures (for unit tests / dry runs):
  python3 benchmark/scoutindex_accuracy/scripts/prepare_datasets.py \\
      --output-dir /tmp/scoutindex_smoke_ds --synthetic-smoke --verify
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

# Force offline mode for any transitive HF library so huggingface.co is NEVER contacted.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

# ---------------------------------------------------------------------------
# Canonical 40-task specifications matching ScoutIndex paper §7.2 Tables 5–7
# ---------------------------------------------------------------------------

LONGBENCH_TASKS: dict[str, dict[str, Any]] = {
    "qasper": {
        "category": "Single-Doc QA",
        "metric": "qa_f1",
        "max_new_tokens": 128,
        "prompt": (
            "You are given a scientific article and a question. Answer the question as "
            "concisely as you can, using a single phrase or sentence if possible. If the "
            "question cannot be answered based on the information in the article, write "
            '"unanswerable". If the question is a yes/no question, answer "yes", "no", '
            'or "unanswerable". Do not provide any explanation.\n\n'
            "Article: {context}\n\n"
            "Answer the question based on the above article as concisely as you can, "
            "using a single phrase or sentence if possible.\n\n"
            "Question: {input}\n\nAnswer:"
        ),
    },
    "multifieldqa_en": {
        "category": "Single-Doc QA",
        "metric": "qa_f1",
        "max_new_tokens": 64,
        "prompt": (
            "Read the following text and answer briefly.\n\n"
            "{context}\n\n"
            "Now, answer the following question based on the above text, only give me "
            "the answer and do not output any other words.\n\n"
            "Question: {input}\nAnswer:"
        ),
    },
    "hotpotqa": {
        "category": "Multi-Doc QA",
        "metric": "qa_f1",
        "max_new_tokens": 32,
        "prompt": (
            "Answer the question based on the given passages. Only give me the answer "
            "and do not output any other words.\n\n"
            "The following are given passages.\n{context}\n\n"
            "Answer the question based on the given passages. Only give me the answer "
            "and do not output any other words.\n\n"
            "Question: {input}\nAnswer:"
        ),
    },
    "2wikimqa": {
        "category": "Multi-Doc QA",
        "metric": "qa_f1",
        "max_new_tokens": 32,
        "prompt": (
            "Answer the question based on the given passages. Only give me the answer "
            "and do not output any other words.\n\n"
            "The following are given passages.\n{context}\n\n"
            "Answer the question based on the given passages. Only give me the answer "
            "and do not output any other words.\n\n"
            "Question: {input}\nAnswer:"
        ),
    },
    "musique": {
        "category": "Multi-Doc QA",
        "metric": "qa_f1",
        "max_new_tokens": 32,
        "prompt": (
            "Answer the question based on the given passages. Only give me the answer "
            "and do not output any other words.\n\n"
            "The following are given passages.\n{context}\n\n"
            "Answer the question based on the given passages. Only give me the answer "
            "and do not output any other words.\n\n"
            "Question: {input}\nAnswer:"
        ),
    },
    "dureader": {
        "category": "Multi-Doc QA",
        "metric": "rouge_zh",
        "max_new_tokens": 128,
        "prompt": (
            "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n"
            "请基于上述文章回答下面的问题。\n\n问题：{input}\n回答："
        ),
    },
    "multi_news": {
        "category": "Summarization",
        "metric": "rouge_l",
        "max_new_tokens": 512,
        "prompt": (
            "You are given several news passages. Write a one-page summary of all news.\n\n"
            "News:\n{context}\n\n"
            "Now, write a one-page summary of all the news.\n\nSummary:"
        ),
    },
    "qmsum": {
        "category": "Summarization",
        "metric": "rouge_l",
        "max_new_tokens": 512,
        "prompt": (
            "You are given a meeting transcript and a query containing a question or "
            "instruction. Answer the query in one or more sentences.\n\n"
            "Transcript:\n{context}\n\n"
            "Now, answer the query based on the above meeting transcript in one or more sentences.\n\n"
            "Query: {input}\nAnswer:"
        ),
    },
    "vcsum": {
        "category": "Summarization",
        "metric": "rouge_zh",
        "max_new_tokens": 512,
        "prompt": (
            "下面有一段会议记录，请你阅读后，总结这段会议的内容。\n会议记录：\n{context}\n\n会议总结："
        ),
    },
    "triviaqa": {
        "category": "Few-shot",
        "metric": "qa_f1",
        "max_new_tokens": 32,
        "prompt": (
            "Answer the question based on the given passage. Only give me the answer "
            "and do not output any other words. The following are some examples.\n\n"
            "{context}\n\n{input}"
        ),
    },
    "samsum": {
        "category": "Few-shot",
        "metric": "rouge_l",
        "max_new_tokens": 128,
        "prompt": (
            "Summarize the dialogue into a few short sentences. The following are some examples.\n\n"
            "{context}\n\n{input}"
        ),
    },
    "passage_count": {
        "category": "Synthetic",
        "metric": "count",
        "max_new_tokens": 32,
        "prompt": (
            "There are some paragraphs below sourced from Wikipedia. Some of them may be "
            "duplicates. Please carefully read these paragraphs and determine how many "
            "unique paragraphs there are after removing duplicates. In other words, how "
            "many non-repeating paragraphs are there in total?\n\n"
            "{context}\n\n"
            "Please enter the final count of unique paragraphs after removing duplicates. "
            "The output format should only contain the number, such as 1, 2, 3, and so on.\n\n"
            "The final answer is: "
        ),
    },
    "passage_retrieval_en": {
        "category": "Synthetic",
        "metric": "retrieval_en",
        "max_new_tokens": 32,
        "prompt": (
            "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine "
            "which paragraph the abstract is from.\n\n"
            "{context}\n\n"
            "The following is an abstract.\n\n{input}\n\n"
            "Please enter the number of the paragraph that the abstract is from. The answer "
            'format must be like "Paragraph 1", "Paragraph 2", etc.\n\n'
            "The answer is: "
        ),
    },
    "lcc": {
        "category": "Code",
        "metric": "code_sim",
        "max_new_tokens": 64,
        "prompt": (
            "Please complete the code given below.\n{context}Next line of code:\n"
        ),
    },
}

LEVAL_TASKS: dict[str, dict[str, Any]] = {
    "financial_qa": {"category": "QA", "metric": "rouge_l", "max_new_tokens": 256},
    "gov_report_summ": {"category": "Summ", "metric": "rouge_l", "max_new_tokens": 512},
    "legal_contract_qa": {"category": "QA", "metric": "rouge_l", "max_new_tokens": 256},
    "meeting_summ": {"category": "Summ", "metric": "rouge_l", "max_new_tokens": 512},
    "multidoc_qa": {"category": "QA", "metric": "rouge_l", "max_new_tokens": 256},
    "narrative_qa": {"category": "QA", "metric": "rouge_l", "max_new_tokens": 128},
    "natural_question": {"category": "QA", "metric": "qa_f1", "max_new_tokens": 64},
    "news_summ": {"category": "Summ", "metric": "rouge_l", "max_new_tokens": 512},
    "paper_assistant": {"category": "QA", "metric": "rouge_l", "max_new_tokens": 256},
    "patent_summ": {"category": "Summ", "metric": "rouge_l", "max_new_tokens": 512},
    "review_summ": {"category": "Summ", "metric": "rouge_l", "max_new_tokens": 512},
    "scientific_qa": {"category": "QA", "metric": "rouge_l", "max_new_tokens": 256},
    "tv_show_summ": {"category": "Summ", "metric": "rouge_l", "max_new_tokens": 512},
}

RULER_TASKS: dict[str, dict[str, Any]] = {
    "niah_single_1": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 64},
    "niah_single_2": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 64},
    "niah_single_3": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 64},
    "niah_multikey_1": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 64},
    "niah_multikey_2": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 64},
    "niah_multikey_3": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 64},
    "niah_multivalue": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 96},
    "niah_multiquery": {"category": "Retrieval", "metric": "ruler_all", "max_new_tokens": 96},
    "vt": {"category": "Multi-hop", "metric": "ruler_all", "max_new_tokens": 64},
    "cwe": {"category": "Aggregation", "metric": "ruler_all", "max_new_tokens": 128},
    "fwe": {"category": "Aggregation", "metric": "ruler_all", "max_new_tokens": 64},
    "qa_1": {"category": "QA", "metric": "ruler_part", "max_new_tokens": 32},
    "qa_2": {"category": "QA", "metric": "ruler_part", "max_new_tokens": 32},
}

# OpenCompass Shanghai Aliyun OSS mirrors (no HF required)
OPENCOMPASS_LONGBENCH_URL = (
    "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/Longbench.zip"
)
OPENCOMPASS_RULER_URL = (
    "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ruler.zip"
)
LEVAL_GITHUB_URL = "https://github.com/OpenLMLab/LEval.git"

# Fallback English essay paragraphs used only when both ModelScope & OSS are unreachable
# or in --synthetic-smoke mode.
_FALLBACK_ESSAY_PARAS = [
    (
        "Before college the two main things I worked on, outside of school, were writing and "
        "programming. I did not write essays. I wrote what beginning writers were supposed to "
        "write then, and probably still are: short stories. My stories were awful. They had "
        "hardly any plot, just characters with strong feelings, which I imagined made them deep."
    ),
    (
        "The first programs I tried writing were on the IBM 1401 that our school district used "
        "for data processing. This was in ninth grade, so I was thirteen or fourteen. The school "
        "district's 1401 happened to be in the basement of our junior high school, and my friend "
        "Rich and I got permission to use it. It was like a mini Bond villain's lair down there."
    ),
    (
        "With microcomputers, everything changed. Now you could have a computer sitting right "
        "in front of you, on a desk, that could respond to your keystrokes as it was running "
        "instead of just churning through a stack of punch cards and then stopping. Memory was "
        "tiny, yet the immediacy made experimentation feel alive in a completely new way."
    ),
    (
        "Systems researchers eventually noticed that hardware bottlenecks shift as soon as one "
        "layer is optimized. Eliminating redundant memory transfers reveals synchronization gaps "
        "that were previously invisible, and solving synchronization exposes fine-grained cache "
        "locality constraints inside modern wide-vector and matrix-accelerated server CPUs."
    ),
]

_WORD_ADJS = [
    "amber", "ancient", "arctic", "brisk", "calm", "cedar", "civic", "clear", "cobalt", "coral",
    "crisp", "delta", "eager", "elder", "ember", "faint", "frost", "gilded", "grand", "green",
    "harbor", "ivory", "jade", "keen", "linen", "lucid", "lunar", "maple", "misty", "noble",
    "ochre", "olive", "opal", "outer", "pearl", "pine", "plain", "polar", "proud", "quiet",
    "rapid", "regal", "river", "rocky", "royal", "rustic", "sable", "sandy", "sharp", "silver",
    "slate", "solar", "solid", "sonic", "stark", "steel", "stony", "stout", "sunny", "swift",
    "tidal", "timber", "topaz", "urban", "vivid", "warm", "west", "wild", "windy", "winter",
]

_WORD_NOUNS = [
    "anchor", "arch", "atlas", "badge", "basin", "beacon", "birch", "blade", "bloom", "bridge",
    "brook", "cabin", "cairn", "canal", "canyon", "cedar", "chord", "cliff", "clock", "cloud",
    "comet", "compass", "copper", "crane", "crest", "crown", "delta", "depot", "drift", "dune",
    "eagle", "ember", "falcon", "ferry", "field", "fjord", "flame", "flint", "forge", "fountain",
    "garden", "glacier", "grove", "harbor", "haven", "heron", "horizon", "island", "kernel", "lantern",
    "ledge", "lighthouse", "meadow", "mesa", "mirror", "monolith", "nebula", "orchard", "osprey", "pass",
    "pebble", "pillar", "plains", "plume", "portal", "prism", "quarry", "quartz", "rapids", "ridge",
]


class TokenCounter:
    """Calibrated token length counter using local DeepSeek-V4 tokenizer when provided."""

    def __init__(self, tokenizer_path: str | None = None) -> None:
        self._tok = None
        if tokenizer_path:
            try:
                from transformers import AutoTokenizer

                self._tok = AutoTokenizer.from_pretrained(
                    tokenizer_path,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                print(f"[tokenizer] Loaded local tokenizer from {tokenizer_path}")
            except Exception as exc:
                print(
                    f"[tokenizer] WARNING: could not load local tokenizer at "
                    f"{tokenizer_path} ({exc}); falling back to calibrated heuristic."
                )

    def count(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        # Accurate empirical ratio for English prose/digits (~1.33 tokens per whitespace word,
        # or ~3.8 chars/token for dense strings).
        words = len(text.split())
        chars_est = len(text) / 3.8
        return max(1, int(round(max(words * 1.32, chars_est))))


def _try_modelscope_download(dataset_id: str, target_dir: Path) -> Path | None:
    """Download a dataset repo from ModelScope without touching HuggingFace."""
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError:
        print(
            f"[modelscope] `modelscope` package not installed; skipping {dataset_id}. "
            "Install via `pip install modelscope`."
        )
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        print(f"[modelscope] Downloading dataset {dataset_id} -> {target_dir} ...")
        local_path = snapshot_download(
            dataset_id=dataset_id,
            repo_type="dataset",
            local_dir=str(target_dir),
        )
        return Path(local_path)
    except Exception as exc:
        print(f"[modelscope] WARNING: failed to download {dataset_id}: {exc}")
        return None


def _download_and_extract_zip(url: str, dest_dir: Path) -> Path | None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / Path(url).name
    try:
        print(f"[oss] Downloading {url} -> {zip_path} ...")
        urllib.request.urlretrieve(url, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        return dest_dir
    except Exception as exc:
        print(f"[oss] WARNING: failed to download/extract {url}: {exc}")
        return None


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# 1. LongBench (14 non-overlapping tasks)
# ---------------------------------------------------------------------------


def _locate_longbench_file(root: Path, task: str) -> Path | None:
    for candidate in [
        root / "data" / f"{task}.jsonl",
        root / f"{task}.jsonl",
        root / "Longbench" / "data" / f"{task}.jsonl",
        root / "Longbench" / f"{task}.jsonl",
    ]:
        if candidate.is_file():
            return candidate
    # Extract data.zip if ModelScope downloaded a zip archive
    for zpath in root.rglob("*.zip"):
        extract_dir = zpath.parent / "_extracted"
        if not extract_dir.exists():
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(extract_dir)
            except Exception:
                continue
        for match in extract_dir.rglob(f"{task}.jsonl"):
            return match
    for match in root.rglob(f"{task}.jsonl"):
        return match
    return None


def prepare_longbench(
    output_dir: Path, raw_dir: Path, *, max_samples: int | None = None
) -> dict[str, int]:
    lb_raw = raw_dir / "longbench"
    if not any(lb_raw.rglob("qasper.jsonl")):
        ms_dir = _try_modelscope_download("ZhipuAI/LongBench", lb_raw)
        if ms_dir is None or _locate_longbench_file(lb_raw, "qasper") is None:
            _download_and_extract_zip(OPENCOMPASS_LONGBENCH_URL, lb_raw)

    out_root = output_dir / "longbench"
    counts: dict[str, int] = {}
    for task, spec in LONGBENCH_TASKS.items():
        src = _locate_longbench_file(lb_raw, task)
        if src is None:
            print(f"[longbench] WARNING: missing source file for task {task} under {lb_raw}")
            counts[task] = 0
            continue
        raw_rows = _read_jsonl(src)
        if max_samples is not None:
            raw_rows = raw_rows[:max_samples]
        formatted: list[dict[str, Any]] = []
        for idx, row in enumerate(raw_rows):
            ctx = row.get("context", "")
            inp = row.get("input", "")
            prompt = spec["prompt"].format(context=ctx, input=inp)
            answers = row.get("answers", [])
            if isinstance(answers, str):
                answers = [answers]
            formatted.append(
                {
                    "id": str(row.get("_id", f"longbench_{task}_{idx}")),
                    "suite": "longbench",
                    "task": task,
                    "category": spec["category"],
                    "length_bucket": "native",
                    "prompt": prompt,
                    "answers": answers,
                    "all_classes": row.get("all_classes", None),
                    "metric": spec["metric"],
                    "max_new_tokens": spec["max_new_tokens"],
                    "meta": {
                        "language": row.get("language", "en"),
                        "native_length": row.get("length", None),
                    },
                }
            )
        _write_jsonl(out_root / f"{task}.jsonl", formatted)
        counts[task] = len(formatted)
        print(f"[longbench] Prepared {task}: {len(formatted)} samples")
    return counts


# ---------------------------------------------------------------------------
# 2. L-Eval (13 open-ended tasks via GitHub OpenLMLab/LEval)
# ---------------------------------------------------------------------------


def prepare_leval(
    output_dir: Path,
    raw_dir: Path,
    *,
    local_repo: Path | None = None,
    max_samples: int | None = None,
) -> dict[str, int]:
    leval_repo = local_repo if local_repo is not None else (raw_dir / "LEval")
    if not leval_repo.is_dir():
        leval_repo.parent.mkdir(parents=True, exist_ok=True)
        print(f"[leval] Cloning {LEVAL_GITHUB_URL} -> {leval_repo} ...")
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", LEVAL_GITHUB_URL, str(leval_repo)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            print(f"[leval] WARNING: git clone failed ({exc}); pass --leval-local-dir if pre-cloned.")

    data_root = leval_repo / "LEval-data" / "Open-ended-tasks"
    out_root = output_dir / "leval"
    counts: dict[str, int] = {}
    for task, spec in LEVAL_TASKS.items():
        src = data_root / f"{task}.jsonl"
        if not src.is_file():
            matches = list(leval_repo.rglob(f"{task}.jsonl")) if leval_repo.is_dir() else []
            src = matches[0] if matches else None
        if src is None or not src.is_file():
            print(f"[leval] WARNING: missing {task}.jsonl under {leval_repo}")
            counts[task] = 0
            continue
        raw_docs = _read_jsonl(src)
        formatted: list[dict[str, Any]] = []
        sample_idx = 0
        for doc_idx, doc in enumerate(raw_docs):
            doc_input = str(doc.get("input", ""))
            instructions = doc.get("instructions", [])
            outputs = doc.get("outputs", [])
            for q_idx, (inst, ref) in enumerate(zip(instructions, outputs)):
                prompt = (
                    f"Now you are given a very long document. Please follow the instruction "
                    f"based on this document.\n\nDocument:\n{doc_input}\n\n"
                    f"Instruction: {inst}\n\nAnswer:"
                )
                ans_list = ref if isinstance(ref, list) else [str(ref)]
                formatted.append(
                    {
                        "id": f"leval_{task}_d{doc_idx}_q{q_idx}",
                        "suite": "leval",
                        "task": task,
                        "category": spec["category"],
                        "length_bucket": "native",
                        "prompt": prompt,
                        "answers": ans_list,
                        "all_classes": None,
                        "metric": spec["metric"],
                        "max_new_tokens": spec["max_new_tokens"],
                        "meta": {"doc_idx": doc_idx, "q_idx": q_idx},
                    }
                )
                sample_idx += 1
                if max_samples is not None and sample_idx >= max_samples:
                    break
            if max_samples is not None and sample_idx >= max_samples:
                break
        _write_jsonl(out_root / f"{task}.jsonl", formatted)
        counts[task] = len(formatted)
        print(f"[leval] Prepared {task}: {len(formatted)} QA/summ pairs")
    return counts


# ---------------------------------------------------------------------------
# 3. RULER (all 13 tasks x 16K/32K/64K/128K/256K, 100% Zero-HF)
# ---------------------------------------------------------------------------


def _load_essay_corpus(raw_dir: Path) -> list[str]:
    corpus_dir = raw_dir / "ruler_corpora" / "essays"
    texts: list[str] = []
    if not corpus_dir.exists() or not any(corpus_dir.rglob("*")):
        _try_modelscope_download("AI-ModelScope/Needle-in-a-Haystack-Corpus", corpus_dir)
    if corpus_dir.exists():
        for ext in ("*.txt", "*.md", "*.jsonl", "*.json"):
            for fp in sorted(corpus_dir.rglob(ext)):
                try:
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                    if fp.suffix == ".jsonl":
                        for line in raw.splitlines():
                            obj = json.loads(line)
                            for k in ("text", "content", "essay", "context"):
                                if isinstance(obj.get(k), str) and len(obj[k]) > 100:
                                    texts.append(obj[k])
                                    break
                    elif fp.suffix == ".json":
                        obj = json.loads(raw)
                        if isinstance(obj, list):
                            for item in obj:
                                if isinstance(item, str) and len(item) > 100:
                                    texts.append(item)
                                elif isinstance(item, dict):
                                    for k in ("text", "content", "essay", "context"):
                                        if isinstance(item.get(k), str) and len(item[k]) > 100:
                                            texts.append(item[k])
                                            break
                    else:
                        if len(raw.strip()) > 100:
                            texts.append(raw.strip())
                except Exception:
                    continue
    paras: list[str] = []
    for t in texts:
        for p in t.split("\n\n"):
            p = " ".join(p.split())
            if len(p) >= 80:
                paras.append(p)
    if len(paras) < 20:
        # Check OpenCompass ruler.zip fallback if available
        oss_dir = raw_dir / "ruler_corpora" / "oss_ruler"
        if not oss_dir.exists():
            _download_and_extract_zip(OPENCOMPASS_RULER_URL, oss_dir)
        for fp in sorted(oss_dir.rglob("*.txt")) if oss_dir.exists() else []:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            for p in raw.split("\n\n"):
                p = " ".join(p.split())
                if len(p) >= 80:
                    paras.append(p)
    if len(paras) < 10:
        print("[ruler] Using built-in fallback essay corpus (no external corpus found).")
        paras = list(_FALLBACK_ESSAY_PARAS)
    return paras


def _load_qa_docs(raw_dir: Path, dataset_kind: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Load (qa_pairs, distractor_passages) from ModelScope/LongBench without HF."""
    qa_pairs: list[dict[str, Any]] = []
    passages: list[str] = []
    if dataset_kind == "squad":
        sq_dir = raw_dir / "ruler_corpora" / "squad"
        if not sq_dir.exists() or not any(sq_dir.rglob("*")):
            if _try_modelscope_download("modelscope/squad", sq_dir) is None:
                _try_modelscope_download("OmniData/SQuAD", sq_dir)
        for fp in sorted(sq_dir.rglob("*.json*")) if sq_dir.exists() else []:
            try:
                if fp.suffix == ".jsonl":
                    for row in _read_jsonl(fp):
                        ctx = row.get("context", "")
                        q = row.get("question", "")
                        ans = row.get("answers", {})
                        ans_list = ans.get("text", []) if isinstance(ans, dict) else (ans if isinstance(ans, list) else [str(ans)])
                        if ctx and q and ans_list:
                            passages.append(ctx)
                            qa_pairs.append({"question": q, "answers": ans_list, "gold_docs": [ctx]})
                else:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(obj, dict) and "data" in obj:
                        for art in obj["data"]:
                            for para in art.get("paragraphs", []):
                                ctx = para.get("context", "")
                                if not ctx:
                                    continue
                                passages.append(ctx)
                                for qa in para.get("qas", []):
                                    q = qa.get("question", "")
                                    ans_list = [a["text"] for a in qa.get("answers", []) if "text" in a]
                                    if q and ans_list:
                                        qa_pairs.append({"question": q, "answers": ans_list, "gold_docs": [ctx]})
            except Exception:
                continue
    else:  # hotpotqa
        hp_dir = raw_dir / "ruler_corpora" / "hotpotqa"
        lb_hp = _locate_longbench_file(raw_dir / "longbench", "hotpotqa")
        if lb_hp is not None and lb_hp.is_file():
            for row in _read_jsonl(lb_hp):
                ctx = str(row.get("context", ""))
                q = str(row.get("input", ""))
                ans = row.get("answers", [])
                if isinstance(ans, str):
                    ans = [ans]
                chunks = [c.strip() for c in ctx.split("\n\n") if len(c.strip()) > 60]
                if chunks and q and ans:
                    passages.extend(chunks)
                    qa_pairs.append({"question": q, "answers": ans, "gold_docs": chunks[:2]})
        if not qa_pairs:
            if not hp_dir.exists() or not any(hp_dir.rglob("*")):
                _try_modelscope_download("Melmaphother/Agent-R1-data", hp_dir)
            for fp in sorted(hp_dir.rglob("*.json*")) if hp_dir.exists() else []:
                try:
                    if fp.suffix == ".jsonl":
                        for row in _read_jsonl(fp):
                            q = row.get("question", "")
                            ans = row.get("answer", "")
                            ctx = row.get("context", "")
                            if q and ans and ctx:
                                doc_str = ctx if isinstance(ctx, str) else str(ctx)
                                passages.append(doc_str)
                                qa_pairs.append({"question": q, "answers": [str(ans)], "gold_docs": [doc_str]})
                except Exception:
                    continue

    if not qa_pairs:
        # Deterministic synthetic multi-fact QA fallback (used in --synthetic-smoke or offline mode)
        rng = random.Random(101 if dataset_kind == "squad" else 202)
        for i in range(120):
            city = f"Veridia-{i:03d}"
            year = 1920 + (i % 95)
            founder = f"Dr. {_WORD_ADJS[i % len(_WORD_ADJS)].title()} {_WORD_NOUNS[(i * 3) % len(_WORD_NOUNS)].title()}"
            if dataset_kind == "squad":
                doc = (
                    f"The observatory at {city} was established in {year} by {founder} "
                    f"to study long-period atmospheric waves across the northern ridge."
                )
                passages.append(doc)
                qa_pairs.append(
                    {
                        "question": f"Who established the observatory at {city}?",
                        "answers": [founder],
                        "gold_docs": [doc],
                    }
                )
            else:
                landmark = f"Mount {_WORD_NOUNS[(i * 7 + 5) % len(_WORD_NOUNS)].title()}-{i}"
                doc1 = f"{founder} served as the chief architect of {landmark} beginning in {year}."
                doc2 = f"{landmark} is located directly north of the coastal valley of {city}."
                passages.extend([doc1, doc2])
                qa_pairs.append(
                    {
                        "question": f"Which coastal valley lies directly south of the landmark designed by {founder}?",
                        "answers": [city],
                        "gold_docs": [doc1, doc2],
                    }
                )
            rng.random()
    return qa_pairs, passages


def _rand_word_key(rng: random.Random) -> str:
    return f"{rng.choice(_WORD_ADJS)}-{rng.choice(_WORD_NOUNS)}"


def _rand_digits(rng: random.Random, n: int = 7) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _rand_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _build_ruler_sample(
    task: str,
    target_tokens: int,
    sample_idx: int,
    rng: random.Random,
    counter: TokenCounter,
    essays: list[str],
    squad_qa: tuple[list[dict[str, Any]], list[str]],
    hotpot_qa: tuple[list[dict[str, Any]], list[str]],
) -> dict[str, Any]:
    """Generate one NVIDIA-RULER-format sample calibrated to ``target_tokens``."""
    spec = RULER_TASKS[task]
    # Reserve space for prompt header/question + generation output tokens.
    budget = max(512, target_tokens - spec["max_new_tokens"] - 192)

    if task.startswith("niah_"):
        use_essay = task in (
            "niah_single_2",
            "niah_single_3",
            "niah_multikey_1",
            "niah_multivalue",
            "niah_multiquery",
        )
        key_kind = "uuid" if task == "niah_multikey_3" else "word"
        val_kind = (
            "uuid"
            if task in ("niah_single_3", "niah_multikey_3")
            else "number"
        )

        def make_key() -> str:
            return _rand_uuid(rng) if key_kind == "uuid" else _rand_word_key(rng)

        def make_val() -> str:
            return _rand_uuid(rng) if val_kind == "uuid" else _rand_digits(rng, 7)

        if task == "niah_multivalue":
            target_key = make_key()
            target_vals = [make_val() for _ in range(4)]
            needles = [
                f"One of the special magic numbers for {target_key} is: {v}."
                for v in target_vals
            ]
            question = f"What are all the special magic numbers for {target_key} mentioned in the provided text?"
            answers = target_vals
            header = (
                "Some special magic numbers are hidden within the following text. "
                "Make sure to memorize them. I will quiz you about the numbers afterwards.\n"
            )
            suffix = f"\n{question}\nThe special magic numbers for {target_key} mentioned in the provided text are:"
        elif task == "niah_multiquery":
            keys = [make_key() for _ in range(4)]
            vals = [make_val() for _ in range(4)]
            needles = [
                f"One of the special magic numbers for {k} is: {v}."
                for k, v in zip(keys, vals)
            ]
            key_str = ", ".join(keys)
            question = f"What are all the special magic numbers for {key_str} mentioned in the provided text?"
            answers = vals
            header = (
                "Some special magic numbers are hidden within the following text. "
                "Make sure to memorize them. I will quiz you about the numbers afterwards.\n"
            )
            suffix = f"\n{question}\nThe special magic numbers for {key_str} mentioned in the provided text are:"
        else:
            target_key = make_key()
            target_val = make_val()
            val_label = "uuid" if val_kind == "uuid" else "number"
            needle = f"One of the special magic {val_label}s for {target_key} is: {target_val}."
            needles = [needle]
            answers = [target_val]
            header = (
                f"Some special magic {val_label}s are hidden within the following text. "
                f"Make sure to memorize it. I will quiz you about the {val_label} afterwards.\n"
            )
            suffix = (
                f"\nWhat is the special magic {val_label} for {target_key} mentioned in the provided text?\n"
                f"The special magic {val_label} for {target_key} mentioned in the provided text is:"
            )

        # Build haystack chunks up to `budget` tokens
        if task in ("niah_multikey_2", "niah_multikey_3"):
            unit_sample = (
                f"One of the special magic {'uuids' if val_kind == 'uuid' else 'numbers'} "
                f"for {make_key()} is: {make_val()}."
            )
            unit_toks = max(1, counter.count(unit_sample))
            n_units = max(8, budget // unit_toks)
            chunks = [
                f"One of the special magic {'uuids' if val_kind == 'uuid' else 'numbers'} "
                f"for {make_key()} is: {make_val()}."
                for _ in range(n_units)
            ]
        elif use_essay:
            avg_para = sum(counter.count(essays[i % len(essays)]) for i in range(min(8, len(essays)))) / max(
                1, min(8, len(essays))
            )
            n_units = max(4, int(budget / max(1.0, avg_para)))
            start_off = rng.randint(0, max(0, len(essays) - 1))
            chunks = [essays[(start_off + i) % len(essays)] for i in range(n_units)]
            # For niah_multikey_1, also sprinkle distractor key-value needles into the essay
            if task == "niah_multikey_1":
                for _ in range(min(16, max(4, n_units // 8))):
                    pos = rng.randint(0, len(chunks))
                    chunks.insert(
                        pos,
                        f"One of the special magic numbers for {make_key()} is: {make_val()}.",
                    )
        else:
            # niah_single_1: repeated noise sentence (official NVIDIA RULER template)
            noise = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
            unit_toks = max(1, counter.count(noise))
            n_units = max(8, budget // unit_toks)
            chunks = [noise] * n_units

        # Insert target needle(s) at stratified depths across the haystack
        n_chunks = len(chunks)
        for ni, ndl in enumerate(needles):
            depth = ((sample_idx + ni * 0.23) % 0.92) + 0.04
            ins_idx = min(n_chunks, max(0, int(depth * n_chunks)))
            chunks.insert(ins_idx, ndl)
            n_chunks += 1

        prompt = header + "\n".join(chunks) + suffix

    elif task == "vt":
        # Multi-hop Variable Tracking: X0 = <5-digit>, X1 = X0, ..., X4 = X3 across haystack
        num_hops = 4
        val = _rand_digits(rng, 5)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        var_names = [
            f"{rng.choice(letters)}{rng.choice(letters)}{rng.choice(letters)}{rng.randint(10, 99)}"
            for _ in range(num_hops + 1)
        ]
        chain_stmts = [f"VAR {var_names[0]} = {val}"] + [
            f"VAR {var_names[h]} = VAR {var_names[h - 1]}" for h in range(1, num_hops + 1)
        ]
        noise = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
        unit_toks = max(1, counter.count(noise))
        n_units = max(16, budget // unit_toks)
        chunks = [noise] * n_units
        # Insert hops strictly in order across the context
        positions = sorted(rng.sample(range(1, max(num_hops + 3, n_units)), num_hops + 1))
        for offset, (pos, stmt) in enumerate(zip(positions, chain_stmts)):
            chunks.insert(min(len(chunks), pos + offset), stmt)
        prompt = (
            "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
            + "\n".join(chunks)
            + f"\n\nQuestion: Find all variables that are assigned the value {val} in the text above.\n"
            f"Answer: According to the chain(s) of variable assignment in the text above, "
            f"{num_hops + 1} variables are assigned the value {val}, they are:"
        )
        answers = var_names

    elif task in ("cwe", "fwe"):
        # Common / Frequent Words Extraction
        vocab = [f"{a}_{n}" for a in _WORD_ADJS[:40] for n in _WORD_NOUNS[:40]]
        rng.shuffle(vocab)
        if task == "cwe":
            k_common = 10
            common_words = vocab[:k_common]
            uncommon_pool = vocab[k_common:]
            unit_toks = max(1, counter.count(" ".join(uncommon_pool[:20]))) / 20.0
            total_words = max(120, int(budget / max(1.0, unit_toks)))
            # Common words appear 30x each; uncommon words appear 1-3x
            seq: list[str] = []
            for cw in common_words:
                seq.extend([cw] * 30)
            rem = max(0, total_words - len(seq))
            for i in range(rem):
                seq.append(uncommon_pool[i % len(uncommon_pool)])
            rng.shuffle(seq)
            numbered = [f"{i + 1}. {w}" for i, w in enumerate(seq[:total_words])]
            prompt = (
                "Below is a numbered list of words. In these words, some appear more often than "
                "others. Memorize the ones that appear most often.\n"
                + " ".join(numbered)
                + f"\nQuestion: What are the {k_common} most common words in the above list?\n"
                "Answer: The top 10 most common words in the above list are:"
            )
            answers = common_words
        else:
            # FWE: Zipfian-like coded words, top-3 most frequent
            top3 = vocab[:3]
            rest = vocab[3:]
            unit_toks = max(1, counter.count(" ".join(rest[:20]))) / 20.0
            total_words = max(120, int(budget / max(1.0, unit_toks)))
            seq = top3[0:1] * 40 + top3[1:2] * 35 + top3[2:3] * 30
            rem = max(0, total_words - len(seq))
            for i in range(rem):
                seq.append(rest[i % len(rest)])
            rng.shuffle(seq)
            prompt = (
                "Read the following coded text and track the frequency of each coded word. "
                "Find the three most frequently appeared coded words.\n"
                + " ".join(seq[:total_words])
                + "\nQuestion: Do not provide any explanation. Please ignore the dots '....'. "
                "What are the three most frequently appeared words in the above coded text?\n"
                "Answer: According to the coded text above, the three most frequently appeared words are:"
            )
            answers = top3

    else:
        # qa_1 (SQuAD) or qa_2 (HotpotQA)
        qa_pairs, passages = squad_qa if task == "qa_1" else hotpot_qa
        qa_item = qa_pairs[sample_idx % len(qa_pairs)]
        gold_docs = list(qa_item["gold_docs"])
        gold_set = set(gold_docs)
        distractors = [p for p in passages if p not in gold_set] or list(essays)
        avg_doc_toks = sum(
            counter.count(distractors[i % len(distractors)]) for i in range(min(8, len(distractors)))
        ) / max(1, min(8, len(distractors)))
        n_docs = max(len(gold_docs) + 2, int(budget / max(1.0, avg_doc_toks)))
        docs = [
            distractors[(sample_idx * 17 + i) % len(distractors)]
            for i in range(max(1, n_docs - len(gold_docs)))
        ]
        for gi, gdoc in enumerate(gold_docs):
            depth = ((sample_idx * 0.19 + gi * 0.37) % 0.90) + 0.05
            ins = min(len(docs), max(0, int(depth * len(docs))))
            docs.insert(ins, gdoc)
        numbered_docs = "\n\n".join(f"Document {i + 1}:\n{d}" for i, d in enumerate(docs))
        prompt = (
            "Answer the question based on the given documents. Only give me the answer and do "
            "not output any other words.\n\n"
            f"The following are given documents.\n\n{numbered_docs}\n\n"
            "Answer the question based on the given documents. Only give me the answer and do "
            "not output any other words.\n\n"
            f"Question: {qa_item['question']} Answer:"
        )
        answers = list(qa_item["answers"])

    return {
        "id": f"ruler_{task}_{target_tokens}_{sample_idx}",
        "suite": "ruler",
        "task": task,
        "category": spec["category"],
        "length_bucket": str(target_tokens),
        "prompt": prompt,
        "answers": answers,
        "all_classes": None,
        "metric": spec["metric"],
        "max_new_tokens": spec["max_new_tokens"],
        "meta": {"target_tokens": target_tokens, "sample_idx": sample_idx},
    }


def prepare_ruler(
    output_dir: Path,
    raw_dir: Path,
    *,
    lengths: list[int],
    num_samples: int,
    seed: int,
    counter: TokenCounter,
    synthetic_smoke: bool = False,
) -> dict[str, int]:
    if synthetic_smoke:
        essays = list(_FALLBACK_ESSAY_PARAS)
        squad_qa = _load_qa_docs(raw_dir / "_empty_smoke", "squad")
        hotpot_qa = _load_qa_docs(raw_dir / "_empty_smoke", "hotpotqa")
    else:
        essays = _load_essay_corpus(raw_dir)
        squad_qa = _load_qa_docs(raw_dir, "squad")
        hotpot_qa = _load_qa_docs(raw_dir, "hotpotqa")

    counts: dict[str, int] = {}
    for target_len in lengths:
        bucket_dir = output_dir / "ruler" / f"len_{target_len}"
        for t_idx, task in enumerate(RULER_TASKS):
            rng = random.Random(seed + target_len * 31 + t_idx * 997)
            samples = [
                _build_ruler_sample(
                    task,
                    target_len,
                    s_idx,
                    rng,
                    counter,
                    essays,
                    squad_qa,
                    hotpot_qa,
                )
                for s_idx in range(num_samples)
            ]
            _write_jsonl(bucket_dir / f"{task}.jsonl", samples)
            counts[f"{target_len}/{task}"] = len(samples)
        print(
            f"[ruler] Prepared length={target_len}: "
            f"{len(RULER_TASKS)} tasks x {num_samples} samples -> {bucket_dir}"
        )
    return counts


# ---------------------------------------------------------------------------
# 4. Synthetic smoke generator & extra pure-ModelScope downloads
# ---------------------------------------------------------------------------


def prepare_synthetic_smoke(
    output_dir: Path,
    *,
    ruler_lengths: list[int],
    samples_per_task: int = 3,
    seed: int = 42,
) -> None:
    """Create tiny deterministic fixtures for all 40 tasks (zero network)."""
    counter = TokenCounter(None)
    # LongBench 14 tasks
    for idx, (task, spec) in enumerate(LONGBENCH_TASKS.items()):
        rows = []
        for s in range(samples_per_task):
            ctx = (
                f"Paragraph 1: DeepSeek-V4 uses 4:1 compressed sparse attention with index key cache {idx}-{s}.\n\n"
                f"Paragraph 2: ScoutIndex offloads Indexer-K to host DRAM and refines top-2k in L2 cache.\n"
            ) * 4
            inp = f"What cache does ScoutIndex refine in sample {s}?"
            ans = (
                ["2"]
                if spec["metric"] == "count"
                else (["Paragraph 2"] if spec["metric"] == "retrieval_en" else ["Indexer-K in L2 cache"])
            )
            rows.append(
                {
                    "id": f"smoke_lb_{task}_{s}",
                    "suite": "longbench",
                    "task": task,
                    "category": spec["category"],
                    "length_bucket": "native",
                    "prompt": spec["prompt"].format(context=ctx, input=inp),
                    "answers": ans,
                    "all_classes": None,
                    "metric": spec["metric"],
                    "max_new_tokens": min(32, spec["max_new_tokens"]),
                    "meta": {"synthetic_smoke": True},
                }
            )
        _write_jsonl(output_dir / "longbench" / f"{task}.jsonl", rows)

    # L-Eval 13 open-ended tasks
    for idx, (task, spec) in enumerate(LEVAL_TASKS.items()):
        rows = []
        for s in range(samples_per_task):
            rows.append(
                {
                    "id": f"smoke_leval_{task}_{s}",
                    "suite": "leval",
                    "task": task,
                    "category": spec["category"],
                    "length_bucket": "native",
                    "prompt": (
                        f"Document:\nSection {idx}.{s}: ScoutIndex combines asynchronous lookahead "
                        f"shortlisting with synchronous exact L2 refinement.\n\n"
                        f"Instruction: Summarize the two stages of ScoutIndex.\n\nAnswer:"
                    ),
                    "answers": [
                        "ScoutIndex combines asynchronous lookahead shortlisting with synchronous exact L2 refinement."
                    ],
                    "all_classes": None,
                    "metric": spec["metric"],
                    "max_new_tokens": min(32, spec["max_new_tokens"]),
                    "meta": {"synthetic_smoke": True},
                }
            )
        _write_jsonl(output_dir / "leval" / f"{task}.jsonl", rows)

    # RULER 13 tasks (use compact 1024-token synthetic prompts for smoke speed)
    prepare_ruler(
        output_dir,
        output_dir / "_raw_smoke",
        lengths=ruler_lengths,
        num_samples=samples_per_task,
        seed=seed,
        counter=counter,
        synthetic_smoke=True,
    )


def prepare_extra_modelscope(output_dir: Path) -> None:
    extra_dir = output_dir / "extra_modelscope"
    for ds_id in (
        "iic/ruler-128k-subset",
        "ZhipuAI/LongBench-v2",
        "InfiniAI/LVEval",
        "AI-ModelScope/mrcr",
        "evalscope/AA-LCR",
    ):
        slug = ds_id.replace("/", "__")
        _try_modelscope_download(ds_id, extra_dir / slug)


def verify_datasets(output_dir: Path, ruler_lengths: list[int]) -> bool:
    ok = True
    print(f"\n=== Verifying prepared datasets in {output_dir} ===")

    lb_found = 0
    for task in LONGBENCH_TASKS:
        p = output_dir / "longbench" / f"{task}.jsonl"
        n = sum(1 for _ in p.open("r", encoding="utf-8")) if p.is_file() else 0
        if n > 0:
            lb_found += 1
        else:
            ok = False
            print(f"  [MISSING] longbench/{task}.jsonl")
    print(f"  LongBench : {lb_found}/{len(LONGBENCH_TASKS)} tasks present")

    leval_found = 0
    for task in LEVAL_TASKS:
        p = output_dir / "leval" / f"{task}.jsonl"
        n = sum(1 for _ in p.open("r", encoding="utf-8")) if p.is_file() else 0
        if n > 0:
            leval_found += 1
        else:
            ok = False
            print(f"  [MISSING] leval/{task}.jsonl")
    print(f"  L-Eval    : {leval_found}/{len(LEVAL_TASKS)} tasks present")

    for length in ruler_lengths:
        r_found = 0
        for task in RULER_TASKS:
            p = output_dir / "ruler" / f"len_{length}" / f"{task}.jsonl"
            n = sum(1 for _ in p.open("r", encoding="utf-8")) if p.is_file() else 0
            if n > 0:
                r_found += 1
            else:
                ok = False
                print(f"  [MISSING] ruler/len_{length}/{task}.jsonl")
        print(f"  RULER {length:>6d}: {r_found}/{len(RULER_TASKS)} tasks present")

    print(f"=== Verification {'PASSED' if ok else 'INCOMPLETE'} ===\n")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Zero-HuggingFace dataset preparation for ScoutIndex DeepSeek-V4 accuracy evaluation."
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark/scoutindex_accuracy/datasets"),
    )
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Cache directory for raw ModelScope/GitHub downloads (default: <output-dir>/_raw).",
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["longbench", "ruler", "leval"],
        choices=["longbench", "ruler", "leval", "extra_ms"],
    )
    ap.add_argument(
        "--ruler-lengths",
        nargs="+",
        type=int,
        default=[16384, 32768, 65536, 131072, 262144],
    )
    ap.add_argument("--ruler-num-samples", type=int, default=50)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--tokenizer", type=str, default=None)
    ap.add_argument("--leval-local-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.output_dir
    raw_dir: Path = args.raw_dir if args.raw_dir is not None else (out_dir / "_raw")

    if args.synthetic_smoke:
        smoke_lens = args.ruler_lengths if args.ruler_lengths != [16384, 32768, 65536, 131072, 262144] else [2048, 4096]
        prepare_synthetic_smoke(out_dir, ruler_lengths=smoke_lens, samples_per_task=3, seed=args.seed)
        if args.verify:
            return 0 if verify_datasets(out_dir, smoke_lens) else 1
        return 0

    if args.verify and not any(
        flag in sys.argv for flag in ("--suites", "--ruler-num-samples", "--leval-local-dir")
    ):
        return 0 if verify_datasets(out_dir, args.ruler_lengths) else 1

    counter = TokenCounter(args.tokenizer)
    if "longbench" in args.suites:
        prepare_longbench(out_dir, raw_dir, max_samples=args.max_samples)
    if "leval" in args.suites:
        prepare_leval(
            out_dir,
            raw_dir,
            local_repo=args.leval_local_dir,
            max_samples=args.max_samples,
        )
    if "ruler" in args.suites:
        prepare_ruler(
            out_dir,
            raw_dir,
            lengths=args.ruler_lengths,
            num_samples=args.ruler_num_samples,
            seed=args.seed,
            counter=counter,
        )
    if "extra_ms" in args.suites:
        prepare_extra_modelscope(out_dir)

    if args.verify:
        return 0 if verify_datasets(out_dir, args.ruler_lengths) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
