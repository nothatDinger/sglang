"""Official benchmark scorers and output-divergence metrics for ScoutIndex accuracy evaluation.

Implements zero-HF, self-contained evaluation metrics matching:
  - LongBench (14 tasks): QA F1 (en/zh), ROUGE-L (en/zh), passage_count,
    passage_retrieval_en, and code edit similarity (lcc).
  - L-Eval (13 open-ended tasks): ROUGE-L and QA F1 over multi-reference outputs.
  - RULER (13 tasks): ``string_match_all`` (NIAH/VT/CWE/FWE) and
    ``string_match_part`` (QA_1/QA_2).
  - Exact-vs-Candidate generation agreement: Token Exact-Match Rate,
    First-Diverge Step, and Top-K Next-Token Logprob KL Divergence.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

# ---------------------------------------------------------------------------
# Text normalization helpers (matching official SQuAD / LongBench / RULER)
# ---------------------------------------------------------------------------

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ZH_PUNCT = (
    "，。！？；：“”‘’（）【】《》、—…·「」『』〈〉"
    + string.punctuation
)
_ZH_PUNCT_TABLE = str.maketrans("", "", _ZH_PUNCT)


def normalize_answer_en(s: str) -> str:
    s = s.lower()
    s = s.translate(_PUNCT_TABLE)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def normalize_answer_zh(s: str) -> str:
    s = s.lower().translate(_ZH_PUNCT_TABLE)
    return "".join(s.split())


def _tokenize_zh(s: str) -> list[str]:
    norm = normalize_answer_zh(s)
    if not norm:
        return []
    try:
        import jieba  # type: ignore[import-not-found]

        return [tok for tok in jieba.cut(norm) if tok.strip()]
    except ImportError:
        return list(norm)


def _token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_tokens)
    rec = num_same / len(ref_tokens)
    return 2.0 * prec * rec / (prec + rec)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Space-efficient O(min(|a|, |b|)) LCS length for ROUGE-L."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        cur = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            if tok_a == tok_b:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[-1]


def _rouge_l_tokens(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    # Bound pathological outputs for fast scoring while staying faithful to standard eval.
    if len(pred_tokens) > 2048:
        pred_tokens = pred_tokens[:2048]
    if len(ref_tokens) > 2048:
        ref_tokens = ref_tokens[:2048]
    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred_tokens)
    rec = lcs / len(ref_tokens)
    return 2.0 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Official LongBench / L-Eval / RULER metric implementations (return [0, 100])
# ---------------------------------------------------------------------------


def qa_f1_score(prediction: str, ground_truths: list[str]) -> float:
    pred_first = prediction.strip().split("\n")[0]
    p_toks = normalize_answer_en(pred_first).split()
    best = 0.0
    for gt in ground_truths:
        r_toks = normalize_answer_en(str(gt)).split()
        best = max(best, _token_f1(p_toks, r_toks))
    return 100.0 * best


def qa_f1_zh_score(prediction: str, ground_truths: list[str]) -> float:
    pred_first = prediction.strip().split("\n")[0]
    p_toks = _tokenize_zh(pred_first)
    best = 0.0
    for gt in ground_truths:
        best = max(best, _token_f1(p_toks, _tokenize_zh(str(gt))))
    return 100.0 * best


def rouge_l_score(prediction: str, ground_truths: list[str]) -> float:
    p_toks = normalize_answer_en(prediction).split()
    best = 0.0
    for gt in ground_truths:
        r_toks = normalize_answer_en(str(gt)).split()
        best = max(best, _rouge_l_tokens(p_toks, r_toks))
    return 100.0 * best


def rouge_zh_score(prediction: str, ground_truths: list[str]) -> float:
    p_toks = _tokenize_zh(prediction)
    best = 0.0
    for gt in ground_truths:
        best = max(best, _rouge_l_tokens(p_toks, _tokenize_zh(str(gt))))
    return 100.0 * best


def count_score(prediction: str, ground_truths: list[str]) -> float:
    numbers = re.findall(r"\d+", prediction)
    if not numbers:
        return 0.0
    gt_set = {str(g).strip() for g in ground_truths}
    hits = sum(1 for n in numbers if n in gt_set)
    return 100.0 * (hits / len(numbers))


def retrieval_en_score(prediction: str, ground_truths: list[str]) -> float:
    pattern = r"Paragraph (\d+)"
    best = 0.0
    for gt in ground_truths:
        m_gt = re.findall(pattern, str(gt))
        if not m_gt:
            continue
        target = m_gt[0]
        pred_nums = re.findall(r"\d+", prediction)
        if not pred_nums:
            continue
        hits = sum(1 for n in pred_nums if n == target)
        best = max(best, hits / len(pred_nums))
    return 100.0 * best


def code_sim_score(prediction: str, ground_truths: list[str]) -> float:
    lines = [
        line.strip()
        for line in prediction.lstrip("\n").splitlines()
        if line.strip() and not line.strip().startswith(("`", "#", "//"))
    ]
    pred_line = lines[0] if lines else ""
    best = 0.0
    for gt in ground_truths:
        ratio = SequenceMatcher(None, pred_line, str(gt).strip()).ratio()
        best = max(best, ratio)
    return 100.0 * best


def _postprocess_ruler_pred(prediction: str) -> str:
    pred = prediction.strip()
    pred = pred.split("\n")[0] if "\n" in pred and len(pred.split("\n")[0]) > 0 else pred
    return pred.lower()


def ruler_string_match_all(prediction: str, ground_truths: list[str]) -> float:
    """RULER NIAH / VT / CWE / FWE: fraction of required reference items matched."""
    if not ground_truths:
        return 0.0
    pred_low = prediction.lower()
    hits = sum(1 for ref in ground_truths if str(ref).strip().lower() in pred_low)
    return 100.0 * (hits / len(ground_truths))


def ruler_string_match_part(prediction: str, ground_truths: list[str]) -> float:
    """RULER QA_1 / QA_2: 100 if any acceptable reference string appears in prediction."""
    if not ground_truths:
        return 0.0
    pred_low = _postprocess_ruler_pred(prediction)
    pred_full_low = prediction.lower()
    for ref in ground_truths:
        r = str(ref).strip().lower()
        if r and (r in pred_low or r in pred_full_low):
            return 100.0
    return 0.0


def score_sample(metric: str, prediction: str, answers: list[str]) -> float:
    """Dispatch a sample to its canonical benchmark scorer (returns score in [0, 100])."""
    m = metric.strip().lower()
    if m == "qa_f1":
        return qa_f1_score(prediction, answers)
    if m == "qa_f1_zh":
        return qa_f1_zh_score(prediction, answers)
    if m == "rouge_l":
        return rouge_l_score(prediction, answers)
    if m == "rouge_zh":
        return rouge_zh_score(prediction, answers)
    if m == "count":
        return count_score(prediction, answers)
    if m == "retrieval_en":
        return retrieval_en_score(prediction, answers)
    if m == "code_sim":
        return code_sim_score(prediction, answers)
    if m == "ruler_all":
        return ruler_string_match_all(prediction, answers)
    if m == "ruler_part":
        return ruler_string_match_part(prediction, answers)
    raise ValueError(f"Unknown metric type: {metric}")


# ---------------------------------------------------------------------------
# Output token agreement & next-token logprob KL divergence vs Exact GPU
# ---------------------------------------------------------------------------


def compute_output_agreement(
    pred_tokens: list[str],
    ref_tokens: list[str],
    pred_text: str = "",
    ref_text: str = "",
) -> dict[str, Any]:
    """Compare generated token sequence against Exact GPU reference output."""
    n = max(len(pred_tokens), len(ref_tokens))
    if n == 0:
        return {
            "token_exact_match_rate": 1.0,
            "first_diverge_step": None,
            "string_exact_match": pred_text.strip() == ref_text.strip(),
            "ref_len": 0,
            "pred_len": 0,
        }
    common_len = min(len(pred_tokens), len(ref_tokens))
    matches = 0
    first_div: int | None = None
    for i in range(common_len):
        if pred_tokens[i] == ref_tokens[i]:
            matches += 1
        elif first_div is None:
            first_div = i
    if first_div is None and len(pred_tokens) != len(ref_tokens):
        first_div = common_len
    return {
        "token_exact_match_rate": matches / float(n),
        "first_diverge_step": first_div,
        "string_exact_match": pred_text.strip() == ref_text.strip(),
        "ref_len": len(ref_tokens),
        "pred_len": len(pred_tokens),
    }


def compute_next_token_kl(
    pred_step_top_logprobs: list[dict[str, float]],
    ref_step_top_logprobs: list[dict[str, float]],
    *,
    floor_logprob: float = -20.0,
) -> dict[str, float]:
    """Compute step-wise KL(P_ref || P_pred) from OpenAI ``top_logprobs`` dicts.

    Each element is a mapping ``{token_str: logprob}`` for one decode step.
    Returns mean, p95, and max KL (in nats) across aligned steps.
    """
    steps = min(len(pred_step_top_logprobs), len(ref_step_top_logprobs))
    if steps == 0:
        return {"mean_kl": 0.0, "p95_kl": 0.0, "max_kl": 0.0, "steps": 0}

    kls: list[float] = []
    for i in range(steps):
        p_map = pred_step_top_logprobs[i]
        r_map = ref_step_top_logprobs[i]
        if not r_map:
            continue
        # Renormalize ref distribution over its top-K support, compute KL(ref || pred)
        r_max = max(r_map.values())
        r_exp = {tok: math.exp(lp - r_max) for tok, lp in r_map.items()}
        r_sum = sum(r_exp.values()) or 1.0
        r_probs = {tok: v / r_sum for tok, v in r_exp.items()}

        # Build pred log-probs on union support with floor for unseen tokens
        union_toks = set(r_map.keys()) | set(p_map.keys())
        p_raw = {tok: p_map.get(tok, floor_logprob) for tok in union_toks}
        p_max = max(p_raw.values())
        p_exp = {tok: math.exp(lp - p_max) for tok, lp in p_raw.items()}
        p_sum = sum(p_exp.values()) or 1.0
        p_log_z = p_max + math.log(p_sum)

        kl = 0.0
        for tok, rp in r_probs.items():
            if rp <= 0.0:
                continue
            log_p = p_raw[tok] - p_log_z
            kl += rp * (math.log(rp) - log_p)
        kls.append(max(0.0, kl))

    if not kls:
        return {"mean_kl": 0.0, "p95_kl": 0.0, "max_kl": 0.0, "steps": 0}
    kls_sorted = sorted(kls)
    p95_idx = min(len(kls_sorted) - 1, int(0.95 * (len(kls_sorted) - 1)))
    return {
        "mean_kl": sum(kls) / len(kls),
        "p95_kl": kls_sorted[p95_idx],
        "max_kl": kls_sorted[-1],
        "steps": len(kls),
    }
