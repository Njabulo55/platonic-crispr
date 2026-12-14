"""
Pure-Python GSM8K dataset splitting, prompt formatting, stop-string trimming,
degenerate-loop detection, and strict exact-match numeric answer extraction.
"""

from __future__ import annotations

import random
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple


STOP_STRINGS = ("\n\nQuestion:", "\nQuestion:", "\n\nQ:", "\nQ:")

_HASH_RE = re.compile(r"####\s*([-+]?\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")


def normalize_gsm8k_question_key(question: str) -> str:
    return re.sub(r"\s+", " ", str(question).strip().lower())


def normalize_numeric_str(raw: Optional[str]) -> Optional[str]:
    """Canonicalizes numeric strings (strips $, commas, trailing .00) to exact Decimal string."""
    if raw is None:
        return None
    s = str(raw).strip()
    s = s.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    if not s:
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    if d == d.to_integral_value():
        return str(int(d))
    norm = format(d.normalize(), "f")
    if "." in norm:
        norm = norm.rstrip("0").rstrip(".")
    return norm


def extract_gsm8k_gold_answer(answer_text: str) -> Optional[str]:
    """Extracts the canonical gold number following `####` in official GSM8K solutions."""
    m = _HASH_RE.search(str(answer_text))
    if not m:
        return None
    return normalize_numeric_str(m.group(1))


def trim_gsm8k_generation(text: str, stop_strings: Sequence[str] = STOP_STRINGS) -> str:
    """Truncates generated CoT completion at the earliest stop string (next question header)."""
    out = str(text)
    cut = len(out)
    for st in stop_strings:
        idx = out.find(st)
        if idx != -1 and idx < cut:
            cut = idx
    return out[:cut].strip()


def extract_gsm8k_predicted_answer(generated_text: str) -> Tuple[Optional[str], str]:
    """
    Extracts predicted final numeric answer from a trimmed GSM8K generation.
    Priority:
      1. Canonical `#### <num>` marker (matches GSM8K CoT format)
      2. LaTeX `\\boxed{<num>}`
      3. Standardized last-number fallback in generated text
    Returns `(canonical_num_str_or_None, extraction_source)`.
    """
    trimmed = trim_gsm8k_generation(generated_text)
    m_hash = _HASH_RE.search(trimmed)
    if m_hash:
        val = normalize_numeric_str(m_hash.group(1))
        if val is not None:
            return val, "hash"

    boxed = _BOXED_RE.findall(trimmed)
    if boxed:
        nums = _NUM_RE.findall(boxed[-1])
        if nums:
            val = normalize_numeric_str(nums[-1])
            if val is not None:
                return val, "boxed"

    nums = _NUM_RE.findall(trimmed)
    if nums:
        val = normalize_numeric_str(nums[-1])
        if val is not None:
            return val, "last_number"
    return None, "none"


def is_degenerate_loop(generated_text: str, ngram: int = 8, min_repeats: int = 3) -> bool:
    """Detects repetitive token/word loops in greedy autoregressive CoT generations."""
    trimmed = trim_gsm8k_generation(generated_text)
    words = trimmed.split()
    if len(words) < ngram * min_repeats:
        return False
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(words) - ngram + 1):
        key = tuple(words[i : i + ngram])
        c = counts.get(key, 0) + 1
        if c >= min_repeats:
            return True
        counts[key] = c
    return False


def format_gsm8k_prompt(question: str, fewshot_prefix: str = "") -> str:
    q = str(question).strip()
    if fewshot_prefix:
        return f"{fewshot_prefix.rstrip()}\n\nQuestion: {q}\nAnswer:"
    return f"Question: {q}\nAnswer:"


def format_gsm8k_fewshot_prefix(exemplars: Sequence[Dict[str, Any]], k: int = 4) -> str:
    parts: List[str] = []
    for ex in list(exemplars)[: max(0, int(k))]:
        q = str(ex["question"]).strip()
        a = str(ex["answer"]).strip()
        parts.append(f"Question: {q}\nAnswer: {a}")
    return "\n\n".join(parts)


def grade_gsm8k_prediction(generated_text: str, gold_num: str) -> Dict[str, Any]:
    pred_num, source = extract_gsm8k_predicted_answer(generated_text)
    gold_canon = normalize_numeric_str(gold_num)
    exact = bool(pred_num is not None and gold_canon is not None and pred_num == gold_canon)
    return {
        "exact_match": exact,
        "pred_num": pred_num,
        "gold_num": gold_canon,
        "extract_source": source,
        "is_loop": is_degenerate_loop(generated_text),
    }


def build_disjoint_gsm8k_splits(
    raw_train: Sequence[Dict[str, Any]],
    raw_test: Sequence[Dict[str, Any]],
    n_dev: int = 400,
    n_fewshot: int = 8,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Constructs strictly disjoint GSM8K `train`, `dev`, `test`, and `fewshot_8` splits
    with zero normalized-question overlap across splits and verified numeric gold answers.
    """
    test_clean: List[Dict[str, Any]] = []
    test_keys: set[str] = set()
    for row in raw_test:
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        g = extract_gsm8k_gold_answer(a)
        qk = normalize_gsm8k_question_key(q)
        if not qk or g is None or qk in test_keys:
            continue
        test_keys.add(qk)
        test_clean.append({"question": q, "answer": a, "gold_num": g})

    train_pool: List[Dict[str, Any]] = []
    seen_tr: set[str] = set(test_keys)
    for row in raw_train:
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        g = extract_gsm8k_gold_answer(a)
        qk = normalize_gsm8k_question_key(q)
        if not qk or g is None or qk in seen_tr:
            continue
        seen_tr.add(qk)
        train_pool.append({"question": q, "answer": a, "gold_num": g})

    rng = random.Random(int(seed))
    rng.shuffle(train_pool)

    k_dev = min(int(n_dev), max(1, len(train_pool) // 4))
    dev_split = train_pool[:k_dev]
    rem = train_pool[k_dev:]

    # Prefer concise, well-formatted multi-step exemplars from remaining train split for few-shot ICL
    short_cands = [r for r in rem if 120 <= len(r["answer"]) <= 420]
    fewshot_split = (short_cands if len(short_cands) >= n_fewshot else rem)[: int(n_fewshot)]
    fewshot_keys = {normalize_gsm8k_question_key(r["question"]) for r in fewshot_split}
    train_split = [r for r in rem if normalize_gsm8k_question_key(r["question"]) not in fewshot_keys]

    # Strict disjointness assertions
    k_tr = {normalize_gsm8k_question_key(r["question"]) for r in train_split}
    k_dv = {normalize_gsm8k_question_key(r["question"]) for r in dev_split}
    k_te = {normalize_gsm8k_question_key(r["question"]) for r in test_clean}
    assert k_tr.isdisjoint(k_dv), "GSM8K train/dev overlap!"
    assert k_tr.isdisjoint(k_te), "GSM8K train/test overlap!"
    assert k_dv.isdisjoint(k_te), "GSM8K dev/test overlap!"
    assert fewshot_keys.isdisjoint(k_dv) and fewshot_keys.isdisjoint(k_te), "GSM8K fewshot leaks dev/test!"

    return {
        "train": train_split,
        "dev": dev_split,
        "test": test_clean,
        "fewshot_8": fewshot_split,
    }
