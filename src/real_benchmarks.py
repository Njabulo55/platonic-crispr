from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# =============================================================================
# Pure-Python Formatting, Deduplication, and lm-eval-harness Exact Scoring
# =============================================================================

def normalize_question_key(text: str) -> str:
    """Canonical lowercase alphanumeric key used to prevent any train/test question leakage."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def format_qa_prompt(question: str) -> str:
    """Standard lm-eval-harness zero-shot prompt for ARC-Challenge / OpenBookQA / SciQ."""
    return f"Question: {question.strip()}\nAnswer:"


def format_fewshot_prefix(exemplars: Sequence[Dict[str, Any]], k: int = 5) -> str:
    """Builds a deterministic k-shot ICL prefix matching lm-eval-harness ARC-Challenge style."""
    blocks: List[str] = []
    for ex in list(exemplars)[:k]:
        gold_text = str(ex["choices"][int(ex["gold_idx"])]).strip()
        blocks.append(f"Question: {str(ex['question']).strip()}\nAnswer: {gold_text}")
    return "\n\n".join(blocks) + "\n\n" if blocks else ""


def format_piqa_prompt(goal: str) -> str:
    """Standard lm-eval-harness prompt for PIQA."""
    return f"Question: {goal.strip()}\nAnswer:"


def format_winogrande_pair(sentence: str, option1: str, option2: str) -> Tuple[List[str], str]:
    """
    Standard lm-eval-harness WinoGrande split at `_`:
      prefixes = [sentence[:idx] + option1, sentence[:idx] + option2]
      continuation = sentence[idx+1:]  (shared suffix whose log-likelihood is compared)
    """
    idx = sentence.index("_")
    prefix_head = sentence[:idx]
    suffix = sentence[idx + 1 :]
    return [f"{prefix_head}{option1}", f"{prefix_head}{option2}"], suffix


def score_mcq_loglikelihoods(
    raw_lls: Sequence[float],
    choice_texts: Sequence[str],
    gold_idx: int,
) -> Dict[str, Any]:
    """
    Exact lm-eval-harness MCQ scoring:
      - `acc`:      argmax over raw sum of continuation token log-probabilities
      - `acc_norm`: argmax over byte-length-normalized log-likelihood `ll / max(len(utf8_bytes), 1)`
    """
    assert len(raw_lls) == len(choice_texts) and len(raw_lls) >= 2
    norm_lls = [
        float(ll) / max(len(str(txt).encode("utf-8")), 1)
        for ll, txt in zip(raw_lls, choice_texts)
    ]
    pred_raw = int(max(range(len(raw_lls)), key=lambda i: raw_lls[i]))
    pred_norm = int(max(range(len(norm_lls)), key=lambda i: norm_lls[i]))
    return {
        "correct_raw": pred_raw == int(gold_idx),
        "correct_norm": pred_norm == int(gold_idx),
        "pred_raw": pred_raw,
        "pred_norm": pred_norm,
        "raw_lls": [float(x) for x in raw_lls],
        "norm_lls": [float(x) for x in norm_lls],
    }


def build_arc_sciq_train_dataset(
    arc_train: Sequence[Dict[str, Any]],
    sciq_train: Sequence[Dict[str, Any]],
    held_out_questions: Optional[Sequence[str]] = None,
    max_sciq: int = 4000,
    arc_repeat: int = 3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Builds a strictly leak-free scientific MCQ training set combining ARC-Challenge train
    and SciQ train, removing any item whose normalized question overlaps with held-out
    ARC-Challenge or OpenBookQA test questions.
    """
    banned = {normalize_question_key(q) for q in (held_out_questions or [])}
    rng = random.Random(seed)

    clean_arc: List[Dict[str, Any]] = []
    for item in arc_train:
        q_key = normalize_question_key(str(item["question"]))
        if q_key in banned or len(item.get("choices", [])) < 2:
            continue
        clean_arc.append(
            {
                "source": "arc_train",
                "question": str(item["question"]).strip(),
                "prompt": format_qa_prompt(str(item["question"])),
                "choices": [f" {str(c).strip()}" for c in item["choices"]],
                "gold_idx": int(item["gold_idx"]),
            }
        )

    clean_sciq: List[Dict[str, Any]] = []
    for item in sciq_train:
        q_key = normalize_question_key(str(item["question"]))
        if q_key in banned or len(item.get("choices", [])) < 2:
            continue
        # Shuffle SciQ choice order deterministically so gold_idx is uniform across 0..3
        raw_choices = [str(c).strip() for c in item["choices"]]
        gold_str = raw_choices[int(item["gold_idx"])]
        order = list(range(len(raw_choices)))
        rng.shuffle(order)
        shuf_choices = [f" {raw_choices[i]}" for i in order]
        new_gold = order.index(int(item["gold_idx"]))
        assert shuf_choices[new_gold].strip() == gold_str
        clean_sciq.append(
            {
                "source": "sciq_train",
                "question": str(item["question"]).strip(),
                "prompt": format_qa_prompt(str(item["question"])),
                "choices": shuf_choices,
                "gold_idx": int(new_gold),
            }
        )

    rng.shuffle(clean_sciq)
    selected_sciq = clean_sciq[: max(0, int(max_sciq))]

    combined = list(clean_arc) * max(1, int(arc_repeat)) + selected_sciq
    rng.shuffle(combined)
    return combined


def build_disjoint_train_dev_splits(
    arc_train: Sequence[Dict[str, Any]],
    sciq_train: Sequence[Dict[str, Any]],
    held_out_questions: Optional[Sequence[str]] = None,
    n_dev_arc: int = 350,
    n_dev_sciq: int = 250,
    max_train_sciq: int = 4000,
    arc_repeat: int = 3,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Creates strictly disjoint `(train_mcq, dev_mcq)` splits with zero normalized-question
    overlap between Train, Dev, and Held-Out Test (`ARC-Challenge test` + `OpenBookQA test`).
    Prioritizes `ARC-Challenge train` items in Dev (`n_dev_arc=350`, `n_dev_sciq=250` -> 600 items)
    so Dev matches ARC-Challenge test difficulty while keeping zero test leakage.
    """
    banned = {normalize_question_key(q) for q in (held_out_questions or [])}
    rng = random.Random(seed)

    seen_keys = set(banned)

    def _clean_unique(rows: Sequence[Dict[str, Any]], source: str, shuffle_choices: bool) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in rows:
            q_txt = str(item["question"]).strip()
            q_key = normalize_question_key(q_txt)
            if not q_key or q_key in seen_keys or len(item.get("choices", [])) < 2:
                continue
            seen_keys.add(q_key)
            raw_choices = [str(c).strip() for c in item["choices"]]
            gold_idx = int(item["gold_idx"])
            if shuffle_choices:
                order = list(range(len(raw_choices)))
                rng.shuffle(order)
                shuf_choices = [f" {raw_choices[i]}" for i in order]
                new_gold = order.index(gold_idx)
            else:
                shuf_choices = [f" {c}" for c in raw_choices]
                new_gold = gold_idx
            out.append(
                {
                    "source": source,
                    "question": q_txt,
                    "prompt": format_qa_prompt(q_txt),
                    "choices": shuf_choices,
                    "gold_idx": int(new_gold),
                }
            )
        return out

    clean_arc = _clean_unique(arc_train, source="arc_train", shuffle_choices=False)
    clean_sciq = _clean_unique(sciq_train, source="sciq_train", shuffle_choices=True)
    rng.shuffle(clean_arc)
    rng.shuffle(clean_sciq)

    k_arc_dev = min(int(n_dev_arc), max(1, len(clean_arc) // 2))
    k_sciq_dev = min(int(n_dev_sciq), max(0, len(clean_sciq) // 2))

    dev_arc = clean_arc[:k_arc_dev]
    tr_arc = clean_arc[k_arc_dev:]
    dev_sciq = clean_sciq[:k_sciq_dev]
    tr_sciq = clean_sciq[k_sciq_dev : k_sciq_dev + max(0, int(max_train_sciq))]

    dev_mcq = list(dev_arc) + list(dev_sciq)
    rng.shuffle(dev_mcq)
    train_mcq = list(tr_arc) * max(1, int(arc_repeat)) + list(tr_sciq)
    rng.shuffle(train_mcq)

    # Hard runtime assertions verifying zero Train/Dev/Test overlap
    tr_keys = {normalize_question_key(x["question"]) for x in train_mcq}
    dv_keys = {normalize_question_key(x["question"]) for x in dev_mcq}
    assert tr_keys.isdisjoint(dv_keys), "Train/Dev question overlap detected!"
    assert tr_keys.isdisjoint(banned), "Train/Test question overlap detected!"
    assert dv_keys.isdisjoint(banned), "Dev/Test question overlap detected!"
    return train_mcq, dev_mcq


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for symmetric p=0.5 (exact McNemar test)."""
    if n <= 0:
        return 1.0
    m = min(int(k), int(n) - int(k))
    log_half = -float(n) * math.log(2.0)
    tail = 0.0
    for i in range(m + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c + log_half)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci_and_mcnemar(
    y_a: Sequence[int],
    y_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes exact paired comparison statistics on binary item-level outcomes `(y_a - y_b)`:
      - `diff_pp`: mean difference in percentage points
      - `ci95_low_pp`, `ci95_high_pp`: 10,000-resample paired bootstrap 95% confidence interval
      - `n_a_only`, `n_b_only`: discordant item counts (A right & B wrong vs B right & A wrong)
      - `mcnemar_exact_p`: exact two-sided McNemar binomial p-value on discordant pairs
    """
    assert len(y_a) == len(y_b) and len(y_a) > 0, f"Mismatched lengths: {len(y_a)} vs {len(y_b)}"
    n = len(y_a)
    a_arr = [1 if int(v) else 0 for v in y_a]
    b_arr = [1 if int(v) else 0 for v in y_b]
    diffs = [a - b for a, b in zip(a_arr, b_arr)]

    mean_a = sum(a_arr) / n
    mean_b = sum(b_arr) / n
    diff_pp = (mean_a - mean_b) * 100.0
    n_a_only = sum(1 for d in diffs if d == 1)
    n_b_only = sum(1 for d in diffs if d == -1)
    p_mcnemar = _exact_two_sided_binomial_p(n_a_only, n_a_only + n_b_only)

    # Fast vectorized multinomial bootstrap via numpy when available, else pure Python
    try:
        import numpy as np

        rng_np = np.random.default_rng(seed)
        d_np = np.asarray(diffs, dtype=np.int8)
        # Sample in chunks of 2000 to bound memory cleanly
        boot_vals = np.empty(n_boot, dtype=np.float64)
        chunk = 2000
        for s in range(0, n_boot, chunk):
            m = min(chunk, n_boot - s)
            idx = rng_np.integers(0, n, size=(m, n))
            boot_vals[s : s + m] = d_np[idx].mean(axis=1) * 100.0
        lo = float(np.percentile(boot_vals, 2.5))
        hi = float(np.percentile(boot_vals, 97.5))
    except ImportError:
        rng_py = random.Random(seed)
        boot_list: List[float] = []
        for _ in range(n_boot):
            tot = 0
            for _j in range(n):
                tot += diffs[rng_py.randrange(n)]
            boot_list.append((tot / n) * 100.0)
        boot_list.sort()
        lo = boot_list[int(0.025 * (n_boot - 1))]
        hi = boot_list[int(0.975 * (n_boot - 1))]

    return {
        "n_items": int(n),
        "acc_a": round(mean_a, 4),
        "acc_b": round(mean_b, 4),
        "diff_pp": round(diff_pp, 2),
        "ci95_low_pp": round(lo, 2),
        "ci95_high_pp": round(hi, 2),
        "n_a_only": int(n_a_only),
        "n_b_only": int(n_b_only),
        "mcnemar_exact_p": float(f"{p_mcnemar:.4e}"),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def ties_trim_tensor_values(values: Sequence[float], keep_frac: float = 0.2) -> List[float]:
    """Pure-Python TIES-style magnitude pruning helper (keeps top `keep_frac` by |x|)."""
    n = len(values)
    if n == 0 or keep_frac >= 1.0:
        return [float(v) for v in values]
    k = max(1, int(round(n * keep_frac)))
    mags = sorted((abs(float(v)) for v in values), reverse=True)
    thresh = mags[min(k - 1, n - 1)]
    return [float(v) if abs(float(v)) >= thresh else 0.0 for v in values]


def load_offline_benchmark_suite(benchmarks_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Loads pre-saved offline JSON benchmark files produced by the Kaggle prep kernel."""
    expected = [
        "arc_challenge_train.json",
        "arc_challenge_test.json",
        "sciq_train.json",
        "openbookqa_test.json",
        "winogrande_val.json",
        "piqa_val.json",
    ]
    suite: Dict[str, List[Dict[str, Any]]] = {}
    for fname in expected:
        p = benchmarks_dir / fname
        if p.exists():
            suite[fname.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))
    return suite


# =============================================================================
# PyTorch Batched Log-Likelihood Evaluators, Contrastive LoRA, & Baselines
# =============================================================================

def compute_continuation_loglikelihoods_batched(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Tuple[str, str]],
    batch_size: int = 32,
    max_length: int = 512,
) -> List[float]:
    """
    Computes exact sum of token log-probabilities `sum_t log P(y_t | prompt, y_{<t})`
    for each `(prompt, continuation)` pair in batched forward passes with zero off-by-one drift.
    """
    import torch
    import torch.nn.functional as F
    from src.multitoken_skill import align_prompt_and_target_ids

    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    encoded: List[Tuple[List[int], int, int]] = []
    for prompt_txt, cont_txt in pairs:
        full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt_txt, cont_txt)
        if len(full_ids) > max_length:
            overflow = len(full_ids) - max_length
            full_ids = full_ids[overflow:]
            p_len = max(1, p_len - overflow)
        encoded.append((full_ids, p_len, len(full_ids) - p_len))

    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    lls = [0.0] * len(encoded)

    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            max_l = max(len(encoded[i][0]) for i in idxs)
            input_ids = torch.full((len(idxs), max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(idxs), max_l), dtype=torch.long, device=device)
            for row_i, orig_i in enumerate(idxs):
                ids = encoded[orig_i][0]
                input_ids[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[row_i, : len(ids)] = 1

            logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            target_tokens = input_ids[:, 1:]
            token_lps = log_probs.gather(-1, target_tokens.unsqueeze(-1)).squeeze(-1)

            for row_i, orig_i in enumerate(idxs):
                ids, p_len, t_len = encoded[orig_i]
                if t_len <= 0:
                    lls[orig_i] = -1e9
                    continue
                s_pos = max(0, p_len - 1)
                e_pos = len(ids) - 1
                lls[orig_i] = float(token_lps[row_i, s_pos:e_pos].sum().item())

    return lls


def evaluate_mcq_benchmark(
    model: Any,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    fewshot_prefix: str = "",
    batch_size: int = 32,
    max_length: int = 768,
    return_item_correct: bool = False,
) -> Dict[str, Any]:
    """Evaluates ARC-Challenge, OpenBookQA, or PIQA with exact lm-eval-harness `acc` and `acc_norm`."""
    pairs: List[Tuple[str, str]] = []
    offsets: List[Tuple[int, int, List[str], int]] = []
    for it in items:
        if "goal" in it:
            prompt = fewshot_prefix + format_piqa_prompt(str(it["goal"]))
        else:
            prompt = fewshot_prefix + format_qa_prompt(str(it["question"]))
        choices = [f" {str(c).strip()}" for c in it["choices"]]
        s = len(pairs)
        for c in choices:
            pairs.append((prompt, c))
        offsets.append((s, len(pairs), choices, int(it["gold_idx"])))

    all_lls = compute_continuation_loglikelihoods_batched(
        model, tokenizer, pairs, batch_size=batch_size, max_length=max_length
    )

    raw_flags: List[int] = []
    norm_flags: List[int] = []
    for s, e, choices, gold_idx in offsets:
        sc = score_mcq_loglikelihoods(all_lls[s:e], choices, gold_idx)
        raw_flags.append(1 if sc["correct_raw"] else 0)
        norm_flags.append(1 if sc["correct_norm"] else 0)

    n = max(len(offsets), 1)
    acc = sum(raw_flags) / n
    acc_norm = sum(norm_flags) / n
    se_norm = math.sqrt(max(acc_norm * (1.0 - acc_norm), 0.0) / n)
    out: Dict[str, Any] = {
        "n_items": len(offsets),
        "acc": round(acc, 4),
        "acc_norm": round(acc_norm, 4),
        "acc_norm_stderr": round(se_norm, 4),
    }
    if return_item_correct:
        out["item_correct_raw"] = raw_flags
        out["item_correct_norm"] = norm_flags
    return out


def evaluate_winogrande_benchmark(
    model: Any,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    batch_size: int = 32,
    max_length: int = 256,
    return_item_correct: bool = False,
) -> Dict[str, Any]:
    """Evaluates WinoGrande validation split (1,267 items) via exact lm-eval-harness suffix log-likelihood."""
    pairs: List[Tuple[str, str]] = []
    golds: List[int] = []
    for it in items:
        prefixes, suffix = format_winogrande_pair(
            str(it["sentence"]), str(it["option1"]), str(it["option2"])
        )
        pairs.append((prefixes[0], suffix))
        pairs.append((prefixes[1], suffix))
        golds.append(int(it["gold_idx"]))

    all_lls = compute_continuation_loglikelihoods_batched(
        model, tokenizer, pairs, batch_size=batch_size, max_length=max_length
    )
    flags: List[int] = []
    for idx, gold in enumerate(golds):
        ll0 = all_lls[2 * idx]
        ll1 = all_lls[2 * idx + 1]
        pred = 0 if ll0 >= ll1 else 1
        flags.append(1 if pred == gold else 0)
    n = max(len(golds), 1)
    acc = sum(flags) / n
    se = math.sqrt(max(acc * (1.0 - acc), 0.0) / n)
    out: Dict[str, Any] = {
        "n_items": len(golds),
        "acc": round(acc, 4),
        "acc_stderr": round(se, 4),
    }
    if return_item_correct:
        out["item_correct"] = flags
    return out


def train_mcq_contrastive_lora(
    base_model: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    target_layers: List[int],
    r: int = 16,
    lora_alpha: int = 32,
    lr: float = 2e-4,
    max_steps: int = 350,
    grad_accum_items: int = 8,
    sft_weight: float = 0.25,
    seed: int = 42,
    step_callback: Optional[Callable[[int, Any, float], None]] = None,
    callback_steps: Optional[Sequence[int]] = None,
    target_modules: Optional[Sequence[str]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Trains a LoRA on real MCQ items (`ARC-Challenge + SciQ`) using the exact
    differentiable `acc_norm` contrastive cross-entropy loss over candidate choices plus
    a mild gold-choice SFT NLL anchor (`sft_weight`), matching `lm-eval-harness` directly.
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from src.multitoken_skill import align_prompt_and_target_ids

    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(base_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    resolved_targets = list(target_modules) if target_modules is not None else ["gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=resolved_targets,
        layers_to_transform=list(target_layers),
        layers_pattern="layers",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    assert trainable_params > 0, f"No trainable LoRA params matched for target_modules={resolved_targets}, layers={target_layers}"

    tokenized_items: List[Tuple[List[List[int]], List[int], List[float], int]] = []
    for it in train_items:
        prompt = str(it["prompt"])
        choices = [str(c) for c in it["choices"]]
        gold_idx = int(it["gold_idx"])
        seqs: List[List[int]] = []
        p_lens: List[int] = []
        byte_lens: List[float] = []
        valid = True
        for c in choices:
            full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt, c)
            if len(t_ids) == 0 or len(full_ids) > 384:
                valid = False
                break
            seqs.append(full_ids)
            p_lens.append(p_len)
            byte_lens.append(float(max(len(c.encode("utf-8")), 1)))
        if valid:
            tokenized_items.append((seqs, p_lens, byte_lens, gold_idx))

    opt = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    cb_set = set(int(s) for s in (callback_steps or []))
    loss_log: List[float] = []

    opt.zero_grad(set_to_none=True)
    n_pool = len(tokenized_items)
    assert n_pool > 0, "No valid tokenized MCQ training items!"

    for step in range(1, int(max_steps) + 1):
        step_loss_val = 0.0
        for _ in range(grad_accum_items):
            seqs, p_lens, byte_lens, gold_idx = tokenized_items[rng.randrange(n_pool)]
            k = len(seqs)
            max_l = max(len(s) for s in seqs)
            input_ids = torch.full((k, max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((k, max_l), dtype=torch.long, device=device)
            for row_i, s in enumerate(seqs):
                input_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[row_i, : len(s)] = 1

            logits = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            targets = input_ids[:, 1:]
            tok_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

            choice_scores: List[torch.Tensor] = []
            gold_mean_nll: Optional[torch.Tensor] = None
            for row_i, s in enumerate(seqs):
                s_pos = max(0, p_lens[row_i] - 1)
                e_pos = len(s) - 1
                sum_lp = tok_lps[row_i, s_pos:e_pos].sum()
                choice_scores.append(sum_lp / byte_lens[row_i])
                if row_i == gold_idx:
                    gold_mean_nll = -sum_lp / max(e_pos - s_pos, 1)

            score_vec = torch.stack(choice_scores).unsqueeze(0)
            ce_loss = F.cross_entropy(score_vec * 4.0, torch.tensor([gold_idx], device=device))
            assert gold_mean_nll is not None
            loss = (ce_loss + float(sft_weight) * gold_mean_nll) / float(grad_accum_items)
            loss.backward()
            step_loss_val += float(loss.item())

        torch.nn.utils.clip_grad_norm_(
            [p for p in peft_model.parameters() if p.requires_grad], max_norm=1.0
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss_log.append(step_loss_val)

        if step % 50 == 0 or step == max_steps:
            recent = sum(loss_log[-25:]) / max(len(loss_log[-25:]), 1)
            print(
                f"[MCQ LoRA L{target_layers[0]}-{target_layers[-1]}] step {step}/{max_steps} "
                f"| loss={recent:.4f} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

        if step_callback is not None and step in cb_set:
            peft_model.eval()
            step_callback(step, peft_model, time.time() - t0)
            peft_model.train()

    peft_model.eval()
    meta = {
        "target_layers": list(target_layers),
        "target_modules": resolved_targets,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "r": r,
        "lora_alpha": lora_alpha,
        "max_steps": int(max_steps),
        "grad_accum_items": int(grad_accum_items),
        "final_loss": round(sum(loss_log[-20:]) / max(len(loss_log[-20:]), 1), 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return peft_model, meta


def extract_mlp_lora_deltas(
    peft_model: Any,
    target_layers: List[int],
) -> Dict[int, Dict[str, Any]]:
    """
    Extracts exact effective LoRA weight deltas `dW = (alpha / r) * B @ A` on CPU FP32
    for `gate_proj`, `up_proj`, `down_proj` across `target_layers` (for TIES / Task-Vector baseline).
    """
    import torch
    from src.canonicalize import get_transformer_blocks

    base = peft_model.base_model.model
    blocks = get_transformer_blocks(base)
    deltas: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx in target_layers:
            mlp = blocks[l_idx].mlp
            layer_d: Dict[str, Any] = {}
            for name in ("gate_proj", "up_proj", "down_proj"):
                mod = getattr(mlp, name)
                if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                    adapter = next(iter(mod.lora_A.keys()))
                    A = mod.lora_A[adapter].weight.detach().cpu().float()
                    B = mod.lora_B[adapter].weight.detach().cpu().float()
                    scale = float(mod.scaling[adapter])
                    layer_d[name] = (B @ A) * scale
            deltas[l_idx] = layer_d
    return deltas


def harvest_mcq_plasmid_dataset(
    peft_model: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    neutral_prompts: Sequence[str],
    target_layers: List[int],
    anchor_mu_a: Dict[int, Any],
    max_task_items: int = 600,
    batch_size: int = 16,
    seed: int = 42,
    on_policy: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """
    Harvests real-skill `(h_in, delta_out)` states from Donor A's MLP LoRA across:
      - `task`: answer-decision & continuation token states of `(prompt + choice)` pairs
      - `neutral`: general SQuAD anchor states (target delta = 0)
    When `on_policy=True`, harvests exact step-by-step LoRA-trajectory deltas
    `MLP_lora(h_lora) - MLP_base(h_lora)` so multi-layer cascading plasmids match the
    exact on-policy inputs seen across stacked layers.
    """
    import torch
    from src.canonicalize import get_transformer_blocks
    from src.multitoken_skill import align_prompt_and_target_ids

    peft_model.eval()
    device = next(peft_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    base = peft_model.base_model.model
    blocks = get_transformer_blocks(base)

    rng = random.Random(seed)
    chosen_items = list(train_items)
    rng.shuffle(chosen_items)
    chosen_items = chosen_items[:max_task_items]

    task_seqs: List[Tuple[List[int], int, int, float]] = []
    for it in chosen_items:
        prompt = str(it["prompt"])
        choices = [str(c) for c in it["choices"]]
        gold_idx = int(it["gold_idx"])
        dist_cands = [i for i in range(len(choices)) if i != gold_idx]
        pick_idxs = [gold_idx] + ([rng.choice(dist_cands)] if dist_cands else [])
        for ci in pick_idxs:
            full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt, choices[ci])
            if len(t_ids) == 0 or len(full_ids) > 256:
                continue
            s_pos = max(0, p_len - 1)
            e_pos = len(full_ids) - 1
            w = 1.5 if ci == gold_idx else 1.0
            task_seqs.append((full_ids, s_pos, e_pos, w))

    h_task: Dict[int, List[Any]] = {l: [] for l in target_layers}
    d_task: Dict[int, List[Any]] = {l: [] for l in target_layers}
    w_task: Dict[int, List[Any]] = {l: [] for l in target_layers}
    h_null: Dict[int, List[Any]] = {l: [] for l in target_layers}

    cache_in: Dict[int, Any] = {}
    cache_out: Dict[int, Any] = {}

    def _make_hook(l_idx: int):
        def _hook(_mod, inp, out):
            cache_in[l_idx] = inp[0].detach()
            cache_out[l_idx] = out.detach()

        return _hook

    hooks = [blocks[l].mlp.register_forward_hook(_make_hook(l)) for l in target_layers]
    try:
        with torch.no_grad():
            for start in range(0, len(task_seqs), batch_size):
                batch = task_seqs[start : start + batch_size]
                max_l = max(len(x[0]) for x in batch)
                input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
                for row_i, (ids, _, _, _) in enumerate(batch):
                    input_ids[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    attn_mask[row_i, : len(ids)] = 1

                cache_in.clear()
                cache_out.clear()
                peft_model.enable_adapter_layers()
                _ = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                in_lora = {l: cache_in[l].clone() for l in target_layers}
                out_lora = {l: cache_out[l].clone() for l in target_layers}

                peft_model.disable_adapter_layers()
                if on_policy:
                    in_ref = in_lora
                    out_base: Dict[int, Any] = {}
                    # Evaluate exact base MLP on the on-policy LoRA input at each layer
                    for l in target_layers:
                        out_base[l] = blocks[l].mlp(in_lora[l]).detach()
                else:
                    cache_in.clear()
                    cache_out.clear()
                    _ = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    in_ref = {l: cache_in[l].clone() for l in target_layers}
                    out_base = {l: cache_out[l].clone() for l in target_layers}

                for l in target_layers:
                    for row_i, (_, s_pos, e_pos, wt) in enumerate(batch):
                        if e_pos <= s_pos:
                            continue
                        h_slice = in_ref[l][row_i, s_pos:e_pos].float().cpu()
                        d_slice = (out_lora[l][row_i, s_pos:e_pos] - out_base[l][row_i, s_pos:e_pos]).float().cpu()
                        w_slice = torch.full((h_slice.size(0),), float(wt), dtype=torch.float32)
                        h_task[l].append(h_slice)
                        d_task[l].append(d_slice)
                        w_task[l].append(w_slice)

            peft_model.disable_adapter_layers()
            for start in range(0, len(neutral_prompts), batch_size):
                batch_p = list(neutral_prompts[start : start + batch_size])
                enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=96)
                enc = {k: v.to(device) for k, v in enc.items()}
                cache_in.clear()
                cache_out.clear()
                _ = peft_model(**enc, use_cache=False)
                lens = enc["attention_mask"].sum(dim=1)
                for l in target_layers:
                    for row_i in range(len(batch_p)):
                        pos = int(lens[row_i].item()) - 1
                        if pos >= 0:
                            h_null[l].append(cache_in[l][row_i, pos : pos + 1].float().cpu())
    finally:
        peft_model.enable_adapter_layers()
        for h in hooks:
            h.remove()

    dataset: Dict[int, Dict[str, Any]] = {}
    for l in target_layers:
        dataset[l] = {
            "h_task": torch.cat(h_task[l], dim=0),
            "d_task": torch.cat(d_task[l], dim=0),
            "w_task": torch.cat(w_task[l], dim=0),
            "h_null": torch.cat(h_null[l], dim=0),
            "mu_A": anchor_mu_a[l].detach().cpu().float().squeeze(0),
        }
    print(
        f"[Harvest MCQ {'on-policy' if on_policy else 'off-policy'}] Layers {target_layers[0]}-{target_layers[-1]} | "
        f"N_task_tokens={dataset[target_layers[0]]['h_task'].size(0)} | "
        f"N_null_tokens={dataset[target_layers[0]]['h_null'].size(0)}",
        flush=True,
    )
    return dataset


def train_real_skill_plasmid_bank(
    dataset: Dict[int, Dict[str, Any]],
    d_model: int,
    wiener_filters: Optional[Dict[int, Tuple[Any, Any]]] = None,
    noise_mode: str = "oof_residual",
    oof_residuals: Optional[Dict[int, Any]] = None,
    d_latent: int = 512,
    k: int = 64,
    steps: int = 1200,
    lr: float = 3e-3,
    batch_size: int = 256,
    null_weight: float = 0.5,
    device: str = "cuda",
    seed: int = 42,
) -> Tuple[Dict[int, Any], Dict[int, Dict[str, float]]]:
    """
    Trains per-layer `WienerFilteredPlasmid` (when `wiener_filters` is provided) or
    `RobustTopKPlasmid` (when `wiener_filters is None`) on real-skill trajectory deltas.
    Supports `noise_mode` in `{"oof_residual", "universal", "clean"}`.
    """
    import torch
    from src.gate4_plasmid import RobustTopKPlasmid, WienerFilteredPlasmid

    torch.manual_seed(seed)
    plasmids: Dict[int, Any] = {}
    stats: Dict[int, Dict[str, float]] = {}

    for l_idx, part in sorted(dataset.items()):
        mu_A = part["mu_A"].to(device=device, dtype=torch.float32)
        H_t = part["h_task"].to(device=device, dtype=torch.float32)
        D_t = part["d_task"].to(device=device, dtype=torch.float32)
        W_t = part["w_task"].to(device=device, dtype=torch.float32)
        H_n = part["h_null"].to(device=device, dtype=torch.float32)

        oof_E = (
            oof_residuals[l_idx].to(device=device, dtype=torch.float32)
            if (noise_mode == "oof_residual" and oof_residuals is not None and l_idx in oof_residuals)
            else None
        )

        sig_rms = float((H_t - mu_A.unsqueeze(0)).norm(dim=-1).mean().item())
        d_rms = float(D_t.norm(dim=-1).mean().item())

        if wiener_filters is not None and l_idx in wiener_filters:
            V_b, w_r = wiener_filters[l_idx]
            plasmid: Any = WienerFilteredPlasmid(
                d_model=d_model,
                V_basis=V_b.to(device=device, dtype=torch.float32),
                weights_r=w_r.to(device=device, dtype=torch.float32),
                d_latent=d_latent,
                k=k,
                mu_A=mu_A,
            ).to(device)
        else:
            plasmid = RobustTopKPlasmid(
                d_model=d_model,
                d_latent=d_latent,
                k=k,
                mu_A=mu_A,
            ).to(device)

        opt = torch.optim.AdamW(plasmid.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        n_t = H_t.size(0)
        n_n = H_n.size(0)
        b_t = min(batch_size, n_t)
        b_n = min(max(64, batch_size // 2), n_n)

        for _ in range(steps):
            idx_t = torch.randint(0, n_t, (b_t,), device=device)
            idx_n = torch.randint(0, n_n, (b_n,), device=device)
            ht = H_t[idx_t]
            dt = D_t[idx_t]
            wt = W_t[idx_t]
            hn = H_n[idx_n]

            if noise_mode == "clean":
                ht_in = ht
                hn_in = hn
            elif noise_mode == "oof_residual" and oof_E is not None:
                e_t = oof_E[torch.randint(0, oof_E.size(0), (b_t,), device=device)]
                e_n = oof_E[torch.randint(0, oof_E.size(0), (b_n,), device=device)]
                s_t = torch.rand((b_t, 1), device=device)
                s_n = torch.rand((b_n, 1), device=device)
                ht_in = ht + s_t * e_t
                hn_in = hn + s_n * e_n
            else:
                scale = 0.85 * sig_rms / math.sqrt(d_model)
                s_t = torch.rand((b_t, 1), device=device)
                s_n = torch.rand((b_n, 1), device=device)
                ht_in = ht + s_t * scale * torch.randn_like(ht)
                hn_in = hn + s_n * scale * torch.randn_like(hn)

            pred_t = plasmid(ht_in)
            pred_n = plasmid(hn_in)

            per_tok_mse = (pred_t - dt).pow(2).mean(dim=-1)
            loss_task = (per_tok_mse * wt).sum() / wt.sum().clamp(min=1e-6)
            loss_null = pred_n.pow(2).mean()
            loss = loss_task + float(null_weight) * loss_null

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        plasmid.eval()
        with torch.no_grad():
            p_clean = plasmid(H_t)
            var_d = (D_t - D_t.mean(dim=0, keepdim=True)).pow(2).sum().clamp(min=1e-8)
            clean_r2 = float(1.0 - (p_clean - D_t).pow(2).sum().item() / var_d.item())
            p_null = plasmid(H_n)
            null_ratio = float(p_null.norm(dim=-1).mean().item() / max(d_rms, 1e-8))
            pred_ratio = float(p_clean.norm(dim=-1).mean().item() / max(d_rms, 1e-8))

        stats[l_idx] = {
            "n_task": int(n_t),
            "n_null": int(n_n),
            "clean_R2": round(clean_r2, 4),
            "pred_over_sig": round(pred_ratio, 4),
            "null_over_sig": round(null_ratio, 4),
            "d_rms": round(d_rms, 5),
        }
        print(
            f"[RealSkillPlasmid {noise_mode} L{l_idx:02d}] clean_R2={clean_r2:.4f} | "
            f"pred/sig={pred_ratio:.3f} | null/sig={null_ratio:.4f}",
            flush=True,
        )
        plasmids[l_idx] = plasmid.cpu()

    return plasmids, stats


def apply_and_eval_weight_interp_baseline(
    host_b: Any,
    donor_mlp_weights: Dict[int, Dict[str, Any]],
    lambdas: Sequence[float],
    eval_fn: Callable[[], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Baseline 1: Plain Weight Interpolation `(1 - lam) * W_B + lam * W_A` on target-layer
    MLP projections (restoring Host B's exact original weights after each lambda).
    """
    import torch
    from src.canonicalize import get_transformer_blocks

    blocks = get_transformer_blocks(host_b)
    backup: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx, w_map in donor_mlp_weights.items():
            mlp = blocks[l_idx].mlp
            backup[l_idx] = {
                name: getattr(mlp, name).weight.data.detach().clone().cpu()
                for name in w_map.keys()
            }

        results: List[Dict[str, Any]] = []
        try:
            for lam in lambdas:
                for l_idx, w_map in donor_mlp_weights.items():
                    mlp = blocks[l_idx].mlp
                    for name, w_a in w_map.items():
                        param = getattr(mlp, name).weight
                        w_b = backup[l_idx][name]
                        if w_a.shape != w_b.shape:
                            raise ValueError(f"Weight interp shape mismatch L{l_idx}.{name}: {w_a.shape} vs {w_b.shape}")
                        blended = (1.0 - float(lam)) * w_b.float() + float(lam) * w_a.float()
                        param.data.copy_(blended.to(device=param.device, dtype=param.dtype))
                metrics = eval_fn()
                results.append({"lambda": float(lam), **metrics})
                print(f"[Baseline WeightInterp lam={lam:.2f}] {metrics}", flush=True)
        finally:
            for l_idx, w_map in backup.items():
                mlp = blocks[l_idx].mlp
                for name, w_orig in w_map.items():
                    param = getattr(mlp, name).weight
                    param.data.copy_(w_orig.to(device=param.device, dtype=param.dtype))
    return results


def apply_and_eval_task_vector_ties_baseline(
    host_b: Any,
    donor_lora_deltas: Dict[int, Dict[str, Any]],
    eval_fn: Callable[[], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Baseline 2: Direct Task Vector (`W_B + s * dW_A`) and TIES-20% magnitude-trimmed
    task vector transplant onto unaligned native Host B (restoring exact weights afterward).
    """
    import torch
    from src.canonicalize import get_transformer_blocks

    blocks = get_transformer_blocks(host_b)
    backup: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx, d_map in donor_lora_deltas.items():
            mlp = blocks[l_idx].mlp
            backup[l_idx] = {
                name: getattr(mlp, name).weight.data.detach().clone().cpu()
                for name in d_map.keys()
            }

        configs = [
            {"mode": "task_vector_raw", "scale": 1.0, "ties_keep_frac": 1.0},
            {"mode": "task_vector_half", "scale": 0.5, "ties_keep_frac": 1.0},
            {"mode": "ties_top20", "scale": 1.0, "ties_keep_frac": 0.2},
        ]
        results: List[Dict[str, Any]] = []
        try:
            for cfg in configs:
                scale = float(cfg["scale"])
                keep_frac = float(cfg["ties_keep_frac"])
                for l_idx, d_map in donor_lora_deltas.items():
                    mlp = blocks[l_idx].mlp
                    for name, dw in d_map.items():
                        param = getattr(mlp, name).weight
                        w_b = backup[l_idx][name].float()
                        delta = dw.float()
                        if keep_frac < 1.0:
                            flat = delta.abs().reshape(-1)
                            k_keep = max(1, int(flat.numel() * keep_frac))
                            thresh = torch.kthvalue(flat, flat.numel() - k_keep + 1).values
                            delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
                        updated = w_b + scale * delta
                        param.data.copy_(updated.to(device=param.device, dtype=param.dtype))
                metrics = eval_fn()
                row = {**cfg, **metrics}
                results.append(row)
                print(f"[Baseline {cfg['mode']}] {metrics}", flush=True)
        finally:
            for l_idx, w_map in backup.items():
                mlp = blocks[l_idx].mlp
                for name, w_orig in w_map.items():
                    param = getattr(mlp, name).weight
                    param.data.copy_(w_orig.to(device=param.device, dtype=param.dtype))
    return results


# =============================================================================
# Fair Aligned Baselines on CanonHostB:
#   B1: R_late-Aligned Task Vector (raw & TIES-20%)
#   B2: R_late + Git Re-Basin Neuron-Aligned Task Vector (P_l in S_{d_ff})
#   B3: Uncompressed Direct Functional Delta (Donor-MLP Diff, zero transcoder)
# =============================================================================

def harvest_mlp_hidden_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    target_layers: List[int],
    batch_size: int = 32,
    max_length: int = 96,
) -> Dict[int, Any]:
    """
    Harvests last-token SwiGLU hidden neuron activations `Z_l = SiLU(W_gate h) * (W_up h)`
    (`down_proj` input) of shape `[N, d_ff]` in CPU BF16 for Git Re-Basin neuron matching.
    """
    import torch
    from src.canonicalize import get_transformer_blocks

    model.eval()
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    blocks = get_transformer_blocks(model)
    buckets: Dict[int, List[Any]] = {l: [] for l in target_layers}
    cache_z: Dict[int, Any] = {}

    def _make_pre_hook(l_idx: int):
        def _hook(_mod, inp):
            cache_z[l_idx] = inp[0].detach()

        return _hook

    hooks = [blocks[l].mlp.down_proj.register_forward_pre_hook(_make_pre_hook(l)) for l in target_layers]
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch_p = list(prompts[start : start + batch_size])
                enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                enc = {k: v.to(device) for k, v in enc.items()}
                cache_z.clear()
                _ = model(**enc, use_cache=False)
                lens = enc["attention_mask"].sum(dim=1) - 1
                rows = torch.arange(len(batch_p), device=device)
                for l in target_layers:
                    z_last = cache_z[l][rows, lens].to(dtype=torch.bfloat16).cpu()
                    buckets[l].append(z_last)
    finally:
        for h in hooks:
            h.remove()
        tokenizer.padding_side = orig_side

    return {l: torch.cat(buckets[l], dim=0) for l in target_layers}


def solve_neuron_permutation_gpu(
    Z_a: Any,
    Z_b: Any,
    device: str = "cuda",
    eps_schedule: Sequence[float] = (0.1, 0.02, 0.005),
    max_iters_per_eps: int = 200,
    two_opt_passes: int = 2,
) -> Tuple[Any, Dict[str, float]]:
    """
    Solves the linear assignment problem `max_{perm} sum_j cos(Z_b[:, j], Z_a[:, perm[j]])`
    between two `[N, d_ff]` neuron activation matrices using a vectorized GPU/CPU
    epsilon-scaling Auction algorithm + greedy completion + 2-opt swap polish.

    Returns:
      - `perm` (`LongTensor [d_ff]` on CPU): bijection where Host B neuron `j` maps to Donor A neuron `perm[j]`.
      - `stats`: train-set mean cosine before vs after matching and wall-clock time.
    """
    import torch

    t0 = time.time()
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    A = Z_a.to(device=dev, dtype=torch.float32)
    B = Z_b.to(device=dev, dtype=torch.float32)
    A = A - A.mean(dim=0, keepdim=True)
    B = B - B.mean(dim=0, keepdim=True)
    A = A / A.norm(dim=0, keepdim=True).clamp(min=1e-8)
    B = B / B.norm(dim=0, keepdim=True).clamp(min=1e-8)

    d_ff = int(B.size(1))
    assert A.size(1) == d_ff, f"Expected matched d_ff, got A={A.size(1)} vs B={d_ff}"

    # Similarity matrix S[j, i] = cos(Z_b[:, j], Z_a[:, i]) in [-1, 1]
    S = B.T @ A  # [d_ff, d_ff]
    raw_cos = float(S.diagonal().mean().item())

    # 1) Vectorized epsilon-scaling Auction (Bertsekas)
    prices = torch.zeros(d_ff, device=dev, dtype=torch.float32)
    row_to_col = torch.full((d_ff,), -1, device=dev, dtype=torch.long)
    col_to_row = torch.full((d_ff,), -1, device=dev, dtype=torch.long)

    for eps in eps_schedule:
        row_to_col.fill_(-1)
        col_to_row.fill_(-1)
        for _it in range(int(max_iters_per_eps)):
            unassigned = torch.nonzero(row_to_col == -1, as_tuple=False).squeeze(-1)
            if unassigned.numel() == 0:
                break
            # Compute top-2 net values (S[r, c] - prices[c]) for all unassigned rows in parallel
            net = S[unassigned] - prices.unsqueeze(0)
            top2_vals, top2_cols = torch.topk(net, k=2, dim=1)
            best_cols = top2_cols[:, 0]
            bids = top2_vals[:, 0] - top2_vals[:, 1] + float(eps)

            # Resolve competing bids per column deterministically (CUDA-safe, no duplicate scatter_ race):
            # Sort ascending by bid, then stably by column so the last entry of each column group is the max bidder.
            o1 = torch.argsort(bids, stable=True)
            o2 = torch.argsort(best_cols[o1], stable=True)
            idx_sorted = o1[o2]
            s_cols = best_cols[idx_sorted]
            s_rows = unassigned[idx_sorted]
            s_bids = bids[idx_sorted]

            is_last = torch.ones_like(s_cols, dtype=torch.bool)
            if s_cols.numel() > 1:
                is_last[:-1] = s_cols[:-1] != s_cols[1:]

            won_cols = s_cols[is_last]
            new_owners = s_rows[is_last]
            won_bids = s_bids[is_last]
            prev_owners = col_to_row[won_cols]

            # Evict previous owners
            evicted = prev_owners[prev_owners >= 0]
            if evicted.numel() > 0:
                row_to_col[evicted] = -1

            # Assign winning rows and raise column prices
            row_to_col[new_owners] = won_cols
            col_to_row[won_cols] = new_owners
            prices[won_cols] += won_bids

        if int((row_to_col == -1).sum().item()) == 0:
            continue

    # 2) Exact greedy completion for any unassigned residual rows/cols
    rem_rows = torch.nonzero(row_to_col == -1, as_tuple=False).squeeze(-1)
    rem_cols = torch.nonzero(col_to_row == -1, as_tuple=False).squeeze(-1)
    if rem_rows.numel() > 0:
        sub_S = S[rem_rows][:, rem_cols]  # [m, m]
        m = int(rem_rows.numel())
        used_c = torch.zeros(m, device=dev, dtype=torch.bool)
        # Assign in order of highest peak similarity
        row_order = torch.argsort(sub_S.max(dim=1).values, descending=True)
        neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
        for idx_r in row_order.tolist():
            scores = torch.where(used_c, neg_inf, sub_S[idx_r])
            best_c = int(torch.argmax(scores).item())
            used_c[best_c] = True
            r_global = int(rem_rows[idx_r].item())
            c_global = int(rem_cols[best_c].item())
            row_to_col[r_global] = c_global
            col_to_row[c_global] = r_global

    # 3) Fast vectorized 2-opt swap polish on top-k candidate partners per row
    perm = row_to_col.clone()
    inv_perm = col_to_row.clone()
    row_idx = torch.arange(d_ff, device=dev)
    for _pass in range(int(two_opt_passes)):
        cur_sim = S[row_idx, perm]  # [d_ff]
        # Propose each row's top-1 favorite column; check pairwise swap gain
        fav_col = torch.argmax(S, dim=1)
        partner_row = inv_perm[fav_col]
        gain = (S[row_idx, fav_col] + S[partner_row, perm]) - (cur_sim + cur_sim[partner_row])
        # Apply disjoint improving swaps greedily in descending gain order
        improv = torch.nonzero((gain > 1e-5) & (partner_row != row_idx), as_tuple=False).squeeze(-1)
        if improv.numel() == 0:
            break
        improv = improv[torch.argsort(gain[improv], descending=True)]
        touched = torch.zeros(d_ff, device=dev, dtype=torch.bool)
        swaps = 0
        for r1 in improv[:4096].tolist():
            r2 = int(partner_row[r1].item())
            if touched[r1] or touched[r2]:
                continue
            c1 = int(perm[r1].item())
            c2 = int(perm[r2].item())
            if float(S[r1, c2].item() + S[r2, c1].item()) > float(S[r1, c1].item() + S[r2, c2].item()) + 1e-6:
                perm[r1] = c2
                perm[r2] = c1
                inv_perm[c2] = r1
                inv_perm[c1] = r2
                touched[r1] = True
                touched[r2] = True
                swaps += 1
        if swaps == 0:
            break

    matched_cos = float(S[row_idx, perm].mean().item())
    perm_cpu = perm.detach().cpu()
    # Assert exact bijection
    assert int(torch.unique(perm_cpu).numel()) == d_ff, "Neuron permutation is not a valid bijection!"
    del S, A, B
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return perm_cpu, {
        "d_ff": d_ff,
        "train_cos_before": round(raw_cos, 4),
        "train_cos_after": round(matched_cos, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def evaluate_neuron_permutation_cos(Z_a: Any, Z_b: Any, perm: Any) -> Dict[str, float]:
    """Evaluates held-out neuron activation cosine before (identity) vs after permutation `perm`."""
    import torch

    A = Z_a.float()
    B = Z_b.float()
    A = A - A.mean(dim=0, keepdim=True)
    B = B - B.mean(dim=0, keepdim=True)
    A = A / A.norm(dim=0, keepdim=True).clamp(min=1e-8)
    B = B / B.norm(dim=0, keepdim=True).clamp(min=1e-8)
    cos_before = float((B * A).sum(dim=0).mean().item())
    cos_after = float((B * A[:, perm.long()]).sum(dim=0).mean().item())
    return {
        "val_cos_before": round(cos_before, 4),
        "val_cos_after": round(cos_after, 4),
    }


def apply_and_eval_aligned_task_vector_baseline(
    canon_host_b: Any,
    donor_lora_deltas: Dict[int, Dict[str, Any]],
    s_in_by_layer: Dict[int, float],
    rho_out_by_layer: Dict[int, float],
    alphas: Sequence[float],
    eval_fn: Callable[[], Dict[str, Any]],
    neuron_perms: Optional[Dict[int, Any]] = None,
    ties_keep_fracs: Sequence[float] = (1.0, 0.2),
    label_prefix: str = "B1_Rlate_TV",
) -> List[Dict[str, Any]]:
    """
    Evaluates fair weight-space aligned task-vector baselines directly on `CanonHostB`:
      - B1 (`neuron_perms=None`): `R_late`-aligned task vector (residual basis aligned,
        MLP hidden neurons unaligned) with input/output RMS calibration `(1/s_in, rho_out)`.
      - B2 (`neuron_perms={l: perm_l}`): `R_late` + Git Re-Basin neuron-aligned task vector
        (`P_l dW_gate_A`, `P_l dW_up_A`, `dW_down_A P_l^T`).
    Restores exact original `CanonHostB` weights after every configuration.
    """
    import torch
    from src.canonicalize import get_transformer_blocks

    blocks = get_transformer_blocks(canon_host_b)
    backup: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for l_idx, d_map in donor_lora_deltas.items():
            mlp = blocks[l_idx].mlp
            backup[l_idx] = {
                name: getattr(mlp, name).weight.data.detach().clone().cpu()
                for name in d_map.keys()
            }

        results: List[Dict[str, Any]] = []
        try:
            for keep_frac in ties_keep_fracs:
                mode_tag = "raw" if float(keep_frac) >= 1.0 else f"ties{int(round(keep_frac * 100))}"
                for alpha in alphas:
                    for l_idx, d_map in donor_lora_deltas.items():
                        mlp = blocks[l_idx].mlp
                        s_in = max(float(s_in_by_layer.get(l_idx, 1.0)), 1e-6)
                        rho_out = float(rho_out_by_layer.get(l_idx, 1.0))
                        perm = neuron_perms[l_idx].long() if (neuron_perms is not None and l_idx in neuron_perms) else None
                        for name, dw_raw in d_map.items():
                            param = getattr(mlp, name).weight
                            w_b = backup[l_idx][name].float()
                            delta = dw_raw.float()
                            if perm is not None:
                                if name in ("gate_proj", "up_proj"):
                                    delta = delta[perm, :]
                                elif name == "down_proj":
                                    delta = delta[:, perm]
                            if float(keep_frac) < 1.0:
                                flat = delta.abs().reshape(-1)
                                k_keep = max(1, int(flat.numel() * float(keep_frac)))
                                thresh = torch.kthvalue(flat, flat.numel() - k_keep + 1).values
                                delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
                            if name in ("gate_proj", "up_proj"):
                                scale_eff = float(alpha) / s_in
                            else:
                                scale_eff = float(alpha) * rho_out
                            updated = w_b + scale_eff * delta
                            param.data.copy_(updated.to(device=param.device, dtype=param.dtype))

                    metrics = eval_fn()
                    row = {
                        "mode": mode_tag,
                        "ties_keep_frac": float(keep_frac),
                        "alpha": float(alpha),
                        **metrics,
                    }
                    results.append(row)
                    print(f"[{label_prefix} {mode_tag} a={alpha:.2f}] {metrics}", flush=True)
        finally:
            for l_idx, w_map in backup.items():
                mlp = blocks[l_idx].mlp
                for name, w_orig in w_map.items():
                    param = getattr(mlp, name).weight
                    param.data.copy_(w_orig.to(device=param.device, dtype=param.dtype))
    return results


class UncompressedDonorMLPDiffGraft:
    """
    Baseline B3: Pure residual-space alignment with optional online Wiener/TopK denoising controls.
    Directly injects `alpha * rho_out[la] * (MLP_A_lora_la(u_A) - MLP_A_base_la(u_A)) @ R_out[la].T`
    into frozen Host B at layer `lb = layer_map[la]` (defaults to `la`), where
    `u_A = ((h_B - mu_B[la]) / s_in[la]) @ R_in[la] + mu_A[la]` matches the plasmid's exact
    affine input/output frame. When `r_in_by_layer=None` and `r_out_by_layer=None`, operates
    in pure identity mode (`R_in=I, R_out=I`) on canonicalized `CanonHostB`.

    Optional denoising controls (NO student plasmid fit):
      - `wiener_filters`: `{la: (V_basis, weights_r)}` applies the exact same spectral Wiener
        filter `V diag(w) V^T` (preserving centered RMS scale) to `h_scaled` before `MLP_A`.
      - `output_topk_frac`: float in `(0, 1]` keeps only the top `round(d_model * frac)` largest
        magnitude coordinates of `dy_a` per token (matching the plasmid's `k / d_latent` sparsity).
    """

    def __init__(
        self,
        canon_host_b: Any,
        donor_base_mlps: Dict[int, Dict[str, Any]],
        donor_lora_deltas: Dict[int, Dict[str, Any]],
        mu_a: Dict[int, Any],
        mu_b_canon: Dict[int, Any],
        s_in: Dict[int, float],
        rho_out: Dict[int, float],
        alpha: float = 0.5,
        layer_map: Optional[Dict[int, int]] = None,
        r_in_by_layer: Optional[Dict[int, Any]] = None,
        r_out_by_layer: Optional[Dict[int, Any]] = None,
        wiener_filters: Optional[Dict[int, Tuple[Any, Any]]] = None,
        output_topk_frac: Optional[float] = None,
    ):
        self.host = canon_host_b
        self.donor_base_mlps = donor_base_mlps
        self.donor_lora_deltas = donor_lora_deltas
        self.mu_a = mu_a
        self.mu_b_canon = mu_b_canon
        self.s_in = s_in
        self.rho_out = rho_out
        self.alpha = float(alpha)
        self.layer_map = layer_map
        self.r_in_by_layer = r_in_by_layer
        self.r_out_by_layer = r_out_by_layer
        self.wiener_filters = wiener_filters
        self.output_topk_frac = float(output_topk_frac) if output_topk_frac is not None else None
        self._handles: List[Any] = []
        self._gpu_weights: Dict[int, Dict[str, Any]] = {}
        self._rel_delta_sum = 0.0
        self._rel_delta_count = 0

    def mean_rel_delta(self) -> float:
        return self._rel_delta_sum / max(self._rel_delta_count, 1)

    def __enter__(self):
        import torch
        import torch.nn.functional as F
        from src.canonicalize import get_transformer_blocks

        dev = next(self.host.parameters()).device
        dtype = next(self.host.parameters()).dtype
        blocks = get_transformer_blocks(self.host)

        for la in sorted(self.donor_lora_deltas.keys()):
            lb = int(self.layer_map[la]) if (self.layer_map is not None and la in self.layer_map) else int(la)
            base_w = self.donor_base_mlps[la]
            dw = self.donor_lora_deltas[la]
            w_g_b = base_w["gate_proj"].to(device=dev, dtype=dtype)
            w_u_b = base_w["up_proj"].to(device=dev, dtype=dtype)
            w_d_b = base_w["down_proj"].to(device=dev, dtype=dtype)
            w_g_l = (base_w["gate_proj"].float() + dw["gate_proj"].float()).to(device=dev, dtype=dtype)
            w_u_l = (base_w["up_proj"].float() + dw["up_proj"].float()).to(device=dev, dtype=dtype)
            w_d_l = (base_w["down_proj"].float() + dw["down_proj"].float()).to(device=dev, dtype=dtype)
            r_in = (
                self.r_in_by_layer[la].to(device=dev, dtype=torch.float32)
                if (self.r_in_by_layer is not None and la in self.r_in_by_layer)
                else None
            )
            r_out = (
                self.r_out_by_layer[la].to(device=dev, dtype=torch.float32)
                if (self.r_out_by_layer is not None and la in self.r_out_by_layer)
                else None
            )
            wf_V, wf_w = (None, None)
            if self.wiener_filters is not None and la in self.wiener_filters:
                v_raw, w_raw = self.wiener_filters[la]
                wf_V = v_raw.to(device=dev, dtype=torch.float32)
                wf_w = torch.clamp(w_raw.to(device=dev, dtype=torch.float32), min=0.0, max=1.0)

            self._gpu_weights[la] = {
                "w_g_b": w_g_b,
                "w_u_b": w_u_b,
                "w_d_b": w_d_b,
                "w_g_l": w_g_l,
                "w_u_l": w_u_l,
                "w_d_l": w_d_l,
                "mu_a": self.mu_a[la].to(device=dev, dtype=torch.float32),
                "mu_b": self.mu_b_canon[la].to(device=dev, dtype=torch.float32),
                "s_in": max(float(self.s_in[la]), 1e-6),
                "rho_out": float(self.rho_out[la]),
                "r_in": r_in,
                "r_out": r_out,
                "wf_V": wf_V,
                "wf_w": wf_w,
            }

            def _make_hook(layer_id: int):
                def _hook(_mod, inp, kwargs, out):
                    st = self._gpu_weights[layer_id]
                    h_b = inp[0] if (len(inp) > 0 and inp[0] is not None) else kwargs.get("hidden_states", kwargs.get("x"))
                    out_t = out[0] if isinstance(out, tuple) else out
                    h_scaled = (h_b.float() - st["mu_b"]) / st["s_in"]
                    if st["r_in"] is not None:
                        h_scaled = h_scaled @ st["r_in"]
                    if st["wf_V"] is not None and st["wf_w"] is not None:
                        in_rms = torch.sqrt(h_scaled.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        coeffs = (h_scaled @ st["wf_V"]) * st["wf_w"]
                        h_filt = coeffs @ st["wf_V"].T
                        filt_rms = torch.sqrt(h_filt.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        h_scaled = h_filt * (in_rms / filt_rms)
                    u_a = (h_scaled + st["mu_a"]).to(dtype=dtype)
                    y_base = F.linear(F.silu(F.linear(u_a, st["w_g_b"])) * F.linear(u_a, st["w_u_b"]), st["w_d_b"])
                    y_lora = F.linear(F.silu(F.linear(u_a, st["w_g_l"])) * F.linear(u_a, st["w_u_l"]), st["w_d_l"])
                    dy_a = y_lora.float() - y_base.float()
                    if self.output_topk_frac is not None and 0.0 < self.output_topk_frac < 1.0:
                        d_dim = int(dy_a.shape[-1])
                        k_keep = max(1, min(d_dim, int(round(d_dim * self.output_topk_frac))))
                        _, top_idx = torch.topk(dy_a.abs(), k=k_keep, dim=-1)
                        gated = torch.zeros_like(dy_a)
                        gated.scatter_(-1, top_idx, dy_a.gather(-1, top_idx))
                        dy_a = gated
                    if st["r_out"] is not None:
                        dy_a = dy_a @ st["r_out"].T
                    dy = dy_a * (self.alpha * st["rho_out"])
                    raw_out_norm = out_t.float().norm(dim=-1)
                    active_mask = raw_out_norm > 1e-4
                    if active_mask.any():
                        rel = (dy.norm(dim=-1)[active_mask] / raw_out_norm[active_mask]).mean().item()
                        self._rel_delta_sum += float(rel)
                        self._rel_delta_count += 1
                    updated = out_t + dy.to(dtype=out_t.dtype)
                    if isinstance(out, tuple):
                        return (updated,) + out[1:]
                    return updated

                return _hook

            target_sublayer = blocks[lb].mlp if hasattr(blocks[lb], "mlp") else blocks[lb].mixer
            self._handles.append(target_sublayer.register_forward_hook(_make_hook(la), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        import torch

        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._gpu_weights.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False


class _SupervisedResidualPlasmidHooks:
    """Differentiable post-forward hook wrapper injecting trainable residual plasmids on a frozen host."""

    def __init__(self, base_model: Any, plasmids_by_host_layer: Dict[int, Any]):
        self.base_model = base_model
        self.plasmids = plasmids_by_host_layer
        self._handles: List[Any] = []

    def __enter__(self):
        from src.canonicalize import get_transformer_blocks

        blocks = get_transformer_blocks(self.base_model)
        for lb in sorted(self.plasmids.keys()):
            pl = self.plasmids[lb]
            blk = blocks[lb]
            target_sublayer = blk.mlp if hasattr(blk, "mlp") else blk.mixer

            def _make_hook(mod_pl: Any):
                def _hook(_mod, inp, kwargs, out):
                    h_in = inp[0] if (len(inp) > 0 and inp[0] is not None) else kwargs.get("hidden_states", kwargs.get("x"))
                    out_t = out[0] if isinstance(out, tuple) else out
                    dy = mod_pl(h_in.float()).to(dtype=out_t.dtype)
                    updated = out_t + dy
                    if isinstance(out, tuple):
                        return (updated,) + out[1:]
                    return updated

                return _hook

            self._handles.append(target_sublayer.register_forward_hook(_make_hook(pl), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def train_supervised_residual_plasmid_ceiling(
    base_model: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    target_host_layers: List[int],
    d_model: int,
    d_latent: int = 1024,
    k: int = 128,
    mu_by_host_layer: Optional[Dict[int, Any]] = None,
    lr: float = 2e-4,
    max_steps: int = 300,
    grad_accum_items: int = 8,
    sft_weight: float = 0.25,
    seed: int = 42,
    step_callback: Optional[Callable[[int, Any, float], None]] = None,
    callback_steps: Optional[Sequence[int]] = None,
) -> Tuple[Dict[int, Any], Dict[str, Any]]:
    """
    Causal SSM / Residual-Stream Ceiling Control:
    Freezes ALL parameters of `base_model` (including all 64 Mamba mixers / attention / MLP blocks),
    attaches trainable `RobustTopKPlasmid(d_model, d_latent, k)` modules directly in parallel on
    the residual stream at `target_host_layers`, and trains ONLY those residual modules for
    `max_steps` using the exact same MCQ contrastive + SFT objective as `train_mcq_contrastive_lora`.

    If supervised residual-stream-only modules on frozen Falcon-Mamba match 6-layer SSM mixer LoRA,
    residual-stream placement is not the bottleneck; if they stall far lower, residual-stream edits
    inherently cannot replicate recurrent `B/C/dt` state adaptation.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.gate4_plasmid import RobustTopKPlasmid
    from src.multitoken_skill import align_prompt_and_target_ids

    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(base_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    # Freeze all host weights strictly
    prev_req_grad = {n: p.requires_grad for n, p in base_model.named_parameters()}
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.eval()

    plasmids: Dict[int, Any] = {}
    mod_dict = nn.ModuleDict()
    for lb in target_host_layers:
        mu_init = mu_by_host_layer[lb] if (mu_by_host_layer is not None and lb in mu_by_host_layer) else None
        pl = RobustTopKPlasmid(d_model=d_model, d_latent=d_latent, k=k, mu_A=mu_init).to(device=device, dtype=torch.float32)
        plasmids[int(lb)] = pl
        mod_dict[str(lb)] = pl
    mod_dict.train()

    trainable_params = sum(p.numel() for p in mod_dict.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in base_model.parameters()) + trainable_params

    tokenized_items: List[Tuple[List[List[int]], List[int], List[float], int]] = []
    for it in train_items:
        prompt = str(it["prompt"])
        choices = [str(c) for c in it["choices"]]
        gold_idx = int(it["gold_idx"])
        seqs: List[List[int]] = []
        p_lens: List[int] = []
        byte_lens: List[float] = []
        valid = True
        for c in choices:
            full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt, c)
            if len(t_ids) == 0 or len(full_ids) > 384:
                valid = False
                break
            seqs.append(full_ids)
            p_lens.append(p_len)
            byte_lens.append(float(max(len(c.encode("utf-8")), 1)))
        if valid:
            tokenized_items.append((seqs, p_lens, byte_lens, gold_idx))

    assert len(tokenized_items) > 0, "No valid tokenized MCQ training items!"
    n_pool = len(tokenized_items)
    opt = torch.optim.AdamW(mod_dict.parameters(), lr=lr, weight_decay=0.01)
    cb_set = set(int(s) for s in (callback_steps or []))
    loss_log: List[float] = []

    opt.zero_grad(set_to_none=True)
    try:
        with _SupervisedResidualPlasmidHooks(base_model, plasmids):
            for step in range(1, int(max_steps) + 1):
                step_loss_val = 0.0
                for _ in range(grad_accum_items):
                    seqs, p_lens, byte_lens, gold_idx = tokenized_items[rng.randrange(n_pool)]
                    k_choices = len(seqs)
                    max_l = max(len(s) for s in seqs)
                    input_ids = torch.full((k_choices, max_l), pad_id, dtype=torch.long, device=device)
                    attn_mask = torch.zeros((k_choices, max_l), dtype=torch.long, device=device)
                    for row_i, s in enumerate(seqs):
                        input_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        attn_mask[row_i, : len(s)] = 1

                    logits = base_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                    targets = input_ids[:, 1:]
                    tok_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

                    choice_scores: List[torch.Tensor] = []
                    gold_mean_nll: Optional[torch.Tensor] = None
                    for row_i, s in enumerate(seqs):
                        s_pos = max(0, p_lens[row_i] - 1)
                        e_pos = len(s) - 1
                        sum_lp = tok_lps[row_i, s_pos:e_pos].sum()
                        choice_scores.append(sum_lp / byte_lens[row_i])
                        if row_i == gold_idx:
                            gold_mean_nll = -sum_lp / max(e_pos - s_pos, 1)

                    score_vec = torch.stack(choice_scores).unsqueeze(0)
                    ce_loss = F.cross_entropy(score_vec * 4.0, torch.tensor([gold_idx], device=device))
                    assert gold_mean_nll is not None
                    loss = (ce_loss + float(sft_weight) * gold_mean_nll) / float(grad_accum_items)
                    loss.backward()
                    step_loss_val += float(loss.item())
                    del logits, log_probs, targets, tok_lps, choice_scores, gold_mean_nll, score_vec, ce_loss, loss

                torch.nn.utils.clip_grad_norm_(mod_dict.parameters(), max_norm=1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                loss_log.append(step_loss_val)

                if step % 50 == 0 or step == max_steps:
                    recent = sum(loss_log[-25:]) / max(len(loss_log[-25:]), 1)
                    print(
                        f"[SupResidPlasmid M{target_host_layers[0]}-M{target_host_layers[-1]}] "
                        f"step {step}/{max_steps} | loss={recent:.4f} | elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

                if step_callback is not None and step in cb_set:
                    mod_dict.eval()
                    step_callback(step, base_model, time.time() - t0)
                    mod_dict.train()
    finally:
        for n, p in base_model.named_parameters():
            if n in prev_req_grad:
                p.requires_grad_(prev_req_grad[n])

    mod_dict.eval()
    meta = {
        "target_host_layers": list(target_host_layers),
        "d_model": int(d_model),
        "d_latent": int(d_latent),
        "k": int(k),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "lr": float(lr),
        "max_steps": int(max_steps),
        "grad_accum_items": int(grad_accum_items),
        "final_loss": round(sum(loss_log[-20:]) / max(len(loss_log[-20:]), 1), 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return {lb: pl.cpu().eval() for lb, pl in plasmids.items()}, meta

