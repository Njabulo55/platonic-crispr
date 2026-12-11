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

    n_raw = 0
    n_norm = 0
    for s, e, choices, gold_idx in offsets:
        sc = score_mcq_loglikelihoods(all_lls[s:e], choices, gold_idx)
        if sc["correct_raw"]:
            n_raw += 1
        if sc["correct_norm"]:
            n_norm += 1

    n = max(len(offsets), 1)
    acc = n_raw / n
    acc_norm = n_norm / n
    se_norm = math.sqrt(max(acc_norm * (1.0 - acc_norm), 0.0) / n)
    return {
        "n_items": len(offsets),
        "acc": round(acc, 4),
        "acc_norm": round(acc_norm, 4),
        "acc_norm_stderr": round(se_norm, 4),
    }


def evaluate_winogrande_benchmark(
    model: Any,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    batch_size: int = 32,
    max_length: int = 256,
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
    correct = 0
    for idx, gold in enumerate(golds):
        ll0 = all_lls[2 * idx]
        ll1 = all_lls[2 * idx + 1]
        pred = 0 if ll0 >= ll1 else 1
        if pred == gold:
            correct += 1
    n = max(len(golds), 1)
    acc = correct / n
    se = math.sqrt(max(acc * (1.0 - acc), 0.0) / n)
    return {
        "n_items": len(golds),
        "acc": round(acc, 4),
        "acc_stderr": round(se, 4),
    }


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
) -> Tuple[Any, Dict[str, Any]]:
    """
    Trains an MLP-only LoRA on real MCQ items (`ARC-Challenge + SciQ`) using the exact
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

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=["gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(target_layers),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()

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
) -> Dict[int, Dict[str, Any]]:
    """
    Harvests real-skill `(h_in, delta_out)` states from Donor A's MLP LoRA across:
      - `task`: answer-decision & continuation token states of `(prompt + choice)` pairs
      - `neutral`: general SQuAD anchor states (target delta = 0)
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
                out_lora = {l: cache_out[l].clone() for l in target_layers}

                cache_in.clear()
                cache_out.clear()
                peft_model.disable_adapter_layers()
                _ = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                in_base = {l: cache_in[l].clone() for l in target_layers}
                out_base = {l: cache_out[l].clone() for l in target_layers}

                for l in target_layers:
                    for row_i, (_, s_pos, e_pos, wt) in enumerate(batch):
                        if e_pos <= s_pos:
                            continue
                        h_slice = in_base[l][row_i, s_pos:e_pos].float().cpu()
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
        f"[Harvest MCQ] Layers {target_layers[0]}-{target_layers[-1]} | "
        f"N_task_tokens={dataset[target_layers[0]]['h_task'].size(0)} | "
        f"N_null_tokens={dataset[target_layers[0]]['h_null'].size(0)}",
        flush=True,
    )
    return dataset


def train_real_skill_plasmid_bank(
    dataset: Dict[int, Dict[str, Any]],
    d_model: int,
    wiener_filters: Dict[int, Tuple[Any, Any]],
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
    """Trains per-layer `WienerFilteredPlasmid` transcoders on real-skill MCQ trajectory deltas."""
    import torch
    from src.gate4_plasmid import WienerFilteredPlasmid

    torch.manual_seed(seed)
    plasmids: Dict[int, Any] = {}
    stats: Dict[int, Dict[str, float]] = {}

    for l_idx, part in sorted(dataset.items()):
        V_b, w_r = wiener_filters[l_idx]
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

        plasmid = WienerFilteredPlasmid(
            d_model=d_model,
            V_basis=V_b.to(device=device, dtype=torch.float32),
            weights_r=w_r.to(device=device, dtype=torch.float32),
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

            if noise_mode == "oof_residual" and oof_E is not None:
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
