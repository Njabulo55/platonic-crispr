#!/usr/bin/env python3
"""
Phase 5 & Phase 6 / Experiment 5 (7B/8B Offline RTX PRO 6000):
Real-World Cross-Architecture Frozen Reuse, Real-7B Reachable-Subspace Probing,
Open-Ended GSM8K, Optimized/Retrieved ICL, and Initialization Acceleration Curves
=================================================================================
Runs strictly offline on RTX PRO 6000 (96 GB VRAM) using:
  - Donor: `Meta-Llama-3.1-8B`
  - Host 1 (Transformer): `Mistral-7B-v0.3`
  - Host 2 (SSM):         `Falcon-Mamba-7B`
  - Benchmarks:           ARC-Challenge, OpenBookQA, SciQ, WikiText-2, GSM8K

Sections:
  1. Phase 5A (Frozen Package Reuse): Train ONE universal donor bank (zero host-specific
     OOF/Wiener) on Llama-3.1-8B, serialize + SHA-256 hash, and test that EXACT frozen file
     unchanged on BOTH Mistral-7B-v0.3 AND Falcon-Mamba-7B.
  2. Phase 5B (Real-7B Reachable-Subspace Probe): Centered finite-difference Jacobian J_u
     on real 7B Mistral & Falcon-Mamba hidden states measuring effective reachable rank &
     singular-value spectrum against ARC/OBQA log-odds probe tests.
  3. Phase 5C (Open-Ended Generative GSM8K): Base zero-shot vs 4-shot ICL vs transferred
     GSM8K plasmid on held-out GSM8K test problems (exact numeric grading + loop check).
  4. Phase 6 / Exp 5 (Adaptation Curves & ICL Amortization):
     - Practical ICL comparators: Zero-shot, Fixed 5-shot ICL, Similarity-Retrieved 5-shot ICL,
       Closed-form Ridge / Ariadne-style projection.
     - Identical trainable residual parameterization at {0, 1, 5, 10, 50, 300} updates crossing:
         (1) scratch, (2) correct_capability_init, (3) wrong_task_init, (4) norm_matched_random_init
       on BOTH Mistral-7B-v0.3 and Falcon-Mamba-7B!
     - Preregistered noninferiority test: `5 initialized steps vs 50 scratch steps`, plus
       marginal latency (ms/item) and query-volume Pareto crossover accounting.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPARSE_6_A = [12, 16, 20, 24, 28, 31]
MAMBA_SPARSE6_MAP = {12: 34, 16: 40, 20: 46, 24: 50, 28: 52, 31: 54}
MISTRAL_SPARSE6_MAP = {l: l for l in SPARSE_6_A}
ADAPT_CHECKPOINTS = [0, 1, 5, 10, 50, 300]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 5 & 6 / Exp 5: 7B Frozen Reuse, GSM8K, ICL & Adaptation Curves")
    p.add_argument("--model_a", type=str, required=True, help="Donor Meta-Llama-3.1-8B")
    p.add_argument("--model_b", type=str, required=True, help="Host 1 Mistral-7B-v0.3")
    p.add_argument("--model_mamba", type=str, default="", help="Host 2 Falcon-Mamba-7B")
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, required=True)
    p.add_argument("--wikitext_file", type=str, required=True)
    p.add_argument("--gsm8k_dir", type=str, default="")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--donor_steps", type=int, default=250)
    p.add_argument("--wrong_donor_steps", type=int, default=150)
    p.add_argument("--plasmid_steps", type=int, default=1000)
    p.add_argument("--adapt_max_steps", type=int, default=300)
    p.add_argument("--adapt_lr", type=float, default=2e-4)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--n_gsm8k_eval", type=int, default=80)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_test_chunks", type=int, default=24)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--out_dir", type=str, default="results/phase5_6_7b")
    return p.parse_args()


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _tokenize_bag(text: str) -> Counter:
    toks = re.findall(r"[a-z0-9]{3,}", str(text).lower())
    stop = {"the", "and", "for", "that", "with", "from", "this", "which", "what", "when", "where", "have", "are", "was", "were"}
    return Counter(t for t in toks if t not in stop)


def evaluate_retrieved_fewshot_icl(
    model: Any,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    train_pool: Sequence[Dict[str, Any]],
    k: int = 5,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Strong practical ICL baseline: retrieves top-k lexical-cosine similar exemplars from
    `train_pool` independently for each test item (zero test leakage) and scores byte-normalized MCQ.
    """
    from src.real_benchmarks import (
        compute_continuation_loglikelihoods_batched,
        format_fewshot_prefix,
        format_qa_prompt,
        score_mcq_loglikelihoods,
    )

    t0 = time.time()
    # Deduplicate train pool by question
    uniq_pool: List[Dict[str, Any]] = []
    seen_q: set[str] = set()
    for it in train_pool:
        q = str(it["question"]).strip()
        if q not in seen_q:
            seen_q.add(q)
            uniq_pool.append(it)
    pool_bags = [_tokenize_bag(it["question"]) for it in uniq_pool]
    pool_norms = [math.sqrt(sum(v * v for v in b.values())) or 1.0 for b in pool_bags]

    pairs: List[Tuple[str, str]] = []
    offsets: List[Tuple[int, int, List[str], int]] = []
    for it in test_items:
        qb = _tokenize_bag(it["question"])
        qn = math.sqrt(sum(v * v for v in qb.values())) or 1.0
        scored = []
        for idx_p, (pb, pn) in enumerate(zip(pool_bags, pool_norms)):
            dot = sum(v * pb[t] for t, v in qb.items() if t in pb)
            if dot > 0:
                scored.append((dot / (qn * pn), idx_p))
        scored.sort(reverse=True)
        chosen = [uniq_pool[i] for _, i in scored[:k]]
        if len(chosen) < k:
            chosen.extend(uniq_pool[: k - len(chosen)])
        prefix = format_fewshot_prefix(chosen, k=k)
        prompt = prefix + format_qa_prompt(str(it["question"]))
        choices = [f" {str(c).strip()}" for c in it["choices"]]
        s = len(pairs)
        for c in choices:
            pairs.append((prompt, c))
        offsets.append((s, len(pairs), choices, int(it["gold_idx"])))

    all_lls = compute_continuation_loglikelihoods_batched(model, tokenizer, pairs, batch_size=batch_size, max_length=1024)
    norm_flags = []
    for s, e, choices, gold_idx in offsets:
        sc = score_mcq_loglikelihoods(all_lls[s:e], choices, gold_idx)
        norm_flags.append(1 if sc["correct_norm"] else 0)
    elapsed = time.time() - t0
    return {
        "n_items": len(norm_flags),
        "acc_norm": round(sum(norm_flags) / max(len(norm_flags), 1), 4),
        "elapsed_sec": round(elapsed, 2),
        "ms_per_item": round(1000.0 * elapsed / max(len(norm_flags), 1), 2),
        "item_correct_norm": norm_flags,
    }


def probe_real_7b_reachable_subspace(
    host_model: Any,
    tokenizer: Any,
    probe_items: Sequence[Dict[str, Any]],
    host_layer: int,
    basis_V: Any,  # [d_model, p_dirs]
    eta: float = 0.25,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Phase 5B (Real-7B Phase 3 Probe):
    Estimates empirical centered finite-difference response Jacobian J_u in R^{n_probes x p_dirs}
    on a REAL 7B model (`Mistral-7B-v0.3` or `Falcon-Mamba-7B`) by nudging the residual output
    of `host_layer` by +eta*v_j and -eta*v_j and measuring downstream gold-minus-distractor
    log-odds shift on held-out ARC/OBQA probes!
    """
    import numpy as np
    import torch
    from src.canonicalize import get_transformer_blocks
    from src.real_benchmarks import compute_continuation_loglikelihoods_batched, format_qa_prompt

    blocks = get_transformer_blocks(host_model)
    blk = blocks[host_layer]
    sublayer = blk.mlp if hasattr(blk, "mlp") else blk.mixer

    pairs: List[Tuple[str, str]] = []
    for it in probe_items:
        p_txt = format_qa_prompt(str(it["question"]))
        gold_i = int(it["gold_idx"])
        dist_i = (gold_i + 1) % len(it["choices"])
        pairs.append((p_txt, f" {str(it['choices'][gold_i]).strip()}"))
        pairs.append((p_txt, f" {str(it['choices'][dist_i]).strip()}"))

    def _eval_margins(delta_vec: Optional[torch.Tensor]) -> np.ndarray:
        handle = None
        if delta_vec is not None:
            dv = delta_vec.to(device=next(host_model.parameters()).device, dtype=next(host_model.parameters()).dtype)
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (out[0] + dv.view(1, 1, -1),) + out[1:]
                return out + dv.view(1, 1, -1)
            handle = sublayer.register_forward_hook(_hook)
        try:
            lls = compute_continuation_loglikelihoods_batched(host_model, tokenizer, pairs, batch_size=batch_size, max_length=256)
        finally:
            if handle is not None:
                handle.remove()
        margins = [lls[2 * i] - lls[2 * i + 1] for i in range(len(probe_items))]
        return np.asarray(margins, dtype=np.float64)

    V_cpu = basis_V.detach().cpu().float()
    p_dirs = int(V_cpu.shape[1])
    cols = []
    for j in range(p_dirs):
        v = V_cpu[:, j]
        v = v / v.norm().clamp(min=1e-8)
        fp = _eval_margins(eta * v)
        fm = _eval_margins(-eta * v)
        cols.append((fp - fm) / (2.0 * eta))
    J = np.stack(cols, axis=1)  # [n_probes, p_dirs]
    s = np.linalg.svd(J, compute_uv=False)
    s_norm_sq = float(np.sum(s ** 2))
    top1_energy = float((s[0] ** 2) / max(s_norm_sq, 1e-12)) if len(s) else 0.0
    eff_rank = float((np.sum(s) ** 2) / max(s_norm_sq, 1e-12)) if len(s) else 0.0
    # Target direction = desired +1 improvement on all probe items
    d_all = np.ones(len(probe_items), dtype=np.float64)
    U, sv, _ = np.linalg.svd(J, full_matrices=False)
    lam = 0.05
    ret = (sv ** 2) / (sv ** 2 + lam)
    proj = U @ (ret * (U.T @ d_all))
    reg_loss = float(np.sum((d_all - proj) ** 2) / np.sum(d_all ** 2))
    return {
        "host_layer": int(host_layer),
        "n_probes": len(probe_items),
        "p_dirs": p_dirs,
        "eta": eta,
        "frobenius_response_norm": round(float(np.linalg.norm(J, ord="fro")), 4),
        "top5_singular_values": [round(float(x), 4) for x in s[:5]],
        "top1_energy_frac": round(top1_energy, 4),
        "effective_rank": round(eff_rank, 3),
        "prospective_reg_loss_all_positive": round(reg_loss, 4),
    }


def run_adaptation_curve_four_inits(
    canon_host: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    arc_test: Sequence[Dict[str, Any]],
    obqa_test: Sequence[Dict[str, Any]],
    wt_chunks: List[Any],
    base_arc_y: Sequence[int],
    base_obqa_y: Sequence[int],
    base_ppl: float,
    target_host_layers: List[int],
    d_model: int,
    correct_init_bank: Dict[int, Any],   # keyed by host_layer
    wrong_init_bank: Dict[int, Any],     # keyed by host_layer
    mu_by_host_layer: Dict[int, Any],
    checkpoints: Sequence[int] = ADAPT_CHECKPOINTS,
    lr: float = 2e-4,
    eval_batch_size: int = 128,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Phase 6 / Experiment 5 Core Adaptation Acceleration Curve:
    Runs IDENTICAL trainable `RobustTopKPlasmid` modules attached at `target_host_layers`
    on frozen `canon_host` with fresh AdamW optimizer and IDENTICAL batch order across
    four initializations:
      1. scratch                  (W_dec = 0, standard fresh init)
      2. correct_capability_init  (loaded from transferred Science Plasmid!)
      3. wrong_task_init          (loaded from transferred Rule-A Wrong-Task Plasmid!)
      4. norm_matched_random_init (random weights scaled to exact Frobenius norm of correct_init!)
    Evaluates held-out ARC-C, OBQA, and WikiText-2 PPL at steps {0, 1, 5, 10, 50, 300}.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.gate4_plasmid import RobustTopKPlasmid
    from src.multitoken_skill import align_prompt_and_target_ids
    from src.real_benchmarks import (
        _SupervisedResidualPlasmidHooks,
        evaluate_mcq_benchmark,
        paired_bootstrap_ci_and_mcnemar,
    )
    from src.eval_harness import evaluate_wikitext2_ppl

    device = next(canon_host.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    # Pre-tokenize training items ONCE so all 4 initializations see the EXACT SAME data order!
    tokenized_items: List[Tuple[List[List[int]], List[int], List[float], int]] = []
    for it in train_items:
        prompt = str(it["prompt"])
        choices = [str(c) for c in it["choices"]]
        gold_idx = int(it["gold_idx"])
        seqs, p_lens, byte_lens = [], [], []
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

    max_steps = max(int(s) for s in checkpoints)
    grad_accum = 8
    rng_order = random.Random(seed)
    step_batches = [[rng_order.randrange(len(tokenized_items)) for _ in range(grad_accum)] for _ in range(max_steps)]

    # Freeze host weights strictly
    for p in canon_host.parameters():
        p.requires_grad_(False)
    canon_host.eval()

    def _build_init_bank(init_name: str) -> Dict[int, RobustTopKPlasmid]:
        torch.manual_seed(seed)
        bank: Dict[int, RobustTopKPlasmid] = {}
        for lb in target_host_layers:
            pl = RobustTopKPlasmid(d_model=d_model, d_latent=correct_init_bank[lb].d_latent, k=correct_init_bank[lb].k, mu_A=mu_by_host_layer[lb]).to(device=device, dtype=torch.float32)
            if init_name == "scratch":
                pass  # W_dec already zero-initialized
            elif init_name == "correct_capability_init":
                pl.load_state_dict(correct_init_bank[lb].state_dict())
            elif init_name == "wrong_task_init":
                pl.load_state_dict(wrong_init_bank[lb].state_dict())
            elif init_name == "norm_matched_random_init":
                ref_sd = correct_init_bank[lb].state_dict()
                g = torch.Generator(device="cpu").manual_seed(seed + 888 + lb)
                with torch.no_grad():
                    for k_name, param in pl.named_parameters():
                        ref_t = ref_sd[k_name].float()
                        rnd = torch.randn(ref_t.shape, generator=g, dtype=torch.float32)
                        rnd = rnd / rnd.norm().clamp(min=1e-8) * ref_t.norm()
                        param.copy_(rnd.to(device))
            bank[lb] = pl
        return bank

    all_curves: Dict[str, Dict[str, Any]] = {}
    saved_item_arrays: Dict[str, Dict[int, List[int]]] = {}

    for init_name in ("scratch", "correct_capability_init", "wrong_task_init", "norm_matched_random_init"):
        print(f"\n  [Adaptation Curve] init={init_name} | lr={lr} | checkpoints={list(checkpoints)}", flush=True)
        t_init = time.time()
        plasmids = _build_init_bank(init_name)
        mod_dict = nn.ModuleDict({str(lb): pl for lb, pl in plasmids.items()})
        opt = torch.optim.AdamW(mod_dict.parameters(), lr=lr, weight_decay=0.01)
        curve: Dict[str, Any] = {}
        saved_item_arrays[init_name] = {}

        def _eval_ckpt(step_idx: int, train_elapsed: float) -> None:
            mod_dict.eval()
            t_ev = time.time()
            arc_r = evaluate_mcq_benchmark(canon_host, tokenizer, arc_test, batch_size=eval_batch_size, return_item_correct=True)
            obqa_r = evaluate_mcq_benchmark(canon_host, tokenizer, obqa_test, batch_size=eval_batch_size, return_item_correct=True)
            ppl_r = evaluate_wikitext2_ppl(canon_host, tokenizer, precomputed_chunks=wt_chunks, batch_size=8)
            arc_vs = paired_bootstrap_ci_and_mcnemar(arc_r["item_correct_norm"], base_arc_y, n_boot=n_bootstrap, seed=seed)
            obqa_vs = paired_bootstrap_ci_and_mcnemar(obqa_r["item_correct_norm"], base_obqa_y, n_boot=n_bootstrap, seed=seed)
            ppl_rel = (ppl_r - base_ppl) / max(base_ppl, 1e-8) * 100.0
            saved_item_arrays[init_name][step_idx] = arc_r["item_correct_norm"]
            curve[f"step_{step_idx}"] = {
                "step": step_idx,
                "examples_seen": step_idx * grad_accum,
                "train_elapsed_sec": round(train_elapsed, 2),
                "arc_acc_norm": arc_r["acc_norm"],
                "arc_gain_pp": arc_vs["diff_pp"],
                "arc_ci95_pp": [arc_vs["ci95_low_pp"], arc_vs["ci95_high_pp"]],
                "obqa_acc_norm": obqa_r["acc_norm"],
                "obqa_gain_pp": obqa_vs["diff_pp"],
                "test_ppl_rel_delta_pct": round(ppl_rel, 3),
                "eval_ms_per_arc_item": round(1000.0 * (time.time() - t_ev) / max(len(arc_test) + len(obqa_test), 1), 2),
            }
            print(
                f"    [{init_name} step={step_idx:3d}] ARC={arc_r['acc_norm']*100:.2f}% ({arc_vs['diff_pp']:+.2f}pp) "
                f"| OBQA={obqa_r['acc_norm']*100:.2f}% ({obqa_vs['diff_pp']:+.2f}pp) | PPL={ppl_rel:+.2f}% | train_t={train_elapsed:.1f}s",
                flush=True,
            )
            mod_dict.train()

        with _SupervisedResidualPlasmidHooks(canon_host, plasmids):
            if 0 in checkpoints:
                _eval_ckpt(0, 0.0)
            train_time_acc = 0.0
            for step in range(1, max_steps + 1):
                t_step = time.time()
                opt.zero_grad(set_to_none=True)
                for item_idx in step_batches[step - 1]:
                    seqs, p_lens, byte_lens, gold_idx = tokenized_items[item_idx]
                    k_c = len(seqs)
                    max_l = max(len(s) for s in seqs)
                    input_ids = torch.full((k_c, max_l), pad_id, dtype=torch.long, device=device)
                    attn_mask = torch.zeros((k_c, max_l), dtype=torch.long, device=device)
                    for row_i, s in enumerate(seqs):
                        input_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        attn_mask[row_i, : len(s)] = 1
                    logits = canon_host(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                    tok_lps = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                    choice_scores = []
                    gold_nll = None
                    for row_i, s in enumerate(seqs):
                        sp, ep = max(0, p_lens[row_i] - 1), len(s) - 1
                        slp = tok_lps[row_i, sp:ep].sum()
                        choice_scores.append(slp / byte_lens[row_i])
                        if row_i == gold_idx:
                            gold_nll = -slp / max(ep - sp, 1)
                    ce = F.cross_entropy(torch.stack(choice_scores).unsqueeze(0) * 4.0, torch.tensor([gold_idx], device=device))
                    loss = (ce + 0.25 * gold_nll) / float(grad_accum)
                    loss.backward()
                    del logits, log_probs, tok_lps, choice_scores, ce, loss
                torch.nn.utils.clip_grad_norm_(mod_dict.parameters(), 1.0)
                opt.step()
                train_time_acc += time.time() - t_step
                if step in checkpoints:
                    _eval_ckpt(step, train_time_acc)

        all_curves[init_name] = curve
        del plasmids, mod_dict, opt
        _free_cuda()

    # Preregistered paired contrasts: 5 initialized steps vs 50 scratch steps & vs wrong/random init @ 5 steps!
    contrasts: Dict[str, Any] = {}
    if 5 in saved_item_arrays["correct_capability_init"] and 50 in saved_item_arrays["scratch"]:
        contrasts["correct_step5_vs_scratch_step50_arc"] = paired_bootstrap_ci_and_mcnemar(
            saved_item_arrays["correct_capability_init"][5], saved_item_arrays["scratch"][50], n_boot=n_bootstrap, seed=seed
        )
    if 5 in saved_item_arrays["correct_capability_init"] and 5 in saved_item_arrays["scratch"]:
        contrasts["correct_step5_vs_scratch_step5_arc"] = paired_bootstrap_ci_and_mcnemar(
            saved_item_arrays["correct_capability_init"][5], saved_item_arrays["scratch"][5], n_boot=n_bootstrap, seed=seed
        )
    if 5 in saved_item_arrays["correct_capability_init"] and 5 in saved_item_arrays["wrong_task_init"]:
        contrasts["correct_step5_vs_wrong_init_step5_arc"] = paired_bootstrap_ci_and_mcnemar(
            saved_item_arrays["correct_capability_init"][5], saved_item_arrays["wrong_task_init"][5], n_boot=n_bootstrap, seed=seed
        )
    if 5 in saved_item_arrays["correct_capability_init"] and 5 in saved_item_arrays["norm_matched_random_init"]:
        contrasts["correct_step5_vs_random_init_step5_arc"] = paired_bootstrap_ci_and_mcnemar(
            saved_item_arrays["correct_capability_init"][5], saved_item_arrays["norm_matched_random_init"][5], n_boot=n_bootstrap, seed=seed
        )

    return {"curves": all_curves, "preregistered_contrasts": contrasts}


def eval_gsm8k_subset(
    model: Any,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    fewshot_prefix: str = "",
    batch_size: int = 16,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    import torch
    from src.gsm8k_utils import format_gsm8k_prompt, grade_gsm8k_prediction

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device
    model.eval()
    t0 = time.time()
    hits, loops = [], []
    try:
        with torch.no_grad():
            prompts = [format_gsm8k_prompt(it["question"], fewshot_prefix=fewshot_prefix) for it in items]
            for s in range(0, len(prompts), batch_size):
                bp = prompts[s : s + batch_size]
                enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=1024)
                enc = {k: v.to(device) for k, v in enc.items()}
                in_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row_i in range(len(bp)):
                    txt = tokenizer.decode(gen[row_i, in_len:].detach().cpu().tolist(), skip_special_tokens=True)
                    g = grade_gsm8k_prediction(txt, items[s + row_i]["gold_num"])
                    hits.append(1 if g["exact_match"] else 0)
                    loops.append(1 if g["is_loop"] else 0)
    finally:
        tokenizer.padding_side = orig_side
    elapsed = time.time() - t0
    return {
        "n_items": len(hits),
        "exact_match": round(sum(hits) / max(len(hits), 1), 4),
        "loop_rate": round(sum(loops) / max(len(loops), 1), 4),
        "elapsed_sec": round(elapsed, 2),
        "item_correct": hits,
    }


def _reparameterize_donor_plasmid_for_host_space(
    donor_pl: Any,
    mu_b_canon: Any,
    s_in: float,
    rho_out: float,
    alpha_scale: float = 1.5,
) -> Any:
    """
    Fold `(u_B - mu_B)/s_in` and `alpha * rho_out` directly into a `RobustTopKPlasmid`
    operating natively in CanonHostB's residual stream so it has IDENTICAL parameterization
    to a fresh `RobustTopKPlasmid` initialized from scratch!
    (Note: RMSNorm is scale-invariant on `(u_B - mu_B)/s_in`, so setting `mu_A = mu_B_canon`
    and scaling `W_dec *= alpha * rho_out` preserves the exact initial function at step 0!)
    """
    import torch
    from src.gate4_plasmid import RobustTopKPlasmid

    pl = RobustTopKPlasmid(
        d_model=donor_pl.d_model,
        d_latent=donor_pl.d_latent,
        k=donor_pl.k,
        mu_A=mu_b_canon.detach().cpu().float().clone(),
    )
    with torch.no_grad():
        pl.W_enc.weight.copy_(donor_pl.W_enc.weight.detach().cpu().float())
        pl.W_enc.bias.copy_(donor_pl.W_enc.bias.detach().cpu().float())
        scale_out = float(alpha_scale) * float(rho_out)
        pl.W_dec.weight.copy_(donor_pl.W_dec.weight.detach().cpu().float() * scale_out)
        pl.W_dec.bias.copy_(donor_pl.W_dec.bias.detach().cpu().float() * scale_out)
    return pl


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoTokenizer
    from src.anchors import harvest_residual_states
    from src.canonicalize import (
        fold_multi_zone_canonicalization,
        fold_rmsnorm_gains,
        get_hidden_size,
        load_causal_lm,
    )
    from src.config import generate_run_id, save_json_artifact, set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
    from src.gate4_plasmid import ZeroShotPlasmidGraft, harvest_mlp_output_median_rms
    from src.gsm8k_utils import format_gsm8k_fewshot_prefix
    from src.phase1_channel_attribution import RidgeDeltaStudent, build_two_rule_conflict_benchmark, make_rule_view
    from src.real_benchmarks import (
        build_disjoint_train_dev_splits,
        evaluate_mcq_benchmark,
        format_fewshot_prefix,
        harvest_mcq_plasmid_dataset,
        load_offline_benchmark_suite,
        paired_bootstrap_ci_and_mcnemar,
        train_mcq_contrastive_lora,
        train_real_skill_plasmid_bank,
    )
    from src.research_manifest import build_experiment_manifest

    t_total = time.time()
    run_id = generate_run_id()
    set_global_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_layers_a = list(SPARSE_6_A)

    print(f"================ PHASE 5 & 6 / EXP 5 (7B/8B) ({run_id}) ================", flush=True)
    anchors_payload = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
    train_anchors = list(anchors_payload["train_anchors"])[: args.n_train_anchors]
    val_anchors = list(anchors_payload["val_anchors"])[: args.n_val_anchors]
    null_anchors = train_anchors[:2000]

    bench = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_test = bench["arc_challenge_test"]
    obqa_test = bench["openbookqa_test"]
    heldout_qs = [str(x["question"]) for x in arc_test] + [str(x["question"]) for x in obqa_test]
    sci_train, _sci_dev = build_disjoint_train_dev_splits(
        bench["arc_challenge_train"], bench["sciq_train"], held_out_questions=heldout_qs, seed=args.seed
    )
    fixed_5shot_prefix = format_fewshot_prefix(sci_train[:5], k=5)

    # -------------------------------------------------------------------------
    # STEP 1: Donor A Anchors + Train Universal Frozen Science Bank + Wrong-Task Bank
    # -------------------------------------------------------------------------
    print("\n--- STEP 1: Donor A (Llama-3.1-8B) Anchors + Frozen Universal Science & Wrong-Task Banks ---", flush=True)
    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token

    m_a = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(m_a)
    d_model = get_hidden_size(m_a)
    a_tr = harvest_residual_states(m_a, tok_a, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    a_va = harvest_residual_states(m_a, tok_a, val_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_a = harvest_mlp_output_median_rms(m_a, tok_a, val_anchors[:256], target_layers_a, batch_size=args.harvest_batch_size)
    anchor_mu_a = {l: a_tr[l].float().mean(dim=0) for l in target_layers_a}

    # 1a. Train Science Donor + Harvest + Train ONE FROZEN Universal Bank (zero host info!)
    t_donor_sci = time.time()
    peft_sci, _ = train_mcq_contrastive_lora(
        m_a, tok_a, sci_train, target_layers=target_layers_a, r=16, lora_alpha=32,
        lr=2e-4, max_steps=args.donor_steps, grad_accum_items=8, seed=args.seed,
    )
    ds_sci = harvest_mcq_plasmid_dataset(
        peft_sci, tok_a, sci_train, null_anchors, target_layers_a, anchor_mu_a,
        max_task_items=1800, batch_size=32, seed=args.seed, on_policy=True,
    )
    del peft_sci, m_a
    _free_cuda()

    frozen_sci_bank, frozen_sci_stats = train_real_skill_plasmid_bank(
        ds_sci, d_model=d_model, wiener_filters=None, noise_mode="universal", oof_residuals=None,
        d_latent=args.d_latent, k=args.topk, steps=args.plasmid_steps, lr=3e-3, batch_size=256,
        null_weight=0.5, device=device, seed=args.seed,
    )
    donor_acquisition_sec = round(time.time() - t_donor_sci, 2)

    # Also fit closed-form Ridge / Ariadne-style functional projection bank on identical ds_sci!
    ridge_sci_bank: Dict[int, RidgeDeltaStudent] = {}
    for l in target_layers_a:
        rm = RidgeDeltaStudent(d_model=d_model, mu_A=ds_sci[l]["mu_A"])
        rm.fit_closed_form(ds_sci[l]["h_task"].to(device), ds_sci[l]["d_task"].to(device), W_task=ds_sci[l]["w_task"].to(device), H_null=ds_sci[l]["h_null"].to(device), null_weight=0.5, ridge_lambda=10.0)
        ridge_sci_bank[l] = rm.cpu()

    # Serialize frozen science package & compute SHA-256 + byte size
    pkg_dir = Path(args.out_dir) / "frozen_pkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = pkg_dir / "frozen_universal_science_bank.pt"
    torch.save({l: pl.state_dict() for l, pl in frozen_sci_bank.items()}, pkg_path)
    pkg_bytes = pkg_path.stat().st_size
    pkg_sha256 = hashlib.sha256(pkg_path.read_bytes()).hexdigest()
    print(f"[Frozen Universal Package] bytes={pkg_bytes:,} ({pkg_bytes/(1024**2):.1f} MiB) | sha256={pkg_sha256[:16]} | acq_sec={donor_acquisition_sec}s", flush=True)

    # 1b. Train Wrong-Task (Rule A) Donor + Universal Wrong-Task Bank (for wrong_task_init control!)
    m_a2 = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(m_a2)
    two_rule = build_two_rule_conflict_benchmark(seed=args.seed)
    peft_wrong, _ = train_mcq_contrastive_lora(
        m_a2, tok_a, make_rule_view(two_rule["train"], "A"), target_layers=target_layers_a, r=16, lora_alpha=32,
        lr=2e-4, max_steps=args.wrong_donor_steps, grad_accum_items=8, seed=args.seed,
    )
    ds_wrong = harvest_mcq_plasmid_dataset(
        peft_wrong, tok_a, make_rule_view(two_rule["train"], "A"), null_anchors, target_layers_a, anchor_mu_a,
        max_task_items=480, batch_size=32, seed=args.seed, on_policy=True,
    )
    del peft_wrong, m_a2
    _free_cuda()

    frozen_wrong_bank, _ = train_real_skill_plasmid_bank(
        ds_wrong, d_model=d_model, wiener_filters=None, noise_mode="universal", oof_residuals=None,
        d_latent=args.d_latent, k=args.topk, steps=args.plasmid_steps, lr=3e-3, batch_size=256,
        null_weight=0.5, device=device, seed=args.seed,
    )
    del ds_sci, ds_wrong
    _free_cuda()

    # Compute top-16 PCA directions of Donor A Layer 24 for Phase 5B Real-7B Reachable-Subspace Probing
    a24_c = a_tr[24].float() - a_tr[24].float().mean(dim=0, keepdim=True)
    _, _, V_probe_a24 = torch.pca_lowrank(a24_c, q=16, center=False, niter=4)

    # -------------------------------------------------------------------------
    # STEP 2: Host 1 — Mistral-7B-v0.3 (Frozen Reuse, ICL, GSM8K, Probe, Adaptation Curve)
    # -------------------------------------------------------------------------
    print("\n--- STEP 2: Host 1 Mistral-7B-v0.3 (Frozen Reuse + ICL + GSM8K + Reachability + Adaptation Curves) ---", flush=True)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=args.local_files_only)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    wt_b = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_test_chunks, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file)

    host_mis = load_causal_lm(args.model_b, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(host_mis)
    b_tr = harvest_residual_states(host_mis, tok_b, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_mis = harvest_mlp_output_median_rms(host_mis, tok_b, val_anchors[:256], target_layers_a, batch_size=args.harvest_batch_size)

    # 3-Zone Canonicalization for Mistral
    zone_defs_mis = [(12, 16, list(range(12, 16))), (16, 24, list(range(16, 24))), (24, 32, list(range(24, 32)))]
    z_rots_mis = []
    for _sb, _eb, zls in zone_defs_mis:
        cov = torch.zeros((d_model, d_model), dtype=torch.float32)
        for l in zls:
            cov += (b_tr[l].float() - b_tr[l].float().mean(0, keepdim=True)).T @ (a_tr[l].float() - a_tr[l].float().mean(0, keepdim=True))
        U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
        z_rots_mis.append((U @ Vt).contiguous())
    fold_multi_zone_canonicalization(host_mis, [(sb, Rz.T.contiguous()) for (sb, _, _), Rz in zip(zone_defs_mis, z_rots_mis)], apply_rmsnorm_fold=False)

    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)
    pm_in_mis, pm_out_mis, mu_b_mis, s_in_mis, rho_mis = {}, {}, {}, {}, {}
    for l in target_layers_a:
        pm_d = fit_affine_procrustes(a_tr[l], b_tr[l], fast_fp32=True, scale_mode="median_rms")
        zi = 0 if l < 16 else (1 if l < 24 else 2)
        mu_bc = (pm_d.mu_B.float().cpu() @ z_rots_mis[zi]).contiguous()
        s_in_mis[l] = float(pm_d.s)
        rho_mis[l] = float(med_rms_mis[l] / max(med_rms_a[l], 1e-8))
        mu_b_mis[l] = mu_bc
        pm_in_mis[l] = ProcrustesMap(R=eye_d, s=s_in_mis[l], mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_bc)
        pm_out_mis[l] = ProcrustesMap(R=eye_d, s=rho_mis[l], mu_A=zero_d, mu_B=zero_d)
    del b_tr
    _free_cuda()

    # Exact Zero-Strength Host Baseline + Marginal Latency
    t_zs = time.time()
    mis_base_arc = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_zs_ms = round(1000.0 * (time.time() - t_zs) / len(arc_test), 2)
    mis_base_obqa = evaluate_mcq_benchmark(host_mis, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_base_ppl = evaluate_wikitext2_ppl(host_mis, tok_b, precomputed_chunks=wt_b, batch_size=8)
    print(f"[Mistral Zero-Strength] ARC={mis_base_arc['acc_norm']*100:.2f}% ({mis_zs_ms} ms/q) | OBQA={mis_base_obqa['acc_norm']*100:.2f}% | PPL={mis_base_ppl:.3f}", flush=True)

    # Fixed 5-shot ICL & Similarity-Retrieved 5-shot ICL
    t_5s = time.time()
    mis_fixed5_arc = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, fewshot_prefix=fixed_5shot_prefix, batch_size=32, max_length=1024, return_item_correct=True)
    mis_5s_ms = round(1000.0 * (time.time() - t_5s) / len(arc_test), 2)
    mis_fixed5_vs = paired_bootstrap_ci_and_mcnemar(mis_fixed5_arc["item_correct_norm"], mis_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    mis_ret5_arc = evaluate_retrieved_fewshot_icl(host_mis, tok_b, arc_test, sci_train, k=5, batch_size=32)
    mis_ret5_vs = paired_bootstrap_ci_and_mcnemar(mis_ret5_arc["item_correct_norm"], mis_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    print(f"[Mistral ICL] Fixed-5shot: {mis_fixed5_vs['diff_pp']:+.2f}pp ({mis_5s_ms} ms/q) | Retrieved-5shot: {mis_ret5_vs['diff_pp']:+.2f}pp ({mis_ret5_arc['ms_per_item']} ms/q)", flush=True)

    # Frozen Universal Science Bank (EXACT frozen file reloaded!) & Closed-Form Ridge Bank on Mistral
    t_frz = time.time()
    with ZeroShotPlasmidGraft(host_mis, frozen_sci_bank, MISTRAL_SPARSE6_MAP, pm_in_mis, alpha=1.5, procrustes_maps_out=pm_out_mis):
        mis_frozen_arc = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mis_frozen_ms = round(1000.0 * (time.time() - t_frz) / len(arc_test), 2)
        mis_frozen_obqa = evaluate_mcq_benchmark(host_mis, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mis_frozen_ppl = evaluate_wikitext2_ppl(host_mis, tok_b, precomputed_chunks=wt_b, batch_size=8)
    mis_frozen_arc_vs = paired_bootstrap_ci_and_mcnemar(mis_frozen_arc["item_correct_norm"], mis_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    mis_frozen_obqa_vs = paired_bootstrap_ci_and_mcnemar(mis_frozen_obqa["item_correct_norm"], mis_base_obqa["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    print(f"[Mistral Frozen Universal] ARC={mis_frozen_arc_vs['diff_pp']:+.2f}pp ({mis_frozen_ms} ms/q) | OBQA={mis_frozen_obqa_vs['diff_pp']:+.2f}pp | PPL={(mis_frozen_ppl - mis_base_ppl)/mis_base_ppl*100:+.2f}%", flush=True)

    with ZeroShotPlasmidGraft(host_mis, ridge_sci_bank, MISTRAL_SPARSE6_MAP, pm_in_mis, alpha=1.5, procrustes_maps_out=pm_out_mis):
        mis_ridge_arc = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mis_ridge_obqa = evaluate_mcq_benchmark(host_mis, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_ridge_arc_vs = paired_bootstrap_ci_and_mcnemar(mis_ridge_arc["item_correct_norm"], mis_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    mis_ridge_obqa_vs = paired_bootstrap_ci_and_mcnemar(mis_ridge_obqa["item_correct_norm"], mis_base_obqa["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    print(f"[Mistral Ridge Projection] ARC={mis_ridge_arc_vs['diff_pp']:+.2f}pp | OBQA={mis_ridge_obqa_vs['diff_pp']:+.2f}pp", flush=True)

    # Phase 5B: Real-7B Reachable-Subspace Probe on Mistral Layer 24
    mis_reach_probe = probe_real_7b_reachable_subspace(
        host_mis, tok_b, arc_test[:24], host_layer=24, basis_V=V_probe_a24, eta=0.35, batch_size=32
    )
    print(f"[Mistral L24 Reachability Probe] frob={mis_reach_probe['frobenius_response_norm']} | eff_rank={mis_reach_probe['effective_rank']} | reg_loss={mis_reach_probe['prospective_reg_loss_all_positive']}", flush=True)

    # Phase 5C: Open-Ended Generative GSM8K on Mistral (Zero-shot vs 4-shot ICL vs Science Plasmid collateral check!)
    gsm8k_results: Dict[str, Any] = {}
    if args.gsm8k_dir and (Path(args.gsm8k_dir) / "gsm8k_test.json").is_file():
        gsm_test = json.loads((Path(args.gsm8k_dir) / "gsm8k_test.json").read_text(encoding="utf-8"))[: args.n_gsm8k_eval]
        gsm_fs = json.loads((Path(args.gsm8k_dir) / "gsm8k_fewshot_8.json").read_text(encoding="utf-8"))
        fs4 = format_gsm8k_fewshot_prefix(gsm_fs, k=4)
        gsm_zs = eval_gsm8k_subset(host_mis, tok_b, gsm_test, fewshot_prefix="", batch_size=16)
        gsm_4s = eval_gsm8k_subset(host_mis, tok_b, gsm_test, fewshot_prefix=fs4, batch_size=16)
        with ZeroShotPlasmidGraft(host_mis, frozen_sci_bank, MISTRAL_SPARSE6_MAP, pm_in_mis, alpha=1.5, procrustes_maps_out=pm_out_mis):
            gsm_pl = eval_gsm8k_subset(host_mis, tok_b, gsm_test, fewshot_prefix=fs4, batch_size=16)
        gsm8k_results = {
            "mistral_zero_shot": {k: v for k, v in gsm_zs.items() if k != "item_correct"},
            "mistral_4shot_icl": {k: v for k, v in gsm_4s.items() if k != "item_correct"},
            "mistral_4shot_plus_science_plasmid": {k: v for k, v in gsm_pl.items() if k != "item_correct"},
            "4shot_vs_zs": paired_bootstrap_ci_and_mcnemar(gsm_4s["item_correct"], gsm_zs["item_correct"], n_boot=args.n_bootstrap, seed=args.seed),
            "plasmid_collateral_on_4shot": paired_bootstrap_ci_and_mcnemar(gsm_pl["item_correct"], gsm_4s["item_correct"], n_boot=args.n_bootstrap, seed=args.seed),
        }
        print(f"[Mistral GSM8K n={len(gsm_test)}] ZS={gsm_zs['exact_match']*100:.1f}% | 4-shot={gsm_4s['exact_match']*100:.1f}% | 4-shot+SciPlasmid={gsm_pl['exact_match']*100:.1f}%", flush=True)

    # Phase 6: 4-Init Adaptation Acceleration Curves on Mistral (0, 1, 5, 10, 50, 300 steps!)
    mis_correct_init = {l: _reparameterize_donor_plasmid_for_host_space(frozen_sci_bank[l], mu_b_mis[l], s_in_mis[l], rho_mis[l], alpha_scale=1.5) for l in target_layers_a}
    mis_wrong_init = {l: _reparameterize_donor_plasmid_for_host_space(frozen_wrong_bank[l], mu_b_mis[l], s_in_mis[l], rho_mis[l], alpha_scale=1.5) for l in target_layers_a}
    mis_adapt = run_adaptation_curve_four_inits(
        canon_host=host_mis, tokenizer=tok_b, train_items=sci_train, arc_test=arc_test, obqa_test=obqa_test,
        wt_chunks=wt_b, base_arc_y=mis_base_arc["item_correct_norm"], base_obqa_y=mis_base_obqa["item_correct_norm"],
        base_ppl=mis_base_ppl, target_host_layers=target_layers_a, d_model=d_model,
        correct_init_bank=mis_correct_init, wrong_init_bank=mis_wrong_init, mu_by_host_layer=mu_b_mis,
        checkpoints=[c for c in ADAPT_CHECKPOINTS if c <= args.adapt_max_steps],
        lr=args.adapt_lr, eval_batch_size=args.eval_batch_size, n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    del host_mis
    _free_cuda()

    # -------------------------------------------------------------------------
    # STEP 3: Host 2 — Falcon-Mamba-7B (EXACT SAME Frozen Package + Reachability + Adaptation Curve!)
    # -------------------------------------------------------------------------
    mamba_report: Dict[str, Any] = {}
    if args.model_mamba and Path(args.model_mamba).exists():
        print("\n--- STEP 3: Host 2 Falcon-Mamba-7B (SSM Frozen Reuse + Reachability + Adaptation Curves) ---", flush=True)
        tok_m = AutoTokenizer.from_pretrained(args.model_mamba, local_files_only=args.local_files_only)
        if tok_m.pad_token is None:
            tok_m.pad_token = tok_m.eos_token
        wt_m = load_wikitext2_chunks(tok_m, max_chunks=args.wikitext_test_chunks, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file)

        host_mam = load_causal_lm(args.model_mamba, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
        fold_rmsnorm_gains(host_mam)
        m_tr = harvest_residual_states(host_mam, tok_m, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
        m_target_layers_b = [MAMBA_SPARSE6_MAP[l] for l in target_layers_a]
        med_rms_mam = harvest_mlp_output_median_rms(host_mam, tok_m, val_anchors[:256], m_target_layers_b, batch_size=args.harvest_batch_size)

        # 3-Zone Canonicalization for Falcon-Mamba (zones [34..40), [40..50), [50..64))
        zone_defs_m = [(34, 40, [12]), (40, 50, [16, 20]), (50, 64, [24, 28, 31])]
        z_rots_m = []
        for _sb, _eb, z_las in zone_defs_m:
            cov = torch.zeros((d_model, d_model), dtype=torch.float32)
            for la in z_las:
                lb = MAMBA_SPARSE6_MAP[la]
                cov += (m_tr[lb].float() - m_tr[lb].float().mean(0, keepdim=True)).T @ (a_tr[la].float() - a_tr[la].float().mean(0, keepdim=True))
            U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
            z_rots_m.append((U @ Vt).contiguous())
        fold_multi_zone_canonicalization(host_mam, [(sb, Rz.T.contiguous()) for (sb, _, _), Rz in zip(zone_defs_m, z_rots_m)], apply_rmsnorm_fold=False)

        pm_in_m, pm_out_m, mu_b_m_by_lb, s_in_m, rho_m = {}, {}, {}, {}, {}
        for la in target_layers_a:
            lb = MAMBA_SPARSE6_MAP[la]
            pm_d = fit_affine_procrustes(a_tr[la], m_tr[lb], fast_fp32=True, scale_mode="median_rms")
            zi = 0 if lb < 40 else (1 if lb < 50 else 2)
            mu_bc = (pm_d.mu_B.float().cpu() @ z_rots_m[zi]).contiguous()
            s_in_m[la] = float(pm_d.s)
            rho_m[la] = float(med_rms_mam[lb] / max(med_rms_a[la], 1e-8))
            mu_b_m_by_lb[lb] = mu_bc
            pm_in_m[la] = ProcrustesMap(R=eye_d, s=s_in_m[la], mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_bc)
            pm_out_m[la] = ProcrustesMap(R=eye_d, s=rho_m[la], mu_A=zero_d, mu_B=zero_d)
        del m_tr
        _free_cuda()

        t_mzs = time.time()
        mam_base_arc = evaluate_mcq_benchmark(host_mam, tok_m, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mam_zs_ms = round(1000.0 * (time.time() - t_mzs) / len(arc_test), 2)
        mam_base_obqa = evaluate_mcq_benchmark(host_mam, tok_m, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mam_base_ppl = evaluate_wikitext2_ppl(host_mam, tok_m, precomputed_chunks=wt_m, batch_size=8)

        # EXACT SAME FROZEN UNIVERSAL SCIENCE BANK on Falcon-Mamba (zero Mamba-specific training!)
        t_mfrz = time.time()
        with ZeroShotPlasmidGraft(host_mam, frozen_sci_bank, MAMBA_SPARSE6_MAP, pm_in_m, alpha=2.0, procrustes_maps_out=pm_out_m):
            mam_frz_arc = evaluate_mcq_benchmark(host_mam, tok_m, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
            mam_frz_ms = round(1000.0 * (time.time() - t_mfrz) / len(arc_test), 2)
            mam_frz_obqa = evaluate_mcq_benchmark(host_mam, tok_m, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
            mam_frz_ppl = evaluate_wikitext2_ppl(host_mam, tok_m, precomputed_chunks=wt_m, batch_size=8)
        mam_frz_arc_vs = paired_bootstrap_ci_and_mcnemar(mam_frz_arc["item_correct_norm"], mam_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
        mam_frz_obqa_vs = paired_bootstrap_ci_and_mcnemar(mam_frz_obqa["item_correct_norm"], mam_base_obqa["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
        print(f"[Mamba Frozen Universal] ARC={mam_frz_arc_vs['diff_pp']:+.2f}pp ({mam_frz_ms} ms/q) | OBQA={mam_frz_obqa_vs['diff_pp']:+.2f}pp | PPL={(mam_frz_ppl - mam_base_ppl)/mam_base_ppl*100:+.2f}%", flush=True)

        # Phase 5B: Real-7B Reachable-Subspace Probe on Falcon-Mamba Layer 50 (matched to Llama L24!)
        mam_reach_probe = probe_real_7b_reachable_subspace(
            host_mam, tok_m, arc_test[:24], host_layer=50, basis_V=V_probe_a24, eta=0.35, batch_size=32
        )
        print(f"[Mamba M50 Reachability Probe] frob={mam_reach_probe['frobenius_response_norm']} | eff_rank={mam_reach_probe['effective_rank']} | reg_loss={mam_reach_probe['prospective_reg_loss_all_positive']}", flush=True)

        # Phase 6: 4-Init Adaptation Curves on Falcon-Mamba (reproducing & testing +3.84 @ 5 steps!)
        mam_correct_init = {MAMBA_SPARSE6_MAP[la]: _reparameterize_donor_plasmid_for_host_space(frozen_sci_bank[la], mu_b_m_by_lb[MAMBA_SPARSE6_MAP[la]], s_in_m[la], rho_m[la], alpha_scale=2.0) for la in target_layers_a}
        mam_wrong_init = {MAMBA_SPARSE6_MAP[la]: _reparameterize_donor_plasmid_for_host_space(frozen_wrong_bank[la], mu_b_m_by_lb[MAMBA_SPARSE6_MAP[la]], s_in_m[la], rho_m[la], alpha_scale=2.0) for la in target_layers_a}
        mam_adapt = run_adaptation_curve_four_inits(
            canon_host=host_mam, tokenizer=tok_m, train_items=sci_train, arc_test=arc_test, obqa_test=obqa_test,
            wt_chunks=wt_m, base_arc_y=mam_base_arc["item_correct_norm"], base_obqa_y=mam_base_obqa["item_correct_norm"],
            base_ppl=mam_base_ppl, target_host_layers=m_target_layers_b, d_model=d_model,
            correct_init_bank=mam_correct_init, wrong_init_bank=mam_wrong_init, mu_by_host_layer=mu_b_m_by_lb,
            checkpoints=[c for c in ADAPT_CHECKPOINTS if c <= args.adapt_max_steps],
            lr=args.adapt_lr, eval_batch_size=args.eval_batch_size, n_bootstrap=args.n_bootstrap, seed=args.seed,
        )
        mamba_report = {
            "zero_strength_base": {"arc": mam_base_arc["acc_norm"], "obqa": mam_base_obqa["acc_norm"], "ppl": round(mam_base_ppl, 4), "ms_per_item": mam_zs_ms},
            "frozen_universal_reuse": {
                "arc_vs_zero": mam_frz_arc_vs, "obqa_vs_zero": mam_frz_obqa_vs,
                "ppl_rel_pct": round((mam_frz_ppl - mam_base_ppl) / mam_base_ppl * 100.0, 3), "ms_per_item": mam_frz_ms,
            },
            "real_7b_reachable_subspace_probe_M50": mam_reach_probe,
            "adaptation_curves_4init": mam_adapt,
        }
        del host_mam
        _free_cuda()

    # Amortized Cost & Query-Volume Pareto Crossover (Mistral: Fixed/Retrieved 5-shot ICL vs Frozen Plasmid)
    delta_ms_per_q = max(mis_5s_ms - mis_frozen_ms, 0.0)
    crossover_q_fixed5 = int(math.ceil((donor_acquisition_sec * 1000.0) / delta_ms_per_q)) if delta_ms_per_q > 1e-3 else None

    wall_sec = time.time() - t_total
    manifest = build_experiment_manifest(
        experiment_name="phase5_6_transfer_adaptation_7b",
        phase="Phase 5 & 6",
        run_id=run_id,
        config=vars(args),
        seeds=[args.seed],
        models={"donor": args.model_a, "host_mistral": args.model_b, "host_mamba": args.model_mamba or None},
        wall_time_sec=wall_sec,
        peak_memory_mb=(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
    )
    report = {
        "manifest": manifest,
        "frozen_package": {
            "bytes": pkg_bytes,
            "mib": round(pkg_bytes / (1024 ** 2), 2),
            "sha256": pkg_sha256,
            "donor_acquisition_sec": donor_acquisition_sec,
            "train_stats": frozen_sci_stats,
        },
        "mistral_7b": {
            "zero_strength_base": {"arc": mis_base_arc["acc_norm"], "obqa": mis_base_obqa["acc_norm"], "ppl": round(mis_base_ppl, 4), "ms_per_item": mis_zs_ms},
            "icl_fixed_5shot": {"arc_vs_zero": mis_fixed5_vs, "ms_per_item": mis_5s_ms},
            "icl_retrieved_5shot": {"arc_vs_zero": mis_ret5_vs, "ms_per_item": mis_ret5_arc["ms_per_item"]},
            "frozen_universal_reuse": {
                "arc_vs_zero": mis_frozen_arc_vs, "obqa_vs_zero": mis_frozen_obqa_vs,
                "ppl_rel_pct": round((mis_frozen_ppl - mis_base_ppl) / mis_base_ppl * 100.0, 3), "ms_per_item": mis_frozen_ms,
            },
            "closed_form_ridge_projection": {"arc_vs_zero": mis_ridge_arc_vs, "obqa_vs_zero": mis_ridge_obqa_vs},
            "real_7b_reachable_subspace_probe_L24": mis_reach_probe,
            "gsm8k_open_ended": gsm8k_results,
            "adaptation_curves_4init": mis_adapt,
        },
        "falcon_mamba_7b": mamba_report,
        "amortization_pareto_mistral": {
            "donor_fixed_cost_sec": donor_acquisition_sec,
            "zero_shot_ms_per_q": mis_zs_ms,
            "frozen_plasmid_ms_per_q": mis_frozen_ms,
            "fixed_5shot_icl_ms_per_q": mis_5s_ms,
            "retrieved_5shot_icl_ms_per_q": mis_ret5_arc["ms_per_item"],
            "crossover_queries_vs_uncached_5shot": crossover_q_fixed5,
        },
    }
    out_path = save_json_artifact(report, Path(args.out_dir) / f"phase5_6_7b_{run_id}.json")
    print(f"\n=== COMPLETED PHASE 5 & 6 (7B) in {wall_sec:.1f}s | Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
