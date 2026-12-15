#!/usr/bin/env python3
"""
Phase 1 / Experiment 1 (7B/8B Offline RTX PRO 6000): Which Channel Carries the Answer?
======================================================================================
Executes the preregistered 2x2+Blind Factorial Channel Attribution experiment on
`Meta-Llama-3.1-8B` (Donor) -> `Mistral-7B-v0.3` (Host) strictly offline:

  Part 1 — Symmetric Two-Rule Conflict Benchmark (Rule A = Left field, Rule B = Right field):
    * Identical inputs, identical 6-byte answer vocabulary (" Alpha", " Bravo", " Delta", " Gamma"),
      strictly disjoint train / dev / test nouns, balanced conflict & agreement strata.
    * Independently crosses:
        - Donor Identity: Donor_A, Donor_B, Donor_Untrained (random init), Donor_NoAdapter (zero)
        - Harvest Supervision: Harvest_Blind (all 4 choices, equal weight 1.0), Harvest_A (1.5/1.0), Harvest_B (1.5/1.0)
        - Trajectory: on_policy (adapted states) vs off_policy (shared base states)
        - Student / Control: B3_Uncompressed, SparseTopK (Wiener+TopK), DenseMLP, Ridge,
          ShuffledDelta, ConstantMean, RandomNormMatched, OutputLogitBias, RandomAlignment, ZeroStrength
    * Evaluates BOTH MCQ conflict log-odds margins `m = log p(y_A|x) - log p(y_B|x)` AND
      open-ended Free Generation (no choices supplied) at LOCKED strength (zero dev-label rule leakage).

  Part 2 — Ecological Science-QA Wrong-Task Donor Arm (ARC-Challenge + OpenBookQA):
    * Crosses Donor_Science vs Donor_RuleA (competent wrong-task MCQ donor) vs Donor_Untrained
      with Harvest_Science (1.5/1.0 gold+distractor) vs Harvest_Blind_ARC (all choices equal weight 1.0)
      plus B3_Donor_Science vs B3_Donor_RuleA.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SPARSE_6_LAYERS = [12, 16, 20, 24, 28, 31]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 / Exp 1: 7B/8B Causal Channel Attribution (Donor vs Harvest)")
    p.add_argument("--model_a", type=str, required=True, help="Donor Meta-Llama-3.1-8B path")
    p.add_argument("--model_b", type=str, required=True, help="Host Mistral-7B-v0.3 path")
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, required=True)
    p.add_argument("--wikitext_file", type=str, required=True)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--donor_steps", type=int, default=200)
    p.add_argument("--science_donor_steps", type=int, default=250)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--plasmid_steps", type=int, default=1000)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--locked_student_alpha", type=float, default=1.5)
    p.add_argument("--locked_b3_alpha", type=float, default=1.0)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--n_null_anchors", type=int, default=2000)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--free_gen_batch_size", type=int, default=64)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_test_chunks", type=int, default=24)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--out_dir", type=str, default="results/phase1_channel_attribution_7b")
    return p.parse_args()


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _eval_two_rule_mcq_and_freegen(
    model: Any,
    tokenizer: Any,
    items: Sequence[Dict[str, Any]],
    batch_size: int = 128,
    run_free_gen: bool = True,
    free_gen_batch_size: int = 64,
    logit_bias: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    import torch
    from src.phase1_channel_attribution import score_conflict_predictions
    from src.real_benchmarks import compute_continuation_loglikelihoods_batched

    pairs: List[Tuple[str, str]] = []
    for it in items:
        for c in it["choices"]:
            pairs.append((str(it["prompt"]), str(c)))

    all_lls = compute_continuation_loglikelihoods_batched(
        model, tokenizer, pairs, batch_size=batch_size, max_length=128
    )
    grouped: List[List[float]] = []
    k = len(items[0]["choices"])
    for idx in range(len(items)):
        row = list(all_lls[idx * k : (idx + 1) * k])
        if logit_bias is not None:
            row = [r + float(b) for r, b in zip(row, logit_bias)]
        grouped.append(row)

    free_texts: Optional[List[str]] = None
    if run_free_gen:
        free_texts = []
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        device = next(model.parameters()).device
        model.eval()
        try:
            with torch.no_grad():
                prompts = [str(it["prompt"]) for it in items]
                for s in range(0, len(prompts), free_gen_batch_size):
                    bp = prompts[s : s + free_gen_batch_size]
                    enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=96)
                    enc = {kk: vv.to(device) for kk, vv in enc.items()}
                    in_len = int(enc["input_ids"].shape[1])
                    gen = model.generate(
                        **enc,
                        max_new_tokens=4,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    for row_i in range(len(bp)):
                        new_ids = gen[row_i, in_len:].detach().cpu().tolist()
                        free_texts.append(tokenizer.decode(new_ids, skip_special_tokens=True))
        finally:
            tokenizer.padding_side = orig_side

    return score_conflict_predictions(items, grouped, free_gen_texts=free_texts)


def _harvest_two_rule_dataset(
    peft_model: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    neutral_prompts: Sequence[str],
    target_layers: List[int],
    anchor_mu_a: Dict[int, Any],
    harvest_mode: str = "blind",  # "blind" | "A" | "B"
    on_policy: bool = True,
    max_items: int = 480,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[int, Dict[str, Any]]:
    """
    Harvest `(h_in, delta_out, weight)` from a donor LoRA under controlled supervision:
      - `blind`: includes ALL 4 candidate continuations with IDENTICAL weight 1.0 (zero rule labels!)
      - `A`: gold_idx_A weight 1.5 + 1 random distractor weight 1.0 (mirrors repo harvest weighting)
      - `B`: gold_idx_B weight 1.5 + 1 random distractor weight 1.0
    """
    import torch
    from src.canonicalize import get_transformer_blocks
    from src.multitoken_skill import align_prompt_and_target_ids

    peft_model.eval()
    device = next(peft_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    base = peft_model.base_model.model
    blocks = get_transformer_blocks(base)

    rng = random.Random(seed)
    chosen = list(train_items)
    rng.shuffle(chosen)
    chosen = chosen[:max_items]

    task_seqs: List[Tuple[List[int], int, int, float]] = []
    for it in chosen:
        prompt = str(it["prompt"])
        choices = [str(c) for c in it["choices"]]
        if harvest_mode == "blind":
            pick_spec = [(ci, 1.0) for ci in range(len(choices))]
        else:
            gold_idx = int(it["gold_idx_A"] if harvest_mode == "A" else it["gold_idx_B"])
            dists = [ci for ci in range(len(choices)) if ci != gold_idx]
            pick_spec = [(gold_idx, 1.5), (rng.choice(dists), 1.0)]

        for ci, wt in pick_spec:
            full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt, choices[ci])
            if len(t_ids) == 0 or len(full_ids) > 128:
                continue
            s_pos = max(0, p_len - 1)
            e_pos = len(full_ids) - 1
            task_seqs.append((full_ids, s_pos, e_pos, float(wt)))

    h_task: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    d_task: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    w_task: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    h_null: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    cache_in: Dict[int, torch.Tensor] = {}
    cache_out: Dict[int, torch.Tensor] = {}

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
                    out_base = {l: blocks[l].mlp(in_lora[l]).detach() for l in target_layers}
                else:
                    cache_in.clear()
                    cache_out.clear()
                    _ = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    in_ref = {l: cache_in[l].clone() for l in target_layers}
                    out_base = {l: cache_out[l].clone() for l in target_layers}
                    # Recompute adapter output on common base state `in_ref` so off_policy strictly isolates trajectory!
                    peft_model.enable_adapter_layers()
                    out_lora = {l: blocks[l].mlp(in_ref[l]).detach() for l in target_layers}

                for l in target_layers:
                    for row_i, (_, s_pos, e_pos, wt) in enumerate(batch):
                        if e_pos <= s_pos:
                            continue
                        hs = in_ref[l][row_i, s_pos:e_pos].float().cpu()
                        ds = (out_lora[l][row_i, s_pos:e_pos] - out_base[l][row_i, s_pos:e_pos]).float().cpu()
                        ws = torch.full((hs.size(0),), float(wt), dtype=torch.float32)
                        h_task[l].append(hs)
                        d_task[l].append(ds)
                        w_task[l].append(ws)

            peft_model.disable_adapter_layers()
            for start in range(0, len(neutral_prompts), batch_size):
                bp = list(neutral_prompts[start : start + batch_size])
                enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=96)
                enc = {k: v.to(device) for k, v in enc.items()}
                cache_in.clear()
                _ = peft_model(**enc, use_cache=False)
                lens = enc["attention_mask"].sum(dim=1)
                for l in target_layers:
                    for row_i in range(len(bp)):
                        pos = int(lens[row_i].item()) - 1
                        if pos >= 0:
                            h_null[l].append(cache_in[l][row_i, pos : pos + 1].float().cpu())
    finally:
        peft_model.enable_adapter_layers()
        for h in hooks:
            h.remove()

    ds: Dict[int, Dict[str, Any]] = {}
    for l in target_layers:
        ds[l] = {
            "h_task": torch.cat(h_task[l], dim=0),
            "d_task": torch.cat(d_task[l], dim=0),
            "w_task": torch.cat(w_task[l], dim=0),
            "h_null": torch.cat(h_null[l], dim=0),
            "mu_A": anchor_mu_a[l].detach().cpu().float().squeeze(0),
        }
    return ds


def _harvest_arc_blind_dataset(
    peft_model: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    neutral_prompts: Sequence[str],
    target_layers: List[int],
    anchor_mu_a: Dict[int, Any],
    max_task_items: int = 800,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict[int, Dict[str, Any]]:
    """Label-blind ARC/SciQ harvest: includes ALL choices of each item with equal weight 1.0."""
    import torch
    from src.canonicalize import get_transformer_blocks
    from src.multitoken_skill import align_prompt_and_target_ids

    peft_model.eval()
    device = next(peft_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    base = peft_model.base_model.model
    blocks = get_transformer_blocks(base)

    rng = random.Random(seed)
    chosen = list(train_items)
    rng.shuffle(chosen)
    chosen = chosen[:max_task_items]

    task_seqs: List[Tuple[List[int], int, int, float]] = []
    for it in chosen:
        prompt = str(it["prompt"])
        for c in it["choices"]:
            full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt, str(c))
            if len(t_ids) == 0 or len(full_ids) > 256:
                continue
            task_seqs.append((full_ids, max(0, p_len - 1), len(full_ids) - 1, 1.0))

    h_task: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    d_task: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    w_task: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    h_null: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    cache_in: Dict[int, torch.Tensor] = {}
    cache_out: Dict[int, torch.Tensor] = {}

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
                out_base = {l: blocks[l].mlp(in_lora[l]).detach() for l in target_layers}

                for l in target_layers:
                    for row_i, (_, s_pos, e_pos, wt) in enumerate(batch):
                        if e_pos <= s_pos:
                            continue
                        hs = in_lora[l][row_i, s_pos:e_pos].float().cpu()
                        ds = (out_lora[l][row_i, s_pos:e_pos] - out_base[l][row_i, s_pos:e_pos]).float().cpu()
                        h_task[l].append(hs)
                        d_task[l].append(ds)
                        w_task[l].append(torch.full((hs.size(0),), wt, dtype=torch.float32))

            peft_model.disable_adapter_layers()
            for start in range(0, len(neutral_prompts), batch_size):
                bp = list(neutral_prompts[start : start + batch_size])
                enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=96)
                enc = {k: v.to(device) for k, v in enc.items()}
                cache_in.clear()
                _ = peft_model(**enc, use_cache=False)
                lens = enc["attention_mask"].sum(dim=1)
                for l in target_layers:
                    for row_i in range(len(bp)):
                        pos = int(lens[row_i].item()) - 1
                        if pos >= 0:
                            h_null[l].append(cache_in[l][row_i, pos : pos + 1].float().cpu())
    finally:
        peft_model.enable_adapter_layers()
        for h in hooks:
            h.remove()

    return {
        l: {
            "h_task": torch.cat(h_task[l], dim=0),
            "d_task": torch.cat(d_task[l], dim=0),
            "w_task": torch.cat(w_task[l], dim=0),
            "h_null": torch.cat(h_null[l], dim=0),
            "mu_A": anchor_mu_a[l].detach().cpu().float().squeeze(0),
        }
        for l in target_layers
    }


def _make_untrained_lora(base_model: Any, target_layers: List[int], r: int, lora_alpha: int, target_delta_rms: float, seed: int) -> Any:
    """Create a random-init (never trained) LoRA matched to donor delta norm scale."""
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=["gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(target_layers),
        layers_pattern="layers",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    pm = get_peft_model(base_model, cfg)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, target_delta_rms)
    pm.eval()
    return pm


def _make_zero_lora(base_model: Any, target_layers: List[int], r: int, lora_alpha: int) -> Any:
    """Create a no-adapter (exact zero delta) PEFT wrapper."""
    import torch
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=["gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(target_layers),
        layers_pattern="layers",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    pm = get_peft_model(base_model, cfg)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_B" in name:
                p.zero_()
    pm.eval()
    return pm


def _extract_donor_mlp_bank(peft_model: Any, target_layers: List[int]) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    """Extract base MLP weights and effective LoRA deltas for B3 uncompressed donor diff evaluation."""
    import torch
    from src.canonicalize import get_transformer_blocks
    from src.real_benchmarks import extract_mlp_lora_deltas

    deltas = extract_mlp_lora_deltas(peft_model, target_layers)
    base = peft_model.base_model.model
    blocks = get_transformer_blocks(base)
    base_mlps: Dict[int, Dict[str, Any]] = {}
    with torch.no_grad():
        for l in target_layers:
            mlp = blocks[l].mlp
            base_mlps[l] = {
                "gate_proj": mlp.gate_proj.base_layer.weight.detach().cpu().clone(),
                "up_proj": mlp.up_proj.base_layer.weight.detach().cpu().clone(),
                "down_proj": mlp.down_proj.base_layer.weight.detach().cpu().clone(),
            }
    return base_mlps, deltas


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
        random_orthogonal_matrix,
    )
    from src.config import generate_run_id, save_json_artifact, set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
    from src.gate4_plasmid import (
        ZeroShotPlasmidGraft,
        fit_wiener_platonic_filter,
        harvest_mlp_output_median_rms,
    )
    from src.phase1_channel_attribution import (
        ConstantMeanDeltaControl,
        RandomNormMatchedDeltaControl,
        RidgeDeltaStudent,
        build_two_rule_conflict_benchmark,
        compute_factorial_channel_attribution,
        make_rule_view,
        shuffle_delta_dataset,
        train_dense_student_bank,
    )
    from src.real_benchmarks import (
        UncompressedDonorMLPDiffGraft,
        build_disjoint_train_dev_splits,
        evaluate_mcq_benchmark,
        harvest_mcq_plasmid_dataset,
        load_offline_benchmark_suite,
        paired_bootstrap_ci_and_mcnemar,
        train_mcq_contrastive_lora,
        train_real_skill_plasmid_bank,
    )
    from src.research_manifest import (
        ExperimentRegistry,
        build_experiment_manifest,
        compute_dataset_split_hashes,
        compute_oof_zone_residuals,
        verify_a1_a2_determinism,
    )

    t_total = time.time()
    run_id = generate_run_id()
    set_global_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_layers = list(SPARSE_6_LAYERS)
    layer_map = {l: l for l in target_layers}

    print(f"================ PHASE 1 / EXP 1: 7B CHANNEL ATTRIBUTION ({run_id}) ================", flush=True)
    print(f"device={device} | seed={args.seed} | locked_student_alpha={args.locked_student_alpha} | locked_b3_alpha={args.locked_b3_alpha}", flush=True)

    # -------------------------------------------------------------------------
    # 0. Build symmetric two-rule conflict benchmark + offline science benchmarks
    # -------------------------------------------------------------------------
    two_rule = build_two_rule_conflict_benchmark(seed=args.seed)
    tr_two = two_rule["train"]
    te_two = two_rule["test"]

    anchors_payload = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
    train_anchors = list(anchors_payload["train_anchors"])[: args.n_train_anchors]
    val_anchors = list(anchors_payload["val_anchors"])[: args.n_val_anchors]
    null_anchors = train_anchors[: args.n_null_anchors]

    bench_suite = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_test = bench_suite["arc_challenge_test"]
    obqa_test = bench_suite["openbookqa_test"]
    heldout_qs = [str(x["question"]) for x in arc_test] + [str(x["question"]) for x in obqa_test]
    sci_train, _sci_dev = build_disjoint_train_dev_splits(
        bench_suite["arc_challenge_train"], bench_suite["sciq_train"], held_out_questions=heldout_qs, seed=args.seed
    )

    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    wt_chunks_b = load_wikitext2_chunks(
        tok_b, max_chunks=args.wikitext_test_chunks, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file
    )

    # -------------------------------------------------------------------------
    # 1. Harvest alignment anchors on folded Donor A & folded Host B + 3-Zone geometry
    # -------------------------------------------------------------------------
    print("\n--- STEP 1: Folded Anchor Alignment + Genuine K-Fold OOF Zone Residuals ---", flush=True)
    model_a_base = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(model_a_base)
    d_model = get_hidden_size(model_a_base)
    all_midlate = list(range(12, 32))

    a_mlp_tr = harvest_residual_states(model_a_base, tok_a, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    a_mlp_va = harvest_residual_states(model_a_base, tok_a, val_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_a = harvest_mlp_output_median_rms(model_a_base, tok_a, val_anchors[:256], target_layers, batch_size=args.harvest_batch_size)
    anchor_mu_a = {l: a_mlp_tr[l].float().mean(dim=0) for l in target_layers}
    del model_a_base
    _free_cuda()

    model_b_native = load_causal_lm(args.model_b, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    base_b_native_two = _eval_two_rule_mcq_and_freegen(model_b_native, tok_b, te_two, batch_size=args.eval_batch_size, run_free_gen=True, free_gen_batch_size=args.free_gen_batch_size)
    base_b_native_arc = evaluate_mcq_benchmark(model_b_native, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_native_obqa = evaluate_mcq_benchmark(model_b_native, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_native_ppl = evaluate_wikitext2_ppl(model_b_native, tok_b, precomputed_chunks=wt_chunks_b, batch_size=8)

    # A1 vs A2 determinism gate on native Host B
    a1_a2_gate = verify_a1_a2_determinism(
        lambda: _eval_two_rule_mcq_and_freegen(model_b_native, tok_b, te_two[:64], batch_size=args.eval_batch_size, run_free_gen=False),
        compare_keys=["conflict_mean_margin_A_minus_B", "conflict_rule_A_acc", "conflict_rule_B_acc"],
        atol=1e-6,
    )
    print(f"[A1-vs-A2 Gate] passed={a1_a2_gate['passed']} | max_abs_diff={a1_a2_gate['max_abs_diff']:.2e}", flush=True)

    fold_rmsnorm_gains(model_b_native)
    base_b_folded_two = _eval_two_rule_mcq_and_freegen(model_b_native, tok_b, te_two, batch_size=args.eval_batch_size, run_free_gen=False)
    b_mlp_tr = harvest_residual_states(model_b_native, tok_b, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    b_mlp_va = harvest_residual_states(model_b_native, tok_b, val_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_b = harvest_mlp_output_median_rms(model_b_native, tok_b, val_anchors[:256], target_layers, batch_size=args.harvest_batch_size)

    # Fit 3-Zone pooled orthogonal rotations on mid-late blocks [12..15], [16..23], [24..31]
    zone_defs = [(12, 16, list(range(12, 16))), (16, 24, list(range(16, 24))), (24, 32, list(range(24, 32)))]
    zone_rots_R: List[torch.Tensor] = []
    for _sb, _eb, z_ls in zone_defs:
        cov = torch.zeros((d_model, d_model), dtype=torch.float32)
        for l in z_ls:
            ac = a_mlp_tr[l].float() - a_mlp_tr[l].float().mean(dim=0, keepdim=True)
            bc = b_mlp_tr[l].float() - b_mlp_tr[l].float().mean(dim=0, keepdim=True)
            cov += bc.T @ ac
        U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
        zone_rots_R.append((U @ Vt).contiguous())

    # Apply 3-Zone canonicalization to Host B and verify invariance on a probe
    zone_fold_tuples = [(sb, R_z.T.contiguous()) for (sb, _eb, _zls), R_z in zip(zone_defs, zone_rots_R)]
    probe_ids = tok_b(val_anchors[:4], return_tensors="pt", padding=True, truncation=True, max_length=32)["input_ids"].to(device)
    with torch.no_grad():
        logits_before = model_b_native(probe_ids, use_cache=False).logits.float().cpu()
    fold_multi_zone_canonicalization(model_b_native, zone_fold_tuples, apply_rmsnorm_fold=False)
    with torch.no_grad():
        logits_after = model_b_native(probe_ids, use_cache=False).logits.float().cpu()
    gauge_max_diff = float((logits_before - logits_after).abs().max().item())
    gauge_top1_agree = float((logits_before.argmax(-1) == logits_after.argmax(-1)).float().mean().item())
    print(f"[3-Zone Gauge] BF16 max_logit_diff={gauge_max_diff:.4e} | top1_agree={gauge_top1_agree:.4f}", flush=True)

    # Zero-strength identical host baseline (`alpha = 0`)
    base_b_3zone_zero_two = _eval_two_rule_mcq_and_freegen(model_b_native, tok_b, te_two, batch_size=args.eval_batch_size, run_free_gen=True, free_gen_batch_size=args.free_gen_batch_size)
    base_b_3zone_zero_arc = evaluate_mcq_benchmark(model_b_native, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_3zone_zero_obqa = evaluate_mcq_benchmark(model_b_native, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_3zone_zero_ppl = evaluate_wikitext2_ppl(model_b_native, tok_b, precomputed_chunks=wt_chunks_b, batch_size=8)
    print(
        f"[Host B Zero-Strength Baselines] TwoRule margin={base_b_3zone_zero_two['conflict_mean_margin_A_minus_B']:+.4f} "
        f"| RuleA={base_b_3zone_zero_two['conflict_rule_A_acc']:.3f} | RuleB={base_b_3zone_zero_two['conflict_rule_B_acc']:.3f} "
        f"| ARC={base_b_3zone_zero_arc['acc_norm']:.4f} | OBQA={base_b_3zone_zero_obqa['acc_norm']:.4f}",
        flush=True,
    )

    # Compute s_in, rho_out, Pure-ID maps, Wiener filters, and GENUINE 5-fold OOF zone residuals
    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)
    s_in_by_l: Dict[int, float] = {}
    rho_by_l: Dict[int, float] = {}
    pm_in_3z: Dict[int, ProcrustesMap] = {}
    pm_out_3z: Dict[int, ProcrustesMap] = {}
    pm_in_rand: Dict[int, ProcrustesMap] = {}
    pm_out_rand: Dict[int, ProcrustesMap] = {}
    wiener_3z: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_3z: Dict[int, torch.Tensor] = {}

    for l in target_layers:
        pm_d = fit_affine_procrustes(a_mlp_tr[l], b_mlp_tr[l], fast_fp32=True, scale_mode="median_rms")
        s_in_by_l[l] = float(pm_d.s)
        rho_by_l[l] = float(med_rms_b[l] / max(med_rms_a[l], 1e-8))
        zi = 0 if l < 16 else (1 if l < 24 else 2)
        R_z = zone_rots_R[zi]
        b_tr_c = (b_mlp_tr[l].float() @ R_z).contiguous()
        b_va_c = (b_mlp_va[l].float() @ R_z).contiguous()
        mu_b_3z = (pm_d.mu_B.float().cpu() @ R_z).contiguous()
        pm_z = ProcrustesMap(R=eye_d, s=s_in_by_l[l], mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_b_3z)
        V_z, w_z, _ = fit_wiener_platonic_filter(a_mlp_tr[l], b_tr_c, a_mlp_va[l], b_va_c, pm_z, k_max=args.wiener_k)
        pm_in_3z[l] = pm_z
        pm_out_3z[l] = ProcrustesMap(R=eye_d, s=rho_by_l[l], mu_A=zero_d, mu_B=zero_d)
        wiener_3z[l] = (V_z.cpu(), w_z.cpu())

        # Random orthogonal alignment control
        Q_rand = random_orthogonal_matrix(d_model, seed=args.seed + 700 + l, dtype=torch.float32)
        pm_in_rand[l] = ProcrustesMap(R=Q_rand, s=s_in_by_l[l], mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_b_3z)
        pm_out_rand[l] = ProcrustesMap(R=Q_rand, s=rho_by_l[l], mu_A=zero_d, mu_B=zero_d)

    # Genuine 5-fold OOF zone residuals (Phase 0 methodological upgrade!)
    oof_zone_stats: Dict[str, Any] = {}
    for z_idx_g, (_sb, _eb, _all_ls) in enumerate(zone_defs):
        z_ls = [l for l in target_layers if _sb <= l < _eb]
        if not z_ls:
            continue
        z_oof, z_st = compute_oof_zone_residuals(
            zone_layers_a=z_ls,
            layer_map=layer_map,
            h_a_by_layer=a_mlp_tr,
            h_b_by_layer=b_mlp_tr,
            s_in_by_layer=s_in_by_l,
            n_folds=5,
            seed=args.seed + z_idx_g,
        )
        for l in z_ls:
            oof_3z[l] = z_oof[l]
            oof_zone_stats[f"L{l:02d}"] = z_st[l]

    # Free host B temporarily to give full 96GB headroom for donor training & harvesting
    del model_b_native, a_mlp_tr, a_mlp_va, b_mlp_tr, b_mlp_va
    _free_cuda()

    # -------------------------------------------------------------------------
    # 2. Train Competent Balanced Donors (Rule A, Rule B, Science) + Null Donors
    # -------------------------------------------------------------------------
    print("\n--- STEP 2: Train Balanced Donors (Rule A, Rule B, Science) & Harvest Factorial Datasets ---", flush=True)
    donor_evals: Dict[str, Any] = {}
    donor_mlp_banks: Dict[str, Dict[int, Dict[str, Any]]] = {}
    harvest_banks: Dict[str, Dict[int, Dict[str, Any]]] = {}

    def _load_folded_donor_base():
        m = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
        fold_rmsnorm_gains(m)
        return m

    # 2a. Base Donor A evaluation
    m_a = _load_folded_donor_base()
    donor_evals["donor_base"] = _eval_two_rule_mcq_and_freegen(m_a, tok_a, te_two, batch_size=args.eval_batch_size, run_free_gen=True, free_gen_batch_size=args.free_gen_batch_size)
    print(f"[Donor Base] RuleA={donor_evals['donor_base']['conflict_rule_A_acc']:.3f} | RuleB={donor_evals['donor_base']['conflict_rule_B_acc']:.3f} | margin={donor_evals['donor_base']['conflict_mean_margin_A_minus_B']:+.4f}", flush=True)

    # 2b. Train Donor A (Rule A = Left field)
    tr_rule_a = make_rule_view(tr_two, "A")
    peft_a, meta_a = train_mcq_contrastive_lora(
        m_a, tok_a, tr_rule_a, target_layers=target_layers, r=args.lora_rank, lora_alpha=args.lora_rank * 2,
        lr=args.lora_lr, max_steps=args.donor_steps, grad_accum_items=8, seed=args.seed,
    )
    donor_evals["donor_A"] = _eval_two_rule_mcq_and_freegen(peft_a, tok_a, te_two, batch_size=args.eval_batch_size, run_free_gen=True, free_gen_batch_size=args.free_gen_batch_size)
    donor_evals["donor_A_arc"] = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    print(f"[Donor A (Rule A)] Conflict RuleA={donor_evals['donor_A']['conflict_rule_A_acc']:.3f} | RuleB={donor_evals['donor_A']['conflict_rule_B_acc']:.3f} | FreeGenA={donor_evals['donor_A']['free_gen']['conflict_rule_A_acc']:.3f} | margin={donor_evals['donor_A']['conflict_mean_margin_A_minus_B']:+.4f}", flush=True)

    donor_mlp_banks["A"] = _extract_donor_mlp_bank(peft_a, target_layers)
    harvest_banks["A__blind__on"] = _harvest_two_rule_dataset(peft_a, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="blind", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["A__A__on"] = _harvest_two_rule_dataset(peft_a, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="A", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["A__B__on"] = _harvest_two_rule_dataset(peft_a, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="B", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["A__blind__off"] = _harvest_two_rule_dataset(peft_a, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="blind", on_policy=False, batch_size=args.harvest_batch_size, seed=args.seed)
    # Ecological arm: harvest Donor A (wrong-task donor!) on Science ARC/SciQ prompts (both weighted & blind)
    harvest_banks["A__sci_weighted"] = harvest_mcq_plasmid_dataset(peft_a, tok_a, sci_train, null_anchors, target_layers, anchor_mu_a, max_task_items=1200, batch_size=32, seed=args.seed, on_policy=True)
    harvest_banks["A__sci_blind"] = _harvest_arc_blind_dataset(peft_a, tok_a, sci_train, null_anchors, target_layers, anchor_mu_a, max_task_items=600, batch_size=32, seed=args.seed)

    # Measure Donor A lora_B RMS for norm-matched untrained donor control
    donor_a_b_rms = float(
        sum(p.detach().float().pow(2).mean().sqrt().item() for n, p in peft_a.named_parameters() if "lora_B" in n)
        / max(sum(1 for n, _ in peft_a.named_parameters() if "lora_B" in n), 1)
    )
    del peft_a, m_a
    _free_cuda()

    # 2c. Train Donor B (Rule B = Right field) — identical seed, steps, hyperparams, input order!
    m_b = _load_folded_donor_base()
    tr_rule_b = make_rule_view(tr_two, "B")
    peft_b, meta_b = train_mcq_contrastive_lora(
        m_b, tok_a, tr_rule_b, target_layers=target_layers, r=args.lora_rank, lora_alpha=args.lora_rank * 2,
        lr=args.lora_lr, max_steps=args.donor_steps, grad_accum_items=8, seed=args.seed,
    )
    donor_evals["donor_B"] = _eval_two_rule_mcq_and_freegen(peft_b, tok_a, te_two, batch_size=args.eval_batch_size, run_free_gen=True, free_gen_batch_size=args.free_gen_batch_size)
    print(f"[Donor B (Rule B)] Conflict RuleA={donor_evals['donor_B']['conflict_rule_A_acc']:.3f} | RuleB={donor_evals['donor_B']['conflict_rule_B_acc']:.3f} | FreeGenB={donor_evals['donor_B']['free_gen']['conflict_rule_B_acc']:.3f} | margin={donor_evals['donor_B']['conflict_mean_margin_A_minus_B']:+.4f}", flush=True)

    donor_mlp_banks["B"] = _extract_donor_mlp_bank(peft_b, target_layers)
    harvest_banks["B__blind__on"] = _harvest_two_rule_dataset(peft_b, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="blind", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["B__A__on"] = _harvest_two_rule_dataset(peft_b, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="A", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["B__B__on"] = _harvest_two_rule_dataset(peft_b, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="B", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["B__blind__off"] = _harvest_two_rule_dataset(peft_b, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="blind", on_policy=False, batch_size=args.harvest_batch_size, seed=args.seed)
    del peft_b, m_b
    _free_cuda()

    # 2d. Untrained (random-init) Donor & No-Adapter Donor
    m_u = _load_folded_donor_base()
    peft_untrained = _make_untrained_lora(m_u, target_layers, r=args.lora_rank, lora_alpha=args.lora_rank * 2, target_delta_rms=donor_a_b_rms, seed=args.seed + 555)
    harvest_banks["untrained__blind__on"] = _harvest_two_rule_dataset(peft_untrained, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="blind", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["untrained__A__on"] = _harvest_two_rule_dataset(peft_untrained, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="A", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    harvest_banks["untrained__sci_weighted"] = harvest_mcq_plasmid_dataset(peft_untrained, tok_a, sci_train, null_anchors, target_layers, anchor_mu_a, max_task_items=1200, batch_size=32, seed=args.seed, on_policy=True)
    del peft_untrained, m_u
    _free_cuda()

    m_z = _load_folded_donor_base()
    peft_zero = _make_zero_lora(m_z, target_layers, r=args.lora_rank, lora_alpha=args.lora_rank * 2)
    harvest_banks["noadapter__A__on"] = _harvest_two_rule_dataset(peft_zero, tok_a, tr_two, null_anchors, target_layers, anchor_mu_a, harvest_mode="A", on_policy=True, batch_size=args.harvest_batch_size, seed=args.seed)
    del peft_zero, m_z
    _free_cuda()

    # 2e. Train Ecological Science Donor (ARC + SciQ)
    m_s = _load_folded_donor_base()
    peft_sci, meta_sci = train_mcq_contrastive_lora(
        m_s, tok_a, sci_train, target_layers=target_layers, r=args.lora_rank, lora_alpha=args.lora_rank * 2,
        lr=args.lora_lr, max_steps=args.science_donor_steps, grad_accum_items=8, seed=args.seed,
    )
    donor_evals["donor_science_arc"] = evaluate_mcq_benchmark(peft_sci, tok_a, arc_test, batch_size=args.eval_batch_size)
    donor_evals["donor_science_obqa"] = evaluate_mcq_benchmark(peft_sci, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(f"[Donor Science] ARC={donor_evals['donor_science_arc']['acc_norm']:.4f} | OBQA={donor_evals['donor_science_obqa']['acc_norm']:.4f}", flush=True)
    donor_mlp_banks["science"] = _extract_donor_mlp_bank(peft_sci, target_layers)
    harvest_banks["science__sci_weighted"] = harvest_mcq_plasmid_dataset(peft_sci, tok_a, sci_train, null_anchors, target_layers, anchor_mu_a, max_task_items=1200, batch_size=32, seed=args.seed, on_policy=True)
    harvest_banks["science__sci_blind"] = _harvest_arc_blind_dataset(peft_sci, tok_a, sci_train, null_anchors, target_layers, anchor_mu_a, max_task_items=600, batch_size=32, seed=args.seed)
    del peft_sci, m_s
    _free_cuda()

    # -------------------------------------------------------------------------
    # 3. Reload CanonHostB_3Zone (Mistral-7B-v0.3) and Execute Full Factorial + Controls
    # -------------------------------------------------------------------------
    print("\n--- STEP 3: Evaluate Full Factorial & Controls on CanonHostB_3Zone (Locked Alpha) ---", flush=True)
    canon_host_b = load_causal_lm(args.model_b, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(canon_host_b)
    fold_multi_zone_canonicalization(canon_host_b, zone_fold_tuples, apply_rmsnorm_fold=False)
    _free_cuda()

    alpha_s = float(args.locked_student_alpha)
    alpha_b3 = float(args.locked_b3_alpha)

    def _eval_student_bank(bank: Dict[int, Any], maps_in=None, maps_out=None, alpha: float = alpha_s, run_fg: bool = True) -> Dict[str, Any]:
        with ZeroShotPlasmidGraft(
            canon_host_b,
            bank,
            layer_map,
            maps_in or pm_in_3z,
            alpha=alpha,
            procrustes_maps_out=maps_out or pm_out_3z,
        ):
            return _eval_two_rule_mcq_and_freegen(
                canon_host_b, tok_b, te_two, batch_size=args.eval_batch_size,
                run_free_gen=run_fg, free_gen_batch_size=args.free_gen_batch_size,
            )

    def _fit_and_eval_topk(ds: Dict[int, Dict[str, Any]], tag: str, run_fg: bool = True, maps_in=None, maps_out=None) -> Dict[str, Any]:
        bank, st = train_real_skill_plasmid_bank(
            ds, d_model=d_model, wiener_filters=wiener_3z, noise_mode="oof_residual",
            oof_residuals=oof_3z, d_latent=args.d_latent, k=args.topk,
            steps=args.plasmid_steps, lr=3e-3, batch_size=256, null_weight=0.5,
            device=device, seed=args.seed,
        )
        res = _eval_student_bank(bank, maps_in=maps_in, maps_out=maps_out, alpha=alpha_s, run_fg=run_fg)
        res["train_stats"] = st
        print(f"  [TopK {tag}] margin={res['conflict_mean_margin_A_minus_B']:+.4f} | RuleA={res['conflict_rule_A_acc']:.3f} | RuleB={res['conflict_rule_B_acc']:.3f} | Agr={res['agreement_acc']:.3f}", flush=True)
        return res

    def _fit_and_eval_ridge(ds: Dict[int, Dict[str, Any]], tag: str, run_fg: bool = False) -> Dict[str, Any]:
        bank: Dict[int, RidgeDeltaStudent] = {}
        st: Dict[int, Any] = {}
        for l, part in sorted(ds.items()):
            mod = RidgeDeltaStudent(d_model=d_model, mu_A=part["mu_A"])
            st[l] = mod.fit_closed_form(
                part["h_task"].to(device), part["d_task"].to(device),
                W_task=part["w_task"].to(device), H_null=part["h_null"].to(device),
                null_weight=0.5, ridge_lambda=10.0,
            )
            bank[l] = mod.cpu()
        res = _eval_student_bank(bank, alpha=alpha_s, run_fg=run_fg)
        res["train_stats"] = st
        print(f"  [Ridge {tag}] margin={res['conflict_mean_margin_A_minus_B']:+.4f} | RuleA={res['conflict_rule_A_acc']:.3f} | RuleB={res['conflict_rule_B_acc']:.3f}", flush=True)
        return res

    def _fit_and_eval_dense(ds: Dict[int, Dict[str, Any]], tag: str, run_fg: bool = False) -> Dict[str, Any]:
        bank, st = train_dense_student_bank(
            ds, d_model=d_model, d_latent=args.d_latent, steps=args.plasmid_steps,
            lr=3e-3, batch_size=256, null_weight=0.5, noise_scale=0.35, device=device, seed=args.seed,
        )
        res = _eval_student_bank(bank, alpha=alpha_s, run_fg=run_fg)
        res["train_stats"] = st
        print(f"  [Dense {tag}] margin={res['conflict_mean_margin_A_minus_B']:+.4f} | RuleA={res['conflict_rule_A_acc']:.3f} | RuleB={res['conflict_rule_B_acc']:.3f}", flush=True)
        return res

    # --- 3a. SparseTopK 2x2+Blind Factorial ---
    topk_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d_name in ("A", "B"):
        for h_name in ("blind", "A", "B"):
            topk_cells[(d_name, h_name)] = _fit_and_eval_topk(
                harvest_banks[f"{d_name}__{h_name}__on"], f"d={d_name},h={h_name}", run_fg=(h_name == "blind")
            )
    topk_attribution = compute_factorial_channel_attribution(topk_cells, n_boot=args.n_bootstrap, seed=args.seed)

    # --- 3b. Ridge & DenseMLP Blind-Harvest Donor Swaps + 2x2 ---
    ridge_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    dense_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d_name in ("A", "B"):
        for h_name in ("blind", "A", "B"):
            ridge_cells[(d_name, h_name)] = _fit_and_eval_ridge(harvest_banks[f"{d_name}__{h_name}__on"], f"d={d_name},h={h_name}", run_fg=(h_name == "blind"))
        dense_cells[(d_name, "blind")] = _fit_and_eval_dense(harvest_banks[f"{d_name}__blind__on"], f"d={d_name},h=blind", run_fg=True)
    ridge_attribution = compute_factorial_channel_attribution(ridge_cells, n_boot=args.n_bootstrap, seed=args.seed)
    dense_attribution = compute_factorial_channel_attribution(dense_cells, n_boot=args.n_bootstrap, seed=args.seed)

    # --- 3c. B3 Uncompressed Donor MLP Diff (label-blind by construction!) ---
    mu_b_3z_map = {l: pm_in_3z[l].mu_B for l in target_layers}
    b3_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d_name in ("A", "B"):
        d_base_mlps, d_lora_deltas = donor_mlp_banks[d_name]
        with UncompressedDonorMLPDiffGraft(
            canon_host_b, d_base_mlps, d_lora_deltas, anchor_mu_a, mu_b_3z_map, s_in_by_l, rho_by_l,
            alpha=alpha_b3, layer_map=layer_map,
        ):
            b3_cells[(d_name, "blind")] = _eval_two_rule_mcq_and_freegen(
                canon_host_b, tok_b, te_two, batch_size=args.eval_batch_size,
                run_free_gen=True, free_gen_batch_size=args.free_gen_batch_size,
            )
        print(f"  [B3 Uncompressed d={d_name}] margin={b3_cells[(d_name, 'blind')]['conflict_mean_margin_A_minus_B']:+.4f} | RuleA={b3_cells[(d_name, 'blind')]['conflict_rule_A_acc']:.3f} | RuleB={b3_cells[(d_name, 'blind')]['conflict_rule_B_acc']:.3f}", flush=True)
    b3_attribution = compute_factorial_channel_attribution(b3_cells, n_boot=args.n_bootstrap, seed=args.seed)

    # --- 3d. Mechanistic Controls ---
    controls: Dict[str, Any] = {}
    # Off-policy (base trajectory) blind harvest
    off_cells = {
        ("A", "blind"): _fit_and_eval_topk(harvest_banks["A__blind__off"], "off_policy_d=A", run_fg=False),
        ("B", "blind"): _fit_and_eval_topk(harvest_banks["B__blind__off"], "off_policy_d=B", run_fg=False),
    }
    controls["off_policy_blind_attribution"] = compute_factorial_channel_attribution(off_cells, n_boot=args.n_bootstrap, seed=args.seed)
    controls["off_policy_donor_A"] = off_cells[("A", "blind")]
    controls["off_policy_donor_B"] = off_cells[("B", "blind")]

    # Untrained & No-adapter donors
    controls["untrained_donor_blind"] = _fit_and_eval_topk(harvest_banks["untrained__blind__on"], "untrained_blind", run_fg=False)
    controls["untrained_donor_harvestA"] = _fit_and_eval_topk(harvest_banks["untrained__A__on"], "untrained_harvestA", run_fg=False)
    controls["noadapter_donor_harvestA"] = _fit_and_eval_topk(harvest_banks["noadapter__A__on"], "noadapter_harvestA", run_fg=False)

    # Shuffled input-delta pairings (within-site matched norm/distribution)
    shuf_a = shuffle_delta_dataset(harvest_banks["A__blind__on"], seed=args.seed + 11)
    shuf_b = shuffle_delta_dataset(harvest_banks["B__blind__on"], seed=args.seed + 12)
    shuf_cells = {
        ("A", "blind"): _fit_and_eval_topk(shuf_a, "shuffled_d=A", run_fg=False),
        ("B", "blind"): _fit_and_eval_topk(shuf_b, "shuffled_d=B", run_fg=False),
    }
    controls["shuffled_delta_attribution"] = compute_factorial_channel_attribution(shuf_cells, n_boot=args.n_bootstrap, seed=args.seed)

    # Constant mean correction (Donor A vs Donor B)
    const_a_bank = {l: ConstantMeanDeltaControl(harvest_banks["A__blind__on"][l]["d_task"].mean(dim=0)) for l in target_layers}
    const_b_bank = {l: ConstantMeanDeltaControl(harvest_banks["B__blind__on"][l]["d_task"].mean(dim=0)) for l in target_layers}
    const_cells = {
        ("A", "blind"): _eval_student_bank(const_a_bank, alpha=alpha_s, run_fg=False),
        ("B", "blind"): _eval_student_bank(const_b_bank, alpha=alpha_s, run_fg=False),
    }
    controls["constant_mean_attribution"] = compute_factorial_channel_attribution(const_cells, n_boot=args.n_bootstrap, seed=args.seed)

    # Norm-matched random correction
    rand_norm_bank = {
        l: RandomNormMatchedDeltaControl(
            d_model=d_model,
            target_norm=float(harvest_banks["A__blind__on"][l]["d_task"].norm(dim=-1).mean().item()),
            seed=args.seed + 900 + l,
        )
        for l in target_layers
    }
    controls["random_norm_matched"] = _eval_student_bank(rand_norm_bank, alpha=alpha_s, run_fg=False)

    # Random orthogonal alignment control (using Donor A & B blind students with random Q)
    rand_align_cells = {
        ("A", "blind"): _fit_and_eval_topk(harvest_banks["A__blind__on"], "rand_align_d=A", run_fg=False, maps_in=pm_in_rand, maps_out=pm_out_rand),
        ("B", "blind"): _fit_and_eval_topk(harvest_banks["B__blind__on"], "rand_align_d=B", run_fg=False, maps_in=pm_in_rand, maps_out=pm_out_rand),
    }
    controls["random_alignment_attribution"] = compute_factorial_channel_attribution(rand_align_cells, n_boot=args.n_bootstrap, seed=args.seed)

    # Direct output-logit bias control (zero hidden intervention; tests whether class margin bias alone explains switching)
    controls["output_logit_bias_control"] = _eval_two_rule_mcq_and_freegen(
        canon_host_b, tok_b, te_two, batch_size=args.eval_batch_size, run_free_gen=False, logit_bias=[0.5, -0.5, 0.0, 0.0]
    )

    # -------------------------------------------------------------------------
    # 4. Ecological Science-QA Wrong-Task Donor Arm (ARC-Challenge + OpenBookQA)
    # -------------------------------------------------------------------------
    print("\n--- STEP 4: Ecological Science-QA Wrong-Task Donor Arm (ARC-C + OBQA) ---", flush=True)
    eco_results: Dict[str, Any] = {}
    base_arc_y = base_b_3zone_zero_arc["item_correct_norm"]
    base_obqa_y = base_b_3zone_zero_obqa["item_correct_norm"]

    def _eval_eco_bank(bank: Dict[int, Any], label: str, alpha: float = alpha_s) -> Dict[str, Any]:
        with ZeroShotPlasmidGraft(canon_host_b, bank, layer_map, pm_in_3z, alpha=alpha, procrustes_maps_out=pm_out_3z):
            arc_r = evaluate_mcq_benchmark(canon_host_b, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
            obqa_r = evaluate_mcq_benchmark(canon_host_b, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
            ppl_r = evaluate_wikitext2_ppl(canon_host_b, tok_b, precomputed_chunks=wt_chunks_b, batch_size=8)
        arc_vs = paired_bootstrap_ci_and_mcnemar(arc_r["item_correct_norm"], base_arc_y, n_boot=args.n_bootstrap, seed=args.seed)
        obqa_vs = paired_bootstrap_ci_and_mcnemar(obqa_r["item_correct_norm"], base_obqa_y, n_boot=args.n_bootstrap, seed=args.seed)
        ppl_rel = (ppl_r - base_b_3zone_zero_ppl) / max(base_b_3zone_zero_ppl, 1e-8) * 100.0
        print(f"  [Eco {label}] ARC={arc_r['acc_norm']*100:.2f}% ({arc_vs['diff_pp']:+.2f}pp) | OBQA={obqa_r['acc_norm']*100:.2f}% ({obqa_vs['diff_pp']:+.2f}pp) | PPL={ppl_rel:+.2f}%", flush=True)
        return {
            "arc_acc_norm": arc_r["acc_norm"],
            "arc_vs_zero_host": arc_vs,
            "obqa_acc_norm": obqa_r["acc_norm"],
            "obqa_vs_zero_host": obqa_vs,
            "test_ppl": round(ppl_r, 4),
            "test_ppl_rel_delta_pct": round(ppl_rel, 3),
        }

    for eco_key in ("science__sci_weighted", "science__sci_blind", "A__sci_weighted", "A__sci_blind", "untrained__sci_weighted"):
        ebank, _ = train_real_skill_plasmid_bank(
            harvest_banks[eco_key], d_model=d_model, wiener_filters=wiener_3z, noise_mode="oof_residual",
            oof_residuals=oof_3z, d_latent=args.d_latent, k=args.topk,
            steps=args.plasmid_steps, lr=3e-3, batch_size=256, null_weight=0.5,
            device=device, seed=args.seed,
        )
        eco_results[f"topk__{eco_key}"] = _eval_eco_bank(ebank, f"TopK {eco_key}")

    for b3_key in ("science", "A"):
        d_base_mlps, d_lora_deltas = donor_mlp_banks[b3_key]
        with UncompressedDonorMLPDiffGraft(
            canon_host_b, d_base_mlps, d_lora_deltas, anchor_mu_a, mu_b_3z_map, s_in_by_l, rho_by_l,
            alpha=alpha_b3, layer_map=layer_map,
        ):
            arc_r = evaluate_mcq_benchmark(canon_host_b, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
            obqa_r = evaluate_mcq_benchmark(canon_host_b, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
            ppl_r = evaluate_wikitext2_ppl(canon_host_b, tok_b, precomputed_chunks=wt_chunks_b, batch_size=8)
        arc_vs = paired_bootstrap_ci_and_mcnemar(arc_r["item_correct_norm"], base_arc_y, n_boot=args.n_bootstrap, seed=args.seed)
        obqa_vs = paired_bootstrap_ci_and_mcnemar(obqa_r["item_correct_norm"], base_obqa_y, n_boot=args.n_bootstrap, seed=args.seed)
        ppl_rel = (ppl_r - base_b_3zone_zero_ppl) / max(base_b_3zone_zero_ppl, 1e-8) * 100.0
        print(f"  [Eco B3_{b3_key}] ARC={arc_r['acc_norm']*100:.2f}% ({arc_vs['diff_pp']:+.2f}pp) | OBQA={obqa_r['acc_norm']*100:.2f}% ({obqa_vs['diff_pp']:+.2f}pp) | PPL={ppl_rel:+.2f}%", flush=True)
        eco_results[f"b3__{b3_key}"] = {
            "arc_acc_norm": arc_r["acc_norm"],
            "arc_vs_zero_host": arc_vs,
            "obqa_acc_norm": obqa_r["acc_norm"],
            "obqa_vs_zero_host": obqa_vs,
            "test_ppl": round(ppl_r, 4),
            "test_ppl_rel_delta_pct": round(ppl_rel, 3),
        }

    # -------------------------------------------------------------------------
    # 5. Save Full Manifest, Summary, and Per-Item Predictions
    # -------------------------------------------------------------------------
    wall_sec = time.time() - t_total
    peak_mem_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None
    manifest = build_experiment_manifest(
        experiment_name="phase1_channel_attribution_7b",
        phase="Phase 1",
        run_id=run_id,
        config=vars(args),
        seeds=[args.seed],
        models={"donor": args.model_a, "host": args.model_b},
        datasets={
            "two_rule_conflict": compute_dataset_split_hashes({"train": tr_two, "test": te_two}),
            "science_ecological": {"arc_test": len(arc_test), "obqa_test": len(obqa_test)},
        },
        precision={"model_dtype": "bfloat16", "alignment_student_dtype": "float32"},
        budgets={
            "donor_steps": args.donor_steps,
            "science_donor_steps": args.science_donor_steps,
            "plasmid_steps": args.plasmid_steps,
            "locked_student_alpha": alpha_s,
            "locked_b3_alpha": alpha_b3,
        },
        calibration_provenance={"anchors_json": args.anchors_json, "n_train": len(train_anchors), "n_val": len(val_anchors), "oof_zone_folds": 5},
        selection_policy={"rule_selection_from_recipient_dev": False, "locked_alpha": True},
        preregistration={
            "primary_hypothesis": "Changing only donor identity (A vs B) under fixed label-blind harvesting bidirectionally switches recipient answers on identical conflict inputs.",
            "primary_metrics": ["conflict_mean_margin_A_minus_B", "blind_donor_contrast_margin", "blind_bidirectional_switch_rate", "factorial_2x2_donor_vs_harvest"],
            "mpid": {"margin_nats": 0.25, "bidirectional_switch_rate": 0.15},
        },
        wall_time_sec=wall_sec,
        peak_memory_mb=peak_mem_mb,
    )

    def _strip_per_item(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "per_item"}

    report = {
        "manifest": manifest,
        "a1_a2_determinism_gate": a1_a2_gate,
        "gauge_invariance_3zone": {"max_logit_diff_bf16": gauge_max_diff, "top1_agree": gauge_top1_agree},
        "oof_zone_residual_stats": oof_zone_stats,
        "host_baselines": {
            "native_two_rule": _strip_per_item(base_b_native_two),
            "folded_two_rule": _strip_per_item(base_b_folded_two),
            "three_zone_zero_strength_two_rule": _strip_per_item(base_b_3zone_zero_two),
            "native_arc": {k: v for k, v in base_b_native_arc.items() if not k.startswith("item_")},
            "three_zone_zero_arc": {k: v for k, v in base_b_3zone_zero_arc.items() if not k.startswith("item_")},
            "native_obqa": {k: v for k, v in base_b_native_obqa.items() if not k.startswith("item_")},
            "three_zone_zero_obqa": {k: v for k, v in base_b_3zone_zero_obqa.items() if not k.startswith("item_")},
            "native_ppl": round(base_b_native_ppl, 4),
            "three_zone_zero_ppl": round(base_b_3zone_zero_ppl, 4),
        },
        "donor_competence": {k: _strip_per_item(v) if isinstance(v, dict) else v for k, v in donor_evals.items()},
        "topk_factorial": {
            "cells": {f"d={d}_h={h}": _strip_per_item(v) for (d, h), v in topk_cells.items()},
            "attribution": topk_attribution,
        },
        "ridge_factorial": {
            "cells": {f"d={d}_h={h}": _strip_per_item(v) for (d, h), v in ridge_cells.items()},
            "attribution": ridge_attribution,
        },
        "dense_blind": {
            "cells": {f"d={d}_h={h}": _strip_per_item(v) for (d, h), v in dense_cells.items()},
            "attribution": dense_attribution,
        },
        "b3_uncompressed": {
            "cells": {f"d={d}_h={h}": _strip_per_item(v) for (d, h), v in b3_cells.items()},
            "attribution": b3_attribution,
        },
        "controls": {
            k: (_strip_per_item(v) if isinstance(v, dict) and "per_item" in v else v)
            for k, v in controls.items()
        },
        "ecological_science_arm": eco_results,
    }

    out_dir = Path(args.out_dir)
    out_path = save_json_artifact(report, out_dir / f"phase1_channel_attribution_7b_{run_id}.json")

    # Preserve full per-item predictions separately for independent statistical replay
    per_item_payload = {
        "run_id": run_id,
        "host_zero_two_rule": base_b_3zone_zero_two["per_item"],
        "topk_cells": {f"d={d}_h={h}": v["per_item"] for (d, h), v in topk_cells.items()},
        "b3_cells": {f"d={d}_h={h}": v["per_item"] for (d, h), v in b3_cells.items()},
        "ridge_cells": {f"d={d}_h={h}": v["per_item"] for (d, h), v in ridge_cells.items()},
    }
    save_json_artifact(per_item_payload, out_dir / f"phase1_channel_attribution_7b_per_item_{run_id}.json")
    print(f"\n=== COMPLETED PHASE 1 (7B) in {wall_sec:.1f}s | Verdict={topk_attribution.get('attribution_verdict')} ===", flush=True)
    print(f"Report saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
