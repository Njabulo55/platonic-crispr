#!/usr/bin/env python3
"""
Next-Cycle Stage A Benchmark: Ridge-Primary, Few-Shot Data Sizes, Native LoRA vs. Scratch,
Uniform Regularization, 3-Seed Replication & Optimized-Kernel Latency (7B/8B Offline)
========================================================================================
Directly executes Stage A of the post-Phase-6B research plan on `Mistral-7B-v0.3` and
`Falcon-Mamba-7B` across 3 independent seeds (`42, 123, 777`):

  1. Closed-form Off-Policy Blind Ridge as the PRIMARY cross-host transfer method
     (sweep ranks `r in {16, 64, 256, full}`), with 50M-param Sparse TopK Plasmid demoted
     to an explicit seed-42 ablation on the exact same off-policy dataset.
  2. Genuine few-shot labeled data regimes (`N in {8, 32, 128, full}` nested subsets)
     crossed with adaptation checkpoints `{0, 5, 10, 50}` steps.
  3. Native PEFT LoRA comparison (`frozen_ridge_plus_native_lora` vs `native_lora_scratch`
     vs `wrong_ridge_plus_native_lora`) alongside factorized residual comparison
     (`ridge_svd_lora_direct` vs `lowrank_resid_scratch`) and seed-42 TopK ablation.
  4. IDENTICAL optimizer (`AdamW(weight_decay=0.01)`), gradient clipping (`1.0`), and
     uniform sublayer null-anchor L2 regularization (`null_reg_weight=0.25`) across EVERY arm.
  5. Per-arm dev LR selection strictly on `sci_dev` (`{1e-5, 5e-5, 2e-4}`, `<= +15%` dev PPL
     guardrail) on `seed=42`, locked across seeds `123` and `777` (zero per-seed snooping).
  6. Warmed-up CUDA-event + wall-clock latency re-measurement across optimized kernels
     (including Mistral KV-cache and Falcon-Mamba recurrent prefix-state caching).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPARSE_6_A = [12, 16, 20, 24, 28, 31]
MAMBA_SPARSE6_MAP = {12: 34, 16: 40, 20: 46, 24: 50, 28: 52, 31: 54}
MISTRAL_SPARSE6_MAP = {l: l for l in SPARSE_6_A}
LR_GRID = [1e-5, 5e-5, 2e-4]
DEFAULT_CHECKPOINTS = [0, 5, 10, 50]
RIDGE_RANK_SWEEP = [16, 64, 256, 4096]
PRIMARY_ARMS = [
    "native_lora_scratch",
    "frozen_ridge_plus_native_lora",
    "wrong_ridge_plus_native_lora",
    "ridge_svd_lora_direct",
    "lowrank_resid_scratch",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Next-Cycle 3-Seed Ridge-Primary + LoRA + Few-Shot 7B Benchmark")
    p.add_argument("--model_a", type=str, default="", help="Donor Llama-3.1-8B path")
    p.add_argument("--model_b", type=str, default="", help="Mistral-7B-v0.3 path")
    p.add_argument("--model_mamba", type=str, default="", help="Falcon-Mamba-7B path")
    p.add_argument("--host", type=str, default="mistral", choices=["mistral", "mamba"])
    p.add_argument("--benchmarks_dir", type=str, default="")
    p.add_argument("--anchors_json", type=str, default="")
    p.add_argument("--wikitext_file", type=str, default="")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--fewshot_sizes", type=int, nargs="+", default=[8, 32, 128])
    p.add_argument("--include_full", action="store_true")
    p.add_argument("--checkpoints", type=int, nargs="+", default=DEFAULT_CHECKPOINTS)
    p.add_argument("--obqa_steps", type=int, nargs="+", default=[0, 50])
    p.add_argument("--donor_steps", type=int, default=250)
    p.add_argument("--wrong_donor_steps", type=int, default=160)
    p.add_argument("--plasmid_steps", type=int, default=1000)
    p.add_argument("--ridge_lambda", type=float, default=10.0)
    p.add_argument("--ridge_rank", type=int, default=64)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--null_reg_weight", type=float, default=0.25)
    p.add_argument("--dev_pilot_steps", type=int, default=10)
    p.add_argument("--dev_eval_items", type=int, default=200)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_test_chunks", type=int, default=24)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--run_topk_ablation", action="store_true")
    p.add_argument("--run_latency_bench", action="store_true")
    p.add_argument("--latency_probe_items", type=int, default=256)
    p.add_argument("--locked_lrs_json", type=str, default="", help="Optional JSON string or path locking {arm: lr}")
    p.add_argument("--aggregate_only", action="store_true", help="Aggregate pre-computed per-seed JSON reports")
    p.add_argument("--input_jsons", type=str, nargs="*", default=[])
    p.add_argument("--out_dir", type=str, default="results/next_cycle_ridge_lora_7b")
    return p.parse_args()


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _mean_sd(vals: Sequence[float]) -> Dict[str, Any]:
    xs = [float(v) for v in vals]
    if not xs:
        return {"n": 0, "mean": None, "sd": None}
    m = sum(xs) / len(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": round(m, 4), "sd": round(sd, 4), "per_seed": [round(x, 4) for x in xs]}


def _fit_ridge_bank_from_dataset(
    ds: Dict[int, Dict[str, Any]],
    target_layers_a: Sequence[int],
    d_model: int,
    ridge_lambda: float,
    device: str,
) -> Dict[int, Any]:
    from src.phase1_channel_attribution import RidgeDeltaStudent

    bank: Dict[int, RidgeDeltaStudent] = {}
    for la in target_layers_a:
        part = ds[la]
        rm = RidgeDeltaStudent(d_model=d_model, mu_A=part["mu_A"])
        rm.fit_closed_form(
            part["h_task"].to(device),
            part["d_task"].to(device),
            W_task=part["w_task"].to(device),
            H_null=part["h_null"].to(device),
            null_weight=0.5,
            ridge_lambda=ridge_lambda,
        )
        bank[la] = rm.cpu()
    return bank


def _run_uniform_arm_curve(
    canon_host: Any,
    tokenizer: Any,
    arm_name: str,
    train_subset: Sequence[Dict[str, Any]],
    arc_test: Sequence[Dict[str, Any]],
    obqa_test: Sequence[Dict[str, Any]],
    wt_test_chunks: List[Any],
    base_arc_y: Sequence[int],
    base_obqa_y: Sequence[int],
    base_test_ppl: float,
    target_host_layers: List[int],
    d_model: int,
    ridge_prior_bank: Optional[Dict[int, Any]],
    wrong_prior_bank: Optional[Dict[int, Any]],
    topk_prior_bank: Optional[Dict[int, Any]],
    mu_by_host_layer: Dict[int, Any],
    null_batches: List[Dict[str, Any]],
    lr: float,
    checkpoints: Sequence[int],
    obqa_steps: Sequence[int],
    ridge_rank: int,
    lora_r: int,
    lora_alpha: int,
    null_reg_weight: float,
    eval_batch_size: int,
    n_bootstrap: int,
    seed: int,
    step0_cache: Optional[Dict[str, Any]] = None,
    eval_fn_override: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any], Dict[int, List[int]]]:
    """
    Executes ONE `(arm, N)` adaptation trajectory under strictly identical:
      - `AdamW(lr=lr, weight_decay=0.01)`
      - `clip_grad_norm_(1.0)`
      - `grad_accum = 8`
      - uniform sublayer null-anchor penalty `null_reg_weight * mean_l ||y_adapted_l - y_base_l||^2`
    Returns `(unwrapped_canon_host, curve_dict, arc_item_correct_by_step)`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from src.eval_harness import evaluate_wikitext2_ppl
    from src.multitoken_skill import align_prompt_and_target_ids
    from src.real_benchmarks import (
        _SupervisedResidualPlasmidHooks,
        evaluate_mcq_benchmark,
        paired_bootstrap_ci_and_mcnemar,
    )
    from src.ridge_lora_transfer import (
        FrozenPriorSublayerHooks,
        LowRankResidualScratch,
        LowRankRidgeAdapter,
        compute_uniform_sublayer_null_loss,
        get_peft_target_modules_for_host,
    )

    device = next(canon_host.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    tokenized_items: List[Tuple[List[List[int]], List[int], List[float], int]] = []
    for it in train_subset:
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
    assert len(tokenized_items) > 0, f"No valid tokenized items for arm={arm_name}"

    max_steps = max(int(s) for s in checkpoints)
    grad_accum = 8
    rng_order = random.Random(seed)
    step_batches: List[List[int]] = []
    for _ in range(max_steps):
        if len(tokenized_items) <= grad_accum:
            batch_ids = [rng_order.randrange(len(tokenized_items)) for _ in range(grad_accum)]
            # Ensure all items in small N=8 are touched cleanly
            if len(tokenized_items) == grad_accum:
                batch_ids = list(range(grad_accum))
                rng_order.shuffle(batch_ids)
        else:
            batch_ids = [rng_order.randrange(len(tokenized_items)) for _ in range(grad_accum)]
        step_batches.append(batch_ids)

    for p in canon_host.parameters():
        p.requires_grad_(False)
    canon_host.eval()

    is_peft_arm = arm_name in (
        "native_lora_scratch",
        "frozen_ridge_plus_native_lora",
        "wrong_ridge_plus_native_lora",
        "frozen_topk_plus_native_lora",
    )
    torch.manual_seed(seed)

    active_model: Any = canon_host
    resid_mods: Optional[Dict[int, nn.Module]] = None
    ctx: Any = contextlib.nullcontext()
    prior_ctx: Any = contextlib.nullcontext()

    if is_peft_arm:
        peft_targets = get_peft_target_modules_for_host(canon_host)
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=peft_targets,
            layers_to_transform=list(target_host_layers),
            layers_pattern="layers",
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        active_model = get_peft_model(canon_host, lcfg)
        trainable_params = [p for p in active_model.parameters() if p.requires_grad]
        assert len(trainable_params) > 0, f"Zero trainable PEFT params on {arm_name}"
        if arm_name == "frozen_ridge_plus_native_lora":
            assert ridge_prior_bank is not None
            prior_ctx = FrozenPriorSublayerHooks(active_model, ridge_prior_bank)
        elif arm_name == "wrong_ridge_plus_native_lora":
            assert wrong_prior_bank is not None
            prior_ctx = FrozenPriorSublayerHooks(active_model, wrong_prior_bank)
        elif arm_name == "frozen_topk_plus_native_lora":
            assert topk_prior_bank is not None
            prior_ctx = FrozenPriorSublayerHooks(active_model, topk_prior_bank)
    else:
        resid_mods = {}
        for lb in target_host_layers:
            if arm_name == "ridge_svd_lora_direct":
                assert ridge_prior_bank is not None
                src_mod = ridge_prior_bank[lb]
                if isinstance(src_mod, LowRankRidgeAdapter):
                    mod = LowRankRidgeAdapter(d_model=d_model, rank=src_mod.rank, mu_host=mu_by_host_layer[lb]).to(device=device, dtype=torch.float32)
                    mod.load_state_dict(src_mod.state_dict())
                else:
                    mod = LowRankRidgeAdapter.from_ridge_student(src_mod, rank=ridge_rank).to(device=device, dtype=torch.float32)
            elif arm_name == "lowrank_resid_scratch":
                mod = LowRankResidualScratch(d_model=d_model, rank=ridge_rank, mu_host=mu_by_host_layer[lb], seed=seed + lb).to(device=device, dtype=torch.float32)
            else:
                raise ValueError(f"Unknown arm_name={arm_name}")
            resid_mods[lb] = mod
        mod_dict = nn.ModuleDict({str(lb): m for lb, m in resid_mods.items()})
        trainable_params = list(mod_dict.parameters())
        ctx = _SupervisedResidualPlasmidHooks(canon_host, resid_mods)

    opt = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)
    curve: Dict[str, Any] = {}
    arc_items_by_step: Dict[int, List[int]] = {}
    obqa_set = set(int(s) for s in obqa_steps)

    def _eval_ckpt(step_idx: int, train_elapsed: float) -> None:
        if step_idx == 0 and step0_cache is not None:
            curve["step_0"] = {**step0_cache["summary"], "lr": float(lr)}
            arc_items_by_step[0] = list(step0_cache["arc_items"])
            return

        active_model.eval()
        if eval_fn_override is not None:
            res = eval_fn_override(active_model, step_idx)
            arc_items_by_step[step_idx] = list(res["arc_items"])
            curve[f"step_{step_idx}"] = {**res["summary"], "lr": float(lr), "train_elapsed_sec": round(train_elapsed, 2)}
            return

        arc_r = evaluate_mcq_benchmark(active_model, tokenizer, arc_test, batch_size=eval_batch_size, return_item_correct=True)
        arc_vs = paired_bootstrap_ci_and_mcnemar(arc_r["item_correct_norm"], base_arc_y, n_boot=n_bootstrap, seed=seed)
        ppl_r = evaluate_wikitext2_ppl(active_model, tokenizer, precomputed_chunks=wt_test_chunks, batch_size=8)
        ppl_rel = (ppl_r - base_test_ppl) / max(base_test_ppl, 1e-8) * 100.0

        row: Dict[str, Any] = {
            "step": step_idx,
            "lr": float(lr),
            "examples_seen": step_idx * grad_accum,
            "train_elapsed_sec": round(train_elapsed, 2),
            "arc_acc_norm": arc_r["acc_norm"],
            "arc_gain_pp": arc_vs["diff_pp"],
            "arc_ci95_pp": [arc_vs["ci95_low_pp"], arc_vs["ci95_high_pp"]],
            "test_ppl_rel_delta_pct": round(ppl_rel, 3),
        }
        if step_idx in obqa_set:
            obqa_r = evaluate_mcq_benchmark(active_model, tokenizer, obqa_test, batch_size=eval_batch_size, return_item_correct=True)
            obqa_vs = paired_bootstrap_ci_and_mcnemar(obqa_r["item_correct_norm"], base_obqa_y, n_boot=n_bootstrap, seed=seed)
            row["obqa_acc_norm"] = obqa_r["acc_norm"]
            row["obqa_gain_pp"] = obqa_vs["diff_pp"]
            row["obqa_ci95_pp"] = [obqa_vs["ci95_low_pp"], obqa_vs["ci95_high_pp"]]

        arc_items_by_step[step_idx] = list(arc_r["item_correct_norm"])
        curve[f"step_{step_idx}"] = row
        print(
            f"    [{arm_name} lr={lr:.0e} step={step_idx:2d}] ARC={row['arc_acc_norm']*100:.2f}% ({row['arc_gain_pp']:+.2f}pp) "
            f"| PPL={row['test_ppl_rel_delta_pct']:+.2f}%"
            + (f" | OBQA={row['obqa_gain_pp']:+.2f}pp" if "obqa_gain_pp" in row else ""),
            flush=True,
        )

    try:
        with ctx, prior_ctx:
            if 0 in checkpoints:
                _eval_ckpt(0, 0.0)
            prev_step = 0
            train_t = 0.0
            for ckpt in sorted(int(c) for c in checkpoints if int(c) > 0):
                active_model.train()
                for step_i in range(prev_step + 1, ckpt + 1):
                    t_s = time.time()
                    opt.zero_grad(set_to_none=True)
                    for item_idx in step_batches[step_i - 1]:
                        seqs, p_lens, byte_lens, gold_idx = tokenized_items[item_idx]
                        k_c = len(seqs)
                        max_l = max(len(s) for s in seqs)
                        input_ids = torch.full((k_c, max_l), pad_id, dtype=torch.long, device=device)
                        attn_mask = torch.zeros((k_c, max_l), dtype=torch.long, device=device)
                        for row_i, s in enumerate(seqs):
                            input_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                            attn_mask[row_i, : len(s)] = 1
                        logits = active_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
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

                    if null_reg_weight > 0.0 and null_batches:
                        nb = null_batches[(step_i - 1) % len(null_batches)]
                        n_loss = compute_uniform_sublayer_null_loss(active_model, nb, target_host_layers)
                        (float(null_reg_weight) * n_loss).backward()
                        del n_loss

                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
                    train_t += time.time() - t_s
                _eval_ckpt(ckpt, train_t)
                prev_step = ckpt
    finally:
        if is_peft_arm:
            canon_host = active_model.unload()
            for p in canon_host.parameters():
                p.requires_grad_(False)
            canon_host.eval()
        del opt, active_model, resid_mods
        _free_cuda()

    return canon_host, curve, arc_items_by_step


def aggregate_multi_seed_reports(seed_reports: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate multiple per-seed Stage A reports into 3-seed mean ± SD summaries."""
    assert len(seed_reports) >= 1
    seeds = [int(r["seed"]) for r in seed_reports]

    # 1. Step-0 Ridge rank sweep & Cached ICL
    rank_keys = sorted(seed_reports[0]["step0_ridge_rank_sweep"].keys())
    step0_agg: Dict[str, Any] = {}
    for rk in rank_keys:
        step0_agg[rk] = {
            "arc_gain_pp": _mean_sd([r["step0_ridge_rank_sweep"][rk]["arc_gain_pp"] for r in seed_reports]),
            "obqa_gain_pp": _mean_sd([r["step0_ridge_rank_sweep"][rk]["obqa_gain_pp"] for r in seed_reports]),
            "test_ppl_rel_delta_pct": _mean_sd([r["step0_ridge_rank_sweep"][rk]["test_ppl_rel_delta_pct"] for r in seed_reports]),
        }

    cached_agg = {
        "cached_5shot_arc_pp": _mean_sd([r["cached_5shot_icl"]["vs_zero"]["diff_pp"] for r in seed_reports]),
        "cached_5shot_ms_per_q": _mean_sd([r["cached_5shot_icl"]["ms_per_item_cached"] for r in seed_reports]),
        "uncached_5shot_arc_pp": _mean_sd([r["uncached_5shot_icl"]["vs_zero"]["diff_pp"] for r in seed_reports]),
        "uncached_5shot_ms_per_q": _mean_sd([r["uncached_5shot_icl"]["ms_per_item"] for r in seed_reports]),
    }

    # 2. Few-shot x Arm x Step grid
    n_keys = list(seed_reports[0]["fewshot_adaptation_matrix"].keys())
    matrix_agg: Dict[str, Any] = {}
    for nk in n_keys:
        arm_keys = [
            ak for ak in seed_reports[0]["fewshot_adaptation_matrix"][nk]["arms"].keys()
            if all(ak in sr["fewshot_adaptation_matrix"][nk]["arms"] for sr in seed_reports)
        ]
        matrix_agg[nk] = {"arms": {}, "contrasts": {}}
        for ak in arm_keys:
            step_keys = list(seed_reports[0]["fewshot_adaptation_matrix"][nk]["arms"][ak].keys())
            matrix_agg[nk]["arms"][ak] = {}
            for sk in step_keys:
                matrix_agg[nk]["arms"][ak][sk] = {
                    "arc_gain_pp": _mean_sd([sr["fewshot_adaptation_matrix"][nk]["arms"][ak][sk]["arc_gain_pp"] for sr in seed_reports]),
                    "test_ppl_rel_delta_pct": _mean_sd([sr["fewshot_adaptation_matrix"][nk]["arms"][ak][sk]["test_ppl_rel_delta_pct"] for sr in seed_reports]),
                }
                if all("obqa_gain_pp" in sr["fewshot_adaptation_matrix"][nk]["arms"][ak][sk] for sr in seed_reports):
                    matrix_agg[nk]["arms"][ak][sk]["obqa_gain_pp"] = _mean_sd(
                        [sr["fewshot_adaptation_matrix"][nk]["arms"][ak][sk]["obqa_gain_pp"] for sr in seed_reports]
                    )

        contrast_keys = [
            ck for ck in seed_reports[0]["fewshot_adaptation_matrix"][nk]["contrasts"].keys()
            if all(ck in sr["fewshot_adaptation_matrix"][nk]["contrasts"] for sr in seed_reports)
        ]
        for ck in contrast_keys:
            matrix_agg[nk]["contrasts"][ck] = {
                "diff_pp": _mean_sd([sr["fewshot_adaptation_matrix"][nk]["contrasts"][ck]["diff_pp"] for sr in seed_reports]),
                "per_seed_mcnemar_p": [sr["fewshot_adaptation_matrix"][nk]["contrasts"][ck]["mcnemar_exact_p"] for sr in seed_reports],
            }

    return {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "host": seed_reports[0]["host"],
        "step0_ridge_rank_sweep": step0_agg,
        "cached_vs_uncached_icl": cached_agg,
        "fewshot_adaptation_matrix": matrix_agg,
    }


def _run_seed(
    args: argparse.Namespace,
    seed: int,
    bench: Dict[str, Any],
    train_anchors: List[str],
    val_anchors: List[str],
    null_anchors: List[str],
    locked_lrs: Optional[Dict[str, float]],
    run_id: str,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    import torch
    from transformers import AutoTokenizer
    from src.anchors import harvest_residual_states
    from src.canonicalize import fold_multi_zone_canonicalization, fold_rmsnorm_gains, get_hidden_size, load_causal_lm
    from src.config import set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
    from src.gate4_plasmid import ZeroShotPlasmidGraft, harvest_mlp_output_median_rms
    from src.mamba_triton_kernels import enable_optimized_mamba_kernels
    from src.phase1_channel_attribution import build_two_rule_conflict_benchmark, make_rule_view
    from src.real_benchmarks import (
        build_disjoint_train_dev_splits,
        evaluate_mcq_benchmark,
        format_fewshot_prefix,
        harvest_mcq_plasmid_dataset,
        paired_bootstrap_ci_and_mcnemar,
        train_mcq_contrastive_lora,
        train_real_skill_plasmid_bank,
    )
    from src.ridge_lora_transfer import (
        FrozenPriorSublayerHooks,
        benchmark_optimized_latency,
        build_lowrank_ridge_bank,
        build_nested_fewshot_subsets,
        evaluate_mamba_cached_prefix_5shot_icl,
        precompute_null_anchor_targets,
    )
    from scripts.run_phase5_6_transfer_adaptation_7b import _reparameterize_donor_plasmid_for_host_space
    from scripts.run_phase6_remediation_7b import evaluate_cached_prefix_5shot_icl

    t_seed = time.time()
    set_global_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_layers_a = list(SPARSE_6_A)
    is_mamba = args.host == "mamba"
    host_path = args.model_mamba if is_mamba else args.model_b
    assert host_path and Path(host_path).exists(), f"Missing host checkpoint for host={args.host}: {host_path}"
    layer_map = MAMBA_SPARSE6_MAP if is_mamba else MISTRAL_SPARSE6_MAP
    alpha_graft = 2.0 if is_mamba else 1.5

    arc_test = bench["arc_challenge_test"]
    obqa_test = bench["openbookqa_test"]
    heldout_qs = [str(x["question"]) for x in arc_test] + [str(x["question"]) for x in obqa_test]
    sci_train, sci_dev = build_disjoint_train_dev_splits(
        bench["arc_challenge_train"], bench["sciq_train"], held_out_questions=heldout_qs, seed=seed
    )
    dev_lr_subset = sci_dev[: args.dev_eval_items]
    nested_subsets = build_nested_fewshot_subsets(sci_train, sizes=args.fewshot_sizes, seed=seed)
    fewshot_arms_splits: List[Tuple[str, Dict[str, Any]]] = [
        (f"N_{sz}", nested_subsets[sz]) for sz in sorted(nested_subsets.keys())
    ]
    if args.include_full:
        fewshot_arms_splits.append(("full", {"size": len(sci_train), "items": sci_train, "sha256": "full_split"}))
    fixed_5shot_prefix = format_fewshot_prefix(sci_train[:5], k=5)

    # -------------------------------------------------------------------------
    # STEP 1: Donor Llama-3.1-8B -> Off-Policy Blind Closed-Form Ridge (Primary!)
    # -------------------------------------------------------------------------
    print(f"\n=== SEED {seed} | Host={args.host} | STEP 1: Donor Llama-3.1-8B ===", flush=True)
    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token

    m_a = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(m_a)
    d_model = get_hidden_size(m_a)
    a_tr = harvest_residual_states(m_a, tok_a, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_a = harvest_mlp_output_median_rms(m_a, tok_a, val_anchors[:256], target_layers_a, batch_size=args.harvest_batch_size)
    anchor_mu_a = {l: a_tr[l].float().mean(dim=0) for l in target_layers_a}

    t_acq = time.time()
    peft_sci, _ = train_mcq_contrastive_lora(
        m_a, tok_a, sci_train, target_layers=target_layers_a, r=16, lora_alpha=32,
        lr=2e-4, max_steps=args.donor_steps, grad_accum_items=8, seed=seed,
    )
    ds_sci_off = harvest_mcq_plasmid_dataset(
        peft_sci, tok_a, sci_train, null_anchors, target_layers_a, anchor_mu_a,
        max_task_items=1800, batch_size=32, seed=seed, on_policy=False,
    )
    ridge_sci_a = _fit_ridge_bank_from_dataset(ds_sci_off, target_layers_a, d_model, args.ridge_lambda, device)
    ridge_acq_sec = round(time.time() - t_acq, 2)
    del peft_sci, m_a
    _free_cuda()

    topk_ablation_a: Optional[Dict[int, Any]] = None
    topk_acq_sec: Optional[float] = None
    if args.run_topk_ablation and seed == args.seeds[0]:
        t_tk = time.time()
        topk_ablation_a, _ = train_real_skill_plasmid_bank(
            ds_sci_off, d_model=d_model, wiener_filters=None, noise_mode="universal", oof_residuals=None,
            d_latent=args.d_latent, k=args.topk, steps=args.plasmid_steps, lr=3e-3, batch_size=256,
            null_weight=0.5, device=device, seed=seed,
        )
        topk_acq_sec = round(time.time() - t_tk, 2)
    del ds_sci_off
    _free_cuda()

    # Wrong-Task Donor (Rule A from two-rule benchmark) -> Closed-Form Ridge
    two_rule = build_two_rule_conflict_benchmark(seed=seed, multi_token=True)
    m_w = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(m_w)
    peft_w, _ = train_mcq_contrastive_lora(
        m_w, tok_a, make_rule_view(two_rule["train"], "A"), target_layers=target_layers_a, r=16, lora_alpha=32,
        lr=2e-4, max_steps=args.wrong_donor_steps, grad_accum_items=8, seed=seed,
    )
    ds_wrong_off = harvest_mcq_plasmid_dataset(
        peft_w, tok_a, make_rule_view(two_rule["train"], "A"), null_anchors, target_layers_a, anchor_mu_a,
        max_task_items=360, batch_size=32, seed=seed, on_policy=False,
    )
    ridge_wrong_a = _fit_ridge_bank_from_dataset(ds_wrong_off, target_layers_a, d_model, args.ridge_lambda, device)
    del peft_w, m_w, ds_wrong_off
    _free_cuda()

    # -------------------------------------------------------------------------
    # STEP 2: Canonicalize Host (`Mistral-7B-v0.3` or `Falcon-Mamba-7B`)
    # -------------------------------------------------------------------------
    print(f"\n=== SEED {seed} | STEP 2: Canonicalize Host ({args.host}) ===", flush=True)
    tok_b = AutoTokenizer.from_pretrained(host_path, local_files_only=args.local_files_only)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    wt_all = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_test_chunks + 8, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file)
    wt_dev = wt_all[:8]
    wt_test = wt_all[8 : 8 + args.wikitext_test_chunks]

    canon_host = load_causal_lm(host_path, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    mamba_kernel_info = enable_optimized_mamba_kernels(canon_host) if is_mamba else {"backend": "sdpa_transformer"}
    if is_mamba:
        print(f"  [Mamba Kernels] backend={mamba_kernel_info}", flush=True)
    fold_rmsnorm_gains(canon_host)
    b_tr = harvest_residual_states(canon_host, tok_b, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    target_host_layers = [layer_map[la] for la in target_layers_a]
    med_rms_b = harvest_mlp_output_median_rms(canon_host, tok_b, val_anchors[:256], target_host_layers, batch_size=args.harvest_batch_size)

    if is_mamba:
        zone_defs = [(34, 40, [12]), (40, 50, [16, 20]), (50, 64, [24, 28, 31])]
    else:
        zone_defs = [(12, 16, [12, 13, 14, 15]), (16, 24, list(range(16, 24))), (24, 32, list(range(24, 32)))]

    z_rots = []
    for _sb, _eb, z_las in zone_defs:
        cov = torch.zeros((d_model, d_model), dtype=torch.float32)
        for la in z_las:
            lb = layer_map[la] if la in layer_map else la
            cov += (b_tr[lb].float() - b_tr[lb].float().mean(0, keepdim=True)).T @ (a_tr[la].float() - a_tr[la].float().mean(0, keepdim=True))
        U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
        z_rots.append((U @ Vt).contiguous())
    fold_multi_zone_canonicalization(canon_host, [(sb, Rz.T.contiguous()) for (sb, _, _), Rz in zip(zone_defs, z_rots)], apply_rmsnorm_fold=False)

    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)
    pm_in, pm_out, mu_b, s_in, rho = {}, {}, {}, {}, {}
    for la in target_layers_a:
        lb = layer_map[la]
        pm_d = fit_affine_procrustes(a_tr[la], b_tr[lb], fast_fp32=True, scale_mode="median_rms")
        if is_mamba:
            zi = 0 if lb < 40 else (1 if lb < 50 else 2)
        else:
            zi = 0 if lb < 16 else (1 if lb < 24 else 2)
        mu_bc = (pm_d.mu_B.float().cpu() @ z_rots[zi]).contiguous()
        mu_b[lb] = mu_bc
        s_in[la] = float(pm_d.s)
        rho[la] = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        pm_in[la] = ProcrustesMap(R=eye_d, s=s_in[la], mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_bc)
        pm_out[la] = ProcrustesMap(R=eye_d, s=rho[la], mu_A=zero_d, mu_B=zero_d)
    del a_tr, b_tr
    _free_cuda()

    # Precompute base sublayer targets on short unlabeled SQuAD anchors for UNIFORM null_reg across ALL arms!
    null_batches = precompute_null_anchor_targets(canon_host, tok_b, null_anchors[:64], target_host_layers, batch_size_seqs=2, max_length=64)

    # Host Zero-Strength Base & Cached / Uncached 5-Shot ICL
    base_arc = evaluate_mcq_benchmark(canon_host, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_obqa = evaluate_mcq_benchmark(canon_host, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_dev_ppl = evaluate_wikitext2_ppl(canon_host, tok_b, precomputed_chunks=wt_dev, batch_size=8)
    base_test_ppl = evaluate_wikitext2_ppl(canon_host, tok_b, precomputed_chunks=wt_test, batch_size=8)

    t0 = time.time()
    uncached_5s = evaluate_mcq_benchmark(canon_host, tok_b, arc_test, fewshot_prefix=fixed_5shot_prefix, batch_size=min(32, args.eval_batch_size), max_length=1024, return_item_correct=True)
    uncached_ms = round(1000.0 * (time.time() - t0) / len(arc_test), 2)
    if is_mamba:
        cached_5s = evaluate_mamba_cached_prefix_5shot_icl(canon_host, tok_b, arc_test, fixed_5shot_prefix, batch_size=min(32, args.eval_batch_size))
    else:
        cached_5s = evaluate_cached_prefix_5shot_icl(canon_host, tok_b, arc_test, fixed_5shot_prefix, batch_size=min(32, args.eval_batch_size))
    shadow_agree = sum(1 for a, b in zip(uncached_5s["item_correct_norm"], cached_5s["item_correct_norm"]) if a == b) / len(arc_test)
    uncached_vs = paired_bootstrap_ci_and_mcnemar(uncached_5s["item_correct_norm"], base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed)
    cached_vs = paired_bootstrap_ci_and_mcnemar(cached_5s["item_correct_norm"], base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed)

    # -------------------------------------------------------------------------
    # STEP 3: Step-0 Ridge Rank Sweep + TopK Ablation + Latency Benchmark
    # -------------------------------------------------------------------------
    ridge_banks_by_rank: Dict[int, Dict[int, Any]] = {}
    step0_sweep: Dict[str, Any] = {}
    step0_items_by_rank: Dict[int, List[int]] = {}
    for rk in RIDGE_RANK_SWEEP:
        eff_r = min(int(rk), d_model)
        rb = build_lowrank_ridge_bank(ridge_sci_a, layer_map, mu_b, s_in, rho, rank=eff_r, alpha_scale=alpha_graft)
        ridge_banks_by_rank[eff_r] = rb
        with FrozenPriorSublayerHooks(canon_host, rb):
            ar = evaluate_mcq_benchmark(canon_host, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
            obr = evaluate_mcq_benchmark(canon_host, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
            pr = evaluate_wikitext2_ppl(canon_host, tok_b, precomputed_chunks=wt_test, batch_size=8)
        avs = paired_bootstrap_ci_and_mcnemar(ar["item_correct_norm"], base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed)
        ovs = paired_bootstrap_ci_and_mcnemar(obr["item_correct_norm"], base_obqa["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed)
        key = "full" if eff_r >= d_model else f"rank_{eff_r}"
        step0_items_by_rank[eff_r] = list(ar["item_correct_norm"])
        step0_sweep[key] = {
            "rank": eff_r,
            "arc_acc_norm": ar["acc_norm"],
            "arc_gain_pp": avs["diff_pp"],
            "arc_ci95_pp": [avs["ci95_low_pp"], avs["ci95_high_pp"]],
            "arc_mcnemar_p": avs["mcnemar_exact_p"],
            "obqa_acc_norm": obr["acc_norm"],
            "obqa_gain_pp": ovs["diff_pp"],
            "test_ppl_rel_delta_pct": round((pr - base_test_ppl) / max(base_test_ppl, 1e-8) * 100.0, 3),
            "vs_cached_5shot": paired_bootstrap_ci_and_mcnemar(ar["item_correct_norm"], cached_5s["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed),
        }
        print(f"  [Step-0 Ridge {key}] ARC={avs['diff_pp']:+.2f}pp | OBQA={ovs['diff_pp']:+.2f}pp | PPL={step0_sweep[key]['test_ppl_rel_delta_pct']:+.2f}%", flush=True)

    topk_host_bank: Optional[Dict[int, Any]] = None
    topk_step0_summary: Optional[Dict[str, Any]] = None
    if topk_ablation_a is not None:
        topk_host_bank = {
            layer_map[la]: _reparameterize_donor_plasmid_for_host_space(topk_ablation_a[la], mu_b[layer_map[la]], s_in[la], rho[la], alpha_scale=alpha_graft)
            for la in target_layers_a
        }
        with ZeroShotPlasmidGraft(canon_host, topk_ablation_a, layer_map, pm_in, alpha=alpha_graft, procrustes_maps_out=pm_out):
            ar_tk = evaluate_mcq_benchmark(canon_host, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
            obr_tk = evaluate_mcq_benchmark(canon_host, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
            pr_tk = evaluate_wikitext2_ppl(canon_host, tok_b, precomputed_chunks=wt_test, batch_size=8)
        avs_tk = paired_bootstrap_ci_and_mcnemar(ar_tk["item_correct_norm"], base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed)
        ovs_tk = paired_bootstrap_ci_and_mcnemar(obr_tk["item_correct_norm"], base_obqa["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed)
        topk_step0_summary = {
            "arc_gain_pp": avs_tk["diff_pp"],
            "obqa_gain_pp": ovs_tk["diff_pp"],
            "test_ppl_rel_delta_pct": round((pr_tk - base_test_ppl) / max(base_test_ppl, 1e-8) * 100.0, 3),
            "ridge_full_vs_topk": paired_bootstrap_ci_and_mcnemar(step0_items_by_rank[d_model], ar_tk["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed),
            "ridge_r64_vs_topk": paired_bootstrap_ci_and_mcnemar(step0_items_by_rank[min(args.ridge_rank, d_model)], ar_tk["item_correct_norm"], n_boot=args.n_bootstrap, seed=seed),
        }

    latency_bench: Optional[Dict[str, Any]] = None
    if args.run_latency_bench and seed == args.seeds[0]:
        latency_bench = benchmark_optimized_latency(
            canon_host=canon_host,
            tokenizer=tok_b,
            probe_items=arc_test[: args.latency_probe_items],
            fewshot_prefix=fixed_5shot_prefix,
            is_mamba=is_mamba,
            ridge_full_bank=ridge_banks_by_rank[d_model],
            ridge_lowrank_bank=ridge_banks_by_rank[min(args.ridge_rank, d_model)],
            topk_bank=topk_ablation_a,
            layer_map=layer_map,
            pm_in=pm_in,
            pm_out=pm_out,
            alpha_graft=alpha_graft,
            batch_size=min(32, args.eval_batch_size),
            repeats=3,
        )

    # Primary adaptation prior (default rank-64 SVD Ridge) & Wrong-task prior
    primary_ridge_prior = ridge_banks_by_rank[min(args.ridge_rank, d_model)]
    wrong_ridge_prior = build_lowrank_ridge_bank(ridge_wrong_a, layer_map, mu_b, s_in, rho, rank=min(args.ridge_rank, d_model), alpha_scale=alpha_graft)

    # -------------------------------------------------------------------------
    # STEP 4: Per-Arm Dev LR Selection (Locked on `seed == seeds[0]`)
    # -------------------------------------------------------------------------
    arm_list = list(PRIMARY_ARMS)
    if topk_host_bank is not None:
        arm_list.append("frozen_topk_plus_native_lora")

    selected_lrs: Dict[str, float] = {}
    lr_selection_log: Dict[str, Any] = {}
    if locked_lrs is not None:
        selected_lrs = {k: float(v) for k, v in locked_lrs.items()}
    else:
        pilot_subset = nested_subsets[min(32, max(nested_subsets.keys()))]["items"]
        for arm_name in arm_list:
            cands = []
            for cand_lr in LR_GRID:
                def _dev_eval_fn(model_obj, _st):
                    dr = evaluate_mcq_benchmark(model_obj, tok_b, dev_lr_subset, batch_size=args.eval_batch_size, return_item_correct=True)
                    dp = evaluate_wikitext2_ppl(model_obj, tok_b, precomputed_chunks=wt_dev, batch_size=8)
                    dp_rel = (dp - base_dev_ppl) / max(base_dev_ppl, 1e-8) * 100.0
                    return {"arc_items": dr["item_correct_norm"], "summary": {"dev_acc_norm": dr["acc_norm"], "dev_ppl_rel_pct": round(dp_rel, 3)}}

                canon_host, p_curve, _ = _run_uniform_arm_curve(
                    canon_host, tok_b, arm_name, pilot_subset, dev_lr_subset, obqa_test, wt_dev,
                    base_arc["item_correct_norm"], base_obqa["item_correct_norm"], base_test_ppl,
                    target_host_layers, d_model, primary_ridge_prior, wrong_ridge_prior, topk_host_bank,
                    mu_b, null_batches, lr=cand_lr, checkpoints=[args.dev_pilot_steps], obqa_steps=[],
                    ridge_rank=args.ridge_rank, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                    null_reg_weight=args.null_reg_weight, eval_batch_size=args.eval_batch_size,
                    n_bootstrap=100, seed=seed, eval_fn_override=_dev_eval_fn,
                )
                row = p_curve[f"step_{args.dev_pilot_steps}"]
                cands.append({
                    "lr": cand_lr,
                    "dev_acc_norm": row["dev_acc_norm"],
                    "dev_ppl_rel_pct": row["dev_ppl_rel_pct"],
                    "within_ppl_guardrail": bool(row["dev_ppl_rel_pct"] <= 15.0),
                })
            safe = [c for c in cands if c["within_ppl_guardrail"]]
            best = max(safe, key=lambda c: c["dev_acc_norm"]) if safe else min(cands, key=lambda c: c["dev_ppl_rel_pct"])
            selected_lrs[arm_name] = float(best["lr"])
            lr_selection_log[arm_name] = {"selected_lr": float(best["lr"]), "candidates": cands}
            print(f"  [Dev LR Select] {arm_name} -> lr={best['lr']} (dev_acc={best['dev_acc_norm']*100:.2f}%, dev_ppl={best['dev_ppl_rel_pct']:+.2f}%)", flush=True)

    # -------------------------------------------------------------------------
    # STEP 5: Few-Shot x Step Adaptation Matrix (Sharing Step-0 Across N!)
    # -------------------------------------------------------------------------
    step0_arm_cache: Dict[str, Dict[str, Any]] = {}
    fewshot_matrix: Dict[str, Any] = {}
    for n_label, sub_meta in fewshot_arms_splits:
        print(f"\n  --- Few-Shot Split: {n_label} (size={sub_meta['size']}, sha={sub_meta['sha256']}) ---", flush=True)
        arms_to_run = list(PRIMARY_ARMS)
        if topk_host_bank is not None and n_label in ("N_32", "full"):
            arms_to_run.append("frozen_topk_plus_native_lora")

        split_curves: Dict[str, Any] = {}
        split_items: Dict[str, Dict[int, List[int]]] = {}
        for arm_name in arms_to_run:
            canon_host, curve, item_map = _run_uniform_arm_curve(
                canon_host, tok_b, arm_name, sub_meta["items"], arc_test, obqa_test, wt_test,
                base_arc["item_correct_norm"], base_obqa["item_correct_norm"], base_test_ppl,
                target_host_layers, d_model, primary_ridge_prior, wrong_ridge_prior, topk_host_bank,
                mu_b, null_batches, lr=selected_lrs[arm_name], checkpoints=args.checkpoints,
                obqa_steps=args.obqa_steps, ridge_rank=args.ridge_rank, lora_r=args.lora_r,
                lora_alpha=args.lora_alpha, null_reg_weight=args.null_reg_weight,
                eval_batch_size=args.eval_batch_size, n_bootstrap=args.n_bootstrap, seed=seed,
                step0_cache=step0_arm_cache.get(arm_name),
            )
            if arm_name not in step0_arm_cache and 0 in item_map:
                step0_arm_cache[arm_name] = {"summary": dict(curve["step_0"]), "arc_items": list(item_map[0])}
            split_curves[arm_name] = curve
            split_items[arm_name] = item_map

        contrasts: Dict[str, Any] = {}
        for ckpt in sorted(int(c) for c in args.checkpoints if int(c) > 0):
            contrasts[f"frozen_ridge_lora_vs_scratch_step{ckpt}"] = paired_bootstrap_ci_and_mcnemar(
                split_items["frozen_ridge_plus_native_lora"][ckpt], split_items["native_lora_scratch"][ckpt], n_boot=args.n_bootstrap, seed=seed
            )
            contrasts[f"frozen_ridge_lora_vs_wrong_step{ckpt}"] = paired_bootstrap_ci_and_mcnemar(
                split_items["frozen_ridge_plus_native_lora"][ckpt], split_items["wrong_ridge_plus_native_lora"][ckpt], n_boot=args.n_bootstrap, seed=seed
            )
            contrasts[f"ridge_svd_vs_lowrank_scratch_step{ckpt}"] = paired_bootstrap_ci_and_mcnemar(
                split_items["ridge_svd_lora_direct"][ckpt], split_items["lowrank_resid_scratch"][ckpt], n_boot=args.n_bootstrap, seed=seed
            )
        if 5 in split_items["frozen_ridge_plus_native_lora"] and 50 in split_items["native_lora_scratch"]:
            contrasts["frozen_ridge_lora_step5_vs_scratch_step50"] = paired_bootstrap_ci_and_mcnemar(
                split_items["frozen_ridge_plus_native_lora"][5], split_items["native_lora_scratch"][50], n_boot=args.n_bootstrap, seed=seed
            )

        fewshot_matrix[n_label] = {
            "n_examples": sub_meta["size"],
            "subset_sha256": sub_meta["sha256"],
            "arms": split_curves,
            "contrasts": contrasts,
        }

    del canon_host
    _free_cuda()

    seed_report = {
        "seed": seed,
        "host": args.host,
        "mamba_kernel_info": mamba_kernel_info,
        "wall_time_sec": round(time.time() - t_seed, 2),
        "ridge_acquisition_sec": ridge_acq_sec,
        "topk_ablation_acquisition_sec": topk_acq_sec,
        "zero_strength_base": {"arc": base_arc["acc_norm"], "obqa": base_obqa["acc_norm"], "test_ppl": round(base_test_ppl, 4)},
        "uncached_5shot_icl": {"acc_norm": uncached_5s["acc_norm"], "ms_per_item": uncached_ms, "vs_zero": uncached_vs},
        "cached_5shot_icl": {
            "acc_norm": cached_5s["acc_norm"],
            "ms_per_item_cached": cached_5s["ms_per_item_cached"],
            "prefix_prefill_sec": cached_5s["prefix_prefill_sec"],
            "shadow_agreement_with_uncached": round(shadow_agree, 4),
            "vs_zero": cached_vs,
        },
        "step0_ridge_rank_sweep": step0_sweep,
        "step0_topk_ablation": topk_step0_summary,
        "optimized_latency_benchmark": latency_bench,
        "selected_lrs": selected_lrs,
        "lr_selection_on_dev": lr_selection_log,
        "fewshot_adaptation_matrix": fewshot_matrix,
    }
    return seed_report, selected_lrs


def main() -> None:
    args = parse_args()
    from src.config import generate_run_id, save_json_artifact
    from src.research_manifest import build_experiment_manifest

    run_id = generate_run_id()
    if args.aggregate_only:
        assert args.input_jsons, "--aggregate_only requires --input_jsons"
        seed_reports: List[Dict[str, Any]] = []
        for jp in args.input_jsons:
            loaded = json.loads(Path(jp).read_text(encoding="utf-8"))
            if "per_seed" in loaded:
                seed_reports.extend(loaded["per_seed"])
            else:
                seed_reports.append(loaded)
        agg = aggregate_multi_seed_reports(seed_reports)
        out_path = save_json_artifact(
            {"run_id": run_id, "aggregate": agg, "per_seed": seed_reports},
            Path(args.out_dir) / f"next_cycle_{agg['host']}_agg_{run_id}.json",
        )
        print(f"Aggregated {len(seed_reports)} seeds -> {out_path}", flush=True)
        return

    import torch
    from src.real_benchmarks import load_offline_benchmark_suite

    assert args.model_a and args.benchmarks_dir and args.anchors_json and args.wikitext_file, (
        "--model_a, --benchmarks_dir, --anchors_json, --wikitext_file are required"
    )
    t_total = time.time()
    anchors_payload = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
    train_anchors = list(anchors_payload["train_anchors"])[: args.n_train_anchors]
    val_anchors = list(anchors_payload["val_anchors"])[: args.n_val_anchors]
    null_anchors = train_anchors[:2000]
    bench = load_offline_benchmark_suite(Path(args.benchmarks_dir))

    locked_lrs: Optional[Dict[str, float]] = None
    if args.locked_lrs_json:
        p_lr = Path(args.locked_lrs_json)
        raw_lr = p_lr.read_text(encoding="utf-8") if p_lr.is_file() else args.locked_lrs_json
        locked_lrs = {k: float(v) for k, v in json.loads(raw_lr).items()}

    seed_reports = []
    for s in args.seeds:
        rep, chosen = _run_seed(args, int(s), bench, train_anchors, val_anchors, null_anchors, locked_lrs, run_id)
        seed_reports.append(rep)
        if locked_lrs is None:
            locked_lrs = chosen
        save_json_artifact(rep, Path(args.out_dir) / f"next_cycle_{args.host}_seed{s}_{run_id}.json")

    agg = aggregate_multi_seed_reports(seed_reports)
    wall_sec = time.time() - t_total
    manifest = build_experiment_manifest(
        experiment_name=f"next_cycle_ridge_lora_{args.host}",
        phase="Next-Cycle Stage A",
        run_id=run_id,
        config=vars(args),
        seeds=list(args.seeds),
        models={"donor": args.model_a, "host": args.model_mamba if args.host == "mamba" else args.model_b},
        wall_time_sec=wall_sec,
        peak_memory_mb=(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
    )
    out_path = save_json_artifact(
        {"manifest": manifest, "aggregate": agg, "per_seed": seed_reports},
        Path(args.out_dir) / f"next_cycle_{args.host}_{len(args.seeds)}seed_{run_id}.json",
    )
    print(f"\n=== COMPLETED NEXT-CYCLE STAGE A ({args.host}, seeds={args.seeds}) in {wall_sec:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
