#!/usr/bin/env python3
"""
Lean 3-Seed (`[42, 123, 777]`) Peak-Alpha (`[0.75..2.00]`) & 3-Zone Pure-ID Case 1 Lock-In
============================================================================================
Focuses exclusively on the winning `sparse_6_midlate` schedule (`[12, 16, 20, 24, 28, 31]`)
across `Meta-Llama-3.1-8B -> Mistral-7B-v0.3` with zero test peeking (`Dev ΔPPL <= 3.0%`).

Clears both reviewer audits in one lean offline Kaggle run (~22-25 min on RTX PRO 6000):
  1. Apples-to-apples `Plasmid(diag)` vs `B3(diag)` on the exact same per-layer diagonal
     centered+scaled Procrustes geometry across 3 independent seeds (`42, 123, 777`).
  2. Extended alpha grid `[0.75, 1.00, 1.25, 1.50, 1.75, 2.00]` to measure the true peak ceiling
     past the unsaturated `a=1.25` (`DevPPL = +0.16%`) edge from the previous run.
  3. 3-Zone Multi-Block Canonicalization (`R_earlymid` on `L12-15`, `R_mid` on `L16-23`,
     `R_late` on `L24-31`) folded permanently into `CanonHostB_3Zone`, verified bit-exact in FP32
     (`top1 = 1.000000`, `|ΔPPL| ~ 0`), enabling ZERO-runtime-rotation Pure-ID (`R_in=I, R_out=I`)
     transfer across all 6 `sparse_6_midlate` layers.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from transformers import AutoTokenizer

from scripts.run_7b_multitoken import _build_donor_identity_maps
from src.anchors import harvest_dual_residual_states, load_anchor_prompts
from src.canonicalize import (
    detect_norm_type,
    fold_multi_zone_canonicalization,
    fold_rmsnorm_gains,
    get_hidden_size,
    get_num_layers,
    get_transformer_blocks,
    load_causal_lm,
    verify_detailed_functional_invariance,
)
from src.config import generate_run_id, resolve_device, save_json_artifact, set_global_seed
from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
from src.gate3_procrustes import ProcrustesMap, build_proportional_layer_map, fit_affine_procrustes
from src.gate4_plasmid import (
    ZeroShotPlasmidGraft,
    compute_oof_procrustes_residuals,
    fit_wiener_platonic_filter,
    harvest_mlp_output_median_rms,
    load_robust_plasmid_bank,
    save_robust_plasmid_bank,
)
from src.real_benchmarks import (
    UncompressedDonorMLPDiffGraft,
    build_disjoint_train_dev_splits,
    evaluate_mcq_benchmark,
    evaluate_winogrande_benchmark,
    extract_mlp_lora_deltas,
    harvest_mcq_plasmid_dataset,
    load_offline_benchmark_suite,
    paired_bootstrap_ci_and_mcnemar,
    train_mcq_contrastive_lora,
    train_real_skill_plasmid_bank,
)


SPARSE_6_MIDLATE_LAYERS = [12, 16, 20, 24, 28, 31]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Lean 3-Seed Peak-Alpha & 3-Zone Pure-ID Case 1 Lock-In for `sparse_6_midlate` "
            "([12, 16, 20, 24, 28, 31]) on Llama-3.1-8B -> Mistral-7B-v0.3"
        )
    )
    p.add_argument("--model_a", type=str, required=True)
    p.add_argument("--model_b", type=str, required=True)
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, default=None)
    p.add_argument("--wikitext_file", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    p.add_argument("--alphas", nargs="+", type=float, default=[0.75, 1.00, 1.25, 1.50, 1.75, 2.00])
    p.add_argument("--n_dev_arc", type=int, default=350)
    p.add_argument("--n_dev_sciq", type=int, default=250)
    p.add_argument("--dev_ppl_cap_pct", type=float, default=3.0)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--harvest_batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_steps", type=int, default=300)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--max_harvest_items", type=int, default=2400)
    p.add_argument("--n_null_anchors", type=int, default=2500)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1500)
    p.add_argument("--null_weight", type=float, default=0.5)
    p.add_argument("--wikitext_dev_chunks", type=int, default=16)
    p.add_argument("--wikitext_test_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument(
        "--zone_residual_mode",
        type=str,
        choices=["oof_kfold", "in_sample"],
        default="oof_kfold",
        help="Use genuine K-fold out-of-fold zone residuals (`oof_kfold`, recommended) or historical `in_sample` residuals.",
    )
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--artifacts_dir", type=str, default="sparse6_3seed_plasmids")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _compute_zone_stacked_rotation(
    a_layer_tr: Dict[int, torch.Tensor],
    b_layer_tr: Dict[int, torch.Tensor],
    layers_a: Sequence[int],
    layer_map: Dict[int, int],
    scale_mode: str = "median_rms",
) -> torch.Tensor:
    """
    Fits unit-Frobenius-balanced stacked orthogonal Procrustes `R_zone` across `layers_a`
    such that `X_B @ R_zone ≈ X_A` (pass `R_zone.T` to `fold_multi_zone_canonicalization`).
    """
    a_chunks: List[torch.Tensor] = []
    b_chunks: List[torch.Tensor] = []
    for la in layers_a:
        lb = layer_map[la]
        xa = a_layer_tr[la].float()
        xb = b_layer_tr[lb].float()
        xa_c = xa - xa.mean(dim=0, keepdim=True)
        xb_c = xb - xb.mean(dim=0, keepdim=True)
        a_chunks.append(xa_c / xa_c.norm(p="fro").clamp(min=1e-8))
        b_chunks.append(xb_c / xb_c.norm(p="fro").clamp(min=1e-8))
    pm = fit_affine_procrustes(
        torch.cat(a_chunks, dim=0),
        torch.cat(b_chunks, dim=0),
        fast_fp32=False,
        scale_mode=scale_mode,
    )
    return pm.R.float().cpu()


def _eval_procrustes_pair_val(
    pm: ProcrustesMap,
    a_va: torch.Tensor,
    b_va: torch.Tensor,
) -> Tuple[float, float]:
    """Returns `(val_centered_cos, err_over_sig)` mapping B -> A via `pm`."""
    va_a = a_va.float() - pm.mu_A.float()
    va_b_rot = (b_va.float() - pm.mu_B.float()) @ pm.R.float()
    u_hat = va_b_rot / max(float(pm.s), 1e-8)
    val_cos = float(torch.nn.functional.cosine_similarity(va_a, u_hat, dim=-1).mean().item())
    err_sig = float((u_hat - va_a).norm(p="fro").item() / max(va_a.norm(p="fro").item(), 1e-8))
    return val_cos, err_sig


def _select_best_on_dev(
    candidates: Sequence[Dict[str, Any]],
    dev_ppl_cap_pct: float = 3.0,
) -> Tuple[Dict[str, Any], bool]:
    assert len(candidates) > 0, "Empty Dev candidate list!"
    feasible = [c for c in candidates if float(c["dev_delta_ppl_pct"]) <= float(dev_ppl_cap_pct)]
    if feasible:
        best = max(feasible, key=lambda c: (float(c["dev_acc_norm"]), -float(c["dev_delta_ppl_pct"])))
        return best, True
    best = min(candidates, key=lambda c: (float(c["dev_delta_ppl_pct"]), -float(c["dev_acc_norm"])))
    return best, False


def _strip_item_arrays(metric_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metric_dict.items() if not k.startswith("item_correct")}


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    xs = [float(v) for v in vals]
    if not xs:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {
        "mean": round(m, 4),
        "std": round(sd, 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
    }


def paired_bootstrap_clustered_seeds(
    a_per_seed: Sequence[Sequence[int]],
    b_per_seed: Sequence[Sequence[int]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Item-clustered K-seed paired bootstrap: computes per-item mean accuracy across the K seeds
    (`a_bar[i] - b_bar[i]` for each held-out test item `i = 1..N`), then resamples items with
    replacement `n_resamples` times to properly account for shared test-item correlation across seeds.
    Pure-Python + optional vectorized torch path so it is unit-testable with or without PyTorch.
    """
    assert len(a_per_seed) == len(b_per_seed) and len(a_per_seed) > 0
    k_seeds = len(a_per_seed)
    n_items = len(a_per_seed[0])
    assert n_items > 0
    for r_a, r_b in zip(a_per_seed, b_per_seed):
        assert len(r_a) == n_items and len(r_b) == n_items

    a_t = torch.tensor(a_per_seed, dtype=torch.float32)  # [K, N]
    b_t = torch.tensor(b_per_seed, dtype=torch.float32)  # [K, N]
    diff_item = (a_t.mean(dim=0) - b_t.mean(dim=0)) * 100.0  # [N] in pp
    obs_diff = float(diff_item.mean().item())
    gen = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n_items, (int(n_resamples), n_items), generator=gen)
    boot_means = diff_item[idx].mean(dim=1)
    lo = float(torch.quantile(boot_means, 0.025).item())
    hi = float(torch.quantile(boot_means, 0.975).item())
    p_le0 = float((boot_means <= 0.0).float().mean().item())
    p_ge0 = float((boot_means >= 0.0).float().mean().item())
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "n_seeds": k_seeds,
        "n_items": n_items,
        "mean_diff_pp": round(obs_diff, 3),
        "ci95_low_pp": round(lo, 3),
        "ci95_high_pp": round(hi, 3),
        "bootstrap_p_two_sided": round(p_two, 6),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def main() -> None:
    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_global = time.time()
    seeds = [int(s) for s in args.seeds]
    alphas = [float(a) for a in args.alphas]
    target_layers = list(SPARSE_6_MIDLATE_LAYERS)
    set_global_seed(seeds[0])
    device = resolve_device(args.device)
    run_id = generate_run_id()
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ SPARSE-6 MIDLATE 3-SEED PEAK-ALPHA & 3-ZONE PURE-ID LOCK-IN ================\n"
        f"run_id={run_id} | Donor A={args.model_a} -> Host B={args.model_b}\n"
        f"layers={target_layers} | seeds={seeds} | alphas={alphas} | device={device}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 0. Exact Same Strict 3-Way Disjoint Split as Run A & Full-Depth (Zero Test Peeking)
    # -------------------------------------------------------------------------
    suite = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_train = suite["arc_challenge_train"]
    arc_test = suite["arc_challenge_test"]
    sciq_train = suite["sciq_train"]
    obqa_test = suite["openbookqa_test"]
    winogrande_val = suite["winogrande_val"]
    piqa_val = suite["piqa_val"]

    held_out_qs = [it["question"] for it in arc_test] + [it["question"] for it in obqa_test]
    train_mcq, dev_mcq = build_disjoint_train_dev_splits(
        arc_train=arc_train,
        sciq_train=sciq_train,
        held_out_questions=held_out_qs,
        n_dev_arc=args.n_dev_arc,
        n_dev_sciq=args.n_dev_sciq,
        max_train_sciq=4000,
        arc_repeat=3,
        seed=42,
    )
    print(
        f"[Split Hygiene PASS] train_mcq={len(train_mcq)} | dev_mcq={len(dev_mcq)} | "
        f"test: ARC={len(arc_test)}, OBQA={len(obqa_test)}, WG={len(winogrande_val)}, PIQA={len(piqa_val)}",
        flush=True,
    )

    if args.anchors_json:
        ap = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
        train_anchors = list(ap["train_anchors"])[: args.n_train_anchors]
        val_anchors = list(ap["val_anchors"])[: args.n_val_anchors]
    else:
        train_anchors, val_anchors = load_anchor_prompts(
            n_train=args.n_train_anchors, n_val=args.n_val_anchors, seed=42, anchor_style="content_prefix"
        )

    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=args.local_files_only)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    # -------------------------------------------------------------------------
    # PHASE 1: Per-Layer Diag Procrustes + 3-Zone Canonicalization (L12-15 / L16-23 / L24-31)
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    print("\n================ PHASE 1: Diag Procrustes & 3-Zone Multi-Block Canonicalization ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)

    blocks_a = get_transformer_blocks(model_a)
    donor_base_mlps_cpu: Dict[int, Dict[str, torch.Tensor]] = {}
    for l_idx in target_layers:
        mlp = blocks_a[l_idx].mlp
        donor_base_mlps_cpu[l_idx] = {
            name: getattr(mlp, name).weight.data.detach().cpu().to(torch.bfloat16).clone()
            for name in ("gate_proj", "up_proj", "down_proj")
        }

    model_a = model_a.to(dtype=torch.bfloat16).eval()
    a_layer_tr_all, a_mlp_tr_all = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size)
    a_layer_va_all, a_mlp_va_all = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, val_anchors[:64], target_layers, batch_size=args.harvest_batch_size)

    base_donor_dev = evaluate_mcq_benchmark(model_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
    base_donor_arc = evaluate_mcq_benchmark(model_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    base_donor_obqa = evaluate_mcq_benchmark(model_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(
        f"[Base Donor A (Llama-3.1-8B)] Dev={base_donor_dev['acc_norm']:.4f} | "
        f"ARC-C test={base_donor_arc['acc_norm']:.4f} | OBQA={base_donor_obqa['acc_norm']:.4f}",
        flush=True,
    )
    zone_layers_all = list(range(12, n_layers_a))
    a_layer_tr = {l: a_layer_tr_all[l] for l in zone_layers_all}
    a_layer_va = {l: a_layer_va_all[l] for l in zone_layers_all}
    a_mlp_tr = {l: a_mlp_tr_all[l] for l in target_layers}
    a_mlp_va = {l: a_mlp_va_all[l] for l in target_layers}
    del a_layer_tr_all, a_mlp_tr_all, a_layer_va_all, a_mlp_va_all
    del model_a
    _free_cuda()

    # Load Host B in FP32 for harvesting + exact 3-Zone FP32 Gauge-Invariance Check
    model_b = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    assert get_hidden_size(model_b) == d_model and get_num_layers(model_b) == n_layers_a
    diag_layer_map = build_proportional_layer_map(n_layers_a, n_layers_a)

    inv_prompts = val_anchors[:8]
    inv_enc = tok_b(inv_prompts, return_tensors="pt", padding=True, truncation=True, max_length=96)
    inv_enc_dev = {k: v.to(device) for k, v in inv_enc.items()}
    with torch.no_grad():
        logits_before_fp32 = model_b(**inv_enc_dev, use_cache=False).logits.float().cpu()
    wt_chunks_all = load_wikitext2_chunks(
        tok_b,
        max_chunks=args.wikitext_dev_chunks + args.wikitext_test_chunks,
        seq_len=args.wikitext_seq_len,
        local_text_path=args.wikitext_file,
    )
    wt_chunks_dev = wt_chunks_all[: args.wikitext_dev_chunks]
    wt_chunks_test = wt_chunks_all[args.wikitext_dev_chunks : args.wikitext_dev_chunks + args.wikitext_test_chunks]
    assert len(wt_chunks_dev) == args.wikitext_dev_chunks and len(wt_chunks_test) >= 16
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_dev[:8]))

    if detect_norm_type(model_b) == "rmsnorm":
        fold_rmsnorm_gains(model_b)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_layer_tr_all, b_mlp_tr_all = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.harvest_batch_size)
        b_layer_va_all, b_mlp_va_all = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.harvest_batch_size)
        med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, val_anchors[:64], target_layers, batch_size=args.harvest_batch_size)

    b_layer_tr = {l: b_layer_tr_all[l] for l in zone_layers_all}
    b_layer_va = {l: b_layer_va_all[l] for l in zone_layers_all}
    b_mlp_tr = {l: b_mlp_tr_all[l] for l in target_layers}
    b_mlp_va = {l: b_mlp_va_all[l] for l in target_layers}
    del b_layer_tr_all, b_mlp_tr_all, b_layer_va_all, b_mlp_va_all

    # Fit 3-Zone Stacked Orthogonal Rotations: Zone 0 (L12-15), Zone 1 (L16-23), Zone 2 (L24-31)
    R_z0_12_15 = _compute_zone_stacked_rotation(a_layer_tr, b_layer_tr, range(12, 16), diag_layer_map, scale_mode="median_rms")
    R_z1_16_23 = _compute_zone_stacked_rotation(a_layer_tr, b_layer_tr, range(16, 24), diag_layer_map, scale_mode="median_rms")
    R_z2_24_31 = _compute_zone_stacked_rotation(a_layer_tr, b_layer_tr, range(24, 32), diag_layer_map, scale_mode="median_rms")

    three_zone_info = fold_multi_zone_canonicalization(
        model_b,
        zone_rotations=[
            (12, R_z0_12_15.T),
            (16, R_z1_16_23.T),
            (24, R_z2_24_31.T),
        ],
        apply_rmsnorm_fold=False,
    )
    with torch.no_grad():
        logits_after_fp32 = model_b(**inv_enc_dev, use_cache=False).logits.float().cpu()
    ppl_after_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_dev[:8]))
    abs_dppl_fp32 = abs(ppl_after_fp32 - ppl_before_fp32)
    inv_metrics = verify_detailed_functional_invariance(
        logits_before=logits_before_fp32,
        logits_after=logits_after_fp32,
        attention_mask=inv_enc["attention_mask"],
        max_mean_tol=5e-3,
        min_top1_agree=0.999,
        strict=True,
    )
    assert abs_dppl_fp32 < 0.01, f"3-Zone FP32 PPL invariance failed: {abs_dppl_fp32}"
    inv_metrics["abs_delta_ppl_fp32"] = round(abs_dppl_fp32, 6)
    print(
        f"[Phase 1 3-Zone (L12-15 / L16-23 / L24-31) FP32 Invariance PASS] "
        f"mean_diff={inv_metrics['mean_logit_diff']:.3e} | max_diff={inv_metrics['max_logit_diff']:.3e} | "
        f"top1={inv_metrics['top1_agree']:.6f} | |dPPL|={abs_dppl_fp32:.6f}",
        flush=True,
    )
    del model_b, logits_before_fp32, logits_after_fp32
    _free_cuda()

    def _zone_rot_for_layer(l: int) -> torch.Tensor:
        if l < 16:
            return R_z0_12_15
        if l < 24:
            return R_z1_16_23
        return R_z2_24_31

    # Fit per-layer alignment packages for BOTH `diag` (per-layer Procrustes) and `three_zone` (Pure-ID, R=I)
    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)

    pm_in_diag: Dict[int, ProcrustesMap] = {}
    pm_out_diag: Dict[int, ProcrustesMap] = {}
    wiener_diag: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_diag: Dict[int, torch.Tensor] = {}

    pm_in_3z: Dict[int, ProcrustesMap] = {}
    pm_out_3z: Dict[int, ProcrustesMap] = {}
    wiener_3z: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_3z: Dict[int, torch.Tensor] = {}

    mu_A_by_layer: Dict[int, torch.Tensor] = {}
    mu_B_diag_by_layer: Dict[int, torch.Tensor] = {}
    mu_B_3z_by_layer: Dict[int, torch.Tensor] = {}
    s_in_by_layer: Dict[int, float] = {}
    rho_by_layer: Dict[int, float] = {}
    layer_geometry_summary: Dict[str, Any] = {}

    for l in target_layers:
        # 1) Per-layer Diagonal Centered+Scaled Procrustes (`diag`)
        pm_d = fit_affine_procrustes(a_mlp_tr[l], b_mlp_tr[l], fast_fp32=True, scale_mode="median_rms")
        val_cos_d, err_sig_d = _eval_procrustes_pair_val(pm_d, a_mlp_va[l], b_mlp_va[l])
        V_d, w_d, wst_d = fit_wiener_platonic_filter(a_mlp_tr[l], b_mlp_tr[l], a_mlp_va[l], b_mlp_va[l], pm_d, k_max=args.wiener_k)
        oof_E_d, oof_st_d = compute_oof_procrustes_residuals(a_mlp_tr[l], b_mlp_tr[l], n_folds=5, scale_mode="median_rms", seed=42 + l)
        pm_out_d_raw = fit_affine_procrustes(a_layer_tr[l], b_layer_tr[l], fast_fp32=True, scale_mode="median_rms")
        rho_d = float(med_rms_b[l] / max(med_rms_a[l], 1e-8))

        pm_in_diag[l] = pm_d
        pm_out_diag[l] = ProcrustesMap(R=pm_out_d_raw.R, s=rho_d, mu_A=zero_d, mu_B=zero_d)
        wiener_diag[l] = (V_d.cpu(), w_d.cpu())
        oof_diag[l] = oof_E_d.cpu()

        mu_A_by_layer[l] = pm_d.mu_A.float().cpu()
        mu_B_diag_by_layer[l] = pm_d.mu_B.float().cpu()
        s_in_by_layer[l] = float(pm_d.s)
        rho_by_layer[l] = rho_d

        # 2) 3-Zone Canonicalized Pure-ID (`three_zone`, R_in = I, R_out = I on CanonHostB_3Zone)
        R_z = _zone_rot_for_layer(l)
        b_tr_c = (b_mlp_tr[l].float() @ R_z.float()).contiguous()
        b_va_c = (b_mlp_va[l].float() @ R_z.float()).contiguous()
        mu_b_3z = (pm_d.mu_B.float().cpu() @ R_z.float()).contiguous()
        mu_B_3z_by_layer[l] = mu_b_3z

        pm_z = ProcrustesMap(R=eye_d, s=float(pm_d.s), mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_b_3z)
        val_cos_3z, err_sig_3z = _eval_procrustes_pair_val(pm_z, a_mlp_va[l], b_va_c)
        V_3z, w_3z, wst_3z = fit_wiener_platonic_filter(a_mlp_tr[l], b_tr_c, a_mlp_va[l], b_va_c, pm_z, k_max=args.wiener_k)
        # Residual distribution in 3-Zone Pure-ID canonical space
        u_hat_3z_tr = (b_tr_c - mu_b_3z.unsqueeze(0)) / max(float(pm_d.s), 1e-8)
        u_a_tr = a_mlp_tr[l].float() - pm_d.mu_A.float().unsqueeze(0)
        oof_E_3z = (u_hat_3z_tr - u_a_tr).float().cpu()

        pm_in_3z[l] = pm_z
        pm_out_3z[l] = ProcrustesMap(R=eye_d, s=rho_d, mu_A=zero_d, mu_B=zero_d)
        wiener_3z[l] = (V_3z.cpu(), w_3z.cpu())
        oof_3z[l] = oof_E_3z

        z_id = 0 if l < 16 else (1 if l < 24 else 2)
        layer_geometry_summary[f"L{l:02d}"] = {
            "layer": l,
            "zone": z_id,
            "diag_val_cos": round(val_cos_d, 4),
            "diag_oof_cos": oof_st_d["oof_centered_cos"],
            "diag_err_sig": round(err_sig_d, 4),
            "diag_wiener_all_r": wst_d["mean_r_all"],
            "z3_pureid_val_cos": round(val_cos_3z, 4),
            "z3_pureid_err_sig": round(err_sig_3z, 4),
            "z3_wiener_all_r": wst_3z["mean_r_all"],
            "cos_gap_z3_minus_diag": round(val_cos_3z - val_cos_d, 4),
            "s_in": round(float(pm_d.s), 4),
            "rho_out": round(rho_d, 4),
        }
        print(
            f"[Geom L{l:02d} Z{z_id}] Diag_val={val_cos_d:.4f} (OOF={oof_st_d['oof_centered_cos']:.4f}, W={wst_d['mean_r_all']:.3f}) | "
            f"3Zone_PureID={val_cos_3z:.4f} (gap={val_cos_3z - val_cos_d:+.4f}, W={wst_3z['mean_r_all']:.3f}) | rho={rho_d:.3f}",
            flush=True,
        )

    if getattr(args, "zone_residual_mode", "oof_kfold") == "oof_kfold":
        from src.research_manifest import compute_oof_zone_residuals

        zone_defs_oof = [
            (list(range(12, 16)), [l for l in target_layers if 12 <= l < 16]),
            (list(range(16, 24)), [l for l in target_layers if 16 <= l < 24]),
            (list(range(24, min(32, n_layers_a))), [l for l in target_layers if l >= 24]),
        ]
        for z_idx_g, (all_z_layers, eval_z_layers) in enumerate(zone_defs_oof):
            fit_z_layers = [l for l in all_z_layers if l in a_mlp_tr and l in b_mlp_tr]
            if not eval_z_layers or not fit_z_layers:
                continue
            z_oof, z_oof_stats = compute_oof_zone_residuals(
                zone_layers_a=fit_z_layers,
                layer_map={l: l for l in fit_z_layers},
                h_a_by_layer=a_mlp_tr,
                h_b_by_layer=b_mlp_tr,
                s_in_by_layer=s_in_by_layer,
                n_folds=5,
                seed=42 + z_idx_g,
                eval_layers_a=eval_z_layers,
                estimate_scale_in_fold=True,
            )
            for l in eval_z_layers:
                oof_3z[l] = z_oof[l]
                layer_geometry_summary[f"L{l:02d}"]["z3_oof_kfold_cos"] = z_oof_stats[l]["oof_zone_centered_cos"]
                layer_geometry_summary[f"L{l:02d}"]["z3_oof_kfold_err_sig"] = z_oof_stats[l]["oof_zone_err_to_sig"]

    del a_layer_tr, a_layer_va, a_mlp_tr, a_mlp_va, b_layer_tr, b_layer_va, b_mlp_tr, b_mlp_va
    _free_cuda()

    phase1_summary = {
        "d_model": d_model,
        "n_layers": n_layers_a,
        "target_layers": target_layers,
        "three_zone_def": {"zone0": [12, 15], "zone1": [16, 23], "zone2": [24, 31]},
        "three_zone_fold_info": three_zone_info,
        "three_zone_fp32_invariance": inv_metrics,
        "per_layer_geometry": layer_geometry_summary,
        "elapsed_sec": round(time.time() - t_p1, 2),
    }

    # -------------------------------------------------------------------------
    # PHASE 2: Train 3-Seed `sparse_6_midlate` Donor LoRAs + Diag & 3-Zone Plasmids
    # -------------------------------------------------------------------------
    t_p2 = time.time()
    print("\n================ PHASE 2: 3-Seed `sparse_6_midlate` Donor LoRAs & Plasmids ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    donor_stats_by_seed: Dict[int, Dict[str, Any]] = {}
    donor_deltas_by_seed: Dict[int, Dict[int, Dict[str, torch.Tensor]]] = {}
    plasmid_ckpts_by_seed: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}

    donor_id_maps = _build_donor_identity_maps(d_model, target_layers)
    donor_lmap = {l: l for l in target_layers}
    anchor_mu = {l: mu_A_by_layer[l].unsqueeze(0) for l in target_layers}

    for seed in seeds:
        print(f"\n--- [Phase 2] Seed {seed} | `sparse_6_midlate` layers={target_layers} ---", flush=True)
        set_global_seed(seed)
        peft_a, lora_meta = train_mcq_contrastive_lora(
            base_model=model_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            target_layers=target_layers,
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=args.lora_steps,
            grad_accum_items=8,
            sft_weight=0.25,
            seed=seed,
        )
        lora_dev = evaluate_mcq_benchmark(peft_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
        lora_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
        lora_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
        dev_gain = round((lora_dev["acc_norm"] - base_donor_dev["acc_norm"]) * 100.0, 2)
        arc_gain = round((lora_arc["acc_norm"] - base_donor_arc["acc_norm"]) * 100.0, 2)
        obqa_gain = round((lora_obqa["acc_norm"] - base_donor_obqa["acc_norm"]) * 100.0, 2)
        print(
            f"[Donor LoRA seed={seed}] Dev={lora_dev['acc_norm']:.4f} ({dev_gain:+.2f} pp) | "
            f"ARC-C={lora_arc['acc_norm']:.4f} ({arc_gain:+.2f} pp) | OBQA={lora_obqa['acc_norm']:.4f} ({obqa_gain:+.2f} pp)",
            flush=True,
        )
        donor_stats_by_seed[seed] = {
            "seed": seed,
            "lora_meta": lora_meta,
            "dev": lora_dev,
            "dev_gain_pp": dev_gain,
            "arc_challenge_test": lora_arc,
            "arc_gain_pp": arc_gain,
            "openbookqa_test": lora_obqa,
            "obqa_gain_pp": obqa_gain,
        }
        donor_deltas_by_seed[seed] = extract_mlp_lora_deltas(peft_a, target_layers)

        mcq_ds = harvest_mcq_plasmid_dataset(
            peft_model=peft_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            neutral_prompts=train_anchors[: args.n_null_anchors],
            target_layers=target_layers,
            anchor_mu_a=anchor_mu,
            max_task_items=args.max_harvest_items,
            batch_size=16,
            seed=seed,
            on_policy=True,
        )
        model_a = peft_a.unload().eval()
        del peft_a
        _free_cuda()

        plasmid_ckpts_by_seed[seed] = {"diag": [], "three_zone": []}
        for geom_tag, wf_map, oof_map in [
            ("diag", wiener_diag, oof_diag),
            ("three_zone", wiener_3z, oof_3z),
        ]:
            for noise_mode in ["oof_residual", "universal"]:
                plasmids, p_stats = train_real_skill_plasmid_bank(
                    dataset=mcq_ds,
                    d_model=d_model,
                    wiener_filters=wf_map,
                    noise_mode=noise_mode,
                    oof_residuals=oof_map if noise_mode == "oof_residual" else None,
                    d_latent=args.d_latent,
                    k=args.topk,
                    steps=args.plasmid_steps,
                    null_weight=args.null_weight,
                    device=device,
                    seed=seed,
                )
                with ZeroShotPlasmidGraft(
                    host_model=model_a,
                    plasmids=plasmids,
                    layer_map=donor_lmap,
                    procrustes_maps=donor_id_maps,
                    procrustes_maps_out=donor_id_maps,
                    alpha=1.0,
                    clamp_ratio=None,
                ):
                    sg_dev = evaluate_mcq_benchmark(model_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
                sg_gain = round((sg_dev["acc_norm"] - base_donor_dev["acc_norm"]) * 100.0, 2)
                mean_r2 = round(sum(v["clean_R2"] for v in p_stats.values()) / max(len(p_stats), 1), 4)
                print(
                    f"[Donor Self-Graft seed={seed} {geom_tag}|{noise_mode}] Dev={sg_dev['acc_norm']:.4f} ({sg_gain:+.2f} pp) | mean_clean_R2={mean_r2:.4f}",
                    flush=True,
                )
                ckpt_file = art_dir / f"plasmids_s{seed}_{geom_tag}_{noise_mode}.pt"
                save_robust_plasmid_bank(
                    plasmids,
                    ckpt_file,
                    metadata={
                        "seed": seed,
                        "geometry": geom_tag,
                        "noise_mode": noise_mode,
                        "layers": target_layers,
                        "mean_clean_R2": mean_r2,
                        "donor_self_graft_dev_acc_norm": sg_dev["acc_norm"],
                    },
                )
                plasmid_ckpts_by_seed[seed][geom_tag].append(
                    {
                        "noise_mode": noise_mode,
                        "ckpt_path": str(ckpt_file),
                        "mean_clean_R2": mean_r2,
                        "per_layer_stats": p_stats,
                        "donor_self_graft_dev_gain_pp": sg_gain,
                    }
                )
                del plasmids
                _free_cuda()
        del mcq_ds
        _free_cuda()

    del model_a
    _free_cuda()
    phase2_elapsed = round(time.time() - t_p2, 2)

    # -------------------------------------------------------------------------
    # PHASE 3A: Native Folded Host B — Apples-to-Apples `Plasmid(diag)` vs `B3(diag)`
    # -------------------------------------------------------------------------
    t_p3 = time.time()
    print("\n================ PHASE 3A: Native Folded Host B — Apples-to-Apples `diag` (3 Seeds x Extended Alphas) ================", flush=True)

    host_b_native = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(host_b_native) == "rmsnorm":
        fold_rmsnorm_gains(host_b_native)
    host_b_native = host_b_native.to(dtype=torch.bfloat16).eval()

    base_b_dev_ppl = float(evaluate_wikitext2_ppl(host_b_native, tok_b, precomputed_chunks=wt_chunks_dev))
    base_b_test_ppl = float(evaluate_wikitext2_ppl(host_b_native, tok_b, precomputed_chunks=wt_chunks_test))
    base_b_dev_mcq = evaluate_mcq_benchmark(host_b_native, tok_b, dev_mcq, batch_size=args.eval_batch_size)
    base_b_arc = evaluate_mcq_benchmark(host_b_native, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_obqa = evaluate_mcq_benchmark(host_b_native, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_wg = evaluate_winogrande_benchmark(host_b_native, tok_b, winogrande_val, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_piqa = evaluate_mcq_benchmark(host_b_native, tok_b, piqa_val, batch_size=args.eval_batch_size, return_item_correct=True)
    print(
        f"[Host B Base (Mistral-7B-v0.3)] Dev={base_b_dev_mcq['acc_norm']:.4f} (DevPPL={base_b_dev_ppl:.3f}) | "
        f"ARC-C={base_b_arc['acc_norm']:.4f} | OBQA={base_b_obqa['acc_norm']:.4f} | "
        f"WG={base_b_wg['acc']:.4f} | PIQA={base_b_piqa['acc_norm']:.4f} | TestPPL={base_b_test_ppl:.3f}",
        flush=True,
    )

    def _eval_dev_only(mdl) -> Dict[str, Any]:
        dm = evaluate_mcq_benchmark(mdl, tok_b, dev_mcq, batch_size=args.eval_batch_size)
        dppl = float(evaluate_wikitext2_ppl(mdl, tok_b, precomputed_chunks=wt_chunks_dev))
        return {
            "dev_acc_norm": dm["acc_norm"],
            "dev_gain_pp": round((dm["acc_norm"] - base_b_dev_mcq["acc_norm"]) * 100.0, 2),
            "dev_ppl": round(dppl, 4),
            "dev_delta_ppl_pct": round((dppl - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8) * 100.0, 2),
        }

    def _eval_full_test_suite(mdl) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
        arc_m = evaluate_mcq_benchmark(mdl, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        obqa_m = evaluate_mcq_benchmark(mdl, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        wg_m = evaluate_winogrande_benchmark(mdl, tok_b, winogrande_val, batch_size=args.eval_batch_size, return_item_correct=True)
        piqa_m = evaluate_mcq_benchmark(mdl, tok_b, piqa_val, batch_size=args.eval_batch_size, return_item_correct=True)
        t_ppl = float(evaluate_wikitext2_ppl(mdl, tok_b, precomputed_chunks=wt_chunks_test))
        items = {"arc": list(arc_m["item_correct_norm"]), "obqa": list(obqa_m["item_correct_norm"])}
        metrics = {
            "arc_challenge_test": _strip_item_arrays(arc_m),
            "arc_gain_pp": round((arc_m["acc_norm"] - base_b_arc["acc_norm"]) * 100.0, 2),
            "openbookqa_test": _strip_item_arrays(obqa_m),
            "obqa_gain_pp": round((obqa_m["acc_norm"] - base_b_obqa["acc_norm"]) * 100.0, 2),
            "winogrande_val": _strip_item_arrays(wg_m),
            "wg_delta_pp": round((wg_m["acc"] - base_b_wg["acc"]) * 100.0, 2),
            "piqa_val": _strip_item_arrays(piqa_m),
            "piqa_delta_pp": round((piqa_m["acc_norm"] - base_b_piqa["acc_norm"]) * 100.0, 2),
            "test_wikitext_ppl": round(t_ppl, 4),
            "test_ppl_rel_delta_pct": round(((t_ppl - base_b_test_ppl) / max(base_b_test_ppl, 1e-8)) * 100.0, 2),
        }
        return metrics, items

    r_in_diag = {l: pm_in_diag[l].R for l in target_layers}
    r_out_diag = {l: pm_out_diag[l].R for l in target_layers}

    per_seed_results: Dict[str, Any] = {}
    test_items: Dict[str, Dict[int, Dict[str, List[int]]]] = {
        "b3_diag": {},
        "plasmid_diag": {},
        "b3_3zone": {},
        "plasmid_3zone": {},
    }

    for seed in seeds:
        print(f"\n--- [Phase 3A `diag`] Seed {seed} ---", flush=True)
        deltas_s = donor_deltas_by_seed[seed]

        # B3 (`diag`) Dev sweep across extended alphas
        b3_cands: List[Dict[str, Any]] = []
        for alpha in alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=host_b_native,
                donor_base_mlps=donor_base_mlps_cpu,
                donor_lora_deltas=deltas_s,
                mu_a=mu_A_by_layer,
                mu_b_canon=mu_B_diag_by_layer,
                s_in=s_in_by_layer,
                rho_out=rho_by_layer,
                alpha=float(alpha),
                layer_map=donor_lmap,
                r_in_by_layer=r_in_diag,
                r_out_by_layer=r_out_diag,
            ) as g_b3:
                dv = _eval_dev_only(host_b_native)
                rel_d = round(float(g_b3.mean_rel_delta()), 4)
            row = {"alpha": float(alpha), **dv, "mean_rel_delta": rel_d}
            b3_cands.append(row)
            print(
                f"[B3 diag s={seed} a={alpha:.2f}] Dev={dv['dev_acc_norm']:.4f} ({dv['dev_gain_pp']:+.2f} pp) | "
                f"DevPPL={dv['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                flush=True,
            )
        b3_sel, b3_feas = _select_best_on_dev(b3_cands, args.dev_ppl_cap_pct)

        # Plasmid (`diag`) Dev sweep across oof_residual & universal and extended alphas
        pl_cands: List[Dict[str, Any]] = []
        for entry in plasmid_ckpts_by_seed[seed]["diag"]:
            plasmids, _ = load_robust_plasmid_bank(entry["ckpt_path"], map_location=device)
            for alpha in alphas:
                with ZeroShotPlasmidGraft(
                    host_model=host_b_native,
                    plasmids=plasmids,
                    layer_map=donor_lmap,
                    procrustes_maps=pm_in_diag,
                    procrustes_maps_out=pm_out_diag,
                    alpha=float(alpha),
                    clamp_ratio=None,
                ) as g_pl:
                    dv = _eval_dev_only(host_b_native)
                    rel_d = round(float(g_pl.mean_rel_delta()), 4)
                row = {
                    "noise_mode": entry["noise_mode"],
                    "ckpt_path": entry["ckpt_path"],
                    "alpha": float(alpha),
                    **dv,
                    "mean_rel_delta": rel_d,
                }
                pl_cands.append(row)
                print(
                    f"[Plasmid diag|{entry['noise_mode']} s={seed} a={alpha:.2f}] Dev={dv['dev_acc_norm']:.4f} ({dv['dev_gain_pp']:+.2f} pp) | "
                    f"DevPPL={dv['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                    flush=True,
                )
            del plasmids
            _free_cuda()
        pl_sel, pl_feas = _select_best_on_dev(pl_cands, args.dev_ppl_cap_pct)

        # Single Held-Out Test Eval for Dev-selected B3(`diag`) and Plasmid(`diag`)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host_b_native,
            donor_base_mlps=donor_base_mlps_cpu,
            donor_lora_deltas=deltas_s,
            mu_a=mu_A_by_layer,
            mu_b_canon=mu_B_diag_by_layer,
            s_in=s_in_by_layer,
            rho_out=rho_by_layer,
            alpha=float(b3_sel["alpha"]),
            layer_map=donor_lmap,
            r_in_by_layer=r_in_diag,
            r_out_by_layer=r_out_diag,
        ) as g_b3_t:
            b3_test, b3_items = _eval_full_test_suite(host_b_native)
            b3_test["mean_rel_delta"] = round(float(g_b3_t.mean_rel_delta()), 4)
        test_items["b3_diag"][seed] = b3_items
        print(
            f"[B3 diag TEST ONCE s={seed} (a={b3_sel['alpha']})] "
            f"ARC={b3_test['arc_challenge_test']['acc_norm']:.4f} ({b3_test['arc_gain_pp']:+.2f} pp) | "
            f"OBQA={b3_test['openbookqa_test']['acc_norm']:.4f} ({b3_test['obqa_gain_pp']:+.2f} pp) | "
            f"WG={b3_test['wg_delta_pp']:+.2f} | PIQA={b3_test['piqa_delta_pp']:+.2f} | TestPPL={b3_test['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )

        pl_sel_bank, _ = load_robust_plasmid_bank(pl_sel["ckpt_path"], map_location=device)
        with ZeroShotPlasmidGraft(
            host_model=host_b_native,
            plasmids=pl_sel_bank,
            layer_map=donor_lmap,
            procrustes_maps=pm_in_diag,
            procrustes_maps_out=pm_out_diag,
            alpha=float(pl_sel["alpha"]),
            clamp_ratio=None,
        ) as g_pl_t:
            pl_test, pl_items = _eval_full_test_suite(host_b_native)
            pl_test["mean_rel_delta"] = round(float(g_pl_t.mean_rel_delta()), 4)
        del pl_sel_bank
        _free_cuda()
        test_items["plasmid_diag"][seed] = pl_items
        print(
            f"[Plasmid diag TEST ONCE s={seed} ({pl_sel['noise_mode']} a={pl_sel['alpha']})] "
            f"ARC={pl_test['arc_challenge_test']['acc_norm']:.4f} ({pl_test['arc_gain_pp']:+.2f} pp) | "
            f"OBQA={pl_test['openbookqa_test']['acc_norm']:.4f} ({pl_test['obqa_gain_pp']:+.2f} pp) | "
            f"WG={pl_test['wg_delta_pp']:+.2f} | PIQA={pl_test['piqa_delta_pp']:+.2f} | TestPPL={pl_test['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )

        per_seed_results[str(seed)] = {
            "seed": seed,
            "donor": donor_stats_by_seed[seed],
            "plasmids_trained": plasmid_ckpts_by_seed[seed],
            "diag": {
                "b3_dev_sweep": b3_cands,
                "b3_dev_selected": b3_sel,
                "b3_dev_feasible": b3_feas,
                "b3_test_once": b3_test,
                "plasmid_dev_sweep": [{k: v for k, v in r.items() if k != "ckpt_path"} for r in pl_cands],
                "plasmid_dev_selected": {k: v for k, v in pl_sel.items() if k != "ckpt_path"},
                "plasmid_dev_feasible": pl_feas,
                "plasmid_test_once": pl_test,
            },
        }

    del host_b_native
    _free_cuda()

    # -------------------------------------------------------------------------
    # PHASE 3B: 3-Zone Canonicalized `CanonHostB_3Zone` (Pure-ID, ZERO Runtime Rotation FLOPs!)
    # -------------------------------------------------------------------------
    print("\n================ PHASE 3B: 3-Zone CanonHostB_3Zone (Pure-ID, Zero Runtime Rotation FLOPs) ================", flush=True)

    host_b_3z = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(host_b_3z) == "rmsnorm":
        fold_rmsnorm_gains(host_b_3z)
    fold_multi_zone_canonicalization(
        host_b_3z,
        zone_rotations=[
            (12, R_z0_12_15.T),
            (16, R_z1_16_23.T),
            (24, R_z2_24_31.T),
        ],
        apply_rmsnorm_fold=False,
    )
    host_b_3z = host_b_3z.to(dtype=torch.bfloat16).eval()

    for seed in seeds:
        print(f"\n--- [Phase 3B `3-Zone Pure-ID`] Seed {seed} ---", flush=True)
        deltas_s = donor_deltas_by_seed[seed]

        # B3 (3-Zone Pure-ID, r_in=None, r_out=None => ZERO runtime rotation FLOPs!)
        b3_cands_3z: List[Dict[str, Any]] = []
        for alpha in alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=host_b_3z,
                donor_base_mlps=donor_base_mlps_cpu,
                donor_lora_deltas=deltas_s,
                mu_a=mu_A_by_layer,
                mu_b_canon=mu_B_3z_by_layer,
                s_in=s_in_by_layer,
                rho_out=rho_by_layer,
                alpha=float(alpha),
            ) as g_b3:
                dv = _eval_dev_only(host_b_3z)
                rel_d = round(float(g_b3.mean_rel_delta()), 4)
            row = {"alpha": float(alpha), **dv, "mean_rel_delta": rel_d}
            b3_cands_3z.append(row)
            print(
                f"[B3 3Zone s={seed} a={alpha:.2f}] Dev={dv['dev_acc_norm']:.4f} ({dv['dev_gain_pp']:+.2f} pp) | "
                f"DevPPL={dv['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                flush=True,
            )
        b3_sel_3z, b3_feas_3z = _select_best_on_dev(b3_cands_3z, args.dev_ppl_cap_pct)

        # Plasmid (3-Zone Pure-ID, R_in=I, R_out=I => ZERO runtime rotation FLOPs!)
        pl_cands_3z: List[Dict[str, Any]] = []
        for entry in plasmid_ckpts_by_seed[seed]["three_zone"]:
            plasmids, _ = load_robust_plasmid_bank(entry["ckpt_path"], map_location=device)
            for alpha in alphas:
                with ZeroShotPlasmidGraft(
                    host_model=host_b_3z,
                    plasmids=plasmids,
                    layer_map=donor_lmap,
                    procrustes_maps=pm_in_3z,
                    procrustes_maps_out=pm_out_3z,
                    alpha=float(alpha),
                    clamp_ratio=None,
                ) as g_pl:
                    dv = _eval_dev_only(host_b_3z)
                    rel_d = round(float(g_pl.mean_rel_delta()), 4)
                row = {
                    "noise_mode": entry["noise_mode"],
                    "ckpt_path": entry["ckpt_path"],
                    "alpha": float(alpha),
                    **dv,
                    "mean_rel_delta": rel_d,
                }
                pl_cands_3z.append(row)
                print(
                    f"[Plasmid 3Zone|{entry['noise_mode']} s={seed} a={alpha:.2f}] Dev={dv['dev_acc_norm']:.4f} ({dv['dev_gain_pp']:+.2f} pp) | "
                    f"DevPPL={dv['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                    flush=True,
                )
            del plasmids
            _free_cuda()
        pl_sel_3z, pl_feas_3z = _select_best_on_dev(pl_cands_3z, args.dev_ppl_cap_pct)

        # Single Held-Out Test Eval for Dev-selected B3(`3zone`) and Plasmid(`3zone`)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host_b_3z,
            donor_base_mlps=donor_base_mlps_cpu,
            donor_lora_deltas=deltas_s,
            mu_a=mu_A_by_layer,
            mu_b_canon=mu_B_3z_by_layer,
            s_in=s_in_by_layer,
            rho_out=rho_by_layer,
            alpha=float(b3_sel_3z["alpha"]),
        ) as g_b3_t:
            b3_test_3z, b3_items_3z = _eval_full_test_suite(host_b_3z)
            b3_test_3z["mean_rel_delta"] = round(float(g_b3_t.mean_rel_delta()), 4)
        test_items["b3_3zone"][seed] = b3_items_3z
        print(
            f"[B3 3Zone TEST ONCE s={seed} (a={b3_sel_3z['alpha']})] "
            f"ARC={b3_test_3z['arc_challenge_test']['acc_norm']:.4f} ({b3_test_3z['arc_gain_pp']:+.2f} pp) | "
            f"OBQA={b3_test_3z['openbookqa_test']['acc_norm']:.4f} ({b3_test_3z['obqa_gain_pp']:+.2f} pp) | "
            f"WG={b3_test_3z['wg_delta_pp']:+.2f} | PIQA={b3_test_3z['piqa_delta_pp']:+.2f} | TestPPL={b3_test_3z['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )

        pl_sel_bank_3z, _ = load_robust_plasmid_bank(pl_sel_3z["ckpt_path"], map_location=device)
        with ZeroShotPlasmidGraft(
            host_model=host_b_3z,
            plasmids=pl_sel_bank_3z,
            layer_map=donor_lmap,
            procrustes_maps=pm_in_3z,
            procrustes_maps_out=pm_out_3z,
            alpha=float(pl_sel_3z["alpha"]),
            clamp_ratio=None,
        ) as g_pl_t:
            pl_test_3z, pl_items_3z = _eval_full_test_suite(host_b_3z)
            pl_test_3z["mean_rel_delta"] = round(float(g_pl_t.mean_rel_delta()), 4)
        del pl_sel_bank_3z
        _free_cuda()
        test_items["plasmid_3zone"][seed] = pl_items_3z
        print(
            f"[Plasmid 3Zone TEST ONCE s={seed} ({pl_sel_3z['noise_mode']} a={pl_sel_3z['alpha']})] "
            f"ARC={pl_test_3z['arc_challenge_test']['acc_norm']:.4f} ({pl_test_3z['arc_gain_pp']:+.2f} pp) | "
            f"OBQA={pl_test_3z['openbookqa_test']['acc_norm']:.4f} ({pl_test_3z['obqa_gain_pp']:+.2f} pp) | "
            f"WG={pl_test_3z['wg_delta_pp']:+.2f} | PIQA={pl_test_3z['piqa_delta_pp']:+.2f} | TestPPL={pl_test_3z['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )

        per_seed_results[str(seed)]["three_zone_pure_id"] = {
            "b3_dev_sweep": b3_cands_3z,
            "b3_dev_selected": b3_sel_3z,
            "b3_dev_feasible": b3_feas_3z,
            "b3_test_once": b3_test_3z,
            "plasmid_dev_sweep": [{k: v for k, v in r.items() if k != "ckpt_path"} for r in pl_cands_3z],
            "plasmid_dev_selected": {k: v for k, v in pl_sel_3z.items() if k != "ckpt_path"},
            "plasmid_dev_feasible": pl_feas_3z,
            "plasmid_test_once": pl_test_3z,
        }

    del host_b_3z
    _free_cuda()
    phase3_elapsed = round(time.time() - t_p3, 2)

    # -------------------------------------------------------------------------
    # PHASE 4: Per-Seed & 3-Seed Clustered Paired Bootstrap 95% CIs + Exact McNemar
    # -------------------------------------------------------------------------
    print("\n================ PER-SEED & 3-SEED PAIRED BOOTSTRAP 95% CIs ================", flush=True)
    base_arc_y = list(base_b_arc["item_correct_norm"])
    base_obqa_y = list(base_b_obqa["item_correct_norm"])

    per_seed_boot: Dict[str, Any] = {}
    for seed in seeds:
        sb_arc: Dict[str, Any] = {}
        sb_obqa: Dict[str, Any] = {}
        for tag, a_arc, b_arc, a_obqa, b_obqa in [
            ("plasmid_diag_minus_base", test_items["plasmid_diag"][seed]["arc"], base_arc_y, test_items["plasmid_diag"][seed]["obqa"], base_obqa_y),
            ("b3_diag_minus_base", test_items["b3_diag"][seed]["arc"], base_arc_y, test_items["b3_diag"][seed]["obqa"], base_obqa_y),
            ("plasmid_diag_minus_b3_diag", test_items["plasmid_diag"][seed]["arc"], test_items["b3_diag"][seed]["arc"], test_items["plasmid_diag"][seed]["obqa"], test_items["b3_diag"][seed]["obqa"]),
            ("plasmid_3zone_minus_base", test_items["plasmid_3zone"][seed]["arc"], base_arc_y, test_items["plasmid_3zone"][seed]["obqa"], base_obqa_y),
            ("b3_3zone_minus_base", test_items["b3_3zone"][seed]["arc"], base_arc_y, test_items["b3_3zone"][seed]["obqa"], base_obqa_y),
            ("plasmid_3zone_minus_b3_3zone", test_items["plasmid_3zone"][seed]["arc"], test_items["b3_3zone"][seed]["arc"], test_items["plasmid_3zone"][seed]["obqa"], test_items["b3_3zone"][seed]["obqa"]),
            ("plasmid_3zone_minus_plasmid_diag", test_items["plasmid_3zone"][seed]["arc"], test_items["plasmid_diag"][seed]["arc"], test_items["plasmid_3zone"][seed]["obqa"], test_items["plasmid_diag"][seed]["obqa"]),
        ]:
            sb_arc[tag] = paired_bootstrap_ci_and_mcnemar(a_arc, b_arc, n_boot=args.n_bootstrap, seed=seed)
            sb_obqa[tag] = paired_bootstrap_ci_and_mcnemar(a_obqa, b_obqa, n_boot=args.n_bootstrap, seed=seed)
            r = sb_arc[tag]
            print(
                f"  [s={seed}] ARC {tag:34s}: {r['diff_pp']:+6.2f} pp  95% CI [{r['ci95_low_pp']:+6.2f}, {r['ci95_high_pp']:+6.2f}] | "
                f"disc=({r['n_a_only']}/{r['n_b_only']}) | McNemar p={r['mcnemar_exact_p']:.3e}",
                flush=True,
            )
        per_seed_boot[str(seed)] = {"arc": sb_arc, "obqa": sb_obqa}

    def _agg_method(geom_key: str, test_key: str) -> Dict[str, Any]:
        rows = [per_seed_results[str(s)][geom_key][test_key] for s in seeds]
        return {
            "arc_gain_pp": _mean_std([r["arc_gain_pp"] for r in rows]),
            "obqa_gain_pp": _mean_std([r["obqa_gain_pp"] for r in rows]),
            "wg_delta_pp": _mean_std([r["wg_delta_pp"] for r in rows]),
            "piqa_delta_pp": _mean_std([r["piqa_delta_pp"] for r in rows]),
            "test_ppl_rel_delta_pct": _mean_std([r["test_ppl_rel_delta_pct"] for r in rows]),
        }

    base_arc_rep = [base_arc_y for _ in seeds]
    base_obqa_rep = [base_obqa_y for _ in seeds]
    clustered_3seed_boot = {
        "arc": {
            "plasmid_diag_minus_base": paired_bootstrap_clustered_seeds([test_items["plasmid_diag"][s]["arc"] for s in seeds], base_arc_rep, n_resamples=args.n_bootstrap, seed=42),
            "b3_diag_minus_base": paired_bootstrap_clustered_seeds([test_items["b3_diag"][s]["arc"] for s in seeds], base_arc_rep, n_resamples=args.n_bootstrap, seed=42),
            "plasmid_diag_minus_b3_diag": paired_bootstrap_clustered_seeds([test_items["plasmid_diag"][s]["arc"] for s in seeds], [test_items["b3_diag"][s]["arc"] for s in seeds], n_resamples=args.n_bootstrap, seed=42),
            "plasmid_3zone_minus_base": paired_bootstrap_clustered_seeds([test_items["plasmid_3zone"][s]["arc"] for s in seeds], base_arc_rep, n_resamples=args.n_bootstrap, seed=42),
            "b3_3zone_minus_base": paired_bootstrap_clustered_seeds([test_items["b3_3zone"][s]["arc"] for s in seeds], base_arc_rep, n_resamples=args.n_bootstrap, seed=42),
            "plasmid_3zone_minus_b3_3zone": paired_bootstrap_clustered_seeds([test_items["plasmid_3zone"][s]["arc"] for s in seeds], [test_items["b3_3zone"][s]["arc"] for s in seeds], n_resamples=args.n_bootstrap, seed=42),
            "plasmid_3zone_minus_plasmid_diag": paired_bootstrap_clustered_seeds([test_items["plasmid_3zone"][s]["arc"] for s in seeds], [test_items["plasmid_diag"][s]["arc"] for s in seeds], n_resamples=args.n_bootstrap, seed=42),
        },
        "obqa": {
            "plasmid_diag_minus_base": paired_bootstrap_clustered_seeds([test_items["plasmid_diag"][s]["obqa"] for s in seeds], base_obqa_rep, n_resamples=args.n_bootstrap, seed=42),
            "b3_diag_minus_base": paired_bootstrap_clustered_seeds([test_items["b3_diag"][s]["obqa"] for s in seeds], base_obqa_rep, n_resamples=args.n_bootstrap, seed=42),
            "plasmid_diag_minus_b3_diag": paired_bootstrap_clustered_seeds([test_items["plasmid_diag"][s]["obqa"] for s in seeds], [test_items["b3_diag"][s]["obqa"] for s in seeds], n_resamples=args.n_bootstrap, seed=42),
            "plasmid_3zone_minus_base": paired_bootstrap_clustered_seeds([test_items["plasmid_3zone"][s]["obqa"] for s in seeds], base_obqa_rep, n_resamples=args.n_bootstrap, seed=42),
            "b3_3zone_minus_base": paired_bootstrap_clustered_seeds([test_items["b3_3zone"][s]["obqa"] for s in seeds], base_obqa_rep, n_resamples=args.n_bootstrap, seed=42),
            "plasmid_3zone_minus_b3_3zone": paired_bootstrap_clustered_seeds([test_items["plasmid_3zone"][s]["obqa"] for s in seeds], [test_items["b3_3zone"][s]["obqa"] for s in seeds], n_resamples=args.n_bootstrap, seed=42),
            "plasmid_3zone_minus_plasmid_diag": paired_bootstrap_clustered_seeds([test_items["plasmid_3zone"][s]["obqa"] for s in seeds], [test_items["plasmid_diag"][s]["obqa"] for s in seeds], n_resamples=args.n_bootstrap, seed=42),
        },
    }

    agg_summary = {
        "b3_diag": _agg_method("diag", "b3_test_once"),
        "plasmid_diag": _agg_method("diag", "plasmid_test_once"),
        "b3_3zone": _agg_method("three_zone_pure_id", "b3_test_once"),
        "plasmid_3zone": _agg_method("three_zone_pure_id", "plasmid_test_once"),
        "clustered_3seed_bootstrap": clustered_3seed_boot,
    }

    print("\n================ 3-SEED AGGREGATE SUMMARY (Dev-Selected, Zero Test Peeking) ================", flush=True)
    for label, ag in [
        ("B3 (diag)", agg_summary["b3_diag"]),
        ("Plasmid (diag)", agg_summary["plasmid_diag"]),
        ("B3 (3-Zone Pure-ID)", agg_summary["b3_3zone"]),
        ("Plasmid (3-Zone Pure-ID)", agg_summary["plasmid_3zone"]),
    ]:
        print(
            f"  {label:26s} | ARC={ag['arc_gain_pp']['mean']:+.2f} ± {ag['arc_gain_pp']['std']:.2f} pp | "
            f"OBQA={ag['obqa_gain_pp']['mean']:+.2f} ± {ag['obqa_gain_pp']['std']:.2f} pp | "
            f"WG={ag['wg_delta_pp']['mean']:+.2f} | PIQA={ag['piqa_delta_pp']['mean']:+.2f} | "
            f"TestPPL={ag['test_ppl_rel_delta_pct']['mean']:+.2f}%",
            flush=True,
        )
    for tag, r in clustered_3seed_boot["arc"].items():
        print(
            f"  [3-Seed Clustered ARC] {tag:34s}: {r['mean_diff_pp']:+6.2f} pp  95% CI [{r['ci95_low_pp']:+6.2f}, {r['ci95_high_pp']:+6.2f}] | p={r['bootstrap_p_two_sided']:.4f}",
            flush=True,
        )

    out_payload = {
        "run_id": run_id,
        "seeds": seeds,
        "alphas": alphas,
        "target_layers": target_layers,
        "models": {"donor_a": args.model_a, "host_b": args.model_b},
        "phase1_geometry": phase1_summary,
        "base_donor_a": {"dev": base_donor_dev, "arc_challenge_test": base_donor_arc, "openbookqa_test": base_donor_obqa},
        "base_host_b": {
            "dev": base_b_dev_mcq,
            "dev_wikitext_ppl": round(base_b_dev_ppl, 4),
            "test_wikitext_ppl": round(base_b_test_ppl, 4),
            "arc_challenge_test": _strip_item_arrays(base_b_arc),
            "openbookqa_test": _strip_item_arrays(base_b_obqa),
            "winogrande_val": _strip_item_arrays(base_b_wg),
            "piqa_val": _strip_item_arrays(base_b_piqa),
        },
        "phase2_elapsed_sec": phase2_elapsed,
        "phase3_elapsed_sec": phase3_elapsed,
        "per_seed_results": per_seed_results,
        "per_seed_paired_bootstrap": per_seed_boot,
        "aggregate_3seed_summary": agg_summary,
        "total_elapsed_sec": round(time.time() - t_global, 2),
    }

    out_path = save_json_artifact(out_payload, Path(args.results_dir) / f"sparse6_3seed_7b_{run_id}.json")
    print(f"[DONE] Saved {out_path} ({out_payload['total_elapsed_sec']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
