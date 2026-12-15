#!/usr/bin/env python3
"""
Single-Pass Controls & Ceilings Audit (Blocks A–D, Offline RTX PRO 6000)
========================================================================
Closes all five methodological audit items before Step 2 (3-Model Hub / GSM8K / Router):

  - Block A: Matched 300-Step Sparse Host-B LoRA Ceiling on Mistral-7B-v0.3
             (3 seeds [42, 123, 777] on exact sparse_6 [12,16,20,24,28,31] MLP layers,
              evaluated at step=5 & step=300, plus full-32L 300-step ceiling on seed=42).
  - Block B: Causally Isolating Denoising vs. Plasmid Distillation on BOTH Hosts
             - Extended low-alpha B3 sweep [0.15, 0.25, 0.40, 0.55, 0.75, 1.00, 1.25, 1.50]
               (no bottom-clipping on either Mistral or Falcon-Mamba, including Mamba sparse_8).
             - B3_raw vs. B3_wiener (same input spectral Wiener filter, NO student fit) vs.
               B3_wiener_topk (same Wiener filter + 6.25% TopK output sparsity matching k=64/1024,
               NO student fit) vs. Zero-Shot Plasmid in identical 3-Zone Pure-ID canonical space.
  - Block C: Direct Causal Test of SSM Residual-Stream Hypothesis on Falcon-Mamba-7B
             - Freeze all 64 Falcon-Mamba mixers completely (RMSNorm-folded exact gauge);
               attach 6 trainable RobustTopKPlasmid(4096, 1024, 64) modules at [34,40,46,50,52,54]
               and train 300 steps directly on Host B (callback_steps=[5, 300]).
  - Block D: Identical-Seed Rerun Variance (seed=42 x 2 consecutive runs: run_a vs run_b)
             on BOTH Mistral and Falcon-Mamba (logging Dev-selected flip + fixed-config
             BF16 drift), PLUS apples-to-apples Mistral vs. Mamba alignment metric dump.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SPARSE_6_MIDLATE = [12, 16, 20, 24, 28, 31]
SPARSE_8_FULLDEPTH = [4, 8, 12, 16, 20, 24, 28, 31]
MISTRAL_SPARSE6_MAP = {l: l for l in SPARSE_6_MIDLATE}
MISTRAL_STACK_MAP = {l: l for l in range(12, 32)}
MAMBA_SPARSE6_MAP = {12: 34, 16: 40, 20: 46, 24: 50, 28: 52, 31: 54}
MAMBA_SPARSE8_MAP = {4: 17, 8: 22, 12: 34, 16: 40, 20: 46, 24: 50, 28: 52, 31: 54}


def summarize_rerun_variance(run_a: Dict[str, Any], run_b: Dict[str, Any]) -> Dict[str, Any]:
    """Pure-logic summary of identical-seed consecutive rerun variance."""
    arc_a = float(run_a["arc_gain_pp"])
    arc_b = float(run_b["arc_gain_pp"])
    obqa_a = float(run_a["obqa_gain_pp"])
    obqa_b = float(run_b["obqa_gain_pp"])
    ppl_a = float(run_a["test_ppl_rel_delta_pct"])
    ppl_b = float(run_b["test_ppl_rel_delta_pct"])
    return {
        "arc_run_a_pp": round(arc_a, 2),
        "arc_run_b_pp": round(arc_b, 2),
        "arc_abs_diff_pp": round(abs(arc_a - arc_b), 2),
        "arc_mean_pp": round(0.5 * (arc_a + arc_b), 2),
        "obqa_run_a_pp": round(obqa_a, 2),
        "obqa_run_b_pp": round(obqa_b, 2),
        "obqa_abs_diff_pp": round(abs(obqa_a - obqa_b), 2),
        "obqa_mean_pp": round(0.5 * (obqa_a + obqa_b), 2),
        "test_ppl_abs_diff_pct": round(abs(ppl_a - ppl_b), 2),
        "bank_flipped": (run_a.get("noise_mode") != run_b.get("noise_mode"))
        if ("noise_mode" in run_a and "noise_mode" in run_b)
        else False,
        "alpha_flipped": (run_a.get("alpha") != run_b.get("alpha"))
        if ("alpha" in run_a and "alpha" in run_b)
        else False,
    }


def _strip_item_arrays(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("item_correct")}


def _select_best_on_dev(
    sweep_rows: List[Dict[str, Any]],
    dev_ppl_cap_pct: float = 3.0,
) -> Tuple[Dict[str, Any], bool]:
    feasible = [r for r in sweep_rows if float(r["dev_delta_ppl_pct"]) <= float(dev_ppl_cap_pct)]
    if feasible:
        best = max(feasible, key=lambda r: (float(r["dev_acc_norm"]), -float(r["dev_delta_ppl_pct"])))
        return best, True
    best = min(sweep_rows, key=lambda r: (float(r["dev_delta_ppl_pct"]), -float(r["dev_acc_norm"])))
    return best, False


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controls & Ceilings Audit (Blocks A–D) on Mistral-7B & Falcon-Mamba-7B")
    p.add_argument("--model_a", type=str, required=True, help="Donor Llama-3.1-8B path")
    p.add_argument("--model_mistral", type=str, required=True, help="Host Mistral-7B-v0.3 path")
    p.add_argument("--model_mamba", type=str, required=True, help="Host Falcon-Mamba-7B path")
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, required=True)
    p.add_argument("--wikitext_file", type=str, required=True)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--mistral_b4_seeds", type=str, default="42,123,777")
    p.add_argument("--audit_seed", type=int, default=42)
    p.add_argument("--b3_raw_alphas", type=str, default="0.15,0.25,0.40,0.55,0.75,1.00,1.25,1.50")
    p.add_argument("--b3_denoised_alphas", type=str, default="0.15,0.25,0.40,0.55,0.75,1.00,1.25,1.50,2.00")
    p.add_argument("--mistral_plasmid_alphas", type=str, default="1.25,1.50,1.75,2.00,2.50")
    p.add_argument("--mamba_plasmid_alphas", type=str, default="1.50,2.00,2.50,3.00,3.50")
    p.add_argument("--n_dev_arc", type=int, default=350)
    p.add_argument("--n_dev_sciq", type=int, default=250)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_dev_chunks", type=int, default=16)
    p.add_argument("--wikitext_test_chunks", type=int, default=32)
    p.add_argument("--wikitext_batch_size", type=int, default=16)
    p.add_argument("--dev_ppl_cap_pct", type=float, default=3.0)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--lora_steps", type=int, default=300)
    p.add_argument("--b4_ref_step", type=int, default=5)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1500)
    p.add_argument("--null_weight", type=float, default=0.5)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--max_harvest_items", type=int, default=2400)
    p.add_argument("--n_null_anchors", type=int, default=2500)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--out_dir", type=str, default="results/controls_ceilings_audit_7b")
    p.add_argument("--artifacts_dir", type=str, default="artifacts/controls_ceilings_audit_7b")
    p.add_argument(
        "--reference_mistral_report",
        type=str,
        default="",
        help="Optional path to a saved 3-seed Mistral JSON report to compute cross-run recovery ratios with provenance (never hard-coded).",
    )
    return p.parse_args()


def _eval_procrustes_pair_val(pmap: Any, a_va: Any, b_va: Any) -> Tuple[float, float]:
    import torch
    import torch.nn.functional as F

    a_c = a_va.float() - pmap.mu_A.float().unsqueeze(0)
    b_hat = ((b_va.float() - pmap.mu_B.float().unsqueeze(0)) / max(float(pmap.s), 1e-8)) @ pmap.R.float()
    cos = float(F.cosine_similarity(b_hat, a_c, dim=-1).mean().item())
    err_sig = float((b_hat - a_c).norm(dim=-1).mean().item() / max(float(a_c.norm(dim=-1).mean().item()), 1e-8))
    return cos, err_sig


def _fit_host_geometry_bundle(
    host_name: str,
    target_layers_a: List[int],
    layer_map: Dict[int, int],
    stack_layer_map: Dict[int, int],
    n_layers_b: int,
    cka_matrix_norm: List[List[float]],
    cka_matrix_out: List[List[float]],
    a_mlp_tr: Dict[int, Any],
    a_mlp_va: Dict[int, Any],
    a_out_tr: Dict[int, Any],
    a_out_va: Dict[int, Any],
    a_sublayer_rms: Dict[int, float],
    b_norm_tr: Dict[int, Any],
    b_norm_va: Dict[int, Any],
    b_out_tr: Dict[int, Any],
    b_out_va: Dict[int, Any],
    b_sublayer_rms: Dict[int, float],
    wiener_k: int,
    n_zones: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fits apples-to-apples per-layer Diag + Multi-Zone Pure-ID geometry & Wiener filters."""
    import torch
    import torch.nn.functional as F
    from scripts.run_mamba_cross_arch_7b import build_three_zone_bounds_for_host_b
    from scripts.run_mamba_stage1a_diag_7b import _build_zone_geometry, build_four_zone_bounds_for_host_b
    from src.gate3_procrustes import fit_affine_procrustes
    from src.gate4_plasmid import compute_oof_procrustes_residuals, fit_wiener_platonic_filter

    mu_a_d: Dict[int, torch.Tensor] = {}
    s_in_d: Dict[int, float] = {}
    rho_out_d: Dict[int, float] = {}
    diag_stats: Dict[str, Dict[str, Any]] = {}
    for la in target_layers_a:
        lb = layer_map[la]
        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_norm_tr[lb], fast_fp32=True, scale_mode="median_rms")
        rho_out = float(b_sublayer_rms[lb] / max(a_sublayer_rms[la], 1e-8))
        mu_a_d[la] = pm_in.mu_A.float().cpu().clone()
        s_in_d[la] = float(pm_in.s)
        rho_out_d[la] = rho_out
        d_cos, d_err = _eval_procrustes_pair_val(pm_in, a_mlp_va[la], b_norm_va[lb])
        V_d, w_d, wst_d = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_norm_tr[lb], a_mlp_va[la], b_norm_va[lb], pm_in, k_max=wiener_k
        )
        # Exact held-out Wiener-filtered cosine in diag space
        u_hat_d = ((b_norm_va[lb].float() - pm_in.mu_B.float().unsqueeze(0)) / max(float(pm_in.s), 1e-8)) @ pm_in.R.float()
        u_a_va = a_mlp_va[la].float() - pm_in.mu_A.float().unsqueeze(0)
        u_dw = ((u_hat_d @ V_d.float()) * w_d.float()) @ V_d.float().T
        d_wiener_cos = float(F.cosine_similarity(u_dw, u_a_va, dim=-1).mean().item())
        _, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_norm_tr[lb], n_folds=5, scale_mode="median_rms", seed=seed + la
        )
        diag_stats[f"L{la:02d}->H{lb:02d}"] = {
            "llama_layer": int(la),
            "host_layer": int(lb),
            "cka_norm": round(float(cka_matrix_norm[la][lb]), 4),
            "cka_out": round(float(cka_matrix_out[la][lb]), 4),
            "diag_val_cos": round(d_cos, 4),
            "diag_oof_cos": round(float(oof_st["oof_centered_cos"]), 4),
            "diag_err_sig": round(d_err, 4),
            "diag_wiener_val_cos": round(d_wiener_cos, 4),
            "diag_wiener_mean_w": round(float(w_d.mean().item()), 4),
            "diag_wiener_k_eff": round(float(wst_d.get("k_eff", 0.0)), 2),
            "s_in": round(float(pm_in.s), 4),
            "rho_out": round(rho_out, 4),
        }

    if n_zones == 3:
        zone_specs = build_three_zone_bounds_for_host_b(layer_map, n_layers_b=n_layers_b)
    else:
        zone_specs = build_four_zone_bounds_for_host_b(layer_map, n_layers_b=n_layers_b)

    geom_z = _build_zone_geometry(
        zone_specs=zone_specs,
        target_layers_a=target_layers_a,
        matched_layer_map=stack_layer_map,
        cka_matrix_norm=cka_matrix_norm,
        a_mlp_tr=a_mlp_tr,
        b_norm_tr=b_norm_tr,
        a_out_tr=a_out_tr,
        b_out_tr=b_out_tr,
        a_mlp_va=a_mlp_va,
        b_norm_va=b_norm_va,
        a_out_va=a_out_va,
        b_out_va=b_out_va,
        s_in_by_la=s_in_d,
        rho_out_by_la=rho_out_d,
        wiener_k=wiener_k,
        seed=seed,
    )

    apples_to_apples: Dict[str, Dict[str, Any]] = {}
    for la in target_layers_a:
        lb = layer_map[la]
        k_h = f"L{la:02d}->H{lb:02d}"
        k_m = f"L{la:02d}->M{lb:02d}"
        zs = geom_z["per_layer_zone_stats"][k_m]
        V_z, w_z = geom_z["wiener"][la]
        pm_in_z = geom_z["maps_in"][la]
        R_z = geom_z["zone_rotations_R"][zs["zone_idx"]]
        b_va_rot = b_norm_va[lb].float() @ R_z.float()
        u_hat_va = (b_va_rot - pm_in_z.mu_B.float().unsqueeze(0)) / max(float(pm_in_z.s), 1e-8)
        u_a_va = a_mlp_va[la].float() - pm_in_z.mu_A.float().unsqueeze(0)
        u_w = ((u_hat_va @ V_z.float()) * w_z.float()) @ V_z.float().T
        z_wiener_cos = float(F.cosine_similarity(u_w, u_a_va, dim=-1).mean().item())
        row = dict(diag_stats[k_h])
        row.update(
            {
                "zone_idx": int(zs["zone_idx"]),
                "zone_pureid_val_cos": float(zs["zone_in_val_cos"]),
                "zone_pureid_err_sig": float(zs["zone_in_err_sig"]),
                "zone_wiener_val_cos": round(z_wiener_cos, 4),
                "zone_wiener_mean_w": float(zs["wiener_mean_w"]),
            }
        )
        apples_to_apples[k_h] = row
        print(
            f"  [{host_name} {k_h}] CKA={row['cka_norm']:.4f} | "
            f"diag_cos={row['diag_val_cos']:.4f} (oof={row['diag_oof_cos']:.4f}) | "
            f"zone_cos={row['zone_pureid_val_cos']:.4f} | zone_wiener_cos={row['zone_wiener_val_cos']:.4f}",
            flush=True,
        )

    return {
        "host_name": host_name,
        "n_zones": n_zones,
        "target_layers_a": list(target_layers_a),
        "layer_map": {int(k): int(v) for k, v in layer_map.items()},
        "mu_a": mu_a_d,
        "s_in": s_in_d,
        "rho_out": rho_out_d,
        "geom_z": geom_z,
        "apples_to_apples": apples_to_apples,
    }


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    from scripts.run_mamba_cross_arch_7b import (
        _harvest_sublayer_output_median_rms,
        _mean_std,
        compute_linear_cka_matrix_gpu,
        paired_bootstrap_clustered_seeds,
    )
    from scripts.run_mamba_stage1a_diag_7b import compute_recovery_pct
    from src.anchors import harvest_dual_residual_states
    from src.canonicalize import (
        detect_norm_type,
        fold_multi_zone_canonicalization,
        fold_rmsnorm_gains,
        get_hidden_size,
        get_num_layers,
        get_transformer_blocks,
        load_causal_lm,
    )
    from src.config import set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate4_plasmid import ZeroShotPlasmidGraft, load_robust_plasmid_bank, save_robust_plasmid_bank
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
        train_supervised_residual_plasmid_ceiling,
    )

    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_total = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir)
    art_dir = Path(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    b3_raw_alphas = _parse_float_list(args.b3_raw_alphas)
    b3_denoised_alphas = _parse_float_list(args.b3_denoised_alphas)
    mistral_pl_alphas = _parse_float_list(args.mistral_plasmid_alphas)
    mamba_pl_alphas = _parse_float_list(args.mamba_plasmid_alphas)
    mistral_b4_seeds = _parse_int_list(args.mistral_b4_seeds)
    seed = int(args.audit_seed)
    topk_frac = float(args.topk) / float(args.d_latent)  # 64/1024 = 0.0625

    print("\n================ CONTROLS & CEILINGS AUDIT (BLOCKS A–D) ================", flush=True)
    print(f"run_id={run_id} | audit_seed={seed} | mistral_b4_seeds={mistral_b4_seeds}", flush=True)
    print(
        f"b3_raw_alphas={b3_raw_alphas} | b3_denoised_alphas={b3_denoised_alphas} | "
        f"d_latent={args.d_latent} | topk={args.topk} ({topk_frac:.4f})",
        flush=True,
    )

    # Load offline benchmarks & strictly disjoint Train / Dev / Test (identical to locked 3-seed runs)
    suite = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_test = suite["arc_challenge_test"]
    obqa_test = suite["openbookqa_test"]
    wg_val = suite["winogrande_val"]
    piqa_val = suite["piqa_val"]
    held_out_qs = [x["question"] for x in arc_test] + [x["question"] for x in obqa_test]
    train_mcq, dev_mcq = build_disjoint_train_dev_splits(
        arc_train=suite["arc_challenge_train"],
        sciq_train=suite["sciq_train"],
        held_out_questions=held_out_qs,
        n_dev_arc=args.n_dev_arc,
        n_dev_sciq=args.n_dev_sciq,
        max_train_sciq=4000,
        arc_repeat=3,
        seed=42,
    )

    anchors_raw = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
    train_anchors: List[str] = list(anchors_raw["train_anchors"])[: args.n_train_anchors]
    val_anchors: List[str] = list(anchors_raw["val_anchors"])[: args.n_val_anchors]
    null_anchors = train_anchors[: args.n_null_anchors]

    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    tok_mis = AutoTokenizer.from_pretrained(args.model_mistral, local_files_only=args.local_files_only)
    tok_mam = AutoTokenizer.from_pretrained(args.model_mamba, local_files_only=args.local_files_only)
    for tok in (tok_a, tok_mis, tok_mam):
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

    n_wt_tot = args.wikitext_dev_chunks + args.wikitext_test_chunks
    wt_mis_all = load_wikitext2_chunks(
        tok_mis, max_chunks=n_wt_tot, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file
    )
    wt_dev_mis = wt_mis_all[: args.wikitext_dev_chunks]
    wt_test_mis = wt_mis_all[args.wikitext_dev_chunks : n_wt_tot]

    wt_mam_all = load_wikitext2_chunks(
        tok_mam, max_chunks=n_wt_tot, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file
    )
    wt_dev_mam = wt_mam_all[: args.wikitext_dev_chunks]
    wt_test_mam = wt_mam_all[args.wikitext_dev_chunks : n_wt_tot]

    # =========================================================================
    # PHASE 1: APPLES-TO-APPLES ALIGNMENT GEOMETRY (MISTRAL & FALCON-MAMBA)
    # =========================================================================
    t_p1 = time.time()
    print("\n--- PHASE 1: Apples-to-Apples Alignment Dump (Llama -> Mistral & Llama -> Falcon-Mamba) ---", flush=True)
    model_a_base = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a_base) == "rmsnorm":
        fold_rmsnorm_gains(model_a_base)
    blocks_a = get_transformer_blocks(model_a_base)
    d_model = get_hidden_size(model_a_base)
    donor_base_mlps_all: Dict[int, Dict[str, torch.Tensor]] = {}
    for la in SPARSE_8_FULLDEPTH:
        mlp = blocks_a[la].mlp
        donor_base_mlps_all[la] = {
            "gate_proj": mlp.gate_proj.weight.data.detach().cpu().to(torch.bfloat16).clone(),
            "up_proj": mlp.up_proj.weight.data.detach().cpu().to(torch.bfloat16).clone(),
            "down_proj": mlp.down_proj.weight.data.detach().cpu().to(torch.bfloat16).clone(),
        }
    model_a_bf16 = model_a_base.to(dtype=torch.bfloat16).eval()
    base_a_arc = evaluate_mcq_benchmark(model_a_bf16, tok_a, arc_test, batch_size=args.eval_batch_size)
    base_a_obqa = evaluate_mcq_benchmark(model_a_bf16, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(f"[Base Donor A] ARC-C={base_a_arc['acc_norm']*100:.2f}% | OBQA={base_a_obqa['acc_norm']*100:.2f}%", flush=True)

    a_out_tr, a_mlp_tr = harvest_dual_residual_states(
        model_a_bf16, tok_a, train_anchors, batch_size=args.harvest_batch_size, max_length=96
    )
    a_out_va, a_mlp_va = harvest_dual_residual_states(
        model_a_bf16, tok_a, val_anchors, batch_size=args.harvest_batch_size, max_length=96
    )
    a_sub_rms = _harvest_sublayer_output_median_rms(
        model_a_bf16, tok_a, val_anchors[:128], target_layers=SPARSE_8_FULLDEPTH, batch_size=args.harvest_batch_size
    )
    del model_a_base, model_a_bf16
    _free_cuda()

    # 1A: Mistral-7B-v0.3 folded anchors & 3-Zone geometry
    model_mis_fp32 = load_causal_lm(args.model_mistral, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(model_mis_fp32)
    n_layers_mis = get_num_layers(model_mis_fp32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        mis_out_tr, mis_tr = harvest_dual_residual_states(
            model_mis_fp32, tok_mis, train_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
        mis_out_va, mis_va = harvest_dual_residual_states(
            model_mis_fp32, tok_mis, val_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
        mis_rms = _harvest_sublayer_output_median_rms(
            model_mis_fp32, tok_mis, val_anchors[:128], target_layers=SPARSE_6_MIDLATE, batch_size=args.harvest_batch_size
        )
    del model_mis_fp32
    _free_cuda()

    mis_cka_norm = compute_linear_cka_matrix_gpu(a_mlp_tr, mis_tr, device=str(device))
    mis_cka_out = compute_linear_cka_matrix_gpu(a_out_tr, mis_out_tr, device=str(device))
    mis_bundle = _fit_host_geometry_bundle(
        host_name="Mistral-7B-v0.3",
        target_layers_a=SPARSE_6_MIDLATE,
        layer_map=MISTRAL_SPARSE6_MAP,
        stack_layer_map=MISTRAL_STACK_MAP,
        n_layers_b=n_layers_mis,
        cka_matrix_norm=mis_cka_norm,
        cka_matrix_out=mis_cka_out,
        a_mlp_tr=a_mlp_tr,
        a_mlp_va=a_mlp_va,
        a_out_tr=a_out_tr,
        a_out_va=a_out_va,
        a_sublayer_rms=a_sub_rms,
        b_norm_tr=mis_tr,
        b_norm_va=mis_va,
        b_out_tr=mis_out_tr,
        b_out_va=mis_out_va,
        b_sublayer_rms=mis_rms,
        wiener_k=args.wiener_k,
        n_zones=3,
        seed=seed,
    )
    del mis_tr, mis_va, mis_out_tr, mis_out_va
    _free_cuda()

    # 1B: Falcon-Mamba-7B folded anchors & 3-Zone (sparse_6) + 4-Zone (sparse_8) geometry
    model_mam_fp32 = load_causal_lm(args.model_mamba, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(model_mam_fp32)
    n_layers_mam = get_num_layers(model_mam_fp32)
    mam_rms_layers = sorted(set(MAMBA_SPARSE8_MAP.values()))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        mam_out_tr, mam_tr = harvest_dual_residual_states(
            model_mam_fp32, tok_mam, train_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
        mam_out_va, mam_va = harvest_dual_residual_states(
            model_mam_fp32, tok_mam, val_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
        mam_rms = _harvest_sublayer_output_median_rms(
            model_mam_fp32, tok_mam, val_anchors[:128], target_layers=mam_rms_layers, batch_size=args.harvest_batch_size
        )
    mam_mu_folded_by_lb = {lb: mam_tr[lb].float().mean(dim=0).cpu() for lb in MAMBA_SPARSE6_MAP.values()}
    del model_mam_fp32
    _free_cuda()

    mam_cka_norm = compute_linear_cka_matrix_gpu(a_mlp_tr, mam_tr, device=str(device))
    mam_cka_out = compute_linear_cka_matrix_gpu(a_out_tr, mam_out_tr, device=str(device))
    mam_s6_bundle = _fit_host_geometry_bundle(
        host_name="Falcon-Mamba-7B (sparse_6)",
        target_layers_a=SPARSE_6_MIDLATE,
        layer_map=MAMBA_SPARSE6_MAP,
        stack_layer_map=MAMBA_SPARSE6_MAP,
        n_layers_b=n_layers_mam,
        cka_matrix_norm=mam_cka_norm,
        cka_matrix_out=mam_cka_out,
        a_mlp_tr=a_mlp_tr,
        a_mlp_va=a_mlp_va,
        a_out_tr=a_out_tr,
        a_out_va=a_out_va,
        a_sublayer_rms=a_sub_rms,
        b_norm_tr=mam_tr,
        b_norm_va=mam_va,
        b_out_tr=mam_out_tr,
        b_out_va=mam_out_va,
        b_sublayer_rms=mam_rms,
        wiener_k=args.wiener_k,
        n_zones=3,
        seed=seed,
    )
    mam_s8_bundle = _fit_host_geometry_bundle(
        host_name="Falcon-Mamba-7B (sparse_8)",
        target_layers_a=SPARSE_8_FULLDEPTH,
        layer_map=MAMBA_SPARSE8_MAP,
        stack_layer_map=MAMBA_SPARSE8_MAP,
        n_layers_b=n_layers_mam,
        cka_matrix_norm=mam_cka_norm,
        cka_matrix_out=mam_cka_out,
        a_mlp_tr=a_mlp_tr,
        a_mlp_va=a_mlp_va,
        a_out_tr=a_out_tr,
        a_out_va=a_out_va,
        a_sublayer_rms=a_sub_rms,
        b_norm_tr=mam_tr,
        b_norm_va=mam_va,
        b_out_tr=mam_out_tr,
        b_out_va=mam_out_va,
        b_sublayer_rms=mam_rms,
        wiener_k=args.wiener_k,
        n_zones=4,
        seed=seed,
    )
    del a_mlp_tr, a_mlp_va, a_out_tr, a_out_va, mam_tr, mam_va, mam_out_tr, mam_out_va
    _free_cuda()
    phase1_elapsed = round(time.time() - t_p1, 2)

    # =========================================================================
    # PHASE 2: DONOR LORAS (RMSNORM-FOLDED) & IDENTICAL-SEED RERUN PLASMIDS
    # =========================================================================
    t_p2 = time.time()
    print("\n--- PHASE 2: Identical-Seed Donor LoRAs (run_a, run_b) + sparse_8 Donor ---", flush=True)
    donor_rerun_info: Dict[str, Any] = {}
    donor_deltas_s6_runs: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
    plasmid_paths: Dict[str, Dict[str, Dict[str, Path]]] = {"mistral": {}, "mamba": {}}

    for run_tag in ("run_a", "run_b"):
        set_global_seed(seed)
        model_a_fp32 = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
        if detect_norm_type(model_a_fp32) == "rmsnorm":
            fold_rmsnorm_gains(model_a_fp32)
        model_a = model_a_fp32.to(dtype=torch.bfloat16).eval()
        del model_a_fp32
        peft_a, lora_meta = train_mcq_contrastive_lora(
            base_model=model_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            target_layers=SPARSE_6_MIDLATE,
            target_modules=["gate_proj", "up_proj", "down_proj"],
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=args.lora_steps,
            grad_accum_items=8,
            sft_weight=0.25,
            seed=seed,
        )
        d_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
        d_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
        donor_rerun_info[run_tag] = {
            "final_loss": lora_meta["final_loss"],
            "elapsed_sec": lora_meta["elapsed_sec"],
            "arc_acc_norm": d_arc["acc_norm"],
            "arc_gain_pp": round((d_arc["acc_norm"] - base_a_arc["acc_norm"]) * 100.0, 2),
            "obqa_acc_norm": d_obqa["acc_norm"],
            "obqa_gain_pp": round((d_obqa["acc_norm"] - base_a_obqa["acc_norm"]) * 100.0, 2),
        }
        print(
            f"  [Donor sparse_6 {run_tag} s={seed}] loss={lora_meta['final_loss']:.5f} | "
            f"ARC={d_arc['acc_norm']*100:.2f}% ({donor_rerun_info[run_tag]['arc_gain_pp']:+.2f}pp) | "
            f"OBQA={d_obqa['acc_norm']*100:.2f}% ({donor_rerun_info[run_tag]['obqa_gain_pp']:+.2f}pp)",
            flush=True,
        )
        donor_deltas_s6_runs[run_tag] = extract_mlp_lora_deltas(peft_a, target_layers=SPARSE_6_MIDLATE)

        anchor_mu = {la: mis_bundle["mu_a"][la].unsqueeze(0) for la in SPARSE_6_MIDLATE}
        harvest_ds = harvest_mcq_plasmid_dataset(
            peft_model=peft_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            neutral_prompts=null_anchors,
            target_layers=SPARSE_6_MIDLATE,
            anchor_mu_a=anchor_mu,
            max_task_items=args.max_harvest_items,
            batch_size=16,
            seed=seed,
            on_policy=True,
        )
        del peft_a, model_a
        _free_cuda()

        for host_key, bundle in (("mistral", mis_bundle), ("mamba", mam_s6_bundle)):
            plasmid_paths[host_key][run_tag] = {}
            g_z = bundle["geom_z"]
            for noise_mode in ("oof_residual", "universal"):
                set_global_seed(seed)
                pl_bank, pl_stats = train_real_skill_plasmid_bank(
                    dataset=harvest_ds,
                    d_model=d_model,
                    wiener_filters=g_z["wiener"],
                    noise_mode=noise_mode,
                    oof_residuals=g_z["oof_E"] if noise_mode == "oof_residual" else None,
                    d_latent=args.d_latent,
                    k=args.topk,
                    steps=args.plasmid_steps,
                    lr=3e-3,
                    batch_size=256,
                    null_weight=args.null_weight,
                    device=str(device),
                    seed=seed,
                )
                mean_r2 = round(sum(v["clean_R2"] for v in pl_stats.values()) / max(len(pl_stats), 1), 4)
                ckpt = art_dir / f"audit_{host_key}_{run_tag}_{noise_mode}_s{seed}.pt"
                save_robust_plasmid_bank(
                    pl_bank,
                    ckpt,
                    metadata={"host": host_key, "run_tag": run_tag, "noise_mode": noise_mode, "seed": seed, "mean_clean_R2": mean_r2},
                )
                print(f"    [Plasmid {host_key} {run_tag} {noise_mode}] mean_clean_R2={mean_r2:.4f}", flush=True)
                plasmid_paths[host_key][run_tag][noise_mode] = ckpt
                del pl_bank
                _free_cuda()
        del harvest_ds
        _free_cuda()

    # Train RMSNorm-folded sparse_8 Donor once (seed=42) for Mamba sparse_8 low-alpha B3_raw check
    set_global_seed(seed)
    model_a_s8_fp32 = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a_s8_fp32) == "rmsnorm":
        fold_rmsnorm_gains(model_a_s8_fp32)
    model_a_s8 = model_a_s8_fp32.to(dtype=torch.bfloat16).eval()
    del model_a_s8_fp32
    peft_a_s8, _ = train_mcq_contrastive_lora(
        base_model=model_a_s8,
        tokenizer=tok_a,
        train_items=train_mcq,
        target_layers=SPARSE_8_FULLDEPTH,
        target_modules=["gate_proj", "up_proj", "down_proj"],
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lr=args.lora_lr,
        max_steps=args.lora_steps,
        grad_accum_items=8,
        sft_weight=0.25,
        seed=seed,
    )
    donor_deltas_s8 = extract_mlp_lora_deltas(peft_a_s8, target_layers=SPARSE_8_FULLDEPTH)
    del peft_a_s8, model_a_s8
    _free_cuda()
    phase2_elapsed = round(time.time() - t_p2, 2)

    # Helper to evaluate any host model once on all Test benchmarks
    def _eval_host_bundle(
        m_eval: Any,
        tok_h: Any,
        wt_test_h: Any,
        base_arc: float,
        base_obqa: float,
        base_wg: float,
        base_piqa: float,
        base_ppl: float,
    ) -> Tuple[Dict[str, Any], List[int], List[int]]:
        arc_r = evaluate_mcq_benchmark(m_eval, tok_h, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        obqa_r = evaluate_mcq_benchmark(m_eval, tok_h, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        wg_r = evaluate_winogrande_benchmark(m_eval, tok_h, wg_val, batch_size=args.eval_batch_size)
        piqa_r = evaluate_mcq_benchmark(m_eval, tok_h, piqa_val, batch_size=args.eval_batch_size)
        t_ppl = float(evaluate_wikitext2_ppl(m_eval, tok_h, precomputed_chunks=wt_test_h, batch_size=args.wikitext_batch_size))
        arc_it = list(arc_r["item_correct_norm"])
        obqa_it = list(obqa_r["item_correct_norm"])
        res = {
            "arc_challenge_test": _strip_item_arrays(arc_r),
            "arc_gain_pp": round((arc_r["acc_norm"] - base_arc) * 100.0, 2),
            "openbookqa_test": _strip_item_arrays(obqa_r),
            "obqa_gain_pp": round((obqa_r["acc_norm"] - base_obqa) * 100.0, 2),
            "winogrande_val": _strip_item_arrays(wg_r),
            "wg_delta_pp": round((wg_r["acc"] - base_wg) * 100.0, 2),
            "piqa_val": _strip_item_arrays(piqa_r),
            "piqa_delta_pp": round((piqa_r["acc_norm"] - base_piqa) * 100.0, 2),
            "test_wikitext_ppl": round(t_ppl, 4),
            "test_ppl_rel_delta_pct": round(((t_ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2),
        }
        return res, arc_it, obqa_it

    def _run_b3_variant(
        canon_host: Any,
        tok_h: Any,
        wt_dev_h: Any,
        wt_test_h: Any,
        base_dev_acc: float,
        base_dev_ppl: float,
        base_arc: float,
        base_obqa: float,
        base_wg: float,
        base_piqa: float,
        base_test_ppl: float,
        tag: str,
        target_ls: List[int],
        lmap: Dict[int, int],
        donor_deltas: Dict[int, Dict[str, torch.Tensor]],
        bundle: Dict[str, Any],
        alphas: List[float],
        wiener_filters: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        output_topk_frac: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], List[int], List[int]]:
        sweep: List[Dict[str, Any]] = []
        g_z = bundle["geom_z"]
        for alpha in alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=canon_host,
                donor_base_mlps={la: donor_base_mlps_all[la] for la in target_ls},
                donor_lora_deltas=donor_deltas,
                mu_a=bundle["mu_a"],
                mu_b_canon=g_z["mu_b_canon"],
                s_in=bundle["s_in"],
                rho_out=bundle["rho_out"],
                alpha=alpha,
                layer_map=lmap,
                r_in_by_layer=None,
                r_out_by_layer=None,
                wiener_filters=wiener_filters,
                output_topk_frac=output_topk_frac,
            ) as g:
                dev_m = evaluate_mcq_benchmark(canon_host, tok_h, dev_mcq, batch_size=args.eval_batch_size)
                ppl_d = float(evaluate_wikitext2_ppl(canon_host, tok_h, precomputed_chunks=wt_dev_h, batch_size=args.wikitext_batch_size))
                rel_d = g.mean_rel_delta()
            dppl = ((ppl_d - base_dev_ppl) / max(base_dev_ppl, 1e-8)) * 100.0
            row = {
                "alpha": float(alpha),
                "dev_acc_norm": float(dev_m["acc_norm"]),
                "dev_gain_pp": round((dev_m["acc_norm"] - base_dev_acc) * 100.0, 2),
                "dev_ppl": round(ppl_d, 4),
                "dev_delta_ppl_pct": round(dppl, 2),
                "mean_rel_delta": round(rel_d, 4),
            }
            sweep.append(row)
            print(
                f"  [{tag} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                flush=True,
            )
        best, feas = _select_best_on_dev(sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=canon_host,
            donor_base_mlps={la: donor_base_mlps_all[la] for la in target_ls},
            donor_lora_deltas=donor_deltas,
            mu_a=bundle["mu_a"],
            mu_b_canon=g_z["mu_b_canon"],
            s_in=bundle["s_in"],
            rho_out=bundle["rho_out"],
            alpha=float(best["alpha"]),
            layer_map=lmap,
            r_in_by_layer=None,
            r_out_by_layer=None,
            wiener_filters=wiener_filters,
            output_topk_frac=output_topk_frac,
        ) as g:
            t_res, arc_it, obqa_it = _eval_host_bundle(
                canon_host, tok_h, wt_test_h, base_arc, base_obqa, base_wg, base_piqa, base_test_ppl
            )
            t_res["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
        print(
            f"  ==> [TEST {tag} a={best['alpha']:.2f} feas={feas}] "
            f"ARC={t_res['arc_challenge_test']['acc_norm']*100:.2f}% ({t_res['arc_gain_pp']:+.2f}pp) | "
            f"OBQA={t_res['openbookqa_test']['acc_norm']*100:.2f}% ({t_res['obqa_gain_pp']:+.2f}pp) | "
            f"TestPPL={t_res['test_ppl_rel_delta_pct']:+.2f}% | rel_d={t_res['mean_rel_delta']:.4f}",
            flush=True,
        )
        return {
            "dev_sweep": sweep,
            "dev_selected": best,
            "dev_feasible": feas,
            "test_once": t_res,
        }, arc_it, obqa_it

    def _run_plasmid_eval(
        canon_host: Any,
        tok_h: Any,
        wt_dev_h: Any,
        wt_test_h: Any,
        base_dev_acc: float,
        base_dev_ppl: float,
        base_arc: float,
        base_obqa: float,
        base_wg: float,
        base_piqa: float,
        base_test_ppl: float,
        tag: str,
        lmap: Dict[int, int],
        bundle: Dict[str, Any],
        ckpt_map: Dict[str, Path],
        alphas: List[float],
        fixed_bank: str,
        fixed_alpha: float,
    ) -> Tuple[Dict[str, Any], List[int], List[int]]:
        g_z = bundle["geom_z"]
        sweep: List[Dict[str, Any]] = []
        for nm in ("oof_residual", "universal"):
            pl_bank, _ = load_robust_plasmid_bank(ckpt_map[nm], map_location=str(device))
            for alpha in alphas:
                with ZeroShotPlasmidGraft(
                    host_model=canon_host,
                    plasmids=pl_bank,
                    layer_map=lmap,
                    procrustes_maps=g_z["maps_in"],
                    procrustes_maps_out=g_z["maps_out"],
                    alpha=alpha,
                    clamp_ratio=None,
                ) as g:
                    dev_m = evaluate_mcq_benchmark(canon_host, tok_h, dev_mcq, batch_size=args.eval_batch_size)
                    ppl_d = float(evaluate_wikitext2_ppl(canon_host, tok_h, precomputed_chunks=wt_dev_h, batch_size=args.wikitext_batch_size))
                    rel_d = g.mean_rel_delta()
                dppl = ((ppl_d - base_dev_ppl) / max(base_dev_ppl, 1e-8)) * 100.0
                row = {
                    "noise_mode": nm,
                    "alpha": float(alpha),
                    "dev_acc_norm": float(dev_m["acc_norm"]),
                    "dev_gain_pp": round((dev_m["acc_norm"] - base_dev_acc) * 100.0, 2),
                    "dev_ppl": round(ppl_d, 4),
                    "dev_delta_ppl_pct": round(dppl, 2),
                    "mean_rel_delta": round(rel_d, 4),
                }
                sweep.append(row)
                print(
                    f"  [{tag} {nm} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                    f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                    flush=True,
                )
            del pl_bank
            _free_cuda()

        best, feas = _select_best_on_dev(sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        pl_sel, _ = load_robust_plasmid_bank(ckpt_map[str(best["noise_mode"])], map_location=str(device))
        with ZeroShotPlasmidGraft(
            host_model=canon_host,
            plasmids=pl_sel,
            layer_map=lmap,
            procrustes_maps=g_z["maps_in"],
            procrustes_maps_out=g_z["maps_out"],
            alpha=float(best["alpha"]),
            clamp_ratio=None,
        ) as g:
            t_res, arc_it, obqa_it = _eval_host_bundle(
                canon_host, tok_h, wt_test_h, base_arc, base_obqa, base_wg, base_piqa, base_test_ppl
            )
            t_res["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
            t_res["noise_mode"] = str(best["noise_mode"])
            t_res["alpha"] = float(best["alpha"])
        del pl_sel
        _free_cuda()

        if str(best["noise_mode"]) == fixed_bank and abs(float(best["alpha"]) - fixed_alpha) < 1e-6:
            fixed_res = dict(t_res)
        else:
            pl_fix, _ = load_robust_plasmid_bank(ckpt_map[fixed_bank], map_location=str(device))
            with ZeroShotPlasmidGraft(
                host_model=canon_host,
                plasmids=pl_fix,
                layer_map=lmap,
                procrustes_maps=g_z["maps_in"],
                procrustes_maps_out=g_z["maps_out"],
                alpha=float(fixed_alpha),
                clamp_ratio=None,
            ) as g:
                fixed_res, _, _ = _eval_host_bundle(
                    canon_host, tok_h, wt_test_h, base_arc, base_obqa, base_wg, base_piqa, base_test_ppl
                )
                fixed_res["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
                fixed_res["noise_mode"] = fixed_bank
                fixed_res["alpha"] = float(fixed_alpha)
            del pl_fix
            _free_cuda()

        print(
            f"  ==> [TEST {tag} sel={best['noise_mode']}@{best['alpha']:.2f}] "
            f"ARC={t_res['arc_challenge_test']['acc_norm']*100:.2f}% ({t_res['arc_gain_pp']:+.2f}pp) | "
            f"OBQA={t_res['openbookqa_test']['acc_norm']*100:.2f}% ({t_res['obqa_gain_pp']:+.2f}pp) | "
            f"TestPPL={t_res['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )
        return {
            "dev_sweep": sweep,
            "dev_selected": best,
            "dev_feasible": feas,
            "test_once": t_res,
            "fixed_config_test": fixed_res,
        }, arc_it, obqa_it

    # =========================================================================
    # PHASE 3: MISTRAL-7B-v0.3 (BLOCK A + BLOCK B + BLOCK D)
    # =========================================================================
    t_p3 = time.time()
    print("\n--- PHASE 3: Mistral-7B-v0.3 (Block A: 3-Seed 300-Step Sparse LoRA | Block B: B3 Controls | Block D: Rerun) ---", flush=True)
    model_mis_unfolded = load_causal_lm(args.model_mistral, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device).eval()
    mis_base_dev = evaluate_mcq_benchmark(model_mis_unfolded, tok_mis, dev_mcq, batch_size=args.eval_batch_size)
    mis_base_dev_ppl = float(evaluate_wikitext2_ppl(model_mis_unfolded, tok_mis, precomputed_chunks=wt_dev_mis, batch_size=args.wikitext_batch_size))
    mis_base_test_ppl = float(evaluate_wikitext2_ppl(model_mis_unfolded, tok_mis, precomputed_chunks=wt_test_mis, batch_size=args.wikitext_batch_size))
    mis_base_arc_r = evaluate_mcq_benchmark(model_mis_unfolded, tok_mis, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_base_obqa_r = evaluate_mcq_benchmark(model_mis_unfolded, tok_mis, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_base_wg_r = evaluate_winogrande_benchmark(model_mis_unfolded, tok_mis, wg_val, batch_size=args.eval_batch_size)
    mis_base_piqa_r = evaluate_mcq_benchmark(model_mis_unfolded, tok_mis, piqa_val, batch_size=args.eval_batch_size)
    mis_base_arc = float(mis_base_arc_r["acc_norm"])
    mis_base_obqa = float(mis_base_obqa_r["acc_norm"])
    mis_base_wg = float(mis_base_wg_r["acc"])
    mis_base_piqa = float(mis_base_piqa_r["acc_norm"])
    mis_items: Dict[str, Dict[str, List[int]]] = {
        "base": {"arc": list(mis_base_arc_r["item_correct_norm"]), "obqa": list(mis_base_obqa_r["item_correct_norm"])}
    }
    print(
        f"[Base Mistral-7B-v0.3] Dev={mis_base_dev['acc_norm']*100:.2f}% | ARC={mis_base_arc*100:.2f}% | "
        f"OBQA={mis_base_obqa*100:.2f}% | WG={mis_base_wg*100:.2f}% | PIQA={mis_base_piqa*100:.2f}% | TestPPL={mis_base_test_ppl:.3f}",
        flush=True,
    )

    # BLOCK A: 3-Seed Matched 300-Step Sparse Host-B LoRA on Mistral-7B-v0.3 + full-32L ceiling (seed=42)
    block_a_mistral_per_seed: Dict[str, Any] = {}
    b4_mis_6_arc_seeds: List[List[int]] = []
    b4_mis_6_obqa_seeds: List[List[int]] = []
    b4_mis_6_5step_arc_seeds: List[List[int]] = []
    b4_mis_6_5step_obqa_seeds: List[List[int]] = []

    def _make_mis_cb(rec_map: Dict[int, Dict[str, Any]], cur_seed: int, prefix: str):
        def _cb(step_i: int, m_peft: Any, elapsed_s: float) -> None:
            t_res, arc_it, obqa_it = _eval_host_bundle(
                m_peft, tok_mis, wt_test_mis, mis_base_arc, mis_base_obqa, mis_base_wg, mis_base_piqa, mis_base_test_ppl
            )
            rec_map[step_i] = {
                "step": int(step_i),
                "elapsed_sec": round(elapsed_s, 2),
                "test_once": t_res,
                "arc_items": arc_it,
                "obqa_items": obqa_it,
                "arc_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(arc_it, mis_items["base"]["arc"], n_boot=args.n_bootstrap, seed=cur_seed),
                "obqa_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(obqa_it, mis_items["base"]["obqa"], n_boot=args.n_bootstrap, seed=cur_seed),
            }
            print(
                f"  ==> [Block A Mistral {prefix} s={cur_seed} step={step_i}] ({elapsed_s:.1f}s) | "
                f"ARC={t_res['arc_challenge_test']['acc_norm']*100:.2f}% ({t_res['arc_gain_pp']:+.2f}pp) | "
                f"OBQA={t_res['openbookqa_test']['acc_norm']*100:.2f}% ({t_res['obqa_gain_pp']:+.2f}pp) | "
                f"WG={t_res['wg_delta_pp']:+.2f} | PIQA={t_res['piqa_delta_pp']:+.2f} | TestPPL={t_res['test_ppl_rel_delta_pct']:+.2f}%",
                flush=True,
            )

        return _cb

    for s_b4 in mistral_b4_seeds:
        set_global_seed(s_b4)
        cb_rec: Dict[int, Dict[str, Any]] = {}
        peft_mis, meta_mis = train_mcq_contrastive_lora(
            base_model=model_mis_unfolded,
            tokenizer=tok_mis,
            train_items=train_mcq,
            target_layers=SPARSE_6_MIDLATE,
            target_modules=["gate_proj", "up_proj", "down_proj"],
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=args.lora_steps,
            grad_accum_items=8,
            sft_weight=0.25,
            seed=s_b4,
            step_callback=_make_mis_cb(cb_rec, s_b4, "b4_6matched"),
            callback_steps=[args.b4_ref_step, args.lora_steps],
        )
        b4_mis_6_5step_arc_seeds.append(cb_rec[args.b4_ref_step].pop("arc_items"))
        b4_mis_6_5step_obqa_seeds.append(cb_rec[args.b4_ref_step].pop("obqa_items"))
        arc_300_it = cb_rec[args.lora_steps].pop("arc_items")
        obqa_300_it = cb_rec[args.lora_steps].pop("obqa_items")
        b4_mis_6_arc_seeds.append(arc_300_it)
        b4_mis_6_obqa_seeds.append(obqa_300_it)
        if s_b4 == seed:
            mis_items["b4_6matched_300step"] = {"arc": arc_300_it, "obqa": obqa_300_it}
        block_a_mistral_per_seed[str(s_b4)] = {
            "trainable_params": meta_mis["trainable_params"],
            "step_5": cb_rec[args.b4_ref_step],
            "step_300": cb_rec[args.lora_steps],
        }
        model_mis_unfolded = peft_mis.unload().eval()
        del peft_mis
        _free_cuda()

    # Full-32L 300-step Mistral Host-B LoRA ceiling on seed=42
    set_global_seed(seed)
    cb_full32: Dict[int, Dict[str, Any]] = {}
    peft_mis_f32, meta_mis_f32 = train_mcq_contrastive_lora(
        base_model=model_mis_unfolded,
        tokenizer=tok_mis,
        train_items=train_mcq,
        target_layers=list(range(n_layers_mis)),
        target_modules=["gate_proj", "up_proj", "down_proj"],
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lr=args.lora_lr,
        max_steps=args.lora_steps,
        grad_accum_items=8,
        sft_weight=0.25,
        seed=seed,
        step_callback=_make_mis_cb(cb_full32, seed, "b4_full32"),
        callback_steps=[args.b4_ref_step, args.lora_steps],
    )
    cb_full32[args.b4_ref_step].pop("arc_items", None)
    cb_full32[args.b4_ref_step].pop("obqa_items", None)
    mis_items["b4_full32_300step"] = {
        "arc": cb_full32[args.lora_steps].pop("arc_items"),
        "obqa": cb_full32[args.lora_steps].pop("obqa_items"),
    }
    block_a_mistral_full32 = {
        "seed": seed,
        "trainable_params": meta_mis_f32["trainable_params"],
        "step_5": cb_full32[args.b4_ref_step],
        "step_300": cb_full32[args.lora_steps],
    }
    model_mis_unfolded = peft_mis_f32.unload().eval()
    del peft_mis_f32, model_mis_unfolded
    _free_cuda()

    block_a_mistral_agg = {
        "seeds": mistral_b4_seeds,
        "b4_6matched_5step": {
            "arc_gain_pp": _mean_std([block_a_mistral_per_seed[str(s)]["step_5"]["test_once"]["arc_gain_pp"] for s in mistral_b4_seeds]),
            "obqa_gain_pp": _mean_std([block_a_mistral_per_seed[str(s)]["step_5"]["test_once"]["obqa_gain_pp"] for s in mistral_b4_seeds]),
            "test_ppl_rel_delta_pct": _mean_std([block_a_mistral_per_seed[str(s)]["step_5"]["test_once"]["test_ppl_rel_delta_pct"] for s in mistral_b4_seeds]),
            "clustered_arc_vs_base": paired_bootstrap_clustered_seeds(
                b4_mis_6_5step_arc_seeds, [mis_items["base"]["arc"]] * len(mistral_b4_seeds), n_resamples=args.n_bootstrap, seed=seed
            ),
            "clustered_obqa_vs_base": paired_bootstrap_clustered_seeds(
                b4_mis_6_5step_obqa_seeds, [mis_items["base"]["obqa"]] * len(mistral_b4_seeds), n_resamples=args.n_bootstrap, seed=seed
            ),
        },
        "b4_6matched_300step": {
            "arc_gain_pp": _mean_std([block_a_mistral_per_seed[str(s)]["step_300"]["test_once"]["arc_gain_pp"] for s in mistral_b4_seeds]),
            "obqa_gain_pp": _mean_std([block_a_mistral_per_seed[str(s)]["step_300"]["test_once"]["obqa_gain_pp"] for s in mistral_b4_seeds]),
            "wg_delta_pp": _mean_std([block_a_mistral_per_seed[str(s)]["step_300"]["test_once"]["wg_delta_pp"] for s in mistral_b4_seeds]),
            "piqa_delta_pp": _mean_std([block_a_mistral_per_seed[str(s)]["step_300"]["test_once"]["piqa_delta_pp"] for s in mistral_b4_seeds]),
            "test_ppl_rel_delta_pct": _mean_std([block_a_mistral_per_seed[str(s)]["step_300"]["test_once"]["test_ppl_rel_delta_pct"] for s in mistral_b4_seeds]),
            "clustered_arc_vs_base": paired_bootstrap_clustered_seeds(
                b4_mis_6_arc_seeds, [mis_items["base"]["arc"]] * len(mistral_b4_seeds), n_resamples=args.n_bootstrap, seed=seed
            ),
            "clustered_obqa_vs_base": paired_bootstrap_clustered_seeds(
                b4_mis_6_obqa_seeds, [mis_items["base"]["obqa"]] * len(mistral_b4_seeds), n_resamples=args.n_bootstrap, seed=seed
            ),
        },
    }

    # Canonicalize Mistral-7B-v0.3 (3-Zone Pure-ID) for Block B + Block D
    canon_mis = load_causal_lm(args.model_mistral, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(canon_mis)
    fold_multi_zone_canonicalization(canon_mis, zone_rotations=mis_bundle["geom_z"]["zone_fold_tuples"], apply_rmsnorm_fold=False)
    canon_mis = canon_mis.to(dtype=torch.bfloat16).eval()

    mis_b3_raw, mis_b3_raw_arc, mis_b3_raw_obqa = _run_b3_variant(
        canon_mis, tok_mis, wt_dev_mis, wt_test_mis,
        mis_base_dev["acc_norm"], mis_base_dev_ppl, mis_base_arc, mis_base_obqa, mis_base_wg, mis_base_piqa, mis_base_test_ppl,
        "Mistral B3_raw", SPARSE_6_MIDLATE, MISTRAL_SPARSE6_MAP, donor_deltas_s6_runs["run_a"], mis_bundle,
        alphas=b3_raw_alphas, wiener_filters=None, output_topk_frac=None,
    )
    mis_items["b3_raw"] = {"arc": mis_b3_raw_arc, "obqa": mis_b3_raw_obqa}

    mis_b3_w, mis_b3_w_arc, mis_b3_w_obqa = _run_b3_variant(
        canon_mis, tok_mis, wt_dev_mis, wt_test_mis,
        mis_base_dev["acc_norm"], mis_base_dev_ppl, mis_base_arc, mis_base_obqa, mis_base_wg, mis_base_piqa, mis_base_test_ppl,
        "Mistral B3_wiener", SPARSE_6_MIDLATE, MISTRAL_SPARSE6_MAP, donor_deltas_s6_runs["run_a"], mis_bundle,
        alphas=b3_denoised_alphas, wiener_filters=mis_bundle["geom_z"]["wiener"], output_topk_frac=None,
    )
    mis_items["b3_wiener"] = {"arc": mis_b3_w_arc, "obqa": mis_b3_w_obqa}

    mis_b3_wt, mis_b3_wt_arc, mis_b3_wt_obqa = _run_b3_variant(
        canon_mis, tok_mis, wt_dev_mis, wt_test_mis,
        mis_base_dev["acc_norm"], mis_base_dev_ppl, mis_base_arc, mis_base_obqa, mis_base_wg, mis_base_piqa, mis_base_test_ppl,
        "Mistral B3_wiener_topk", SPARSE_6_MIDLATE, MISTRAL_SPARSE6_MAP, donor_deltas_s6_runs["run_a"], mis_bundle,
        alphas=b3_denoised_alphas, wiener_filters=mis_bundle["geom_z"]["wiener"], output_topk_frac=topk_frac,
    )
    mis_items["b3_wiener_topk"] = {"arc": mis_b3_wt_arc, "obqa": mis_b3_wt_obqa}

    mis_pl_a, mis_pl_a_arc, mis_pl_a_obqa = _run_plasmid_eval(
        canon_mis, tok_mis, wt_dev_mis, wt_test_mis,
        mis_base_dev["acc_norm"], mis_base_dev_ppl, mis_base_arc, mis_base_obqa, mis_base_wg, mis_base_piqa, mis_base_test_ppl,
        "Mistral Plasmid run_a", MISTRAL_SPARSE6_MAP, mis_bundle, plasmid_paths["mistral"]["run_a"],
        alphas=mistral_pl_alphas, fixed_bank="oof_residual", fixed_alpha=2.0,
    )
    mis_items["plasmid_run_a"] = {"arc": mis_pl_a_arc, "obqa": mis_pl_a_obqa}

    mis_pl_b, mis_pl_b_arc, mis_pl_b_obqa = _run_plasmid_eval(
        canon_mis, tok_mis, wt_dev_mis, wt_test_mis,
        mis_base_dev["acc_norm"], mis_base_dev_ppl, mis_base_arc, mis_base_obqa, mis_base_wg, mis_base_piqa, mis_base_test_ppl,
        "Mistral Plasmid run_b", MISTRAL_SPARSE6_MAP, mis_bundle, plasmid_paths["mistral"]["run_b"],
        alphas=mistral_pl_alphas, fixed_bank="oof_residual", fixed_alpha=2.0,
    )
    mis_items["plasmid_run_b"] = {"arc": mis_pl_b_arc, "obqa": mis_pl_b_obqa}

    del canon_mis
    _free_cuda()
    phase3_elapsed = round(time.time() - t_p3, 2)

    # =========================================================================
    # PHASE 4: FALCON-MAMBA-7B (BLOCK B + BLOCK D + BLOCK C RESIDUAL CEILING)
    # =========================================================================
    t_p4 = time.time()
    print("\n--- PHASE 4: Falcon-Mamba-7B (Block B: B3 Controls | Block D: Rerun | Block C: 300-Step Residual Ceiling) ---", flush=True)
    model_mam_unfolded = load_causal_lm(args.model_mamba, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device).eval()
    mam_base_dev = evaluate_mcq_benchmark(model_mam_unfolded, tok_mam, dev_mcq, batch_size=args.eval_batch_size)
    mam_base_dev_ppl = float(evaluate_wikitext2_ppl(model_mam_unfolded, tok_mam, precomputed_chunks=wt_dev_mam, batch_size=args.wikitext_batch_size))
    mam_base_test_ppl = float(evaluate_wikitext2_ppl(model_mam_unfolded, tok_mam, precomputed_chunks=wt_test_mam, batch_size=args.wikitext_batch_size))
    mam_base_arc_r = evaluate_mcq_benchmark(model_mam_unfolded, tok_mam, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mam_base_obqa_r = evaluate_mcq_benchmark(model_mam_unfolded, tok_mam, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mam_base_wg_r = evaluate_winogrande_benchmark(model_mam_unfolded, tok_mam, wg_val, batch_size=args.eval_batch_size)
    mam_base_piqa_r = evaluate_mcq_benchmark(model_mam_unfolded, tok_mam, piqa_val, batch_size=args.eval_batch_size)
    mam_base_arc = float(mam_base_arc_r["acc_norm"])
    mam_base_obqa = float(mam_base_obqa_r["acc_norm"])
    mam_base_wg = float(mam_base_wg_r["acc"])
    mam_base_piqa = float(mam_base_piqa_r["acc_norm"])
    mam_items: Dict[str, Dict[str, List[int]]] = {
        "base": {"arc": list(mam_base_arc_r["item_correct_norm"]), "obqa": list(mam_base_obqa_r["item_correct_norm"])}
    }
    print(
        f"[Base Falcon-Mamba-7B] Dev={mam_base_dev['acc_norm']*100:.2f}% | ARC={mam_base_arc*100:.2f}% | "
        f"OBQA={mam_base_obqa*100:.2f}% | WG={mam_base_wg*100:.2f}% | PIQA={mam_base_piqa*100:.2f}% | TestPPL={mam_base_test_ppl:.3f}",
        flush=True,
    )
    del model_mam_unfolded
    _free_cuda()

    # 4A: Canonicalized Falcon-Mamba (3-Zone Pure-ID, sparse_6) -> Block B + Block D
    canon_mam_z3 = load_causal_lm(args.model_mamba, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(canon_mam_z3)
    fold_multi_zone_canonicalization(canon_mam_z3, zone_rotations=mam_s6_bundle["geom_z"]["zone_fold_tuples"], apply_rmsnorm_fold=False)
    canon_mam_z3 = canon_mam_z3.to(dtype=torch.bfloat16).eval()

    mam_b3_raw, mam_b3_raw_arc, mam_b3_raw_obqa = _run_b3_variant(
        canon_mam_z3, tok_mam, wt_dev_mam, wt_test_mam,
        mam_base_dev["acc_norm"], mam_base_dev_ppl, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl,
        "Mamba s6 B3_raw", SPARSE_6_MIDLATE, MAMBA_SPARSE6_MAP, donor_deltas_s6_runs["run_a"], mam_s6_bundle,
        alphas=b3_raw_alphas, wiener_filters=None, output_topk_frac=None,
    )
    mam_items["b3_raw"] = {"arc": mam_b3_raw_arc, "obqa": mam_b3_raw_obqa}

    mam_b3_w, mam_b3_w_arc, mam_b3_w_obqa = _run_b3_variant(
        canon_mam_z3, tok_mam, wt_dev_mam, wt_test_mam,
        mam_base_dev["acc_norm"], mam_base_dev_ppl, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl,
        "Mamba s6 B3_wiener", SPARSE_6_MIDLATE, MAMBA_SPARSE6_MAP, donor_deltas_s6_runs["run_a"], mam_s6_bundle,
        alphas=b3_denoised_alphas, wiener_filters=mam_s6_bundle["geom_z"]["wiener"], output_topk_frac=None,
    )
    mam_items["b3_wiener"] = {"arc": mam_b3_w_arc, "obqa": mam_b3_w_obqa}

    mam_b3_wt, mam_b3_wt_arc, mam_b3_wt_obqa = _run_b3_variant(
        canon_mam_z3, tok_mam, wt_dev_mam, wt_test_mam,
        mam_base_dev["acc_norm"], mam_base_dev_ppl, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl,
        "Mamba s6 B3_wiener_topk", SPARSE_6_MIDLATE, MAMBA_SPARSE6_MAP, donor_deltas_s6_runs["run_a"], mam_s6_bundle,
        alphas=b3_denoised_alphas, wiener_filters=mam_s6_bundle["geom_z"]["wiener"], output_topk_frac=topk_frac,
    )
    mam_items["b3_wiener_topk"] = {"arc": mam_b3_wt_arc, "obqa": mam_b3_wt_obqa}

    mam_pl_a, mam_pl_a_arc, mam_pl_a_obqa = _run_plasmid_eval(
        canon_mam_z3, tok_mam, wt_dev_mam, wt_test_mam,
        mam_base_dev["acc_norm"], mam_base_dev_ppl, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl,
        "Mamba Plasmid run_a", MAMBA_SPARSE6_MAP, mam_s6_bundle, plasmid_paths["mamba"]["run_a"],
        alphas=mamba_pl_alphas, fixed_bank="oof_residual", fixed_alpha=2.5,
    )
    mam_items["plasmid_run_a"] = {"arc": mam_pl_a_arc, "obqa": mam_pl_a_obqa}

    mam_pl_b, mam_pl_b_arc, mam_pl_b_obqa = _run_plasmid_eval(
        canon_mam_z3, tok_mam, wt_dev_mam, wt_test_mam,
        mam_base_dev["acc_norm"], mam_base_dev_ppl, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl,
        "Mamba Plasmid run_b", MAMBA_SPARSE6_MAP, mam_s6_bundle, plasmid_paths["mamba"]["run_b"],
        alphas=mamba_pl_alphas, fixed_bank="oof_residual", fixed_alpha=2.5,
    )
    mam_items["plasmid_run_b"] = {"arc": mam_pl_b_arc, "obqa": mam_pl_b_obqa}

    del canon_mam_z3
    _free_cuda()

    # 4B: Falcon-Mamba sparse_8 (4-Zone Pure-ID) low-alpha B3_raw bottom-clip audit
    canon_mam_z4 = load_causal_lm(args.model_mamba, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(canon_mam_z4)
    fold_multi_zone_canonicalization(canon_mam_z4, zone_rotations=mam_s8_bundle["geom_z"]["zone_fold_tuples"], apply_rmsnorm_fold=False)
    canon_mam_z4 = canon_mam_z4.to(dtype=torch.bfloat16).eval()

    mam_s8_b3_raw, mam_s8_b3_arc, mam_s8_b3_obqa = _run_b3_variant(
        canon_mam_z4, tok_mam, wt_dev_mam, wt_test_mam,
        mam_base_dev["acc_norm"], mam_base_dev_ppl, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl,
        "Mamba s8 B3_raw_lowalpha", SPARSE_8_FULLDEPTH, MAMBA_SPARSE8_MAP, donor_deltas_s8, mam_s8_bundle,
        alphas=[a for a in b3_raw_alphas if a <= 1.25], wiener_filters=None, output_topk_frac=None,
    )
    mam_items["s8_b3_raw_lowalpha"] = {"arc": mam_s8_b3_arc, "obqa": mam_s8_b3_obqa}
    del canon_mam_z4
    _free_cuda()

    # 4C: BLOCK C — 300-Step Supervised Residual-Stream-Only Ceiling on Falcon-Mamba-7B (ALL 64 mixers frozen)
    print("\n--- BLOCK C: 300-Step Supervised Residual-Stream-Only Ceiling on Falcon-Mamba-7B (Mixers Frozen) ---", flush=True)
    model_mam_frozen_fp32 = load_causal_lm(args.model_mamba, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(model_mam_frozen_fp32)
    model_mam_frozen = model_mam_frozen_fp32.to(dtype=torch.bfloat16).eval()
    del model_mam_frozen_fp32
    _free_cuda()

    cb_sup_res: Dict[int, Dict[str, Any]] = {}

    def _sup_cb(step_i: int, m_eval: Any, elapsed_s: float) -> None:
        t_res, arc_it, obqa_it = _eval_host_bundle(
            m_eval, tok_mam, wt_test_mam, mam_base_arc, mam_base_obqa, mam_base_wg, mam_base_piqa, mam_base_test_ppl
        )
        mam_items[f"sup_resid_{step_i}step"] = {"arc": arc_it, "obqa": obqa_it}
        cb_sup_res[step_i] = {
            "step": int(step_i),
            "elapsed_sec": round(elapsed_s, 2),
            "test_once": t_res,
            "arc_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(arc_it, mam_items["base"]["arc"], n_boot=args.n_bootstrap, seed=seed),
            "obqa_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(obqa_it, mam_items["base"]["obqa"], n_boot=args.n_bootstrap, seed=seed),
        }
        print(
            f"  ==> [Block C SupResidPlasmid M34-M54 step={step_i}] ({elapsed_s:.1f}s) | "
            f"ARC={t_res['arc_challenge_test']['acc_norm']*100:.2f}% ({t_res['arc_gain_pp']:+.2f}pp) | "
            f"OBQA={t_res['openbookqa_test']['acc_norm']*100:.2f}% ({t_res['obqa_gain_pp']:+.2f}pp) | "
            f"WG={t_res['wg_delta_pp']:+.2f} | PIQA={t_res['piqa_delta_pp']:+.2f} | TestPPL={t_res['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )

    set_global_seed(seed)
    _, sup_resid_meta = train_supervised_residual_plasmid_ceiling(
        base_model=model_mam_frozen,
        tokenizer=tok_mam,
        train_items=train_mcq,
        target_host_layers=[MAMBA_SPARSE6_MAP[la] for la in SPARSE_6_MIDLATE],
        d_model=d_model,
        d_latent=args.d_latent,
        k=args.topk,
        mu_by_host_layer=mam_mu_folded_by_lb,
        lr=args.lora_lr,
        max_steps=args.lora_steps,
        grad_accum_items=8,
        sft_weight=0.25,
        seed=seed,
        step_callback=_sup_cb,
        callback_steps=[args.b4_ref_step, args.lora_steps],
    )
    block_c_sup_resid = {
        "meta": sup_resid_meta,
        "step_5": cb_sup_res[args.b4_ref_step],
        "step_300": cb_sup_res[args.lora_steps],
    }
    del model_mam_frozen
    _free_cuda()
    phase4_elapsed = round(time.time() - t_p4, 2)

    # =========================================================================
    # PHASE 5: PAIRED BOOTSTRAP CONTRASTS + RERUN VARIANCE + HONEST RECOVERY %
    # =========================================================================
    print("\n--- PHASE 5: Paired Bootstrap Contrasts & Audit Summary ---", flush=True)

    def _compute_contrasts(item_map: Dict[str, Dict[str, List[int]]], pairs: List[Tuple[str, str, str]]) -> Dict[str, Dict[str, Any]]:
        out_arc, out_obqa = {}, {}
        for tag, ka, kb in pairs:
            out_arc[tag] = paired_bootstrap_ci_and_mcnemar(item_map[ka]["arc"], item_map[kb]["arc"], n_boot=args.n_bootstrap, seed=seed)
            out_obqa[tag] = paired_bootstrap_ci_and_mcnemar(item_map[ka]["obqa"], item_map[kb]["obqa"], n_boot=args.n_bootstrap, seed=seed)
            ra = out_arc[tag]
            print(
                f"  ARC {tag:40s}: {ra['diff_pp']:+6.2f} pp  95% CI [{ra['ci95_low_pp']:+6.2f}, {ra['ci95_high_pp']:+6.2f}] | p={ra['mcnemar_exact_p']:.3e}",
                flush=True,
            )
        return {"arc": out_arc, "obqa": out_obqa}

    print("[Mistral-7B-v0.3 Contrasts]", flush=True)
    mis_contrasts = _compute_contrasts(
        mis_items,
        [
            ("plasmid_run_a_minus_base", "plasmid_run_a", "base"),
            ("plasmid_run_a_minus_b3_raw", "plasmid_run_a", "b3_raw"),
            ("plasmid_run_a_minus_b3_wiener", "plasmid_run_a", "b3_wiener"),
            ("plasmid_run_a_minus_b3_wiener_topk", "plasmid_run_a", "b3_wiener_topk"),
            ("b3_wiener_minus_b3_raw", "b3_wiener", "b3_raw"),
            ("b3_wiener_topk_minus_b3_raw", "b3_wiener_topk", "b3_raw"),
            ("plasmid_run_a_minus_b4_6matched_300step", "plasmid_run_a", "b4_6matched_300step"),
            ("plasmid_run_a_minus_b4_full32_300step", "plasmid_run_a", "b4_full32_300step"),
            ("plasmid_run_a_minus_plasmid_run_b", "plasmid_run_a", "plasmid_run_b"),
        ],
    )

    print("[Falcon-Mamba-7B Contrasts]", flush=True)
    mam_contrasts = _compute_contrasts(
        mam_items,
        [
            ("plasmid_run_a_minus_base", "plasmid_run_a", "base"),
            ("plasmid_run_a_minus_b3_raw", "plasmid_run_a", "b3_raw"),
            ("plasmid_run_a_minus_b3_wiener", "plasmid_run_a", "b3_wiener"),
            ("plasmid_run_a_minus_b3_wiener_topk", "plasmid_run_a", "b3_wiener_topk"),
            ("b3_wiener_minus_b3_raw", "b3_wiener", "b3_raw"),
            ("b3_wiener_topk_minus_b3_raw", "b3_wiener_topk", "b3_raw"),
            ("sup_resid_300step_minus_base", "sup_resid_300step", "base"),
            ("plasmid_run_a_minus_sup_resid_300step", "plasmid_run_a", "sup_resid_300step"),
            ("plasmid_run_a_minus_plasmid_run_b", "plasmid_run_a", "plasmid_run_b"),
        ],
    )

    mis_b4_6m_300_mean_arc = block_a_mistral_agg["b4_6matched_300step"]["arc_gain_pp"]["mean"]
    mis_b4_6m_300_mean_obqa = block_a_mistral_agg["b4_6matched_300step"]["obqa_gain_pp"]["mean"]
    mis_b4_6m_300_s42_arc = block_a_mistral_per_seed[str(seed)]["step_300"]["test_once"]["arc_gain_pp"]
    mis_b4_f32_300_s42_arc = block_a_mistral_full32["step_300"]["test_once"]["arc_gain_pp"]

    rerun_variance = {
        "donor_s6_seed42": {
            "run_a": donor_rerun_info["run_a"],
            "run_b": donor_rerun_info["run_b"],
            "arc_abs_diff_pp": round(abs(donor_rerun_info["run_a"]["arc_gain_pp"] - donor_rerun_info["run_b"]["arc_gain_pp"]), 2),
            "obqa_abs_diff_pp": round(abs(donor_rerun_info["run_a"]["obqa_gain_pp"] - donor_rerun_info["run_b"]["obqa_gain_pp"]), 2),
        },
        "mistral_selected": summarize_rerun_variance(mis_pl_a["test_once"], mis_pl_b["test_once"]),
        "mistral_fixed_oof_a2_0": summarize_rerun_variance(mis_pl_a["fixed_config_test"], mis_pl_b["fixed_config_test"]),
        "mamba_selected": summarize_rerun_variance(mam_pl_a["test_once"], mam_pl_b["test_once"]),
        "mamba_fixed_oof_a2_5": summarize_rerun_variance(mam_pl_a["fixed_config_test"], mam_pl_b["fixed_config_test"]),
    }

    ref_recovery: Dict[str, Any] = {}
    if getattr(args, "reference_mistral_report", ""):
        ref_path = Path(args.reference_mistral_report)
        if ref_path.is_file():
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
            ref_z3 = (
                ref_data.get("aggregate_3seed_summary", {}).get("plasmid_3zone")
                or ref_data.get("aggregate", {}).get("three_zone_plasmid")
                or {}
            )
            ref_arc = ref_z3.get("arc_gain_pp", {}).get("mean")
            ref_obqa = ref_z3.get("obqa_gain_pp", {}).get("mean")
            if ref_arc is not None and ref_obqa is not None:
                ref_recovery = {
                    "reference_run_id": ref_data.get("run_id"),
                    "reference_report_path": str(ref_path),
                    "reference_3seed_arc_gain_pp": float(ref_arc),
                    "reference_3seed_obqa_gain_pp": float(ref_obqa),
                    "plasmid_3seed_recovery_pct_of_b4_6m_arc": compute_recovery_pct(float(ref_arc), mis_b4_6m_300_mean_arc),
                    "plasmid_3seed_recovery_pct_of_b4_6m_obqa": compute_recovery_pct(float(ref_obqa), mis_b4_6m_300_mean_obqa),
                }

    headline = {
        "block_a_mistral_3seed_b4_6matched_300step": {
            "arc_gain_pp": block_a_mistral_agg["b4_6matched_300step"]["arc_gain_pp"],
            "obqa_gain_pp": block_a_mistral_agg["b4_6matched_300step"]["obqa_gain_pp"],
            "test_ppl_rel_delta_pct": block_a_mistral_agg["b4_6matched_300step"]["test_ppl_rel_delta_pct"],
            "full32_s42_arc_gain_pp": mis_b4_f32_300_s42_arc,
            "full32_s42_obqa_gain_pp": block_a_mistral_full32["step_300"]["test_once"]["obqa_gain_pp"],
            "full32_s42_test_ppl_pct": block_a_mistral_full32["step_300"]["test_once"]["test_ppl_rel_delta_pct"],
            "plasmid_s42_live_recovery_pct_of_b4_6m_arc": compute_recovery_pct(mis_pl_a["test_once"]["arc_gain_pp"], mis_b4_6m_300_s42_arc),
            "plasmid_s42_live_recovery_pct_of_b4_f32_arc": compute_recovery_pct(mis_pl_a["test_once"]["arc_gain_pp"], mis_b4_f32_300_s42_arc),
            **ref_recovery,
        },
        "block_b_denoising_controls_mistral": {
            "b3_raw": {"alpha": mis_b3_raw["dev_selected"]["alpha"], "arc_gain_pp": mis_b3_raw["test_once"]["arc_gain_pp"], "obqa_gain_pp": mis_b3_raw["test_once"]["obqa_gain_pp"], "test_ppl_pct": mis_b3_raw["test_once"]["test_ppl_rel_delta_pct"]},
            "b3_wiener": {"alpha": mis_b3_w["dev_selected"]["alpha"], "arc_gain_pp": mis_b3_w["test_once"]["arc_gain_pp"], "obqa_gain_pp": mis_b3_w["test_once"]["obqa_gain_pp"], "test_ppl_pct": mis_b3_w["test_once"]["test_ppl_rel_delta_pct"]},
            "b3_wiener_topk": {"alpha": mis_b3_wt["dev_selected"]["alpha"], "arc_gain_pp": mis_b3_wt["test_once"]["arc_gain_pp"], "obqa_gain_pp": mis_b3_wt["test_once"]["obqa_gain_pp"], "test_ppl_pct": mis_b3_wt["test_once"]["test_ppl_rel_delta_pct"]},
            "plasmid_run_a": {"mode": mis_pl_a["dev_selected"]["noise_mode"], "alpha": mis_pl_a["dev_selected"]["alpha"], "arc_gain_pp": mis_pl_a["test_once"]["arc_gain_pp"], "obqa_gain_pp": mis_pl_a["test_once"]["obqa_gain_pp"], "test_ppl_pct": mis_pl_a["test_once"]["test_ppl_rel_delta_pct"]},
        },
        "block_b_denoising_controls_mamba": {
            "b3_raw": {"alpha": mam_b3_raw["dev_selected"]["alpha"], "arc_gain_pp": mam_b3_raw["test_once"]["arc_gain_pp"], "obqa_gain_pp": mam_b3_raw["test_once"]["obqa_gain_pp"], "test_ppl_pct": mam_b3_raw["test_once"]["test_ppl_rel_delta_pct"]},
            "b3_wiener": {"alpha": mam_b3_w["dev_selected"]["alpha"], "arc_gain_pp": mam_b3_w["test_once"]["arc_gain_pp"], "obqa_gain_pp": mam_b3_w["test_once"]["obqa_gain_pp"], "test_ppl_pct": mam_b3_w["test_once"]["test_ppl_rel_delta_pct"]},
            "b3_wiener_topk": {"alpha": mam_b3_wt["dev_selected"]["alpha"], "arc_gain_pp": mam_b3_wt["test_once"]["arc_gain_pp"], "obqa_gain_pp": mam_b3_wt["test_once"]["obqa_gain_pp"], "test_ppl_pct": mam_b3_wt["test_once"]["test_ppl_rel_delta_pct"]},
            "plasmid_run_a": {"mode": mam_pl_a["dev_selected"]["noise_mode"], "alpha": mam_pl_a["dev_selected"]["alpha"], "arc_gain_pp": mam_pl_a["test_once"]["arc_gain_pp"], "obqa_gain_pp": mam_pl_a["test_once"]["obqa_gain_pp"], "test_ppl_pct": mam_pl_a["test_once"]["test_ppl_rel_delta_pct"]},
            "s8_b3_raw_lowalpha": {"alpha": mam_s8_b3_raw["dev_selected"]["alpha"], "arc_gain_pp": mam_s8_b3_raw["test_once"]["arc_gain_pp"], "obqa_gain_pp": mam_s8_b3_raw["test_once"]["obqa_gain_pp"], "test_ppl_pct": mam_s8_b3_raw["test_once"]["test_ppl_rel_delta_pct"]},
        },
        "block_c_mamba_sup_resid_ceiling": {
            "trainable_params": sup_resid_meta["trainable_params"],
            "step_5_arc_gain_pp": block_c_sup_resid["step_5"]["test_once"]["arc_gain_pp"],
            "step_300_arc_gain_pp": block_c_sup_resid["step_300"]["test_once"]["arc_gain_pp"],
            "step_300_obqa_gain_pp": block_c_sup_resid["step_300"]["test_once"]["obqa_gain_pp"],
            "step_300_wg_delta_pp": block_c_sup_resid["step_300"]["test_once"]["wg_delta_pp"],
            "step_300_piqa_delta_pp": block_c_sup_resid["step_300"]["test_once"]["piqa_delta_pp"],
            "step_300_test_ppl_pct": block_c_sup_resid["step_300"]["test_once"]["test_ppl_rel_delta_pct"],
            "plasmid_recovery_pct_of_sup_resid_arc": compute_recovery_pct(
                mam_pl_a["test_once"]["arc_gain_pp"], block_c_sup_resid["step_300"]["test_once"]["arc_gain_pp"]
            ),
        },
        "block_d_rerun_variance": rerun_variance,
    }

    report = {
        "run_id": run_id,
        "audit_seed": seed,
        "mistral_b4_seeds": mistral_b4_seeds,
        "b3_raw_alphas": b3_raw_alphas,
        "b3_denoised_alphas": b3_denoised_alphas,
        "output_topk_frac": topk_frac,
        "apples_to_apples_alignment": {
            "llama_to_mistral_sparse6": mis_bundle["apples_to_apples"],
            "llama_to_mamba_sparse6": mam_s6_bundle["apples_to_apples"],
            "llama_to_mamba_sparse8": mam_s8_bundle["apples_to_apples"],
        },
        "block_a_mistral_b4_per_seed": block_a_mistral_per_seed,
        "block_a_mistral_b4_aggregate": block_a_mistral_agg,
        "block_a_mistral_b4_full32": block_a_mistral_full32,
        "block_b_mistral": {
            "b3_raw": mis_b3_raw,
            "b3_wiener": mis_b3_w,
            "b3_wiener_topk": mis_b3_wt,
            "plasmid_run_a": mis_pl_a,
            "plasmid_run_b": mis_pl_b,
            "contrasts": mis_contrasts,
        },
        "block_b_mamba": {
            "b3_raw": mam_b3_raw,
            "b3_wiener": mam_b3_w,
            "b3_wiener_topk": mam_b3_wt,
            "s8_b3_raw_lowalpha": mam_s8_b3_raw,
            "plasmid_run_a": mam_pl_a,
            "plasmid_run_b": mam_pl_b,
            "contrasts": mam_contrasts,
        },
        "block_c_mamba_sup_resid": block_c_sup_resid,
        "block_d_rerun_variance": rerun_variance,
        "headline_summary": headline,
        "timings_sec": {
            "phase1_alignment": phase1_elapsed,
            "phase2_donors_and_plasmids": phase2_elapsed,
            "phase3_mistral": phase3_elapsed,
            "phase4_mamba": phase4_elapsed,
            "total": round(time.time() - t_total, 2),
        },
    }

    out_path = out_dir / f"controls_ceilings_audit_7b_{run_id}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Controls & Ceilings Audit saved to {out_path} in {report['timings_sec']['total']:.1f}s", flush=True)
    print(json.dumps(headline, indent=2), flush=True)


if __name__ == "__main__":
    main()
