#!/usr/bin/env python3
"""
Mistral-7B-v0.3 Mechanistic Closure (Experiments 1A & 1B, Offline RTX PRO 6000)
===============================================================================
Resolves the two open causal questions on `Meta-Llama-3.1-8B -> Mistral-7B-v0.3`
strictly offline (`--local_files_only`) with zero test peeking (`Dev ΔPPL <= 3.0%`):

  - Experiment 1B (Causal Closure of Block B — 2x2 Factorial + B3 Controls):
      On identical `seed=42` Donor A (`sparse_6 = [12, 16, 20, 24, 28, 31]`), identical
      `harvest_ds`, and identical `level_0_clean` `CanonHostB_3Zone` (`Mistral-7B-v0.3`):
        1. B3_raw               (no Wiener, no student)
        2. B3_wiener            (exact Wiener, no student)
        3. CleanDecoder_NoWiener (RobustTopKPlasmid, noise_mode="clean", no Wiener)
        4. CleanDecoder_Wiener   (WienerFilteredPlasmid, noise_mode="clean", exact Wiener)
        5. NoiseRobust_NoWiener  (RobustTopKPlasmid, {oof_residual, universal}, no Wiener)
        6. NoiseRobustPlasmid    (WienerFilteredPlasmid, {oof_residual, universal}, exact Wiener)
      Separates bottleneck-decoder regularization vs. noise-robust training vs. Wiener filtering.

  - Experiment 1A (Causal Closure of Block C — Alignment Dose-Response Curve):
      Hold host architecture (`Mistral-7B-v0.3`), base accuracy, Donor A LoRA, and all 6
      graft sites fixed. Progressively degrade the 3-zone orthogonal Procrustes bases `R_z`
      via exact closed-form isotropic geodesic rotations
          R_z(theta) = R_z @ (cos(theta) * I + sin(theta) * J_z),   J_z^T = -J_z, J_z^2 = -I
      solved via bisection over theta >= 0 so mean `zone_pureid_val_cos` hits 5 calibrated
      levels: clean (~0.56) -> 0.51 -> 0.465 (Falcon-Mamba range) -> 0.40 -> 0.30.
      At each level, verify exact FP32 gauge invariance (`top1_agree == 1.0`), refit Wiener
      filters + OOF residuals + NoiseRobustPlasmid, and evaluate Dev-selected `B3_raw`,
      `B3_wiener`, `Plasmid_refit`, and `Plasmid_fixed_clean` on held-out ARC-C + OBQA +
      WikiText-2 PPL with paired bootstrap 95% CIs and exact McNemar p-values.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SPARSE_6_MIDLATE = [12, 16, 20, 24, 28, 31]
MISTRAL_SPARSE6_MAP = {l: l for l in SPARSE_6_MIDLATE}
MISTRAL_STACK_MAP = {l: l for l in range(12, 32)}
DEFAULT_TARGET_COS_LEVELS = [0.51, 0.465, 0.40, 0.30]


def make_skew_orthogonal_generator(d: int, seed: int) -> Any:
    """
    Constructs an exact skew-symmetric orthogonal generator `J in R^{d x d}` (FP64)
    satisfying `J^T = -J` and `J^2 = -I`, via Haar-uniform `U in O(d)`:
        J = U J_0 U^T = U_odd U_even^T - U_even U_odd^T.
    Then `Q(theta) = exp(theta * J) = cos(theta) * I + sin(theta) * J` is an exact
    closed-form `SO(d)` geodesic with uniform principal angle `theta` in all `d/2` planes.
    """
    import torch

    if d < 2 or (d % 2) != 0:
        raise ValueError(f"Dimension d must be an even integer >= 2, got d={d}")
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    A = torch.randn((d, d), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    diag_sign = torch.sign(torch.diagonal(R))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    U = Q * diag_sign.unsqueeze(0)
    u_even = U[:, 0::2]
    u_odd = U[:, 1::2]
    J = u_odd @ u_even.T - u_even @ u_odd.T
    return J.contiguous()


def geodesic_rotate_basis(R_z: Any, J_z: Any, theta: float) -> Any:
    """
    Applies exact closed-form `SO(d)` geodesic rotation `R_z(theta) = R_z @ exp(theta * J_z)`
    in FP64 and returns a contiguous FP32 orthogonal matrix.
    """
    import torch

    R64 = R_z.detach().to(device="cpu", dtype=torch.float64)
    J64 = J_z.detach().to(device="cpu", dtype=torch.float64)
    d = R64.shape[0]
    eye = torch.eye(d, dtype=torch.float64)
    Q_theta = math.cos(float(theta)) * eye + math.sin(float(theta)) * J64
    return (R64 @ Q_theta).to(dtype=torch.float32).contiguous()


def evaluate_mean_zone_val_cos(
    zone_rotations_R: Sequence[Any],
    zone_idx_by_la: Dict[int, int],
    target_layers_a: Sequence[int],
    layer_map: Dict[int, int],
    a_mlp_tr: Dict[int, Any],
    a_mlp_va: Dict[int, Any],
    b_norm_tr: Dict[int, Any],
    b_norm_va: Dict[int, Any],
    s_in_by_la: Dict[int, float],
    device: str = "cpu",
) -> Tuple[float, Dict[int, float]]:
    """Evaluates mean & per-layer `zone_pureid_val_cos` for candidate zone rotations."""
    import torch
    import torch.nn.functional as F

    per_layer: Dict[int, float] = {}
    with torch.no_grad():
        for la in target_layers_a:
            lb = int(layer_map[la])
            zi = int(zone_idx_by_la[la])
            R_z = zone_rotations_R[zi].to(device=device, dtype=torch.float32)
            a_tr = a_mlp_tr[la].to(device=device, dtype=torch.float32)
            a_va = a_mlp_va[la].to(device=device, dtype=torch.float32)
            b_tr = b_norm_tr[lb].to(device=device, dtype=torch.float32)
            b_va = b_norm_va[lb].to(device=device, dtype=torch.float32)

            mu_a = a_tr.mean(dim=0, keepdim=True)
            mu_b_z = (b_tr @ R_z).mean(dim=0, keepdim=True)
            b_hat = ((b_va @ R_z) - mu_b_z) / max(float(s_in_by_la[la]), 1e-8)
            a_c = a_va - mu_a
            per_layer[int(la)] = float(F.cosine_similarity(b_hat, a_c, dim=-1).mean().item())
    mean_cos = sum(per_layer.values()) / max(len(per_layer), 1)
    return float(mean_cos), per_layer


def find_theta_for_target_val_cos(
    base_zone_rotations_R: Sequence[Any],
    generators_J: Sequence[Any],
    zone_idx_by_la: Dict[int, int],
    target_layers_a: Sequence[int],
    layer_map: Dict[int, int],
    a_mlp_tr: Dict[int, Any],
    a_mlp_va: Dict[int, Any],
    b_norm_tr: Dict[int, Any],
    b_norm_va: Dict[int, Any],
    s_in_by_la: Dict[int, float],
    target_val_cos: float,
    n_iters: int = 28,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Bisects `theta in [0, pi/2]` so that `R_z(theta) = R_z @ exp(theta * J_z)` hits
    `target_val_cos` cleanly in mean `zone_pureid_val_cos` across `target_layers_a`.
    """
    cos0, per0 = evaluate_mean_zone_val_cos(
        base_zone_rotations_R, zone_idx_by_la, target_layers_a, layer_map,
        a_mlp_tr, a_mlp_va, b_norm_tr, b_norm_va, s_in_by_la, device=device,
    )
    if target_val_cos >= cos0:
        return {
            "theta_rad": 0.0,
            "theta_deg": 0.0,
            "target_val_cos": round(float(target_val_cos), 4),
            "achieved_val_cos": round(float(cos0), 4),
            "per_layer_val_cos": {int(k): round(float(v), 4) for k, v in per0.items()},
            "rotated_R": [R.detach().cpu().float().clone() for R in base_zone_rotations_R],
        }

    lo = 0.0
    hi = math.pi / 2.0
    best_theta = 0.0
    best_cos = cos0
    best_per = per0
    best_R = [R.detach().cpu().float().clone() for R in base_zone_rotations_R]

    for _ in range(int(n_iters)):
        mid = 0.5 * (lo + hi)
        cand_R = [geodesic_rotate_basis(R_z, J_z, mid) for R_z, J_z in zip(base_zone_rotations_R, generators_J)]
        c_mid, p_mid = evaluate_mean_zone_val_cos(
            cand_R, zone_idx_by_la, target_layers_a, layer_map,
            a_mlp_tr, a_mlp_va, b_norm_tr, b_norm_va, s_in_by_la, device=device,
        )
        if abs(c_mid - target_val_cos) < abs(best_cos - target_val_cos):
            best_theta = mid
            best_cos = c_mid
            best_per = p_mid
            best_R = cand_R
        if c_mid > target_val_cos:
            lo = mid
        else:
            hi = mid

    return {
        "theta_rad": round(float(best_theta), 6),
        "theta_deg": round(math.degrees(float(best_theta)), 3),
        "target_val_cos": round(float(target_val_cos), 4),
        "achieved_val_cos": round(float(best_cos), 4),
        "per_layer_val_cos": {int(k): round(float(v), 4) for k, v in best_per.items()},
        "rotated_R": best_R,
    }


def build_rotated_zone_geometry(
    zone_specs: Sequence[Tuple[int, int, List[int]]],
    rotated_R_list: Sequence[Any],
    target_layers_a: Sequence[int],
    layer_map: Dict[int, int],
    a_mlp_tr: Dict[int, Any],
    b_norm_tr: Dict[int, Any],
    a_mlp_va: Dict[int, Any],
    b_norm_va: Dict[int, Any],
    s_in_by_la: Dict[int, float],
    rho_out_by_la: Dict[int, float],
    wiener_k: int,
) -> Dict[str, Any]:
    """
    Reconstructs the complete 3-Zone Pure-ID geometry bundle (`zone_fold_tuples`,
    `maps_in`, `maps_out`, `mu_b_canon`, `wiener`, `oof_E`, and validation alignment stats)
    for any supplied list of orthogonal zone bases `rotated_R_list`.
    """
    import torch
    import torch.nn.functional as F
    from src.gate3_procrustes import ProcrustesMap
    from src.gate4_plasmid import fit_wiener_platonic_filter

    zone_rotations_R = [R.detach().cpu().float().contiguous() for R in rotated_R_list]
    zone_fold_tuples: List[Tuple[int, torch.Tensor]] = []
    for (sb, _eb, _dls), R_z in zip(zone_specs, zone_rotations_R):
        zone_fold_tuples.append((int(sb), R_z.T.contiguous()))

    def _zone_idx_for_lb(lb: int) -> int:
        for zi, (sb, eb, _dls) in enumerate(zone_specs):
            if sb <= lb < eb:
                return zi
        raise ValueError(f"Host layer {lb} not covered by zone_specs={zone_specs}")

    d_model = int(a_mlp_tr[target_layers_a[0]].shape[-1])
    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)

    maps_in: Dict[int, ProcrustesMap] = {}
    maps_out: Dict[int, ProcrustesMap] = {}
    mu_b_canon: Dict[int, torch.Tensor] = {}
    wiener: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_E: Dict[int, torch.Tensor] = {}
    per_layer_stats: Dict[str, Dict[str, Any]] = {}

    for la in target_layers_a:
        lb = int(layer_map[la])
        zi = _zone_idx_for_lb(lb)
        R_z = zone_rotations_R[zi]

        mu_a = a_mlp_tr[la].float().mean(dim=0)
        b_rot_tr = (b_norm_tr[lb].float() @ R_z).contiguous()
        b_rot_va = (b_norm_va[lb].float() @ R_z).contiguous()
        mu_b_z = b_rot_tr.mean(dim=0)
        mu_b_canon[la] = mu_b_z.cpu()

        s_in = float(s_in_by_la[la])
        rho_out = float(rho_out_by_la[la])

        pm_in = ProcrustesMap(R=eye_d.clone(), s=s_in, mu_A=mu_a.cpu().clone(), mu_B=mu_b_z.cpu().clone())
        pm_out = ProcrustesMap(R=eye_d.clone(), s=rho_out, mu_A=zero_d.clone(), mu_B=zero_d.clone())
        maps_in[la] = pm_in
        maps_out[la] = pm_out

        u_hat_va = (b_rot_va - mu_b_z.unsqueeze(0)) / max(s_in, 1e-8)
        u_a_va = a_mlp_va[la].float() - mu_a.unsqueeze(0)
        z_cos = float(F.cosine_similarity(u_hat_va, u_a_va, dim=-1).mean().item())
        z_err = float((u_hat_va - u_a_va).norm(dim=-1).mean().item() / max(float(u_a_va.norm(dim=-1).mean().item()), 1e-8))

        V_z, w_z, wst_z = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_rot_tr, a_mlp_va[la], b_rot_va, pm_in, k_max=wiener_k
        )
        u_w = ((u_hat_va @ V_z.float()) * w_z.float()) @ V_z.float().T
        z_w_cos = float(F.cosine_similarity(u_w, u_a_va, dim=-1).mean().item())

        u_hat_tr = (b_rot_tr - mu_b_z.unsqueeze(0)) / max(s_in, 1e-8)
        u_a_tr = a_mlp_tr[la].float() - mu_a.unsqueeze(0)
        oof_e_z = (u_hat_tr - u_a_tr).float().cpu()

        wiener[la] = (V_z.cpu(), w_z.cpu())
        oof_E[la] = oof_e_z
        per_layer_stats[f"L{la:02d}->H{lb:02d}"] = {
            "zone_idx": int(zi),
            "zone_pureid_val_cos": round(z_cos, 4),
            "zone_pureid_err_sig": round(z_err, 4),
            "zone_wiener_val_cos": round(z_w_cos, 4),
            "wiener_mean_w": round(float(w_z.mean().item()), 4),
            "wiener_k_eff": round(float(wst_z.get("k_eff", 0.0)), 2),
        }

    mean_cos = round(
        sum(v["zone_pureid_val_cos"] for v in per_layer_stats.values()) / max(len(per_layer_stats), 1), 4
    )
    mean_w_cos = round(
        sum(v["zone_wiener_val_cos"] for v in per_layer_stats.values()) / max(len(per_layer_stats), 1), 4
    )
    mean_err = round(
        sum(v["zone_pureid_err_sig"] for v in per_layer_stats.values()) / max(len(per_layer_stats), 1), 4
    )
    mean_w = round(
        sum(v["wiener_mean_w"] for v in per_layer_stats.values()) / max(len(per_layer_stats), 1), 4
    )
    return {
        "zone_specs": list(zone_specs),
        "zone_rotations_R": zone_rotations_R,
        "zone_fold_tuples": zone_fold_tuples,
        "maps_in": maps_in,
        "maps_out": maps_out,
        "mu_b_canon": mu_b_canon,
        "wiener": wiener,
        "oof_E": oof_E,
        "per_layer_stats": per_layer_stats,
        "summary": {
            "mean_zone_pureid_val_cos": mean_cos,
            "mean_zone_wiener_val_cos": mean_w_cos,
            "mean_zone_pureid_err_sig": mean_err,
            "mean_wiener_w": mean_w,
        },
    }


def _strip_item_arrays(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("item_correct")}


def _extract_ci95_pair(stats: Dict[str, Any]) -> List[float]:
    return [float(stats["ci95_low_pp"]), float(stats["ci95_high_pp"])]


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mistral-7B Mechanistic Closure (Exp 1A Dose-Response & Exp 1B 2x2 Ablation)")
    p.add_argument("--model_a", type=str, required=True, help="Donor Llama-3.1-8B path")
    p.add_argument("--model_mistral", type=str, required=True, help="Host Mistral-7B-v0.3 path")
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, required=True)
    p.add_argument("--wikitext_file", type=str, required=True)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target_val_cos_levels", type=str, default="0.51,0.465,0.40,0.30")
    p.add_argument("--b3_raw_alphas", type=str, default="0.15,0.25,0.40,0.55,0.75,1.00,1.25,1.50")
    p.add_argument("--b3_wiener_alphas", type=str, default="0.15,0.25,0.40,0.55,0.75,1.00,1.25,1.50,2.00")
    p.add_argument("--clean_decoder_alphas", type=str, default="0.50,0.75,1.00,1.25,1.50,1.75,2.00,2.50")
    p.add_argument("--plasmid_clean_alphas", type=str, default="1.00,1.25,1.50,1.75,2.00,2.50")
    p.add_argument("--plasmid_degraded_alphas", type=str, default="1.00,1.50,2.00,2.50,3.00,3.50")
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
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1500)
    p.add_argument("--null_weight", type=float, default=0.5)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--max_harvest_items", type=int, default=2400)
    p.add_argument("--n_null_anchors", type=int, default=2500)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--out_dir", type=str, default="results/mistral_mechanistic_closure_7b")
    p.add_argument("--artifacts_dir", type=str, default="artifacts/mistral_mechanistic_closure_7b")
    return p.parse_args()


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    from scripts.run_mamba_cross_arch_7b import (
        _harvest_sublayer_output_median_rms,
        build_three_zone_bounds_for_host_b,
        compute_linear_cka_matrix_gpu,
    )
    from scripts.run_mamba_stage1a_diag_7b import _build_zone_geometry
    from src.anchors import harvest_dual_residual_states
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
    from src.config import set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import fit_affine_procrustes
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
    seed = int(args.seed)
    target_cos_levels = _parse_float_list(args.target_val_cos_levels)
    b3_raw_alphas = _parse_float_list(args.b3_raw_alphas)
    b3_wiener_alphas = _parse_float_list(args.b3_wiener_alphas)
    clean_dec_alphas = _parse_float_list(args.clean_decoder_alphas)
    pl_clean_alphas = _parse_float_list(args.plasmid_clean_alphas)
    pl_deg_alphas = _parse_float_list(args.plasmid_degraded_alphas)

    print("\n================ MISTRAL-7B MECHANISTIC CLOSURE (EXP 1A & 1B) ================", flush=True)
    print(f"run_id={run_id} | seed={seed} | target_cos_levels={target_cos_levels}", flush=True)

    # -------------------------------------------------------------------------
    # Load strictly disjoint benchmarks, anchors, and WikiText-2 splits
    # -------------------------------------------------------------------------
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
    for tok in (tok_a, tok_mis):
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

    n_wt_tot = args.wikitext_dev_chunks + args.wikitext_test_chunks
    wt_mis_all = load_wikitext2_chunks(
        tok_mis, max_chunks=n_wt_tot, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file
    )
    wt_dev_mis = wt_mis_all[: args.wikitext_dev_chunks]
    wt_test_mis = wt_mis_all[args.wikitext_dev_chunks : n_wt_tot]

    # =========================================================================
    # PHASE 1: HARVEST ANCHORS & CLEAN 3-ZONE GEOMETRY (LLAMA -> MISTRAL)
    # =========================================================================
    t_p1 = time.time()
    print("\n--- PHASE 1: Donor A & Mistral-7B-v0.3 Anchors + Clean 3-Zone Geometry ---", flush=True)
    model_a_fp32 = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a_fp32) == "rmsnorm":
        fold_rmsnorm_gains(model_a_fp32)
    blocks_a = get_transformer_blocks(model_a_fp32)
    d_model = get_hidden_size(model_a_fp32)
    donor_base_mlps: Dict[int, Dict[str, torch.Tensor]] = {}
    for la in SPARSE_6_MIDLATE:
        mlp = blocks_a[la].mlp
        donor_base_mlps[la] = {
            "gate_proj": mlp.gate_proj.weight.data.detach().cpu().to(torch.bfloat16).clone(),
            "up_proj": mlp.up_proj.weight.data.detach().cpu().to(torch.bfloat16).clone(),
            "down_proj": mlp.down_proj.weight.data.detach().cpu().to(torch.bfloat16).clone(),
        }
    model_a_bf16 = model_a_fp32.to(dtype=torch.bfloat16).eval()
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
        model_a_bf16, tok_a, val_anchors[:128], target_layers=SPARSE_6_MIDLATE, batch_size=args.harvest_batch_size
    )
    del model_a_fp32, model_a_bf16
    _free_cuda()

    # Load Mistral FP32, capture invariance probe logits BEFORE folding, then fold RMSNorm & harvest anchors
    probe_enc = tok_mis(val_anchors[:4], return_tensors="pt", padding=True, truncation=True, max_length=64)
    probe_ids = probe_enc["input_ids"].to(device)
    probe_mask = probe_enc["attention_mask"].to(device)

    model_mis_fp32 = load_causal_lm(args.model_mistral, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    with torch.no_grad():
        ref_fp32_logits = model_mis_fp32(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False).logits.detach().cpu()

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

    # Also measure Base Mistral metrics on folded BF16 once (gauge-invariant with unfolded)
    model_mis_bf16 = model_mis_fp32.to(dtype=torch.bfloat16).eval()
    base_dev = evaluate_mcq_benchmark(model_mis_bf16, tok_mis, dev_mcq, batch_size=args.eval_batch_size)
    base_dev_ppl = float(evaluate_wikitext2_ppl(model_mis_bf16, tok_mis, precomputed_chunks=wt_dev_mis, batch_size=args.wikitext_batch_size))
    base_test_ppl = float(evaluate_wikitext2_ppl(model_mis_bf16, tok_mis, precomputed_chunks=wt_test_mis, batch_size=args.wikitext_batch_size))
    base_arc_r = evaluate_mcq_benchmark(model_mis_bf16, tok_mis, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_obqa_r = evaluate_mcq_benchmark(model_mis_bf16, tok_mis, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_wg_r = evaluate_winogrande_benchmark(model_mis_bf16, tok_mis, wg_val, batch_size=args.eval_batch_size)
    base_piqa_r = evaluate_mcq_benchmark(model_mis_bf16, tok_mis, piqa_val, batch_size=args.eval_batch_size)
    base_dev_acc = float(base_dev["acc_norm"])
    base_arc = float(base_arc_r["acc_norm"])
    base_obqa = float(base_obqa_r["acc_norm"])
    base_wg = float(base_wg_r["acc"])
    base_piqa = float(base_piqa_r["acc_norm"])
    base_arc_items = list(base_arc_r["item_correct_norm"])
    base_obqa_items = list(base_obqa_r["item_correct_norm"])
    print(
        f"[Base Mistral-7B-v0.3] Dev={base_dev_acc*100:.2f}% | ARC={base_arc*100:.2f}% | "
        f"OBQA={base_obqa*100:.2f}% | WG={base_wg*100:.2f}% | PIQA={base_piqa*100:.2f}% | "
        f"DevPPL={base_dev_ppl:.3f} | TestPPL={base_test_ppl:.3f}",
        flush=True,
    )
    del model_mis_fp32, model_mis_bf16
    _free_cuda()

    # Fit per-layer scale factors & clean 3-Zone Pure-ID geometry
    mis_cka_norm = compute_linear_cka_matrix_gpu(a_mlp_tr, mis_tr, device=str(device))
    mu_a_by_la: Dict[int, torch.Tensor] = {}
    s_in_by_la: Dict[int, float] = {}
    rho_out_by_la: Dict[int, float] = {}
    for la in SPARSE_6_MIDLATE:
        pm_in = fit_affine_procrustes(a_mlp_tr[la], mis_tr[la], fast_fp32=True, scale_mode="median_rms")
        mu_a_by_la[la] = pm_in.mu_A.float().cpu().clone()
        s_in_by_la[la] = float(pm_in.s)
        rho_out_by_la[la] = float(mis_rms[la] / max(a_sub_rms[la], 1e-8))

    zone_specs = build_three_zone_bounds_for_host_b(MISTRAL_SPARSE6_MAP, n_layers_b=n_layers_mis)
    base_geom_z = _build_zone_geometry(
        zone_specs=zone_specs,
        target_layers_a=SPARSE_6_MIDLATE,
        matched_layer_map=MISTRAL_STACK_MAP,
        cka_matrix_norm=mis_cka_norm,
        a_mlp_tr=a_mlp_tr,
        b_norm_tr=mis_tr,
        a_out_tr=a_out_tr,
        b_out_tr=mis_out_tr,
        a_mlp_va=a_mlp_va,
        b_norm_va=mis_va,
        a_out_va=a_out_va,
        b_out_va=mis_out_va,
        s_in_by_la=s_in_by_la,
        rho_out_by_la=rho_out_by_la,
        wiener_k=args.wiener_k,
        seed=seed,
    )
    del a_out_tr, a_out_va, mis_out_tr, mis_out_va
    _free_cuda()

    zone_idx_by_la: Dict[int, int] = {}
    for la in SPARSE_6_MIDLATE:
        for zi, (sb, eb, _dls) in enumerate(zone_specs):
            if sb <= la < eb:
                zone_idx_by_la[la] = zi
                break

    # Build clean level_0 geometry via unified builder + solve exact bisected geodesic levels
    clean_R_list = list(base_geom_z["zone_rotations_R"])
    geom_by_level: Dict[str, Dict[str, Any]] = {}
    level_meta: Dict[str, Dict[str, Any]] = {}

    geom_0 = build_rotated_zone_geometry(
        zone_specs=zone_specs,
        rotated_R_list=clean_R_list,
        target_layers_a=SPARSE_6_MIDLATE,
        layer_map=MISTRAL_SPARSE6_MAP,
        a_mlp_tr=a_mlp_tr,
        b_norm_tr=mis_tr,
        a_mlp_va=a_mlp_va,
        b_norm_va=mis_va,
        s_in_by_la=s_in_by_la,
        rho_out_by_la=rho_out_by_la,
        wiener_k=args.wiener_k,
    )
    geom_by_level["level_0_clean"] = geom_0
    level_meta["level_0_clean"] = {
        "theta_rad": 0.0,
        "theta_deg": 0.0,
        "target_val_cos": geom_0["summary"]["mean_zone_pureid_val_cos"],
        "achieved_val_cos": geom_0["summary"]["mean_zone_pureid_val_cos"],
        "summary": geom_0["summary"],
        "per_layer_stats": geom_0["per_layer_stats"],
    }
    print(
        f"  [level_0_clean] theta=0.00 deg | mean_val_cos={geom_0['summary']['mean_zone_pureid_val_cos']:.4f} | "
        f"wiener_cos={geom_0['summary']['mean_zone_wiener_val_cos']:.4f} | mean_w={geom_0['summary']['mean_wiener_w']:.4f}",
        flush=True,
    )

    generators_J = [make_skew_orthogonal_generator(d_model, seed=seed + 1000 + zi) for zi in range(len(zone_specs))]
    degraded_level_names: List[str] = []
    for idx_t, t_cos in enumerate(target_cos_levels, start=1):
        lname = f"level_{idx_t}_cos{int(round(t_cos * 1000)):03d}"
        degraded_level_names.append(lname)
        sol = find_theta_for_target_val_cos(
            base_zone_rotations_R=clean_R_list,
            generators_J=generators_J,
            zone_idx_by_la=zone_idx_by_la,
            target_layers_a=SPARSE_6_MIDLATE,
            layer_map=MISTRAL_SPARSE6_MAP,
            a_mlp_tr=a_mlp_tr,
            a_mlp_va=a_mlp_va,
            b_norm_tr=mis_tr,
            b_norm_va=mis_va,
            s_in_by_la=s_in_by_la,
            target_val_cos=t_cos,
            n_iters=28,
            device=str(device),
        )
        # Verify exact orthogonality of rotated bases
        orth_errs = [
            float((R.T @ R - torch.eye(d_model)).abs().max().item())
            for R in sol["rotated_R"]
        ]
        geom_k = build_rotated_zone_geometry(
            zone_specs=zone_specs,
            rotated_R_list=sol["rotated_R"],
            target_layers_a=SPARSE_6_MIDLATE,
            layer_map=MISTRAL_SPARSE6_MAP,
            a_mlp_tr=a_mlp_tr,
            b_norm_tr=mis_tr,
            a_mlp_va=a_mlp_va,
            b_norm_va=mis_va,
            s_in_by_la=s_in_by_la,
            rho_out_by_la=rho_out_by_la,
            wiener_k=args.wiener_k,
        )
        geom_by_level[lname] = geom_k
        level_meta[lname] = {
            "theta_rad": sol["theta_rad"],
            "theta_deg": sol["theta_deg"],
            "target_val_cos": sol["target_val_cos"],
            "achieved_val_cos": geom_k["summary"]["mean_zone_pureid_val_cos"],
            "max_orth_err": round(max(orth_errs), 7),
            "summary": geom_k["summary"],
            "per_layer_stats": geom_k["per_layer_stats"],
        }
        print(
            f"  [{lname}] theta={sol['theta_deg']:.2f} deg | target={t_cos:.3f} -> "
            f"achieved={geom_k['summary']['mean_zone_pureid_val_cos']:.4f} | "
            f"wiener_cos={geom_k['summary']['mean_zone_wiener_val_cos']:.4f} | "
            f"mean_w={geom_k['summary']['mean_wiener_w']:.4f} | orth_err={max(orth_errs):.2e}",
            flush=True,
        )

    del a_mlp_tr, a_mlp_va, mis_tr, mis_va, generators_J
    _free_cuda()
    phase1_elapsed = round(time.time() - t_p1, 2)

    # =========================================================================
    # PHASE 2: DONOR A (LLAMA-3.1-8B) 300-STEP LORA + SINGLE SHARED HARVEST_DS
    # =========================================================================
    t_p2 = time.time()
    print("\n--- PHASE 2: RMSNorm-Folded Donor A LoRA (seed=42) + On-Policy Harvest ---", flush=True)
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
    donor_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    donor_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
    donor_info = {
        "seed": seed,
        "final_loss": lora_meta["final_loss"],
        "elapsed_sec": lora_meta["elapsed_sec"],
        "base_arc_acc_norm": base_a_arc["acc_norm"],
        "base_obqa_acc_norm": base_a_obqa["acc_norm"],
        "arc_acc_norm": donor_arc["acc_norm"],
        "arc_gain_pp": round((donor_arc["acc_norm"] - base_a_arc["acc_norm"]) * 100.0, 2),
        "obqa_acc_norm": donor_obqa["acc_norm"],
        "obqa_gain_pp": round((donor_obqa["acc_norm"] - base_a_obqa["acc_norm"]) * 100.0, 2),
    }
    print(
        f"[Donor A LoRA s={seed}] ARC={donor_arc['acc_norm']*100:.2f}% ({donor_info['arc_gain_pp']:+.2f}pp) | "
        f"OBQA={donor_obqa['acc_norm']*100:.2f}% ({donor_info['obqa_gain_pp']:+.2f}pp)",
        flush=True,
    )
    donor_deltas = extract_mlp_lora_deltas(peft_a, target_layers=SPARSE_6_MIDLATE)

    anchor_mu = {la: mu_a_by_la[la].unsqueeze(0) for la in SPARSE_6_MIDLATE}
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
    phase2_elapsed = round(time.time() - t_p2, 2)

    # -------------------------------------------------------------------------
    # Shared evaluation helpers
    # -------------------------------------------------------------------------
    def _build_canon_mistral(geom: Dict[str, Any], tag: str) -> Tuple[Any, Dict[str, Any]]:
        m_fp32 = load_causal_lm(args.model_mistral, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
        fold_rmsnorm_gains(m_fp32)
        fold_multi_zone_canonicalization(m_fp32, zone_rotations=geom["zone_fold_tuples"], apply_rmsnorm_fold=False)
        with torch.no_grad():
            fold_logits = m_fp32(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False).logits.detach().cpu()
        inv = verify_detailed_functional_invariance(
            ref_fp32_logits, fold_logits, max_mean_tol=2e-3, max_abs_tol=2e-2, strict=False
        )
        print(
            f"  [Gauge Invariance {tag}] max_logit_diff={inv['max_logit_diff']:.3e} | "
            f"mean_logit_diff={inv['mean_logit_diff']:.3e} | top1_agree={inv['top1_agree']:.4f}",
            flush=True,
        )
        m_bf16 = m_fp32.to(dtype=torch.bfloat16).eval()
        del m_fp32
        _free_cuda()
        return m_bf16, inv

    def _eval_test_bundle(m_eval: Any, eval_retention: bool = True) -> Tuple[Dict[str, Any], List[int], List[int]]:
        arc_r = evaluate_mcq_benchmark(m_eval, tok_mis, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        obqa_r = evaluate_mcq_benchmark(m_eval, tok_mis, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        t_ppl = float(evaluate_wikitext2_ppl(m_eval, tok_mis, precomputed_chunks=wt_test_mis, batch_size=args.wikitext_batch_size))
        arc_it = list(arc_r["item_correct_norm"])
        obqa_it = list(obqa_r["item_correct_norm"])
        res: Dict[str, Any] = {
            "arc_challenge_test": _strip_item_arrays(arc_r),
            "arc_gain_pp": round((arc_r["acc_norm"] - base_arc) * 100.0, 2),
            "openbookqa_test": _strip_item_arrays(obqa_r),
            "obqa_gain_pp": round((obqa_r["acc_norm"] - base_obqa) * 100.0, 2),
            "test_wikitext_ppl": round(t_ppl, 4),
            "test_ppl_rel_delta_pct": round(((t_ppl - base_test_ppl) / max(base_test_ppl, 1e-8)) * 100.0, 2),
        }
        if eval_retention:
            wg_r = evaluate_winogrande_benchmark(m_eval, tok_mis, wg_val, batch_size=args.eval_batch_size)
            piqa_r = evaluate_mcq_benchmark(m_eval, tok_mis, piqa_val, batch_size=args.eval_batch_size)
            res["winogrande_val"] = _strip_item_arrays(wg_r)
            res["wg_delta_pp"] = round((wg_r["acc"] - base_wg) * 100.0, 2)
            res["piqa_val"] = _strip_item_arrays(piqa_r)
            res["piqa_delta_pp"] = round((piqa_r["acc_norm"] - base_piqa) * 100.0, 2)
        return res, arc_it, obqa_it

    def _run_b3(
        canon_host: Any,
        geom: Dict[str, Any],
        tag: str,
        alphas: List[float],
        use_wiener: bool,
        eval_retention: bool,
    ) -> Tuple[Dict[str, Any], List[int], List[int]]:
        w_arg = geom["wiener"] if use_wiener else None
        sweep: List[Dict[str, Any]] = []
        for alpha in alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=canon_host,
                donor_base_mlps=donor_base_mlps,
                donor_lora_deltas=donor_deltas,
                mu_a=mu_a_by_la,
                mu_b_canon=geom["mu_b_canon"],
                s_in=s_in_by_la,
                rho_out=rho_out_by_la,
                alpha=alpha,
                layer_map=MISTRAL_SPARSE6_MAP,
                r_in_by_layer=None,
                r_out_by_layer=None,
                wiener_filters=w_arg,
                output_topk_frac=None,
            ) as g:
                dev_m = evaluate_mcq_benchmark(canon_host, tok_mis, dev_mcq, batch_size=args.eval_batch_size)
                ppl_d = float(evaluate_wikitext2_ppl(canon_host, tok_mis, precomputed_chunks=wt_dev_mis, batch_size=args.wikitext_batch_size))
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
            donor_base_mlps=donor_base_mlps,
            donor_lora_deltas=donor_deltas,
            mu_a=mu_a_by_la,
            mu_b_canon=geom["mu_b_canon"],
            s_in=s_in_by_la,
            rho_out=rho_out_by_la,
            alpha=float(best["alpha"]),
            layer_map=MISTRAL_SPARSE6_MAP,
            r_in_by_layer=None,
            r_out_by_layer=None,
            wiener_filters=w_arg,
            output_topk_frac=None,
        ) as g:
            t_res, arc_it, obqa_it = _eval_test_bundle(canon_host, eval_retention=eval_retention)
            t_res["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
            t_res["alpha"] = float(best["alpha"])
        print(
            f"  ==> [TEST {tag} a={best['alpha']:.2f} feas={feas}] "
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
            "arc_vs_base": paired_bootstrap_ci_and_mcnemar(arc_it, base_arc_items, n_boot=args.n_bootstrap, seed=seed),
            "obqa_vs_base": paired_bootstrap_ci_and_mcnemar(obqa_it, base_obqa_items, n_boot=args.n_bootstrap, seed=seed),
        }, arc_it, obqa_it

    def _train_and_eval_plasmid_family(
        canon_host: Any,
        geom: Dict[str, Any],
        tag: str,
        noise_modes: Sequence[str],
        use_wiener: bool,
        alphas: List[float],
        eval_retention: bool,
        save_prefix: str,
        prebuilt_ckpts: Optional[Dict[str, Path]] = None,
    ) -> Tuple[Dict[str, Any], List[int], List[int], Dict[str, Path]]:
        ckpt_map: Dict[str, Path] = {}
        train_stats: Dict[str, Any] = {}
        if prebuilt_ckpts is not None:
            ckpt_map = dict(prebuilt_ckpts)
        else:
            for nm in noise_modes:
                set_global_seed(seed)
                pl_bank, pl_st = train_real_skill_plasmid_bank(
                    dataset=harvest_ds,
                    d_model=d_model,
                    wiener_filters=geom["wiener"] if use_wiener else None,
                    noise_mode=nm,
                    oof_residuals=geom["oof_E"] if nm == "oof_residual" else None,
                    d_latent=args.d_latent,
                    k=args.topk,
                    steps=args.plasmid_steps,
                    lr=3e-3,
                    batch_size=256,
                    null_weight=args.null_weight,
                    device=str(device),
                    seed=seed,
                )
                mean_r2 = round(sum(v["clean_R2"] for v in pl_st.values()) / max(len(pl_st), 1), 4)
                mean_null = round(sum(v["null_over_sig"] for v in pl_st.values()) / max(len(pl_st), 1), 4)
                ckpt = art_dir / f"{save_prefix}_{nm}_s{seed}.pt"
                save_robust_plasmid_bank(
                    pl_bank,
                    ckpt,
                    metadata={
                        "tag": tag,
                        "noise_mode": nm,
                        "use_wiener": use_wiener,
                        "seed": seed,
                        "mean_clean_R2": mean_r2,
                        "mean_null_over_sig": mean_null,
                    },
                )
                ckpt_map[nm] = ckpt
                train_stats[nm] = {
                    "mean_clean_R2": mean_r2,
                    "mean_null_over_sig": mean_null,
                    "per_layer": {str(k): v for k, v in pl_st.items()},
                }
                del pl_bank
                _free_cuda()

        sweep: List[Dict[str, Any]] = []
        for nm in noise_modes:
            pl_bank, _ = load_robust_plasmid_bank(ckpt_map[nm], map_location=str(device))
            for alpha in alphas:
                with ZeroShotPlasmidGraft(
                    host_model=canon_host,
                    plasmids=pl_bank,
                    layer_map=MISTRAL_SPARSE6_MAP,
                    procrustes_maps=geom["maps_in"],
                    procrustes_maps_out=geom["maps_out"],
                    alpha=alpha,
                    clamp_ratio=None,
                ) as g:
                    dev_m = evaluate_mcq_benchmark(canon_host, tok_mis, dev_mcq, batch_size=args.eval_batch_size)
                    ppl_d = float(evaluate_wikitext2_ppl(canon_host, tok_mis, precomputed_chunks=wt_dev_mis, batch_size=args.wikitext_batch_size))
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
        sel_nm = str(best["noise_mode"])
        pl_sel, _ = load_robust_plasmid_bank(ckpt_map[sel_nm], map_location=str(device))
        with ZeroShotPlasmidGraft(
            host_model=canon_host,
            plasmids=pl_sel,
            layer_map=MISTRAL_SPARSE6_MAP,
            procrustes_maps=geom["maps_in"],
            procrustes_maps_out=geom["maps_out"],
            alpha=float(best["alpha"]),
            clamp_ratio=None,
        ) as g:
            t_res, arc_it, obqa_it = _eval_test_bundle(canon_host, eval_retention=eval_retention)
            t_res["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
            t_res["noise_mode"] = sel_nm
            t_res["alpha"] = float(best["alpha"])
        del pl_sel
        _free_cuda()

        print(
            f"  ==> [TEST {tag} sel={sel_nm}@{best['alpha']:.2f} feas={feas}] "
            f"ARC={t_res['arc_challenge_test']['acc_norm']*100:.2f}% ({t_res['arc_gain_pp']:+.2f}pp) | "
            f"OBQA={t_res['openbookqa_test']['acc_norm']*100:.2f}% ({t_res['obqa_gain_pp']:+.2f}pp) | "
            f"TestPPL={t_res['test_ppl_rel_delta_pct']:+.2f}%",
            flush=True,
        )
        return {
            "train_stats": train_stats,
            "dev_sweep": sweep,
            "dev_selected": best,
            "dev_feasible": feas,
            "test_once": t_res,
            "arc_vs_base": paired_bootstrap_ci_and_mcnemar(arc_it, base_arc_items, n_boot=args.n_bootstrap, seed=seed),
            "obqa_vs_base": paired_bootstrap_ci_and_mcnemar(obqa_it, base_obqa_items, n_boot=args.n_bootstrap, seed=seed),
        }, arc_it, obqa_it, ckpt_map

    # =========================================================================
    # PHASE 3: EXPERIMENT 1B — 2x2 CAUSAL ABLATION ON CLEAN LEVEL_0
    # =========================================================================
    t_exp1b = time.time()
    print("\n--- PHASE 3: Experiment 1B (2x2 CleanDecoder vs. NoiseRobustPlasmid + B3 Controls) ---", flush=True)
    canon_0, inv_0 = _build_canon_mistral(geom_0, tag="level_0_clean")
    level_meta["level_0_clean"]["gauge_invariance"] = inv_0

    exp1b_items: Dict[str, Dict[str, List[int]]] = {
        "base": {"arc": base_arc_items, "obqa": base_obqa_items}
    }
    exp1b_results: Dict[str, Any] = {}

    b3_raw_0, it_a, it_o = _run_b3(canon_0, geom_0, "Exp1B B3_raw", b3_raw_alphas, use_wiener=False, eval_retention=True)
    exp1b_results["B3_raw"] = b3_raw_0
    exp1b_items["B3_raw"] = {"arc": it_a, "obqa": it_o}

    b3_w_0, it_a, it_o = _run_b3(canon_0, geom_0, "Exp1B B3_wiener", b3_wiener_alphas, use_wiener=True, eval_retention=True)
    exp1b_results["B3_wiener"] = b3_w_0
    exp1b_items["B3_wiener"] = {"arc": it_a, "obqa": it_o}

    cd_nw, it_a, it_o, _ = _train_and_eval_plasmid_family(
        canon_0, geom_0, "Exp1B CleanDecoder_NoWiener",
        noise_modes=("clean",), use_wiener=False, alphas=clean_dec_alphas,
        eval_retention=True, save_prefix="exp1b_clean_nowiener",
    )
    exp1b_results["CleanDecoder_NoWiener"] = cd_nw
    exp1b_items["CleanDecoder_NoWiener"] = {"arc": it_a, "obqa": it_o}

    cd_w, it_a, it_o, _ = _train_and_eval_plasmid_family(
        canon_0, geom_0, "Exp1B CleanDecoder_Wiener",
        noise_modes=("clean",), use_wiener=True, alphas=clean_dec_alphas,
        eval_retention=True, save_prefix="exp1b_clean_wiener",
    )
    exp1b_results["CleanDecoder_Wiener"] = cd_w
    exp1b_items["CleanDecoder_Wiener"] = {"arc": it_a, "obqa": it_o}

    nr_nw, it_a, it_o, _ = _train_and_eval_plasmid_family(
        canon_0, geom_0, "Exp1B NoiseRobust_NoWiener",
        noise_modes=("oof_residual", "universal"), use_wiener=False, alphas=clean_dec_alphas,
        eval_retention=True, save_prefix="exp1b_noisy_nowiener",
    )
    exp1b_results["NoiseRobust_NoWiener"] = nr_nw
    exp1b_items["NoiseRobust_NoWiener"] = {"arc": it_a, "obqa": it_o}

    nr_w, it_a, it_o, clean_nr_ckpts = _train_and_eval_plasmid_family(
        canon_0, geom_0, "Exp1B NoiseRobustPlasmid",
        noise_modes=("oof_residual", "universal"), use_wiener=True, alphas=pl_clean_alphas,
        eval_retention=True, save_prefix="exp1b_noisy_wiener",
    )
    exp1b_results["NoiseRobustPlasmid"] = nr_w
    exp1b_items["NoiseRobustPlasmid"] = {"arc": it_a, "obqa": it_o}

    del canon_0
    _free_cuda()

    # Exact paired comparisons for Exp 1B 2x2 factorization
    pairwise_specs_1b = [
        ("CleanDecoder_NoWiener", "B3_raw", "pure_bottleneck_no_wiener_no_noise"),
        ("CleanDecoder_Wiener", "B3_wiener", "pure_bottleneck_given_wiener"),
        ("NoiseRobustPlasmid", "CleanDecoder_Wiener", "pure_noise_training_given_wiener"),
        ("NoiseRobust_NoWiener", "CleanDecoder_NoWiener", "pure_noise_training_no_wiener"),
        ("NoiseRobustPlasmid", "NoiseRobust_NoWiener", "pure_wiener_given_noise_training"),
        ("CleanDecoder_Wiener", "CleanDecoder_NoWiener", "pure_wiener_given_clean_training"),
        ("NoiseRobustPlasmid", "B3_wiener", "full_plasmid_vs_b3_wiener"),
        ("NoiseRobustPlasmid", "B3_raw", "full_plasmid_vs_b3_raw"),
        ("NoiseRobustPlasmid", "CleanDecoder_NoWiener", "full_plasmid_vs_clean_nowiener"),
    ]
    exp1b_pairwise: Dict[str, Any] = {}
    for lhs, rhs, label in pairwise_specs_1b:
        exp1b_pairwise[label] = {
            "lhs": lhs,
            "rhs": rhs,
            "arc": paired_bootstrap_ci_and_mcnemar(
                exp1b_items[lhs]["arc"], exp1b_items[rhs]["arc"], n_boot=args.n_bootstrap, seed=seed
            ),
            "obqa": paired_bootstrap_ci_and_mcnemar(
                exp1b_items[lhs]["obqa"], exp1b_items[rhs]["obqa"], n_boot=args.n_bootstrap, seed=seed
            ),
        }
    exp1b_elapsed = round(time.time() - t_exp1b, 2)

    # =========================================================================
    # PHASE 4: EXPERIMENT 1A — 5-POINT ALIGNMENT DOSE-RESPONSE CURVE
    # =========================================================================
    t_exp1a = time.time()
    print("\n--- PHASE 4: Experiment 1A (5-Point Geodesic Alignment Dose-Response Curve) ---", flush=True)
    clean_winning_nm = str(nr_w["dev_selected"]["noise_mode"])
    clean_fixed_ckpt = {clean_winning_nm: clean_nr_ckpts[clean_winning_nm]}

    exp1a_levels: Dict[str, Any] = {
        "level_0_clean": {
            "geometry": level_meta["level_0_clean"],
            "B3_raw": b3_raw_0,
            "B3_wiener": b3_w_0,
            "Plasmid_refit": nr_w,
            "Plasmid_fixed_clean": {
                "note": "Identical to Plasmid_refit at theta=0",
                "dev_selected": nr_w["dev_selected"],
                "test_once": nr_w["test_once"],
                "arc_vs_base": nr_w["arc_vs_base"],
                "obqa_vs_base": nr_w["obqa_vs_base"],
            },
            "pairwise": {
                "plasmid_refit_vs_b3_wiener_arc": exp1b_pairwise["full_plasmid_vs_b3_wiener"]["arc"],
                "plasmid_refit_vs_b3_wiener_obqa": exp1b_pairwise["full_plasmid_vs_b3_wiener"]["obqa"],
                "plasmid_refit_vs_b3_raw_arc": exp1b_pairwise["full_plasmid_vs_b3_raw"]["arc"],
                "plasmid_refit_vs_b3_raw_obqa": exp1b_pairwise["full_plasmid_vs_b3_raw"]["obqa"],
            },
        }
    }

    for lname in degraded_level_names:
        print(f"\n  >>> Dose-Response Level: {lname} (target_cos={level_meta[lname]['target_val_cos']:.3f}) <<<", flush=True)
        geom_k = geom_by_level[lname]
        canon_k, inv_k = _build_canon_mistral(geom_k, tag=lname)
        level_meta[lname]["gauge_invariance"] = inv_k

        b3r_k, b3r_a, b3r_o = _run_b3(canon_k, geom_k, f"{lname} B3_raw", b3_raw_alphas, use_wiener=False, eval_retention=False)
        b3w_k, b3w_a, b3w_o = _run_b3(canon_k, geom_k, f"{lname} B3_wiener", b3_wiener_alphas, use_wiener=True, eval_retention=False)
        pl_refit_k, plr_a, plr_o, _ = _train_and_eval_plasmid_family(
            canon_k, geom_k, f"{lname} Plasmid_refit",
            noise_modes=("oof_residual", "universal"), use_wiener=True, alphas=pl_deg_alphas,
            eval_retention=True, save_prefix=f"exp1a_{lname}_refit",
        )
        pl_fix_k, plf_a, plf_o, _ = _train_and_eval_plasmid_family(
            canon_k, geom_k, f"{lname} Plasmid_fixed_clean",
            noise_modes=(clean_winning_nm,), use_wiener=True, alphas=pl_deg_alphas,
            eval_retention=False, save_prefix=f"exp1a_{lname}_fixed",
            prebuilt_ckpts=clean_fixed_ckpt,
        )

        exp1a_levels[lname] = {
            "geometry": level_meta[lname],
            "B3_raw": b3r_k,
            "B3_wiener": b3w_k,
            "Plasmid_refit": pl_refit_k,
            "Plasmid_fixed_clean": pl_fix_k,
            "pairwise": {
                "plasmid_refit_vs_b3_wiener_arc": paired_bootstrap_ci_and_mcnemar(plr_a, b3w_a, n_boot=args.n_bootstrap, seed=seed),
                "plasmid_refit_vs_b3_wiener_obqa": paired_bootstrap_ci_and_mcnemar(plr_o, b3w_o, n_boot=args.n_bootstrap, seed=seed),
                "plasmid_refit_vs_b3_raw_arc": paired_bootstrap_ci_and_mcnemar(plr_a, b3r_a, n_boot=args.n_bootstrap, seed=seed),
                "plasmid_refit_vs_b3_raw_obqa": paired_bootstrap_ci_and_mcnemar(plr_o, b3r_o, n_boot=args.n_bootstrap, seed=seed),
                "plasmid_refit_vs_fixed_clean_arc": paired_bootstrap_ci_and_mcnemar(plr_a, plf_a, n_boot=args.n_bootstrap, seed=seed),
                "plasmid_refit_vs_fixed_clean_obqa": paired_bootstrap_ci_and_mcnemar(plr_o, plf_o, n_boot=args.n_bootstrap, seed=seed),
            },
        }
        del canon_k
        _free_cuda()

    exp1a_elapsed = round(time.time() - t_exp1a, 2)

    # -------------------------------------------------------------------------
    # Build crisp headline summary tables for immediate inspection
    # -------------------------------------------------------------------------
    exp1b_table = {}
    for cond_name in (
        "B3_raw",
        "B3_wiener",
        "CleanDecoder_NoWiener",
        "CleanDecoder_Wiener",
        "NoiseRobust_NoWiener",
        "NoiseRobustPlasmid",
    ):
        r = exp1b_results[cond_name]
        t = r["test_once"]
        exp1b_table[cond_name] = {
            "dev_selected": r["dev_selected"],
            "arc_gain_pp": t["arc_gain_pp"],
            "arc_ci95": _extract_ci95_pair(r["arc_vs_base"]),
            "arc_mcnemar_p": r["arc_vs_base"]["mcnemar_exact_p"],
            "obqa_gain_pp": t["obqa_gain_pp"],
            "obqa_ci95": _extract_ci95_pair(r["obqa_vs_base"]),
            "obqa_mcnemar_p": r["obqa_vs_base"]["mcnemar_exact_p"],
            "wg_delta_pp": t.get("wg_delta_pp"),
            "piqa_delta_pp": t.get("piqa_delta_pp"),
            "test_ppl_rel_delta_pct": t["test_ppl_rel_delta_pct"],
            "mean_rel_delta": t.get("mean_rel_delta"),
        }

    exp1a_curve: List[Dict[str, Any]] = []
    for lname in ["level_0_clean"] + degraded_level_names:
        lv = exp1a_levels[lname]
        g_meta = lv["geometry"]
        exp1a_curve.append(
            {
                "level": lname,
                "theta_deg": g_meta["theta_deg"],
                "mean_zone_pureid_val_cos": g_meta["summary"]["mean_zone_pureid_val_cos"],
                "mean_zone_wiener_val_cos": g_meta["summary"]["mean_zone_wiener_val_cos"],
                "mean_wiener_w": g_meta["summary"]["mean_wiener_w"],
                "gauge_top1_agree": g_meta["gauge_invariance"]["top1_agree"],
                "B3_raw_arc_pp": lv["B3_raw"]["test_once"]["arc_gain_pp"],
                "B3_raw_obqa_pp": lv["B3_raw"]["test_once"]["obqa_gain_pp"],
                "B3_raw_ppl_pct": lv["B3_raw"]["test_once"]["test_ppl_rel_delta_pct"],
                "B3_wiener_arc_pp": lv["B3_wiener"]["test_once"]["arc_gain_pp"],
                "B3_wiener_obqa_pp": lv["B3_wiener"]["test_once"]["obqa_gain_pp"],
                "B3_wiener_ppl_pct": lv["B3_wiener"]["test_once"]["test_ppl_rel_delta_pct"],
                "Plasmid_refit_arc_pp": lv["Plasmid_refit"]["test_once"]["arc_gain_pp"],
                "Plasmid_refit_arc_ci95": _extract_ci95_pair(lv["Plasmid_refit"]["arc_vs_base"]),
                "Plasmid_refit_obqa_pp": lv["Plasmid_refit"]["test_once"]["obqa_gain_pp"],
                "Plasmid_refit_obqa_ci95": _extract_ci95_pair(lv["Plasmid_refit"]["obqa_vs_base"]),
                "Plasmid_refit_ppl_pct": lv["Plasmid_refit"]["test_once"]["test_ppl_rel_delta_pct"],
                "Plasmid_refit_sel": f"{lv['Plasmid_refit']['test_once']['noise_mode']}@{lv['Plasmid_refit']['test_once']['alpha']}",
                "Plasmid_fixed_clean_arc_pp": lv["Plasmid_fixed_clean"]["test_once"]["arc_gain_pp"],
                "Plasmid_fixed_clean_obqa_pp": lv["Plasmid_fixed_clean"]["test_once"]["obqa_gain_pp"],
                "Plasmid_refit_vs_B3_wiener_arc": lv["pairwise"]["plasmid_refit_vs_b3_wiener_arc"],
            }
        )

    payload = {
        "run_id": run_id,
        "seed": seed,
        "elapsed_sec": {
            "phase1_geometry": phase1_elapsed,
            "phase2_donor_harvest": phase2_elapsed,
            "exp1b_ablation": exp1b_elapsed,
            "exp1a_dose_response": exp1a_elapsed,
            "total": round(time.time() - t_total, 2),
        },
        "config": {
            "target_layers": SPARSE_6_MIDLATE,
            "d_latent": args.d_latent,
            "topk": args.topk,
            "plasmid_steps": args.plasmid_steps,
            "null_weight": args.null_weight,
            "wiener_k": args.wiener_k,
            "max_harvest_items": args.max_harvest_items,
            "n_null_anchors": args.n_null_anchors,
            "dev_ppl_cap_pct": args.dev_ppl_cap_pct,
            "target_val_cos_levels": target_cos_levels,
        },
        "donor_a": donor_info,
        "base_mistral": {
            "dev_acc_norm": base_dev_acc,
            "dev_wikitext_ppl": round(base_dev_ppl, 4),
            "arc_challenge_test": _strip_item_arrays(base_arc_r),
            "openbookqa_test": _strip_item_arrays(base_obqa_r),
            "winogrande_val": _strip_item_arrays(base_wg_r),
            "piqa_val": _strip_item_arrays(base_piqa_r),
            "test_wikitext_ppl": round(base_test_ppl, 4),
        },
        "headline_summary": {
            "exp1b_2x2_table": exp1b_table,
            "exp1b_pairwise_contrasts": {
                k: {
                    "lhs": v["lhs"],
                    "rhs": v["rhs"],
                    "arc_diff_pp": v["arc"]["diff_pp"],
                    "arc_ci95": _extract_ci95_pair(v["arc"]),
                    "arc_mcnemar_p": v["arc"]["mcnemar_exact_p"],
                    "obqa_diff_pp": v["obqa"]["diff_pp"],
                    "obqa_ci95": _extract_ci95_pair(v["obqa"]),
                    "obqa_mcnemar_p": v["obqa"]["mcnemar_exact_p"],
                }
                for k, v in exp1b_pairwise.items()
            },
            "exp1a_dose_response_curve": exp1a_curve,
        },
        "experiment_1b_details": {
            "conditions": exp1b_results,
            "pairwise": exp1b_pairwise,
        },
        "experiment_1a_details": exp1a_levels,
    }

    out_path = out_dir / f"mistral_mechanistic_closure_7b_{run_id}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved mechanistic closure report to {out_path} (total {payload['elapsed_sec']['total']}s)", flush=True)
    print("\n=== HEADLINE SUMMARY ===", flush=True)
    print(json.dumps(payload["headline_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
