from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoTokenizer

from scripts.run_7b_multitoken import (
    _build_donor_identity_maps,
    _compute_late_stacked_rotation,
    _extract_lm_head_weight,
)
from scripts.run_tier2_gate35_gate45 import (
    evaluate_shared_vocab_lm_head_alignment,
    find_shared_single_token_vocab_pairs,
)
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
from src.gate3_procrustes import (
    ProcrustesMap,
    build_proportional_layer_map,
    fit_affine_procrustes,
    match_layers_by_r2,
)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Full-Depth L0-31 Cross-Layer Alignment Atlas (32x32 CKA + Off-Diagonal Procrustes) "
            "& Sparse Full-Depth vs Two-Block (R_mid + R_late) Cross-Family Transfer Diagnostic"
        )
    )
    p.add_argument("--model_a", type=str, required=True)
    p.add_argument("--model_b", type=str, required=True)
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, default=None)
    p.add_argument("--wikitext_file", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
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
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--artifacts_dir", type=str, default="fulldepth_plasmids")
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
    Fits unit-Frobenius-balanced stacked orthogonal Procrustes `R_zone` across `layers_a`,
    preventing larger-norm deeper layers from drowning out earlier layers within the zone.
    Returns `R_zone` [d, d] in CPU FP32 such that `X_B @ R_zone ≈ X_A` (pass `R_zone.T` to
    `fold_multi_zone_canonicalization`).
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


def main() -> None:
    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_global = time.time()
    seed = int(args.seed)
    set_global_seed(seed)
    device = resolve_device(args.device)
    run_id = generate_run_id()
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ FULL-DEPTH L0-31 ATLAS & SPARSE / TWO-BLOCK KILL GATE ================\n"
        f"run_id={run_id} | Donor A={args.model_a} -> Host B={args.model_b} | seed={seed} | device={device}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 0. Exact Same Strict 3-Way Disjoint Split as Run A (Zero Test Peeking)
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

    shared_vocab_pairs = find_shared_single_token_vocab_pairs(tok_a, tok_b, max_pairs=12000)

    # Candidate transfer schedules
    SCHEDULES: Dict[str, List[int]] = {
        "sparse_6_full": [6, 12, 18, 24, 29, 31],
        "sparse_6_midlate": [12, 16, 20, 24, 28, 31],
        "two_block_16_31": list(range(16, 32)),
        "late_4_anchor": [28, 29, 30, 31],
    }
    needed_donor_layers = sorted({l for ls in SCHEDULES.values() for l in ls})

    # -------------------------------------------------------------------------
    # PHASE 1: Full L0-31 (32x32) Alignment Atlas & Two-Block FP32 Invariance
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    print("\n================ PHASE 1: Full L0-31 (32x32) CKA/Procrustes Atlas & Two-Block Invariance ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)
    lm_head_a = _extract_lm_head_weight(model_a)

    # Save Donor A base MLP weights for B3 (all layers touched by any schedule)
    blocks_a = get_transformer_blocks(model_a)
    donor_base_mlps_cpu: Dict[int, Dict[str, torch.Tensor]] = {}
    for l_idx in needed_donor_layers:
        mlp = blocks_a[l_idx].mlp
        donor_base_mlps_cpu[l_idx] = {
            name: getattr(mlp, name).weight.data.detach().cpu().to(torch.bfloat16).clone()
            for name in ("gate_proj", "up_proj", "down_proj")
        }

    model_a = model_a.to(dtype=torch.bfloat16).eval()
    all_32_layers = list(range(n_layers_a))
    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, val_anchors[:64], all_32_layers, batch_size=args.harvest_batch_size)

    base_donor_dev = evaluate_mcq_benchmark(model_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
    base_donor_arc = evaluate_mcq_benchmark(model_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    base_donor_obqa = evaluate_mcq_benchmark(model_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(
        f"[Base Donor A (Llama-3.1-8B)] Dev={base_donor_dev['acc_norm']:.4f} | "
        f"ARC-C test={base_donor_arc['acc_norm']:.4f} | OBQA={base_donor_obqa['acc_norm']:.4f}",
        flush=True,
    )
    del model_a
    _free_cuda()

    # Load Host B in FP32 for harvesting + Two-Block (R_mid + R_late) FP32 invariance check
    model_b = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    d_model_b = get_hidden_size(model_b)
    n_layers_b = get_num_layers(model_b)
    assert d_model_a == d_model_b and n_layers_a == n_layers_b
    d_model = d_model_a
    diag_layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)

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
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_dev[:8]))

    if detect_norm_type(model_b) == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    lm_head_b_raw = _extract_lm_head_weight(model_b)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.harvest_batch_size)
        b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.harvest_batch_size)
        med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, val_anchors[:64], all_32_layers, batch_size=args.harvest_batch_size)

    # Full 32x32 Linear CKA matrix on MLP-input residual states (validation anchors)
    dtw_map, cka_mat = match_layers_by_r2(a_mlp_tr, b_mlp_tr, a_mlp_va, b_mlp_va)

    # Compute Two-Block Canonicalization (R_mid on L16..23, R_late_24_31 on L24..31) & Single R_late_16_31 ref
    R_late_16_31, R_last = _compute_late_stacked_rotation(
        a_layer_tr=a_layer_tr,
        b_layer_tr=b_layer_tr,
        layer_map=diag_layer_map,
        split_layer_a=16,
        n_layers_a=n_layers_a,
        scale_mode="median_rms",
    )
    R_mid_16_23 = _compute_zone_stacked_rotation(a_layer_tr, b_layer_tr, range(16, 24), diag_layer_map, scale_mode="median_rms")
    R_late_24_31 = _compute_zone_stacked_rotation(a_layer_tr, b_layer_tr, range(24, 32), diag_layer_map, scale_mode="median_rms")

    lm_head_rlate24 = evaluate_shared_vocab_lm_head_alignment(lm_head_a, lm_head_b_raw @ R_late_24_31.float(), shared_vocab_pairs)
    lm_head_rlate16 = evaluate_shared_vocab_lm_head_alignment(lm_head_a, lm_head_b_raw @ R_late_16_31.float(), shared_vocab_pairs)
    print(
        f"[Phase 1 lm_head] R_late(16-31) Top1={lm_head_rlate16['top1_retrieval']:.4f} (Top5={lm_head_rlate16['top5_retrieval']:.4f}) | "
        f"R_late(24-31) Top1={lm_head_rlate24['top1_retrieval']:.4f} (Top5={lm_head_rlate24['top5_retrieval']:.4f})",
        flush=True,
    )

    # Verify exact FP32 functional invariance of Two-Block Multi-Zone Canonicalization!
    two_zone_info = fold_multi_zone_canonicalization(
        model_b,
        zone_rotations=[(16, R_mid_16_23.T), (24, R_late_24_31.T)],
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
    assert abs_dppl_fp32 < 0.01, f"Two-Block FP32 PPL invariance failed: {abs_dppl_fp32}"
    inv_metrics["abs_delta_ppl_fp32"] = round(abs_dppl_fp32, 6)
    print(
        f"[Phase 1 Two-Block (R_mid+R_late) FP32 Invariance PASS] "
        f"mean_diff={inv_metrics['mean_logit_diff']:.3e} | max_diff={inv_metrics['max_logit_diff']:.3e} | "
        f"top1={inv_metrics['top1_agree']:.6f} | |dPPL|={abs_dppl_fp32:.6f}",
        flush=True,
    )
    del model_b
    _free_cuda()

    # Full L0..L31 Atlas: Diagonal vs Peak Off-Diagonal Procrustes, 5-fold OOF, Wiener, and Zone Comparison
    full_32_atlas: Dict[str, Any] = {}
    pm_in_diag: Dict[int, ProcrustesMap] = {}
    pm_out_diag: Dict[int, ProcrustesMap] = {}
    pm_in_best: Dict[int, ProcrustesMap] = {}
    pm_out_best: Dict[int, ProcrustesMap] = {}
    best_layer_map: Dict[int, int] = {}
    wiener_diag: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_diag: Dict[int, torch.Tensor] = {}
    wiener_best: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_best: Dict[int, torch.Tensor] = {}
    rho_diag: Dict[int, float] = {}
    rho_best: Dict[int, float] = {}

    for la in range(n_layers_a):
        # 1) Diagonal (la -> la)
        pm_d = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[la], fast_fp32=True, scale_mode="median_rms")
        val_cos_d, err_sig_d = _eval_procrustes_pair_val(pm_d, a_mlp_va[la], b_mlp_va[la])
        V_d, w_d, wst_d = fit_wiener_platonic_filter(a_mlp_tr[la], b_mlp_tr[la], a_mlp_va[la], b_mlp_va[la], pm_d, k_max=args.wiener_k)
        oof_E_d, oof_st_d = compute_oof_procrustes_residuals(a_mlp_tr[la], b_mlp_tr[la], n_folds=5, scale_mode="median_rms", seed=42 + la)
        pm_out_d_raw = fit_affine_procrustes(a_layer_tr[la], b_layer_tr[la], fast_fp32=True, scale_mode="median_rms")
        rho_d = float(med_rms_b[la] / max(med_rms_a[la], 1e-8))
        pm_out_d = ProcrustesMap(
            R=pm_out_d_raw.R,
            s=rho_d,
            mu_A=torch.zeros(d_model, dtype=torch.float32),
            mu_B=torch.zeros(d_model, dtype=torch.float32),
        )
        pm_in_diag[la] = pm_d
        pm_out_diag[la] = pm_out_d
        wiener_diag[la] = (V_d.cpu(), w_d.cpu())
        oof_diag[la] = oof_E_d.cpu()
        rho_diag[la] = rho_d

        # 2) Peak Off-Diagonal Search around argmax_b CKA[la, b]
        lb_cka = int(cka_mat[la].argmax().item())
        cka_diag = float(cka_mat[la, la].item())
        cka_peak = float(cka_mat[la, lb_cka].item())

        cand_lbs = sorted({c for c in (la, lb_cka - 1, lb_cka, lb_cka + 1) if 0 <= c < n_layers_b})
        best_lb = la
        best_pm_in = pm_d
        best_val_cos = val_cos_d
        best_err_sig = err_sig_d
        for cand_lb in cand_lbs:
            if cand_lb == la:
                continue
            pm_c = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[cand_lb], fast_fp32=True, scale_mode="median_rms")
            vc_c, es_c = _eval_procrustes_pair_val(pm_c, a_mlp_va[la], b_mlp_va[cand_lb])
            if vc_c > best_val_cos + 0.002:
                best_lb = cand_lb
                best_pm_in = pm_c
                best_val_cos = vc_c
                best_err_sig = es_c

        best_layer_map[la] = best_lb
        pm_in_best[la] = best_pm_in
        if best_lb == la:
            pm_out_best[la] = pm_out_d
            wiener_best[la] = wiener_diag[la]
            oof_best[la] = oof_diag[la]
            rho_best[la] = rho_d
        else:
            pm_out_b_raw = fit_affine_procrustes(a_layer_tr[la], b_layer_tr[best_lb], fast_fp32=True, scale_mode="median_rms")
            rho_b = float(med_rms_b[best_lb] / max(med_rms_a[la], 1e-8))
            pm_out_best[la] = ProcrustesMap(
                R=pm_out_b_raw.R,
                s=rho_b,
                mu_A=torch.zeros(d_model, dtype=torch.float32),
                mu_B=torch.zeros(d_model, dtype=torch.float32),
            )
            rho_best[la] = rho_b
            if la in needed_donor_layers:
                V_b, w_b, _ = fit_wiener_platonic_filter(
                    a_mlp_tr[la], b_mlp_tr[best_lb], a_mlp_va[la], b_mlp_va[best_lb], best_pm_in, k_max=args.wiener_k
                )
                oof_E_b, _ = compute_oof_procrustes_residuals(
                    a_mlp_tr[la], b_mlp_tr[best_lb], n_folds=5, scale_mode="median_rms", seed=142 + la
                )
                wiener_best[la] = (V_b.cpu(), w_b.cpu())
                oof_best[la] = oof_E_b.cpu()

        # 3) Compare single R_late(16-31) vs Two-Block R_mid(16-23) / R_late(24-31) on L16..31
        zone_cos = None
        single_rlate_cos = None
        if la >= 16:
            R_z = R_mid_16_23 if la < 24 else R_late_24_31
            pm_z = ProcrustesMap(R=R_z, s=pm_d.s, mu_A=pm_d.mu_A, mu_B=pm_d.mu_B)
            pm_s = ProcrustesMap(R=R_late_16_31, s=pm_d.s, mu_A=pm_d.mu_A, mu_B=pm_d.mu_B)
            zone_cos, _ = _eval_procrustes_pair_val(pm_z, a_mlp_va[la], b_mlp_va[la])
            single_rlate_cos, _ = _eval_procrustes_pair_val(pm_s, a_mlp_va[la], b_mlp_va[la])

        row = {
            "layer_a": la,
            "cka_diag": round(cka_diag, 4),
            "cka_peak_lb": lb_cka,
            "cka_peak": round(cka_peak, 4),
            "dtw_lb": int(dtw_map[la]),
            "diag_val_cos": round(val_cos_d, 4),
            "diag_err_sig": round(err_sig_d, 4),
            "diag_oof_cos": oof_st_d["oof_centered_cos"],
            "best_lb": best_lb,
            "best_val_cos": round(best_val_cos, 4),
            "best_err_sig": round(best_err_sig, 4),
            "wiener_top32_r": wst_d["mean_r_top32"],
            "wiener_top128_r": wst_d["mean_r_top128"],
            "wiener_all_r": wst_d["mean_r_all"],
            "s_in_diag": round(float(pm_d.s), 4),
            "rho_out_diag": round(rho_d, 4),
            "single_rlate16_cos": round(single_rlate_cos, 4) if single_rlate_cos is not None else None,
            "two_block_zone_cos": round(zone_cos, 4) if zone_cos is not None else None,
        }
        full_32_atlas[f"L{la:02d}"] = row
        zone_str = (
            f" | 1blk={single_rlate_cos:.4f} -> 2blk={zone_cos:.4f} ({zone_cos - single_rlate_cos:+.4f})"
            if zone_cos is not None and single_rlate_cos is not None
            else ""
        )
        print(
            f"[Atlas L{la:02d}] CKA(diag={cka_diag:.3f}, pk=L{lb_cka:02d}:{cka_peak:.3f}) | "
            f"Diag_val={val_cos_d:.4f} (OOF={oof_st_d['oof_centered_cos']:.4f}, err/sig={err_sig_d:.3f}) | "
            f"Best=L{best_lb:02d}({best_val_cos:.4f}) | W_all={wst_d['mean_r_all']:.3f} | rho={rho_d:.3f}{zone_str}",
            flush=True,
        )

    # Precompute Two-Block CanonHostB Pure-ID coordinates for L16..31
    mu_A_all = {l: pm_in_diag[l].mu_A.float().cpu() for l in range(n_layers_a)}
    mu_B_twoblk: Dict[int, torch.Tensor] = {}
    for l in range(16, 32):
        R_z = R_mid_16_23 if l < 24 else R_late_24_31
        mu_B_twoblk[l] = (pm_in_diag[l].mu_B.float().cpu() @ R_z.float()).contiguous()
    s_in_diag_all = {l: float(pm_in_diag[l].s) for l in range(n_layers_a)}

    del a_layer_tr, a_mlp_tr, a_layer_va, a_mlp_va, b_layer_tr, b_mlp_tr, b_layer_va, b_mlp_va
    _free_cuda()

    phase1_summary = {
        "d_model": d_model,
        "n_layers": n_layers_a,
        "lm_head_alignment": {"r_late_16_31": lm_head_rlate16, "r_late_24_31": lm_head_rlate24},
        "two_block_zones": two_zone_info,
        "two_block_fp32_invariance": inv_metrics,
        "full_32_atlas": full_32_atlas,
        "best_layer_map": {str(k): int(v) for k, v in best_layer_map.items()},
        "elapsed_sec": round(time.time() - t_p1, 2),
    }

    # -------------------------------------------------------------------------
    # PHASE 2: Donor A Concentrated Sparse Full-Depth & Two-Block LoRAs + Plasmids
    # -------------------------------------------------------------------------
    t_p2 = time.time()
    print("\n================ PHASE 2: Concentrated Sparse Full-Depth & Two-Block Donor LoRAs + Plasmids ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    donor_schedule_stats: Dict[str, Any] = {}
    donor_deltas_by_sched: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
    plasmid_ckpts_by_sched: Dict[str, List[Dict[str, Any]]] = {}

    for sched_name, w_layers in SCHEDULES.items():
        print(f"\n--- [Phase 2] Schedule `{sched_name}` layers={w_layers} ({len(w_layers)}L) ---", flush=True)
        peft_a, lora_meta = train_mcq_contrastive_lora(
            base_model=model_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            target_layers=w_layers,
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
        dev_gain_pp = round((lora_dev["acc_norm"] - base_donor_dev["acc_norm"]) * 100.0, 2)
        arc_gain_pp = round((lora_arc["acc_norm"] - base_donor_arc["acc_norm"]) * 100.0, 2)
        obqa_gain_pp = round((lora_obqa["acc_norm"] - base_donor_obqa["acc_norm"]) * 100.0, 2)
        print(
            f"[Donor LoRA {sched_name}] Dev={lora_dev['acc_norm']:.4f} ({dev_gain_pp:+.2f} pp) | "
            f"ARC-C test={lora_arc['acc_norm']:.4f} ({arc_gain_pp:+.2f} pp) | OBQA={lora_obqa['acc_norm']:.4f} ({obqa_gain_pp:+.2f} pp)",
            flush=True,
        )
        donor_schedule_stats[sched_name] = {
            "layers": list(w_layers),
            "n_layers": len(w_layers),
            "lora_meta": lora_meta,
            "dev": lora_dev,
            "dev_gain_pp": dev_gain_pp,
            "arc_challenge_test": lora_arc,
            "arc_gain_pp": arc_gain_pp,
            "openbookqa_test": lora_obqa,
            "obqa_gain_pp": obqa_gain_pp,
        }
        donor_deltas_by_sched[sched_name] = extract_mlp_lora_deltas(peft_a, w_layers)

        anchor_mu = {l: mu_A_all[l].unsqueeze(0) for l in w_layers}
        mcq_ds = harvest_mcq_plasmid_dataset(
            peft_model=peft_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            neutral_prompts=train_anchors[: args.n_null_anchors],
            target_layers=w_layers,
            anchor_mu_a=anchor_mu,
            max_task_items=args.max_harvest_items,
            batch_size=16,
            seed=seed,
            on_policy=True,
        )
        model_a = peft_a.unload().eval()
        del peft_a
        _free_cuda()

        donor_id_maps = _build_donor_identity_maps(d_model, w_layers)
        donor_lmap = {l: l for l in w_layers}
        w_wiener_d = {l: wiener_diag[l] for l in w_layers}
        w_oof_d = {l: oof_diag[l] for l in w_layers}

        entries: List[Dict[str, Any]] = []
        p_steps = args.plasmid_steps + (500 if sched_name == "two_block_16_31" else 0)
        for noise_mode in ["oof_residual", "universal"]:
            plasmids, p_stats = train_real_skill_plasmid_bank(
                dataset=mcq_ds,
                d_model=d_model,
                wiener_filters=w_wiener_d,
                noise_mode=noise_mode,
                oof_residuals=w_oof_d if noise_mode == "oof_residual" else None,
                d_latent=args.d_latent,
                k=args.topk,
                steps=p_steps,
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
            sg_dev_gain = round((sg_dev["acc_norm"] - base_donor_dev["acc_norm"]) * 100.0, 2)
            mean_r2 = round(sum(v["clean_R2"] for v in p_stats.values()) / max(len(p_stats), 1), 4)
            print(
                f"[Donor Self-Graft {sched_name}|{noise_mode}] Dev={sg_dev['acc_norm']:.4f} ({sg_dev_gain:+.2f} pp) | mean_clean_R2={mean_r2:.4f}",
                flush=True,
            )
            ckpt_file = art_dir / f"plasmids_{sched_name}_{noise_mode}.pt"
            save_robust_plasmid_bank(
                plasmids,
                ckpt_file,
                metadata={
                    "schedule": sched_name,
                    "layers": w_layers,
                    "noise_mode": noise_mode,
                    "mean_clean_R2": mean_r2,
                    "donor_self_graft_dev_acc_norm": sg_dev["acc_norm"],
                },
            )
            entries.append(
                {
                    "schedule": sched_name,
                    "layers": list(w_layers),
                    "noise_mode": noise_mode,
                    "checkpoint_path": str(ckpt_file),
                    "donor_self_graft_dev_acc_norm": sg_dev["acc_norm"],
                    "donor_self_graft_dev_gain_pp": sg_dev_gain,
                    "mean_clean_R2": mean_r2,
                    "plasmid_train_stats": {str(k): v for k, v in p_stats.items()},
                }
            )
            del plasmids
            _free_cuda()

        # If off-diagonal best_layer_map differs from diagonal on sparse schedules, also train best_offdiag oof_residual plasmid
        if sched_name.startswith("sparse_") and any(best_layer_map[l] != l for l in w_layers):
            w_wiener_b = {l: wiener_best[l] for l in w_layers}
            w_oof_b = {l: oof_best[l] for l in w_layers}
            plasmids_b, p_stats_b = train_real_skill_plasmid_bank(
                dataset=mcq_ds,
                d_model=d_model,
                wiener_filters=w_wiener_b,
                noise_mode="oof_residual",
                oof_residuals=w_oof_b,
                d_latent=args.d_latent,
                k=args.topk,
                steps=args.plasmid_steps,
                null_weight=args.null_weight,
                device=device,
                seed=seed + 100,
            )
            ckpt_file_b = art_dir / f"plasmids_{sched_name}_offdiag_oof.pt"
            mean_r2_b = round(sum(v["clean_R2"] for v in p_stats_b.values()) / max(len(p_stats_b), 1), 4)
            save_robust_plasmid_bank(
                plasmids_b,
                ckpt_file_b,
                metadata={"schedule": sched_name, "layers": w_layers, "noise_mode": "offdiag_oof_residual", "mean_clean_R2": mean_r2_b},
            )
            entries.append(
                {
                    "schedule": sched_name,
                    "layers": list(w_layers),
                    "noise_mode": "offdiag_oof_residual",
                    "checkpoint_path": str(ckpt_file_b),
                    "mean_clean_R2": mean_r2_b,
                    "plasmid_train_stats": {str(k): v for k, v in p_stats_b.items()},
                }
            )
            del plasmids_b
            _free_cuda()

        plasmid_ckpts_by_sched[sched_name] = entries
        del mcq_ds
        _free_cuda()

    del model_a
    _free_cuda()
    p2_elapsed = round(time.time() - t_p2, 2)

    # -------------------------------------------------------------------------
    # PHASE 3A: Native Folded Host B — Sparse Full-Depth & Mid-Late Per-Layer Procrustes
    # -------------------------------------------------------------------------
    t_p3 = time.time()
    print("\n================ PHASE 3A: Native Folded Host B (Per-Layer Centered+Scaled Procrustes) ================", flush=True)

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
        f"ARC-C test={base_b_arc['acc_norm']:.4f} | OBQA={base_b_obqa['acc_norm']:.4f} | "
        f"WG={base_b_wg['acc']:.4f} | PIQA={base_b_piqa['acc_norm']:.4f} | TestPPL={base_b_test_ppl:.3f}",
        flush=True,
    )

    def _eval_dev_only(mdl) -> Dict[str, Any]:
        dv = evaluate_mcq_benchmark(mdl, tok_b, dev_mcq, batch_size=args.eval_batch_size)
        dppl_val = float(evaluate_wikitext2_ppl(mdl, tok_b, precomputed_chunks=wt_chunks_dev))
        dppl_pct = round(((dppl_val - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0, 2)
        return {
            "dev_acc_norm": dv["acc_norm"],
            "dev_acc": dv["acc"],
            "dev_lift_pp": round((dv["acc_norm"] - base_b_dev_mcq["acc_norm"]) * 100.0, 2),
            "dev_ppl": round(dppl_val, 4),
            "dev_delta_ppl_pct": dppl_pct,
        }

    def _eval_full_test_suite(mdl) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
        arc_m = evaluate_mcq_benchmark(mdl, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        obqa_m = evaluate_mcq_benchmark(mdl, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        wg_m = evaluate_winogrande_benchmark(mdl, tok_b, winogrande_val, batch_size=args.eval_batch_size, return_item_correct=True)
        piqa_m = evaluate_mcq_benchmark(mdl, tok_b, piqa_val, batch_size=args.eval_batch_size, return_item_correct=True)
        ppl_v = float(evaluate_wikitext2_ppl(mdl, tok_b, precomputed_chunks=wt_chunks_test))
        dppl = round(((ppl_v - base_b_test_ppl) / max(base_b_test_ppl, 1e-8)) * 100.0, 2)
        wg_delta = round((wg_m["acc"] - base_b_wg["acc"]) * 100.0, 2)
        piqa_delta = round((piqa_m["acc_norm"] - base_b_piqa["acc_norm"]) * 100.0, 2)
        summary = {
            "arc_acc_norm": arc_m["acc_norm"],
            "arc_acc": arc_m["acc"],
            "arc_lift_pp": round((arc_m["acc_norm"] - base_b_arc["acc_norm"]) * 100.0, 2),
            "obqa_acc_norm": obqa_m["acc_norm"],
            "obqa_lift_pp": round((obqa_m["acc_norm"] - base_b_obqa["acc_norm"]) * 100.0, 2),
            "winogrande_acc": wg_m["acc"],
            "winogrande_delta_pp": wg_delta,
            "piqa_acc_norm": piqa_m["acc_norm"],
            "piqa_delta_pp": piqa_delta,
            "mean_collateral_drop_pp": round(-(wg_delta + piqa_delta) / 2.0, 2),
            "test_ppl": round(ppl_v, 4),
            "test_delta_ppl_pct": dppl,
        }
        items = {
            "arc": list(arc_m["item_correct_norm"]),
            "obqa": list(obqa_m["item_correct_norm"]),
            "wg": list(wg_m["item_correct"]),
            "piqa": list(piqa_m["item_correct_norm"]),
        }
        return summary, items

    schedule_results: Dict[str, Any] = {}
    test_items_by_tag: Dict[str, Dict[str, List[int]]] = {}

    # Evaluate sparse_6_full and sparse_6_midlate on Native Folded Host B (per-layer centered+scaled Procrustes)
    sparse_alphas = [0.25, 0.50, 0.75, 1.00, 1.25]
    depth_ablation_dev: Dict[str, Any] = {}

    for sched_name in ["sparse_6_full", "sparse_6_midlate"]:
        w_layers = SCHEDULES[sched_name]
        has_offdiag = any(best_layer_map[l] != l for l in w_layers)
        mapping_variants = [("diag", diag_layer_map, pm_in_diag, pm_out_diag, rho_diag)]
        if has_offdiag:
            mapping_variants.append(("offdiag_best", best_layer_map, pm_in_best, pm_out_best, rho_best))

        print(f"\n--- [Phase 3A] `{sched_name}` layers={w_layers} (has_offdiag={has_offdiag}) ---", flush=True)
        b3_dev_cands: List[Dict[str, Any]] = []
        pl_dev_cands: List[Dict[str, Any]] = []

        # 1) B3 Uncompressed Functional Delta Dev Sweep
        for map_tag, lmap, pm_i, pm_o, rho_m in mapping_variants:
            r_in_m = {l: pm_i[l].R for l in w_layers}
            r_out_m = {l: pm_o[l].R for l in w_layers}
            mu_a_m = {l: pm_i[l].mu_A for l in w_layers}
            mu_b_m = {l: pm_i[l].mu_B for l in w_layers}
            s_in_m = {l: float(pm_i[l].s) for l in w_layers}
            for alpha in sparse_alphas:
                with UncompressedDonorMLPDiffGraft(
                    canon_host_b=host_b_native,
                    donor_base_mlps=donor_base_mlps_cpu,
                    donor_lora_deltas=donor_deltas_by_sched[sched_name],
                    mu_a=mu_a_m,
                    mu_b_canon=mu_b_m,
                    s_in=s_in_m,
                    rho_out=rho_m,
                    alpha=float(alpha),
                    layer_map=lmap,
                    r_in_by_layer=r_in_m,
                    r_out_by_layer=r_out_m,
                ) as g_b3:
                    dv = _eval_dev_only(host_b_native)
                    rel_d = round(float(g_b3.mean_rel_delta()), 4)
                row = {"schedule": sched_name, "map_tag": map_tag, "alpha": float(alpha), **dv, "mean_rel_delta": rel_d}
                b3_dev_cands.append(row)
                print(
                    f"[B3 {sched_name}|{map_tag} a={alpha:4.2f}] Dev={row['dev_acc_norm']:.4f} ({row['dev_lift_pp']:+.2f} pp) | "
                    f"DevPPL={row['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                    flush=True,
                )

        # 2) Platonic CRISPR Plasmid Dev Sweep
        for entry in plasmid_ckpts_by_sched[sched_name]:
            n_mode = entry["noise_mode"]
            if n_mode == "offdiag_oof_residual":
                use_variants = [("offdiag_best", best_layer_map, pm_in_best, pm_out_best)]
            else:
                use_variants = [("diag", diag_layer_map, pm_in_diag, pm_out_diag)]
                if has_offdiag and n_mode == "universal":
                    use_variants.append(("offdiag_best", best_layer_map, pm_in_best, pm_out_best))
            plasmids, _ = load_robust_plasmid_bank(entry["checkpoint_path"], map_location="cpu")
            for map_tag, lmap, pm_i, pm_o in use_variants:
                for alpha in sparse_alphas:
                    with ZeroShotPlasmidGraft(
                        host_model=host_b_native,
                        plasmids=plasmids,
                        layer_map=lmap,
                        procrustes_maps=pm_i,
                        procrustes_maps_out=pm_o,
                        alpha=float(alpha),
                        clamp_ratio=None,
                    ) as g_pl:
                        dv = _eval_dev_only(host_b_native)
                        rel_d = round(float(g_pl.mean_rel_delta()), 4)
                    row = {
                        "schedule": sched_name,
                        "map_tag": map_tag,
                        "noise_mode": n_mode,
                        "checkpoint_path": entry["checkpoint_path"],
                        "alpha": float(alpha),
                        **dv,
                        "mean_rel_delta": rel_d,
                    }
                    pl_dev_cands.append(row)
                    print(
                        f"[Plasmid {sched_name}|{map_tag}|{n_mode} a={alpha:4.2f}] Dev={row['dev_acc_norm']:.4f} ({row['dev_lift_pp']:+.2f} pp) | "
                        f"DevPPL={row['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                        flush=True,
                    )
            del plasmids
            _free_cuda()

        b3_win, b3_feas = _select_best_on_dev(b3_dev_cands, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        pl_win, pl_feas = _select_best_on_dev(pl_dev_cands, dev_ppl_cap_pct=args.dev_ppl_cap_pct)

        # Single Held-Out Test Eval for Dev-selected B3
        m_is_off = b3_win["map_tag"] == "offdiag_best"
        lmap_b3 = best_layer_map if m_is_off else diag_layer_map
        pm_i_b3 = pm_in_best if m_is_off else pm_in_diag
        pm_o_b3 = pm_out_best if m_is_off else pm_out_diag
        rho_b3 = rho_best if m_is_off else rho_diag
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host_b_native,
            donor_base_mlps=donor_base_mlps_cpu,
            donor_lora_deltas=donor_deltas_by_sched[sched_name],
            mu_a={l: pm_i_b3[l].mu_A for l in w_layers},
            mu_b_canon={l: pm_i_b3[l].mu_B for l in w_layers},
            s_in={l: float(pm_i_b3[l].s) for l in w_layers},
            rho_out=rho_b3,
            alpha=float(b3_win["alpha"]),
            layer_map=lmap_b3,
            r_in_by_layer={l: pm_i_b3[l].R for l in w_layers},
            r_out_by_layer={l: pm_o_b3[l].R for l in w_layers},
        ) as g_b3_t:
            b3_test_summ, b3_test_items = _eval_full_test_suite(host_b_native)
            b3_test_summ["mean_rel_delta"] = round(float(g_b3_t.mean_rel_delta()), 4)
        test_items_by_tag[f"b3_{sched_name}"] = b3_test_items
        print(
            f"[B3 TEST ONCE {sched_name} ({b3_win['map_tag']} a={b3_win['alpha']})] "
            f"ARC={b3_test_summ['arc_acc_norm']:.4f} ({b3_test_summ['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={b3_test_summ['obqa_acc_norm']:.4f} ({b3_test_summ['obqa_lift_pp']:+.2f} pp) | "
            f"WG={b3_test_summ['winogrande_delta_pp']:+.2f} | PIQA={b3_test_summ['piqa_delta_pp']:+.2f} | "
            f"TestPPL={b3_test_summ['test_delta_ppl_pct']:+.2f}%",
            flush=True,
        )

        # Single Held-Out Test Eval for Dev-selected Plasmid
        p_is_off = pl_win["map_tag"] == "offdiag_best"
        lmap_pl = best_layer_map if p_is_off else diag_layer_map
        pm_i_pl = pm_in_best if p_is_off else pm_in_diag
        pm_o_pl = pm_out_best if p_is_off else pm_out_diag
        win_pl, _ = load_robust_plasmid_bank(pl_win["checkpoint_path"], map_location="cpu")
        with ZeroShotPlasmidGraft(
            host_model=host_b_native,
            plasmids=win_pl,
            layer_map=lmap_pl,
            procrustes_maps=pm_i_pl,
            procrustes_maps_out=pm_o_pl,
            alpha=float(pl_win["alpha"]),
            clamp_ratio=None,
        ) as g_pl_t:
            pl_test_summ, pl_test_items = _eval_full_test_suite(host_b_native)
            pl_test_summ["mean_rel_delta"] = round(float(g_pl_t.mean_rel_delta()), 4)
        test_items_by_tag[f"plasmid_{sched_name}"] = pl_test_items
        print(
            f"[Plasmid TEST ONCE {sched_name} ({pl_win['map_tag']}|{pl_win['noise_mode']} a={pl_win['alpha']})] "
            f"ARC={pl_test_summ['arc_acc_norm']:.4f} ({pl_test_summ['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={pl_test_summ['obqa_acc_norm']:.4f} ({pl_test_summ['obqa_lift_pp']:+.2f} pp) | "
            f"WG={pl_test_summ['winogrande_delta_pp']:+.2f} | PIQA={pl_test_summ['piqa_delta_pp']:+.2f} | "
            f"TestPPL={pl_test_summ['test_delta_ppl_pct']:+.2f}%",
            flush=True,
        )

        # Mechanistic Depth Subset Ablation on Dev for sparse_6_full (isolating early vs mid vs late contribution)
        if sched_name == "sparse_6_full":
            print("\n--- [Depth Subset Ablation on Dev] sparse_6_full (at Dev-selected alpha) ---", flush=True)
            ablation_subsets = {
                "early_only_6_12": [6, 12],
                "mid_only_18_24": [18, 24],
                "late_only_29_31": [29, 31],
                "mid_late_18_24_29_31": [18, 24, 29, 31],
                "no_L6_12_18_24_29_31": [12, 18, 24, 29, 31],
                "all_6_layers": [6, 12, 18, 24, 29, 31],
            }
            for sub_name, sub_ls in ablation_subsets.items():
                sub_pl = {l: win_pl[l] for l in sub_ls}
                with ZeroShotPlasmidGraft(
                    host_model=host_b_native,
                    plasmids=sub_pl,
                    layer_map=lmap_pl,
                    procrustes_maps=pm_i_pl,
                    procrustes_maps_out=pm_o_pl,
                    alpha=float(pl_win["alpha"]),
                    clamp_ratio=None,
                ) as g_ab:
                    dv_ab = _eval_dev_only(host_b_native)
                    dv_ab["mean_rel_delta"] = round(float(g_ab.mean_rel_delta()), 4)
                depth_ablation_dev[sub_name] = {"layers": sub_ls, **dv_ab}
                print(
                    f"[DepthAblation {sub_name:22s}] Dev={dv_ab['dev_acc_norm']:.4f} ({dv_ab['dev_lift_pp']:+.2f} pp) | "
                    f"DevPPL={dv_ab['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={dv_ab['mean_rel_delta']:.4f}",
                    flush=True,
                )

        del win_pl
        _free_cuda()

        schedule_results[sched_name] = {
            "layers": w_layers,
            "b3_dev_sweep": b3_dev_cands,
            "b3_dev_selected": b3_win,
            "b3_dev_feasible": b3_feas,
            "b3_test_once": b3_test_summ,
            "plasmid_dev_sweep": pl_dev_cands,
            "plasmid_dev_selected": pl_win,
            "plasmid_dev_feasible": pl_feas,
            "plasmid_test_once": pl_test_summ,
        }

    del host_b_native
    _free_cuda()

    # -------------------------------------------------------------------------
    # PHASE 3B: Two-Block Canonicalized CanonHostB (R_mid L16-23 + R_late L24-31, Pure-ID!)
    # -------------------------------------------------------------------------
    print("\n================ PHASE 3B: Two-Block CanonHostB (R_mid L16-23 + R_late L24-31, Zero Runtime Rot) ================", flush=True)
    host_b_2blk = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_multi_zone_canonicalization(
        host_b_2blk,
        zone_rotations=[(16, R_mid_16_23.T), (24, R_late_24_31.T)],
        apply_rmsnorm_fold=(detect_norm_type(host_b_2blk) == "rmsnorm"),
    )
    host_b_2blk = host_b_2blk.to(dtype=torch.bfloat16).eval()

    eye_d = torch.eye(d_model, dtype=torch.float32)
    z_d = torch.zeros(d_model, dtype=torch.float32)

    def _build_twoblk_pure_id(layers: Sequence[int]) -> Tuple[Dict[int, ProcrustesMap], Dict[int, ProcrustesMap]]:
        pi = {
            l: ProcrustesMap(R=eye_d, s=s_in_diag_all[l], mu_A=mu_A_all[l], mu_B=mu_B_twoblk[l])
            for l in layers
        }
        po = {
            l: ProcrustesMap(R=eye_d, s=rho_diag[l], mu_A=z_d, mu_B=z_d)
            for l in layers
        }
        return pi, po

    for sched_name, alpha_grid in [
        ("two_block_16_31", [0.25, 0.50, 0.75, 1.00, 1.25, 1.50]),
        ("late_4_anchor", [0.50, 0.75, 1.00, 1.25]),
    ]:
        w_layers = SCHEDULES[sched_name]
        print(f"\n--- [Phase 3B] Two-Block CanonHostB `{sched_name}` layers={w_layers} ---", flush=True)

        # B3 Uncompressed Functional Delta on Two-Block CanonHostB (Pure-ID, R_in=I, R_out=I)
        b3_cands: List[Dict[str, Any]] = []
        for alpha in alpha_grid:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=host_b_2blk,
                donor_base_mlps=donor_base_mlps_cpu,
                donor_lora_deltas=donor_deltas_by_sched[sched_name],
                mu_a=mu_A_all,
                mu_b_canon=mu_B_twoblk,
                s_in=s_in_diag_all,
                rho_out=rho_diag,
                alpha=float(alpha),
            ) as g_b3:
                dv = _eval_dev_only(host_b_2blk)
                rel_d = round(float(g_b3.mean_rel_delta()), 4)
            row = {"schedule": sched_name, "alpha": float(alpha), **dv, "mean_rel_delta": rel_d}
            b3_cands.append(row)
            print(
                f"[B3 2Blk {sched_name} a={alpha:4.2f}] Dev={row['dev_acc_norm']:.4f} ({row['dev_lift_pp']:+.2f} pp) | "
                f"DevPPL={row['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                flush=True,
            )

        # Plasmid on Two-Block CanonHostB (Pure-ID, R_in=I, R_out=I)
        pl_cands: List[Dict[str, Any]] = []
        pi_2b, po_2b = _build_twoblk_pure_id(w_layers)
        for entry in plasmid_ckpts_by_sched[sched_name]:
            n_mode = entry["noise_mode"]
            plasmids, _ = load_robust_plasmid_bank(entry["checkpoint_path"], map_location="cpu")
            for alpha in alpha_grid:
                with ZeroShotPlasmidGraft(
                    host_model=host_b_2blk,
                    plasmids=plasmids,
                    layer_map=diag_layer_map,
                    procrustes_maps=pi_2b,
                    procrustes_maps_out=po_2b,
                    alpha=float(alpha),
                    clamp_ratio=None,
                ) as g_pl:
                    dv = _eval_dev_only(host_b_2blk)
                    rel_d = round(float(g_pl.mean_rel_delta()), 4)
                row = {
                    "schedule": sched_name,
                    "noise_mode": n_mode,
                    "checkpoint_path": entry["checkpoint_path"],
                    "alpha": float(alpha),
                    **dv,
                    "mean_rel_delta": rel_d,
                }
                pl_cands.append(row)
                print(
                    f"[Plasmid 2Blk {sched_name}|{n_mode} a={alpha:4.2f}] Dev={row['dev_acc_norm']:.4f} ({row['dev_lift_pp']:+.2f} pp) | "
                    f"DevPPL={row['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                    flush=True,
                )
            del plasmids
            _free_cuda()

        b3_win, b3_feas = _select_best_on_dev(b3_cands, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        pl_win, pl_feas = _select_best_on_dev(pl_cands, dev_ppl_cap_pct=args.dev_ppl_cap_pct)

        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host_b_2blk,
            donor_base_mlps=donor_base_mlps_cpu,
            donor_lora_deltas=donor_deltas_by_sched[sched_name],
            mu_a=mu_A_all,
            mu_b_canon=mu_B_twoblk,
            s_in=s_in_diag_all,
            rho_out=rho_diag,
            alpha=float(b3_win["alpha"]),
        ) as g_b3_t:
            b3_test_summ, b3_test_items = _eval_full_test_suite(host_b_2blk)
            b3_test_summ["mean_rel_delta"] = round(float(g_b3_t.mean_rel_delta()), 4)
        test_items_by_tag[f"b3_{sched_name}"] = b3_test_items
        print(
            f"[B3 2Blk TEST ONCE {sched_name} (a={b3_win['alpha']})] "
            f"ARC={b3_test_summ['arc_acc_norm']:.4f} ({b3_test_summ['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={b3_test_summ['obqa_acc_norm']:.4f} ({b3_test_summ['obqa_lift_pp']:+.2f} pp) | "
            f"WG={b3_test_summ['winogrande_delta_pp']:+.2f} | PIQA={b3_test_summ['piqa_delta_pp']:+.2f} | "
            f"TestPPL={b3_test_summ['test_delta_ppl_pct']:+.2f}%",
            flush=True,
        )

        win_pl, _ = load_robust_plasmid_bank(pl_win["checkpoint_path"], map_location="cpu")
        with ZeroShotPlasmidGraft(
            host_model=host_b_2blk,
            plasmids=win_pl,
            layer_map=diag_layer_map,
            procrustes_maps=pi_2b,
            procrustes_maps_out=po_2b,
            alpha=float(pl_win["alpha"]),
            clamp_ratio=None,
        ) as g_pl_t:
            pl_test_summ, pl_test_items = _eval_full_test_suite(host_b_2blk)
            pl_test_summ["mean_rel_delta"] = round(float(g_pl_t.mean_rel_delta()), 4)
        del win_pl
        _free_cuda()
        test_items_by_tag[f"plasmid_{sched_name}"] = pl_test_items
        print(
            f"[Plasmid 2Blk TEST ONCE {sched_name} ({pl_win['noise_mode']} a={pl_win['alpha']})] "
            f"ARC={pl_test_summ['arc_acc_norm']:.4f} ({pl_test_summ['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={pl_test_summ['obqa_acc_norm']:.4f} ({pl_test_summ['obqa_lift_pp']:+.2f} pp) | "
            f"WG={pl_test_summ['winogrande_delta_pp']:+.2f} | PIQA={pl_test_summ['piqa_delta_pp']:+.2f} | "
            f"TestPPL={pl_test_summ['test_delta_ppl_pct']:+.2f}%",
            flush=True,
        )

        schedule_results[sched_name] = {
            "layers": w_layers,
            "b3_dev_sweep": b3_cands,
            "b3_dev_selected": b3_win,
            "b3_dev_feasible": b3_feas,
            "b3_test_once": b3_test_summ,
            "plasmid_dev_sweep": pl_cands,
            "plasmid_dev_selected": pl_win,
            "plasmid_dev_feasible": pl_feas,
            "plasmid_test_once": pl_test_summ,
        }

    del host_b_2blk
    _free_cuda()
    p3_elapsed = round(time.time() - t_p3, 2)

    # -------------------------------------------------------------------------
    # PAIRED BOOTSTRAP 95% CIs & EXACT McNEMAR p-VALUES (10,000 resamples)
    # -------------------------------------------------------------------------
    base_arc_y = base_b_arc["item_correct_norm"]
    base_obqa_y = base_b_obqa["item_correct_norm"]
    anchor_pl_y = test_items_by_tag["plasmid_late_4_anchor"]["arc"]

    paired_arc: Dict[str, Any] = {}
    paired_obqa: Dict[str, Any] = {}
    boot_i = 0
    for sched_name in SCHEDULES.keys():
        pl_y = test_items_by_tag[f"plasmid_{sched_name}"]["arc"]
        b3_y = test_items_by_tag[f"b3_{sched_name}"]["arc"]
        paired_arc[f"plasmid_{sched_name}_minus_base"] = paired_bootstrap_ci_and_mcnemar(pl_y, base_arc_y, n_boot=args.n_bootstrap, seed=seed + boot_i)
        boot_i += 1
        paired_arc[f"b3_{sched_name}_minus_base"] = paired_bootstrap_ci_and_mcnemar(b3_y, base_arc_y, n_boot=args.n_bootstrap, seed=seed + boot_i)
        boot_i += 1
        paired_arc[f"plasmid_{sched_name}_minus_b3"] = paired_bootstrap_ci_and_mcnemar(pl_y, b3_y, n_boot=args.n_bootstrap, seed=seed + boot_i)
        boot_i += 1
        if sched_name != "late_4_anchor":
            paired_arc[f"plasmid_{sched_name}_minus_late4_anchor"] = paired_bootstrap_ci_and_mcnemar(
                pl_y, anchor_pl_y, n_boot=args.n_bootstrap, seed=seed + boot_i
            )
            boot_i += 1
            paired_arc[f"b3_{sched_name}_minus_late4_anchor"] = paired_bootstrap_ci_and_mcnemar(
                b3_y, anchor_pl_y, n_boot=args.n_bootstrap, seed=seed + boot_i
            )
            boot_i += 1

        pl_ob = test_items_by_tag[f"plasmid_{sched_name}"]["obqa"]
        b3_ob = test_items_by_tag[f"b3_{sched_name}"]["obqa"]
        paired_obqa[f"plasmid_{sched_name}_minus_base"] = paired_bootstrap_ci_and_mcnemar(pl_ob, base_obqa_y, n_boot=args.n_bootstrap, seed=seed + 100 + boot_i)
        paired_obqa[f"b3_{sched_name}_minus_base"] = paired_bootstrap_ci_and_mcnemar(b3_ob, base_obqa_y, n_boot=args.n_bootstrap, seed=seed + 200 + boot_i)

    print(f"\n================ PAIRED BOOTSTRAP 95% CIs (ARC-C test, n={len(base_arc_y)}) ================", flush=True)
    for k_cmp, st in paired_arc.items():
        print(
            f"  {k_cmp:42s}: {st['diff_pp']:+6.2f} pp  95% CI [{st['ci95_low_pp']:+6.2f}, {st['ci95_high_pp']:+6.2f}] | "
            f"disc=({st['n_a_only']}/{st['n_b_only']}) | McNemar p={st['mcnemar_exact_p']:.3e}",
            flush=True,
        )

    final_payload = {
        "run_id": run_id,
        "seed": seed,
        "models": {"donor_a": args.model_a, "host_b": args.model_b},
        "phase1_atlas": phase1_summary,
        "base_donor_a": {"dev": base_donor_dev, "arc_challenge_test": base_donor_arc, "openbookqa_test": base_donor_obqa},
        "base_host_b": {
            "dev": base_b_dev_mcq,
            "dev_wikitext_ppl": round(base_b_dev_ppl, 4),
            "test_wikitext_ppl": round(base_b_test_ppl, 4),
            "arc_challenge_test": _strip_item_arrays(base_b_arc),
            "openbookqa_test": _strip_item_arrays(base_b_obqa),
            "winogrande_val": _strip_item_arrays(base_b_wg),
            "piqa_val": _strip_item_arrays(base_b_piqa),
            "item_correct_arc": base_arc_y,
            "item_correct_obqa": base_obqa_y,
        },
        "phase2_donor_schedules": donor_schedule_stats,
        "phase2_plasmids": plasmid_ckpts_by_sched,
        "phase2_elapsed_sec": p2_elapsed,
        "phase3_schedule_results": schedule_results,
        "depth_ablation_dev_sparse_6_full": depth_ablation_dev,
        "phase3_elapsed_sec": p3_elapsed,
        "paired_bootstrap_arc_test": paired_arc,
        "paired_bootstrap_obqa_test": paired_obqa,
        "total_elapsed_sec": round(time.time() - t_global, 2),
    }

    out_path = save_json_artifact(final_payload, Path(args.results_dir) / f"fulldepth_sparse_7b_{run_id}.json")
    print("\n================ FINAL SUMMARY (Dev-Selected, Zero Test Peeking) ================", flush=True)
    for sched_name in SCHEDULES.keys():
        sr = schedule_results[sched_name]
        b3t = sr["b3_test_once"]
        plt = sr["plasmid_test_once"]
        print(
            f"  {sched_name:18s} | B3: ARC={b3t['arc_lift_pp']:+.2f} pp (OBQA={b3t['obqa_lift_pp']:+.2f}, PPL={b3t['test_delta_ppl_pct']:+.2f}%) | "
            f"Plasmid: ARC={plt['arc_lift_pp']:+.2f} pp (OBQA={plt['obqa_lift_pp']:+.2f}, WG={plt['winogrande_delta_pp']:+.2f}, "
            f"PIQA={plt['piqa_delta_pp']:+.2f}, PPL={plt['test_delta_ppl_pct']:+.2f}%)",
            flush=True,
        )
    print(f"[DONE] Saved {out_path} ({final_payload['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
