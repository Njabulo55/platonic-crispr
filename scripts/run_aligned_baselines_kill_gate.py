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
    _build_pure_id_maps,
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
    fold_late_zone_canonicalization,
    fold_rmsnorm_gains,
    get_hidden_size,
    get_num_layers,
    get_transformer_blocks,
    load_causal_lm,
    verify_detailed_functional_invariance,
)
from src.config import generate_run_id, parse_layer_range, resolve_device, save_json_artifact, set_global_seed
from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
from src.gate3_procrustes import build_proportional_layer_map, fit_affine_procrustes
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
    apply_and_eval_aligned_task_vector_baseline,
    build_disjoint_train_dev_splits,
    evaluate_mcq_benchmark,
    evaluate_neuron_permutation_cos,
    evaluate_winogrande_benchmark,
    extract_mlp_lora_deltas,
    format_fewshot_prefix,
    harvest_mcq_plasmid_dataset,
    harvest_mlp_hidden_activations,
    load_offline_benchmark_suite,
    paired_bootstrap_ci_and_mcnemar,
    solve_neuron_permutation_gpu,
    train_mcq_contrastive_lora,
    train_real_skill_plasmid_bank,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Strict Dev/Test Disjoint Cross-Family 7B/8B Kill Gate: "
            "B1 (R_late TV) vs B2 (R_late+P_l Git Re-Basin TV) vs B3 (Uncompressed Functional Delta) "
            "vs Platonic CRISPR Plasmid vs B4 (Full L0-31 & Matched Host-B LoRA) with Paired Bootstrap CIs"
        )
    )
    p.add_argument("--model_a", type=str, required=True)
    p.add_argument("--model_b", type=str, required=True)
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, default=None)
    p.add_argument("--wikitext_file", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--split_layer", type=int, default=16)
    p.add_argument("--windows", nargs="+", default=["28-31", "24-31", "16-31"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--n_dev_arc", type=int, default=350)
    p.add_argument("--n_dev_sciq", type=int, default=250)
    p.add_argument("--dev_ppl_cap_pct", type=float, default=3.0)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--harvest_batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_steps", type=int, default=300)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--full_host_b_steps", nargs="+", type=int, default=[5, 15, 50, 200])
    p.add_argument("--matched_host_b_steps", nargs="+", type=int, default=[50, 200])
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
    p.add_argument("--artifacts_dir", type=str, default="real_skill_plasmids")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _alpha_grid_for_window(w_name: str, is_task_vector: bool = False) -> List[float]:
    """Window-aware Dev alpha grid (lower alphas for wider 16-layer windows to prevent compounding)."""
    layers = parse_layer_range(w_name)
    n_l = len(layers)
    if is_task_vector:
        if n_l >= 12:
            return [0.15, 0.30, 0.50, 1.00]
        return [0.25, 0.50, 1.00]
    if n_l >= 12:
        return [0.10, 0.20, 0.30, 0.40, 0.50]
    if n_l >= 7:
        return [0.20, 0.35, 0.50, 0.75]
    return [0.25, 0.50, 0.75, 1.00]


def _select_best_on_dev(
    candidates: Sequence[Dict[str, Any]],
    dev_ppl_cap_pct: float = 3.0,
) -> Tuple[Dict[str, Any], bool]:
    """
    Strictly selects the winning configuration by Dev `acc_norm` subject to hard
    Dev `delta_ppl_pct <= dev_ppl_cap_pct` guardrail. Never inspects Test metrics.
    """
    assert len(candidates) > 0, "Empty Dev candidate list!"
    feasible = [c for c in candidates if float(c["dev_delta_ppl_pct"]) <= float(dev_ppl_cap_pct)]
    if feasible:
        best = max(feasible, key=lambda c: (float(c["dev_acc_norm"]), -float(c["dev_delta_ppl_pct"])))
        return best, True
    # Fallback: pick smallest PPL violation among all candidates if none met cap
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
    base_seed = int(args.seeds[0])
    set_global_seed(base_seed)
    device = resolve_device(args.device)
    run_id = generate_run_id()
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ ALIGNED-BASELINES & STRICT DEV/TEST KILL GATE ================\n"
        f"run_id={run_id} | Donor A={args.model_a} -> Host B={args.model_b} | seeds={args.seeds} | device={device}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 0. Strict 3-Way Disjoint Split (Train / Dev / Held-Out Test)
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
        seed=42,  # Fixed split seed across all model seeds for identical Dev/Train partition
    )
    # 5-shot ICL exemplars strictly from train_mcq (ARC-train subset), zero Dev/Test overlap
    arc_train_only = [it for it in train_mcq if it.get("source") == "arc_train"]
    fewshot_prefix_5 = format_fewshot_prefix(arc_train_only, k=5)

    n_dev_arc_actual = sum(1 for x in dev_mcq if x.get("source") == "arc_train")
    n_dev_sciq_actual = sum(1 for x in dev_mcq if x.get("source") == "sciq_train")
    print(
        f"[Split Hygiene PASS] train_mcq={len(train_mcq)} | dev_mcq={len(dev_mcq)} "
        f"(ARC={n_dev_arc_actual}, SciQ={n_dev_sciq_actual}) | "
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
    print(f"[Phase 1] Shared single-token English vocab pairs: {len(shared_vocab_pairs)}", flush=True)

    windows_parsed = [(w, parse_layer_range(w)) for w in args.windows]
    split_layer = int(args.split_layer)
    # Full canonicalized late half L16..L31 for complete geometry profile + neuron permutations
    all_late_layers = sorted(set(range(split_layer, 32)) | {l for _, ls in windows_parsed for l in ls})

    # -------------------------------------------------------------------------
    # PHASE 1: Full L16-31 Cross-Family Geometry, FP32 Invariance, & GPU Git Re-Basin P_l
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    print("\n================ PHASE 1: Full L16-31 Geometry Profile, FP32 Invariance, & Git Re-Basin P_l ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)
    lm_head_a = _extract_lm_head_weight(model_a)

    # Save Donor A's exact folded base MLP weights (BF16 on CPU) for Baseline B3 (Uncompressed Functional Delta)
    blocks_a = get_transformer_blocks(model_a)
    donor_base_mlps_cpu: Dict[int, Dict[str, torch.Tensor]] = {}
    for l_idx in all_late_layers:
        mlp = blocks_a[l_idx].mlp
        donor_base_mlps_cpu[l_idx] = {
            name: getattr(mlp, name).weight.data.detach().cpu().to(torch.bfloat16).clone()
            for name in ("gate_proj", "up_proj", "down_proj")
        }

    model_a = model_a.to(dtype=torch.bfloat16).eval()
    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, val_anchors[:64], all_late_layers, batch_size=args.harvest_batch_size)
    # Harvest Donor A SwiGLU hidden activations Z_l^A [N, 14336] on L16..31 for Git Re-Basin B2
    z_a_tr = harvest_mlp_hidden_activations(model_a, tok_a, train_anchors, all_late_layers, batch_size=args.harvest_batch_size)
    z_a_va = harvest_mlp_hidden_activations(model_a, tok_a, val_anchors, all_late_layers, batch_size=args.harvest_batch_size)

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

    # Load Host B in FP32 for exact CanonHostB(alpha=0.0) verification
    model_b = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    d_model_b = get_hidden_size(model_b)
    n_layers_b = get_num_layers(model_b)
    assert d_model_a == d_model_b and n_layers_a == n_layers_b
    d_model = d_model_a
    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)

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
    assert len(wt_chunks_dev) == args.wikitext_dev_chunks and len(wt_chunks_test) >= 16, "Insufficient WikiText-2 chunks!"
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_dev[:8]))

    if detect_norm_type(model_b) == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    lm_head_b_raw = _extract_lm_head_weight(model_b)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.harvest_batch_size)
        b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.harvest_batch_size)
        med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, val_anchors[:64], all_late_layers, batch_size=args.harvest_batch_size)
        z_b_tr = harvest_mlp_hidden_activations(model_b, tok_b, train_anchors, all_late_layers, batch_size=args.harvest_batch_size)
        z_b_va = harvest_mlp_hidden_activations(model_b, tok_b, val_anchors, all_late_layers, batch_size=args.harvest_batch_size)

    R_late, R_last = _compute_late_stacked_rotation(
        a_layer_tr=a_layer_tr,
        b_layer_tr=b_layer_tr,
        layer_map=layer_map,
        split_layer_a=split_layer,
        n_layers_a=n_layers_a,
        scale_mode="median_rms",
    )

    lm_head_raw = evaluate_shared_vocab_lm_head_alignment(lm_head_a, lm_head_b_raw, shared_vocab_pairs)
    lm_head_rlate = evaluate_shared_vocab_lm_head_alignment(lm_head_a, lm_head_b_raw @ R_late.float(), shared_vocab_pairs)
    lm_head_rlast = evaluate_shared_vocab_lm_head_alignment(lm_head_a, lm_head_b_raw @ R_last.float(), shared_vocab_pairs)
    print(
        f"[Phase 1 lm_head] Raw Top1={lm_head_raw['top1_retrieval']:.4f} (cos={lm_head_raw['mean_row_cos_all']:.4f}) | "
        f"R_late Top1={lm_head_rlate['top1_retrieval']:.4f} (Top5={lm_head_rlate['top5_retrieval']:.4f}, cos={lm_head_rlate['mean_row_cos_all']:.4f}) | "
        f"R_last Top1={lm_head_rlast['top1_retrieval']:.4f} (Top5={lm_head_rlast['top5_retrieval']:.4f})",
        flush=True,
    )

    fold_late_zone_canonicalization(model_b, R_late.T, split_layer=split_layer, apply_rmsnorm_fold=False)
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
    assert abs_dppl_fp32 < 0.01, f"FP32 PPL invariance failed: {abs_dppl_fp32}"
    inv_metrics["abs_delta_ppl_fp32"] = round(abs_dppl_fp32, 6)
    print(
        f"[Phase 1 FP32 Invariance PASS] mean_diff={inv_metrics['mean_logit_diff']:.3e} | "
        f"max_diff={inv_metrics['max_logit_diff']:.3e} | top1={inv_metrics['top1_agree']:.6f} | |dPPL|={abs_dppl_fp32:.6f}",
        flush=True,
    )
    del model_b
    _free_cuda()

    # Fit per-layer Wiener filters, OOF residuals, and GPU Git Re-Basin permutations P_l across ALL L16..31
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_residuals: Dict[int, torch.Tensor] = {}
    mu_A_by_layer: Dict[int, torch.Tensor] = {}
    mu_B_canon_by_layer: Dict[int, torch.Tensor] = {}
    s_in_by_layer: Dict[int, float] = {}
    rho_out_by_layer: Dict[int, float] = {}
    neuron_perms: Dict[int, torch.Tensor] = {}
    layer_diags: Dict[str, Any] = {}

    for la in all_late_layers:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode="median_rms")
        V_b, w_r, w_st = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_mlp_tr[lb], a_mlp_va[la], b_mlp_va[lb], pm_in, k_max=args.wiener_k
        )
        oof_E, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_mlp_tr[lb], n_folds=5, scale_mode="median_rms", seed=42 + la
        )
        wiener_filters[la] = (V_b.cpu(), w_r.cpu())
        oof_residuals[la] = oof_E.cpu()
        mu_A_by_layer[la] = pm_in.mu_A.float().cpu()
        mu_B_canon_by_layer[la] = (pm_in.mu_B.float().cpu() @ R_late.float()).contiguous()
        s_in_by_layer[la] = float(pm_in.s)
        rho_out_by_layer[la] = float(rho_l)

        va_a = a_mlp_va[la].float() - pm_in.mu_A.float()
        va_b_rot = (b_mlp_va[lb].float() @ R_late.float()) - mu_B_canon_by_layer[la]
        u_hat = va_b_rot / max(float(pm_in.s), 1e-8)
        rlate_val_cos = float(torch.nn.functional.cosine_similarity(va_a, u_hat, dim=-1).mean().item())
        rlate_err_sig = float((u_hat - va_a).norm(p="fro").item() / max(va_a.norm(p="fro").item(), 1e-8))

        # Solve 14336 x 14336 Git Re-Basin neuron permutation P_l on GPU
        perm_l, perm_tr_st = solve_neuron_permutation_gpu(z_a_tr[la], z_b_tr[lb], device=device)
        perm_va_st = evaluate_neuron_permutation_cos(z_a_va[la], z_b_va[lb], perm_l)
        neuron_perms[la] = perm_l
        # Free Z buffers immediately per layer
        del z_a_tr[la], z_b_tr[lb], z_a_va[la], z_b_va[lb]

        layer_diags[f"L{la:02d}"] = {
            "s_in": round(float(pm_in.s), 4),
            "rho_out": round(float(rho_l), 4),
            "oof_centered_cos": oof_st["oof_centered_cos"],
            "oof_err_over_sig": oof_st["err_to_signal_ratio"],
            "rlate_val_cos": round(rlate_val_cos, 4),
            "rlate_err_over_sig": round(rlate_err_sig, 4),
            "wiener_top32_r": w_st["mean_r_top32"],
            "wiener_top128_r": w_st["mean_r_top128"],
            "wiener_all_r": w_st["mean_r_all"],
            "git_rebasin_train_cos_before": perm_tr_st["train_cos_before"],
            "git_rebasin_train_cos_after": perm_tr_st["train_cos_after"],
            "git_rebasin_val_cos_before": perm_va_st["val_cos_before"],
            "git_rebasin_val_cos_after": perm_va_st["val_cos_after"],
            "git_rebasin_sec": perm_tr_st["elapsed_sec"],
        }
        print(
            f"[Phase 1 L{la:02d}] R_late_cos={rlate_val_cos:.4f} (OOF={oof_st['oof_centered_cos']:.4f}, err/sig={rlate_err_sig:.3f}) | "
            f"Wiener(32={w_st['mean_r_top32']:.3f}, 128={w_st['mean_r_top128']:.3f}, all={w_st['mean_r_all']:.3f}) | "
            f"rho={rho_l:.3f} | GitReBasin_val_cos: {perm_va_st['val_cos_before']:.4f}->{perm_va_st['val_cos_after']:.4f} ({perm_tr_st['elapsed_sec']:.1f}s)",
            flush=True,
        )

    del a_layer_tr, a_mlp_tr, a_layer_va, a_mlp_va, b_layer_tr, b_mlp_tr, b_layer_va, b_mlp_va
    _free_cuda()

    stage0_ckpt = {
        "d_model": d_model,
        "split_layer": split_layer,
        "layer_map": layer_map,
        "R_late": R_late,
        "mu_A": mu_A_by_layer,
        "mu_B_canon": mu_B_canon_by_layer,
        "s_in": s_in_by_layer,
        "rho_out": rho_out_by_layer,
    }
    phase1_summary = {
        "d_model": d_model,
        "n_layers": n_layers_a,
        "split_layer": split_layer,
        "lm_head_alignment": {"raw": lm_head_raw, "r_late": lm_head_rlate, "r_last": lm_head_rlast},
        "fp32_invariance": inv_metrics,
        "per_layer_L16_31": layer_diags,
        "elapsed_sec": round(time.time() - t_p1, 2),
    }

    # -------------------------------------------------------------------------
    # PHASE 3A (Shared Across Seeds): Host B Base, 5-Shot ICL, & B4 Host-B Supervised LoRA Ceilings
    # -------------------------------------------------------------------------
    t_b4 = time.time()
    print("\n================ PHASE 3A: Frozen Host B Base, 5-Shot ICL, & B4 Direct Host-B LoRA Ceilings ================", flush=True)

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

    icl_5shot_arc = evaluate_mcq_benchmark(
        host_b_native,
        tok_b,
        arc_test,
        fewshot_prefix=fewshot_prefix_5,
        batch_size=max(8, args.eval_batch_size // 2),
        return_item_correct=True,
    )
    icl_5shot_lift = round((icl_5shot_arc["acc_norm"] - base_b_arc["acc_norm"]) * 100.0, 2)
    print(f"[Baseline 5-Shot ICL] ARC-C test={icl_5shot_arc['acc_norm']:.4f} ({icl_5shot_lift:+.2f} pp)", flush=True)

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

    # B4: Direct Host-B LoRA Ceilings on strictly disjoint train_mcq: Full L0-31, L16-31, L24-31
    b4_host_b_lora: Dict[str, List[Dict[str, Any]]] = {}
    b4_item_correct: Dict[str, Dict[str, List[int]]] = {}

    b4_configs = [
        ("0-31", list(range(n_layers_b)), args.full_host_b_steps),
        ("16-31", list(range(16, n_layers_b)), args.matched_host_b_steps),
        ("24-31", list(range(24, n_layers_b)), args.matched_host_b_steps),
    ]
    for b4_name, b4_layers, b4_steps in b4_configs:
        print(f"\n--- [B4 Direct Host-B LoRA] Mistral-7B-v0.3 window {b4_name} (steps={b4_steps}) ---", flush=True)
        curve_rows: List[Dict[str, Any]] = []

        def _make_b4_cb(win_tag: str, rows_acc: List[Dict[str, Any]]):
            def _cb(step: int, mdl, elapsed_s: float) -> None:
                summ, itms = _eval_full_test_suite(mdl)
                row = {"step": int(step), "elapsed_sec": round(elapsed_s, 1), **summ}
                rows_acc.append(row)
                b4_item_correct[f"b4_{win_tag}_step{step}"] = itms
                print(
                    f"[B4 Host-B LoRA {win_tag} step={step:3d} ({elapsed_s:5.1f}s)] "
                    f"ARC={summ['arc_acc_norm']:.4f} ({summ['arc_lift_pp']:+.2f} pp) | "
                    f"OBQA={summ['obqa_acc_norm']:.4f} ({summ['obqa_lift_pp']:+.2f} pp) | "
                    f"WG={summ['winogrande_delta_pp']:+.2f} | PIQA={summ['piqa_delta_pp']:+.2f} | "
                    f"TestPPL={summ['test_delta_ppl_pct']:+.2f}%",
                    flush=True,
                )

            return _cb

        peft_b, _ = train_mcq_contrastive_lora(
            base_model=host_b_native,
            tokenizer=tok_b,
            train_items=train_mcq,
            target_layers=b4_layers,
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=max(b4_steps),
            grad_accum_items=8,
            sft_weight=0.25,
            seed=base_seed,
            step_callback=_make_b4_cb(b4_name, curve_rows),
            callback_steps=b4_steps,
        )
        host_b_native = peft_b.unload().eval()
        del peft_b
        _free_cuda()
        b4_host_b_lora[b4_name] = curve_rows

    del host_b_native
    _free_cuda()
    b4_elapsed = round(time.time() - t_b4, 2)

    # -------------------------------------------------------------------------
    # PER-SEED LOOP: Phase 2 (Donor A LoRA + On-Policy Harvest + Plasmids) &
    #                Phase 3B (Strict Dev Selection -> Single Test Eval for B1, B2, B3, Plasmid)
    # -------------------------------------------------------------------------
    seed_runs: List[Dict[str, Any]] = []

    for seed in args.seeds:
        t_seed = time.time()
        set_global_seed(int(seed))
        print(f"\n================ SEED {seed}: PHASE 2 (Donor A LoRA & Rich On-Policy Plasmids) ================", flush=True)

        model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
        if detect_norm_type(model_a) == "rmsnorm":
            fold_rmsnorm_gains(model_a)
        model_a = model_a.to(dtype=torch.bfloat16).eval()

        donor_locality: Dict[str, Any] = {}
        donor_deltas_by_win: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
        plasmid_entries: List[Dict[str, Any]] = []

        # Train Donor LoRA on all candidate late windows + full 0-31 ceiling (strictly on train_mcq!)
        donor_configs = [(w_name, w_layers, True) for w_name, w_layers in windows_parsed] + [
            ("0-31", list(range(n_layers_a)), False)
        ]

        for w_name, w_layers, build_transfer_assets in donor_configs:
            print(f"\n--- [Seed {seed} Phase 2] Donor A MCQ LoRA on {w_name} ({len(w_layers)}L) ---", flush=True)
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
                seed=int(seed),
            )
            lora_dev = evaluate_mcq_benchmark(peft_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
            lora_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
            lora_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
            dev_gain_pp = round((lora_dev["acc_norm"] - base_donor_dev["acc_norm"]) * 100.0, 2)
            arc_gain_pp = round((lora_arc["acc_norm"] - base_donor_arc["acc_norm"]) * 100.0, 2)
            obqa_gain_pp = round((lora_obqa["acc_norm"] - base_donor_obqa["acc_norm"]) * 100.0, 2)
            print(
                f"[Seed {seed} Donor LoRA {w_name}] Dev={lora_dev['acc_norm']:.4f} ({dev_gain_pp:+.2f} pp) | "
                f"ARC-C test={lora_arc['acc_norm']:.4f} ({arc_gain_pp:+.2f} pp) | OBQA={lora_obqa['acc_norm']:.4f} ({obqa_gain_pp:+.2f} pp)",
                flush=True,
            )
            donor_locality[w_name] = {
                "n_layers": len(w_layers),
                "lora_meta": lora_meta,
                "dev": lora_dev,
                "dev_gain_pp": dev_gain_pp,
                "arc_challenge_test": lora_arc,
                "arc_gain_pp": arc_gain_pp,
                "openbookqa_test": lora_obqa,
                "obqa_gain_pp": obqa_gain_pp,
            }

            if build_transfer_assets:
                donor_deltas_by_win[w_name] = extract_mlp_lora_deltas(peft_a, w_layers)
                anchor_mu = {l: mu_A_by_layer[l].unsqueeze(0) for l in w_layers}
                mcq_ds = harvest_mcq_plasmid_dataset(
                    peft_model=peft_a,
                    tokenizer=tok_a,
                    train_items=train_mcq,
                    neutral_prompts=train_anchors[: args.n_null_anchors],
                    target_layers=w_layers,
                    anchor_mu_a=anchor_mu,
                    max_task_items=args.max_harvest_items,
                    batch_size=16,
                    seed=int(seed),
                    on_policy=True,
                )
                model_a = peft_a.unload().eval()
                del peft_a
                _free_cuda()

                w_wiener = {l: wiener_filters[l] for l in w_layers}
                w_oof = {l: oof_residuals[l] for l in w_layers}
                donor_id_maps = _build_donor_identity_maps(d_model, w_layers)
                donor_lmap = {l: l for l in w_layers}

                for noise_mode in ["oof_residual", "universal"]:
                    plasmids, p_stats = train_real_skill_plasmid_bank(
                        dataset=mcq_ds,
                        d_model=d_model,
                        wiener_filters=w_wiener,
                        noise_mode=noise_mode,
                        oof_residuals=w_oof if noise_mode == "oof_residual" else None,
                        d_latent=args.d_latent,
                        k=args.topk,
                        steps=args.plasmid_steps,
                        null_weight=args.null_weight,
                        device=device,
                        seed=int(seed),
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
                        f"[Seed {seed} Donor Self-Graft {w_name}|{noise_mode}] Dev={sg_dev['acc_norm']:.4f} ({sg_dev_gain:+.2f} pp) | mean_clean_R2={mean_r2:.4f}",
                        flush=True,
                    )
                    ckpt_file = art_dir / f"plasmids_arc_seed{seed}_{w_name.replace('-', '_')}_{noise_mode}.pt"
                    save_robust_plasmid_bank(
                        plasmids,
                        ckpt_file,
                        metadata={
                            "seed": int(seed),
                            "window": w_name,
                            "layers": w_layers,
                            "noise_mode": noise_mode,
                            "donor_self_graft_dev_acc_norm": sg_dev["acc_norm"],
                            "mean_clean_R2": mean_r2,
                        },
                    )
                    plasmid_entries.append(
                        {
                            "window": w_name,
                            "layers": w_layers,
                            "noise_mode": noise_mode,
                            "checkpoint_path": str(ckpt_file),
                            "donor_self_graft_dev": sg_dev,
                            "donor_self_graft_dev_gain_pp": sg_dev_gain,
                            "mean_clean_R2": mean_r2,
                            "plasmid_train_stats": {str(k): v for k, v in p_stats.items()},
                        }
                    )
                    del plasmids
                    _free_cuda()
                del mcq_ds
            else:
                model_a = peft_a.unload().eval()
                del peft_a
                _free_cuda()

        full_arc_gain = donor_locality["0-31"]["arc_gain_pp"]
        for w_name, _ in windows_parsed:
            ratio = round(donor_locality[w_name]["arc_gain_pp"] / full_arc_gain, 3) if abs(full_arc_gain) > 1e-6 else 0.0
            donor_locality[w_name]["fraction_of_full_lora_gain"] = ratio
            print(
                f"[Seed {seed} Locality Ratio {w_name}/0-31] {donor_locality[w_name]['arc_gain_pp']:+.2f} / {full_arc_gain:+.2f} pp = {ratio:.1%}",
                flush=True,
            )

        del model_a
        _free_cuda()

        # ---------------------------------------------------------------------
        # PHASE 3B: Strict Dev-Only Selection on CanonHostB -> Single Held-Out Test Eval
        # ---------------------------------------------------------------------
        print(f"\n================ SEED {seed}: PHASE 3B (Strict Dev Selection -> Single Test Eval on CanonHostB) ================", flush=True)
        host_b_canon = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
        fold_late_zone_canonicalization(
            host_b_canon,
            R_late.T,
            split_layer=split_layer,
            apply_rmsnorm_fold=(detect_norm_type(host_b_canon) == "rmsnorm"),
        )
        host_b_canon = host_b_canon.to(dtype=torch.bfloat16).eval()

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

        # --- B1: R_late-Aligned Task Vector (Dev Sweep ONLY) ---
        print(f"\n--- [Seed {seed} B1] R_late-Aligned Task Vector (Dev Sweep) ---", flush=True)
        b1_dev_candidates: List[Dict[str, Any]] = []
        for w_name, _ in windows_parsed:
            alphas_tv = _alpha_grid_for_window(w_name, is_task_vector=True)
            rows = apply_and_eval_aligned_task_vector_baseline(
                canon_host_b=host_b_canon,
                donor_lora_deltas=donor_deltas_by_win[w_name],
                s_in_by_layer=s_in_by_layer,
                rho_out_by_layer=rho_out_by_layer,
                alphas=alphas_tv,
                eval_fn=lambda: _eval_dev_only(host_b_canon),
                neuron_perms=None,
                ties_keep_fracs=(1.0, 0.2),
                label_prefix=f"B1_Rlate_TV_{w_name}",
            )
            for r in rows:
                b1_dev_candidates.append({"window": w_name, **r})
        b1_win_cfg, b1_feasible = _select_best_on_dev(b1_dev_candidates, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        print(
            f"[B1 Dev-Selected] win={b1_win_cfg['window']} mode={b1_win_cfg['mode']} a={b1_win_cfg['alpha']} "
            f"(feasible={b1_feasible}) | Dev={b1_win_cfg['dev_acc_norm']:.4f} ({b1_win_cfg['dev_lift_pp']:+.2f} pp, DevPPL={b1_win_cfg['dev_delta_ppl_pct']:+.2f}%)",
            flush=True,
        )

        # Single Held-Out Test Eval for B1 Dev Winner
        b1_test_holder: Dict[str, Any] = {}

        def _run_b1_test() -> Dict[str, Any]:
            summ, itms = _eval_full_test_suite(host_b_canon)
            b1_test_holder["summary"] = summ
            b1_test_holder["items"] = itms
            return summ

        _ = apply_and_eval_aligned_task_vector_baseline(
            canon_host_b=host_b_canon,
            donor_lora_deltas=donor_deltas_by_win[b1_win_cfg["window"]],
            s_in_by_layer=s_in_by_layer,
            rho_out_by_layer=rho_out_by_layer,
            alphas=[float(b1_win_cfg["alpha"])],
            eval_fn=_run_b1_test,
            neuron_perms=None,
            ties_keep_fracs=(float(b1_win_cfg["ties_keep_frac"]),),
            label_prefix="B1_TEST_ONCE",
        )

        # --- B2: R_late + Git Re-Basin Neuron-Aligned Task Vector (Dev Sweep ONLY) ---
        print(f"\n--- [Seed {seed} B2] R_late + P_l Neuron-Aligned Task Vector (Dev Sweep) ---", flush=True)
        b2_dev_candidates: List[Dict[str, Any]] = []
        for w_name, _ in windows_parsed:
            alphas_tv = _alpha_grid_for_window(w_name, is_task_vector=True)
            rows = apply_and_eval_aligned_task_vector_baseline(
                canon_host_b=host_b_canon,
                donor_lora_deltas=donor_deltas_by_win[w_name],
                s_in_by_layer=s_in_by_layer,
                rho_out_by_layer=rho_out_by_layer,
                alphas=alphas_tv,
                eval_fn=lambda: _eval_dev_only(host_b_canon),
                neuron_perms=neuron_perms,
                ties_keep_fracs=(1.0, 0.2),
                label_prefix=f"B2_GitReBasin_TV_{w_name}",
            )
            for r in rows:
                b2_dev_candidates.append({"window": w_name, **r})
        b2_win_cfg, b2_feasible = _select_best_on_dev(b2_dev_candidates, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        print(
            f"[B2 Dev-Selected] win={b2_win_cfg['window']} mode={b2_win_cfg['mode']} a={b2_win_cfg['alpha']} "
            f"(feasible={b2_feasible}) | Dev={b2_win_cfg['dev_acc_norm']:.4f} ({b2_win_cfg['dev_lift_pp']:+.2f} pp, DevPPL={b2_win_cfg['dev_delta_ppl_pct']:+.2f}%)",
            flush=True,
        )

        # Single Held-Out Test Eval for B2 Dev Winner
        b2_test_holder: Dict[str, Any] = {}

        def _run_b2_test() -> Dict[str, Any]:
            summ, itms = _eval_full_test_suite(host_b_canon)
            b2_test_holder["summary"] = summ
            b2_test_holder["items"] = itms
            return summ

        _ = apply_and_eval_aligned_task_vector_baseline(
            canon_host_b=host_b_canon,
            donor_lora_deltas=donor_deltas_by_win[b2_win_cfg["window"]],
            s_in_by_layer=s_in_by_layer,
            rho_out_by_layer=rho_out_by_layer,
            alphas=[float(b2_win_cfg["alpha"])],
            eval_fn=_run_b2_test,
            neuron_perms=neuron_perms,
            ties_keep_fracs=(float(b2_win_cfg["ties_keep_frac"]),),
            label_prefix="B2_TEST_ONCE",
        )

        # --- B3: Uncompressed Direct Functional Delta (Donor-MLP Diff, Dev Sweep ONLY) ---
        print(f"\n--- [Seed {seed} B3] Uncompressed Donor-MLP Functional Delta (Dev Sweep) ---", flush=True)
        b3_dev_candidates: List[Dict[str, Any]] = []
        for w_name, w_layers in windows_parsed:
            alphas_fn = _alpha_grid_for_window(w_name, is_task_vector=False)
            for alpha in alphas_fn:
                with UncompressedDonorMLPDiffGraft(
                    canon_host_b=host_b_canon,
                    donor_base_mlps=donor_base_mlps_cpu,
                    donor_lora_deltas=donor_deltas_by_win[w_name],
                    mu_a=mu_A_by_layer,
                    mu_b_canon=mu_B_canon_by_layer,
                    s_in=s_in_by_layer,
                    rho_out=rho_out_by_layer,
                    alpha=float(alpha),
                ) as g_b3:
                    dv = _eval_dev_only(host_b_canon)
                    rel_d = round(float(g_b3.mean_rel_delta()), 4)
                row = {"window": w_name, "alpha": float(alpha), **dv, "mean_rel_delta": rel_d}
                b3_dev_candidates.append(row)
                print(
                    f"[B3_DirectDiff {w_name} a={alpha:4.2f}] Dev={row['dev_acc_norm']:.4f} ({row['dev_lift_pp']:+.2f} pp) | "
                    f"DevPPL={row['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                    flush=True,
                )
        b3_win_cfg, b3_feasible = _select_best_on_dev(b3_dev_candidates, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        print(
            f"[B3 Dev-Selected] win={b3_win_cfg['window']} a={b3_win_cfg['alpha']} (feasible={b3_feasible}) | "
            f"Dev={b3_win_cfg['dev_acc_norm']:.4f} ({b3_win_cfg['dev_lift_pp']:+.2f} pp, DevPPL={b3_win_cfg['dev_delta_ppl_pct']:+.2f}%)",
            flush=True,
        )

        # Single Held-Out Test Eval for B3 Dev Winner
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host_b_canon,
            donor_base_mlps=donor_base_mlps_cpu,
            donor_lora_deltas=donor_deltas_by_win[b3_win_cfg["window"]],
            mu_a=mu_A_by_layer,
            mu_b_canon=mu_B_canon_by_layer,
            s_in=s_in_by_layer,
            rho_out=rho_out_by_layer,
            alpha=float(b3_win_cfg["alpha"]),
        ) as g_b3_test:
            b3_test_summary, b3_test_items = _eval_full_test_suite(host_b_canon)
            b3_test_summary["mean_rel_delta"] = round(float(g_b3_test.mean_rel_delta()), 4)
        print(
            f"[B3 TEST ONCE ({b3_win_cfg['window']} a={b3_win_cfg['alpha']})] "
            f"ARC={b3_test_summary['arc_acc_norm']:.4f} ({b3_test_summary['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={b3_test_summary['obqa_acc_norm']:.4f} ({b3_test_summary['obqa_lift_pp']:+.2f} pp) | "
            f"WG={b3_test_summary['winogrande_delta_pp']:+.2f} | PIQA={b3_test_summary['piqa_delta_pp']:+.2f} | "
            f"TestPPL={b3_test_summary['test_delta_ppl_pct']:+.2f}%",
            flush=True,
        )

        # --- Platonic CRISPR Plasmid (CanonPureID, Dev Sweep ONLY) ---
        print(f"\n--- [Seed {seed} Plasmid] Platonic CRISPR CanonPureID (Dev Sweep) ---", flush=True)
        pl_dev_candidates: List[Dict[str, Any]] = []
        for entry in plasmid_entries:
            w_name = entry["window"]
            w_layers = [int(l) for l in entry["layers"]]
            noise_mode = entry["noise_mode"]
            plasmids, _ = load_robust_plasmid_bank(entry["checkpoint_path"], map_location="cpu")
            pm_in, pm_out = _build_pure_id_maps(stage0_ckpt, w_layers)
            alphas_pl = _alpha_grid_for_window(w_name, is_task_vector=False)
            for alpha in alphas_pl:
                with ZeroShotPlasmidGraft(
                    host_model=host_b_canon,
                    plasmids=plasmids,
                    layer_map=layer_map,
                    procrustes_maps=pm_in,
                    procrustes_maps_out=pm_out,
                    alpha=float(alpha),
                    clamp_ratio=None,
                ) as g_pl:
                    dv = _eval_dev_only(host_b_canon)
                    rel_d = round(float(g_pl.mean_rel_delta()), 4)
                row = {
                    "window": w_name,
                    "layers": w_layers,
                    "noise_mode": noise_mode,
                    "checkpoint_path": entry["checkpoint_path"],
                    "alpha": float(alpha),
                    **dv,
                    "mean_rel_delta": rel_d,
                }
                pl_dev_candidates.append(row)
                print(
                    f"[Plasmid {w_name}|{noise_mode} a={alpha:4.2f}] Dev={row['dev_acc_norm']:.4f} ({row['dev_lift_pp']:+.2f} pp) | "
                    f"DevPPL={row['dev_delta_ppl_pct']:+.2f}% | ||dy||/||y||={rel_d:.4f}",
                    flush=True,
                )
            del plasmids
            _free_cuda()

        pl_win_cfg, pl_feasible = _select_best_on_dev(pl_dev_candidates, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        print(
            f"[Plasmid Dev-Selected] win={pl_win_cfg['window']} noise={pl_win_cfg['noise_mode']} a={pl_win_cfg['alpha']} "
            f"(feasible={pl_feasible}) | Dev={pl_win_cfg['dev_acc_norm']:.4f} ({pl_win_cfg['dev_lift_pp']:+.2f} pp, DevPPL={pl_win_cfg['dev_delta_ppl_pct']:+.2f}%)",
            flush=True,
        )

        # Single Held-Out Test Eval for Overall Dev-Selected Plasmid Winner
        win_plasmids, _ = load_robust_plasmid_bank(pl_win_cfg["checkpoint_path"], map_location="cpu")
        pm_in_w, pm_out_w = _build_pure_id_maps(stage0_ckpt, pl_win_cfg["layers"])
        with ZeroShotPlasmidGraft(
            host_model=host_b_canon,
            plasmids=win_plasmids,
            layer_map=layer_map,
            procrustes_maps=pm_in_w,
            procrustes_maps_out=pm_out_w,
            alpha=float(pl_win_cfg["alpha"]),
            clamp_ratio=None,
        ) as g_pl_test:
            pl_test_summary, pl_test_items = _eval_full_test_suite(host_b_canon)
            pl_test_summary["mean_rel_delta"] = round(float(g_pl_test.mean_rel_delta()), 4)
        del win_plasmids
        _free_cuda()
        print(
            f"[Plasmid TEST ONCE ({pl_win_cfg['window']}|{pl_win_cfg['noise_mode']} a={pl_win_cfg['alpha']})] "
            f"ARC={pl_test_summary['arc_acc_norm']:.4f} ({pl_test_summary['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={pl_test_summary['obqa_acc_norm']:.4f} ({pl_test_summary['obqa_lift_pp']:+.2f} pp) | "
            f"WG={pl_test_summary['winogrande_delta_pp']:+.2f} | PIQA={pl_test_summary['piqa_delta_pp']:+.2f} | "
            f"TestPPL={pl_test_summary['test_delta_ppl_pct']:+.2f}%",
            flush=True,
        )

        # Also evaluate the single Dev-selected config per window for transparent window-scaling diagnostics
        per_window_dev_selected_test: Dict[str, Any] = {}
        for w_name, _ in windows_parsed:
            sub = [c for c in pl_dev_candidates if c["window"] == w_name]
            sub_win, sub_feas = _select_best_on_dev(sub, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
            if (
                sub_win["window"] == pl_win_cfg["window"]
                and sub_win["noise_mode"] == pl_win_cfg["noise_mode"]
                and float(sub_win["alpha"]) == float(pl_win_cfg["alpha"])
            ):
                per_window_dev_selected_test[w_name] = {
                    "selected_on_dev": sub_win,
                    "dev_feasible": sub_feas,
                    "test_summary": pl_test_summary,
                }
            else:
                wp, _ = load_robust_plasmid_bank(sub_win["checkpoint_path"], map_location="cpu")
                pi, po = _build_pure_id_maps(stage0_ckpt, sub_win["layers"])
                with ZeroShotPlasmidGraft(
                    host_model=host_b_canon,
                    plasmids=wp,
                    layer_map=layer_map,
                    procrustes_maps=pi,
                    procrustes_maps_out=po,
                    alpha=float(sub_win["alpha"]),
                    clamp_ratio=None,
                ) as g_sub:
                    sub_summ, _ = _eval_full_test_suite(host_b_canon)
                    sub_summ["mean_rel_delta"] = round(float(g_sub.mean_rel_delta()), 4)
                del wp
                _free_cuda()
                per_window_dev_selected_test[w_name] = {
                    "selected_on_dev": sub_win,
                    "dev_feasible": sub_feas,
                    "test_summary": sub_summ,
                }
                print(
                    f"[Window Diagnostic {w_name} (Dev-selected {sub_win['noise_mode']} a={sub_win['alpha']})] "
                    f"ARC={sub_summ['arc_acc_norm']:.4f} ({sub_summ['arc_lift_pp']:+.2f} pp) | "
                    f"OBQA={sub_summ['obqa_acc_norm']:.4f} ({sub_summ['obqa_lift_pp']:+.2f} pp) | "
                    f"TestPPL={sub_summ['test_delta_ppl_pct']:+.2f}%",
                    flush=True,
                )

        del host_b_canon
        _free_cuda()

        # ---------------------------------------------------------------------
        # PAIRED BOOTSTRAP 95% CIs & EXACT McNEMAR p-VALUES (10,000 resamples)
        # ---------------------------------------------------------------------
        base_arc_y = base_b_arc["item_correct_norm"]
        base_obqa_y = base_b_obqa["item_correct_norm"]
        b1_arc_y = b1_test_holder["items"]["arc"]
        b1_obqa_y = b1_test_holder["items"]["obqa"]
        b2_arc_y = b2_test_holder["items"]["arc"]
        b2_obqa_y = b2_test_holder["items"]["obqa"]
        b3_arc_y = b3_test_items["arc"]
        b3_obqa_y = b3_test_items["obqa"]
        pl_arc_y = pl_test_items["arc"]
        pl_obqa_y = pl_test_items["obqa"]

        matched_b4_key_50 = f"b4_{pl_win_cfg['window']}_step50"
        matched_b4_key_200 = f"b4_{pl_win_cfg['window']}_step200"
        if matched_b4_key_50 not in b4_item_correct:
            matched_b4_key_50 = "b4_24-31_step50"
            matched_b4_key_200 = "b4_24-31_step200"

        paired_arc: Dict[str, Any] = {
            "plasmid_minus_base": paired_bootstrap_ci_and_mcnemar(pl_arc_y, base_arc_y, n_boot=args.n_bootstrap, seed=int(seed)),
            "plasmid_minus_b1_rlate_tv": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b1_arc_y, n_boot=args.n_bootstrap, seed=int(seed) + 1),
            "plasmid_minus_b2_gitrebasin_tv": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b2_arc_y, n_boot=args.n_bootstrap, seed=int(seed) + 2),
            "plasmid_minus_b3_uncompressed_diff": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b3_arc_y, n_boot=args.n_bootstrap, seed=int(seed) + 3),
            "plasmid_minus_b4_matched_step50": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b4_item_correct[matched_b4_key_50]["arc"], n_boot=args.n_bootstrap, seed=int(seed) + 4),
            "plasmid_minus_b4_matched_step200": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b4_item_correct[matched_b4_key_200]["arc"], n_boot=args.n_bootstrap, seed=int(seed) + 5),
            "plasmid_minus_b4_full_0_31_step50": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b4_item_correct["b4_0-31_step50"]["arc"], n_boot=args.n_bootstrap, seed=int(seed) + 6),
            "plasmid_minus_b4_full_0_31_step200": paired_bootstrap_ci_and_mcnemar(pl_arc_y, b4_item_correct["b4_0-31_step200"]["arc"], n_boot=args.n_bootstrap, seed=int(seed) + 7),
            "b3_uncompressed_minus_base": paired_bootstrap_ci_and_mcnemar(b3_arc_y, base_arc_y, n_boot=args.n_bootstrap, seed=int(seed) + 8),
            "b2_gitrebasin_minus_base": paired_bootstrap_ci_and_mcnemar(b2_arc_y, base_arc_y, n_boot=args.n_bootstrap, seed=int(seed) + 9),
            "b1_rlate_tv_minus_base": paired_bootstrap_ci_and_mcnemar(b1_arc_y, base_arc_y, n_boot=args.n_bootstrap, seed=int(seed) + 10),
        }
        paired_obqa: Dict[str, Any] = {
            "plasmid_minus_base": paired_bootstrap_ci_and_mcnemar(pl_obqa_y, base_obqa_y, n_boot=args.n_bootstrap, seed=int(seed) + 20),
            "plasmid_minus_b1_rlate_tv": paired_bootstrap_ci_and_mcnemar(pl_obqa_y, b1_obqa_y, n_boot=args.n_bootstrap, seed=int(seed) + 21),
            "plasmid_minus_b2_gitrebasin_tv": paired_bootstrap_ci_and_mcnemar(pl_obqa_y, b2_obqa_y, n_boot=args.n_bootstrap, seed=int(seed) + 22),
            "plasmid_minus_b3_uncompressed_diff": paired_bootstrap_ci_and_mcnemar(pl_obqa_y, b3_obqa_y, n_boot=args.n_bootstrap, seed=int(seed) + 23),
            "plasmid_minus_b4_full_0_31_step50": paired_bootstrap_ci_and_mcnemar(pl_obqa_y, b4_item_correct["b4_0-31_step50"]["obqa"], n_boot=args.n_bootstrap, seed=int(seed) + 24),
            "b3_uncompressed_minus_base": paired_bootstrap_ci_and_mcnemar(b3_obqa_y, base_obqa_y, n_boot=args.n_bootstrap, seed=int(seed) + 25),
        }

        print(f"\n================ SEED {seed} PAIRED BOOTSTRAP 95% CIs (ARC-C test, n={len(base_arc_y)}) ================", flush=True)
        for k_cmp, st in paired_arc.items():
            print(
                f"  {k_cmp:36s}: {st['diff_pp']:+6.2f} pp  95% CI [{st['ci95_low_pp']:+6.2f}, {st['ci95_high_pp']:+6.2f}] | "
                f"disc=({st['n_a_only']}/{st['n_b_only']}) | McNemar p={st['mcnemar_exact_p']:.3e}",
                flush=True,
            )

        # Decision-Matrix Classification (from paired 95% CIs)
        ci_vs_b3 = paired_arc["plasmid_minus_b3_uncompressed_diff"]
        ci_vs_b2 = paired_arc["plasmid_minus_b2_gitrebasin_tv"]
        ci_vs_b1 = paired_arc["plasmid_minus_b1_rlate_tv"]
        ci_b3_base = paired_arc["b3_uncompressed_minus_base"]
        ci_b2_base = paired_arc["b2_gitrebasin_minus_base"]

        if ci_vs_b3["ci95_low_pp"] > 0.0 and ci_vs_b2["ci95_low_pp"] > 0.0 and ci_vs_b1["ci95_low_pp"] > 0.0:
            decision_case = "CASE_1_PLASMID_LOAD_BEARING"
        elif ci_vs_b2["ci95_high_pp"] <= 0.0 or (ci_b2_base["ci95_low_pp"] > 0.0 and abs(ci_vs_b2["diff_pp"]) < 0.75):
            decision_case = "CASE_3_WEIGHT_ALIGNMENT_SUFFICIENT"
        elif ci_b3_base["ci95_low_pp"] > 0.0 and ci_vs_b3["diff_pp"] <= 0.0:
            decision_case = "CASE_2_RLATE_DRIVES_TRANSFER"
        else:
            decision_case = "MIXED_OR_CI_OVERLAP_NEEDS_3_SEEDS"

        seed_runs.append(
            {
                "seed": int(seed),
                "decision_case": decision_case,
                "donor_locality": donor_locality,
                "trained_plasmids": plasmid_entries,
                "b1_rlate_task_vector": {
                    "dev_sweep": b1_dev_candidates,
                    "dev_selected": b1_win_cfg,
                    "dev_feasible": b1_feasible,
                    "test_once": b1_test_holder["summary"],
                },
                "b2_gitrebasin_task_vector": {
                    "dev_sweep": b2_dev_candidates,
                    "dev_selected": b2_win_cfg,
                    "dev_feasible": b2_feasible,
                    "test_once": b2_test_holder["summary"],
                },
                "b3_uncompressed_functional_delta": {
                    "dev_sweep": b3_dev_candidates,
                    "dev_selected": b3_win_cfg,
                    "dev_feasible": b3_feasible,
                    "test_once": b3_test_summary,
                },
                "platonic_crispr_plasmid": {
                    "dev_sweep": pl_dev_candidates,
                    "dev_selected": pl_win_cfg,
                    "dev_feasible": pl_feasible,
                    "test_once": pl_test_summary,
                    "per_window_dev_selected_test": per_window_dev_selected_test,
                },
                "paired_bootstrap_arc_test": paired_arc,
                "paired_bootstrap_obqa_test": paired_obqa,
                "item_correct_vectors_arc": {
                    "b1": b1_arc_y,
                    "b2": b2_arc_y,
                    "b3": b3_arc_y,
                    "plasmid": pl_arc_y,
                },
                "item_correct_vectors_obqa": {
                    "b1": b1_obqa_y,
                    "b2": b2_obqa_y,
                    "b3": b3_obqa_y,
                    "plasmid": pl_obqa_y,
                },
                "elapsed_sec": round(time.time() - t_seed, 2),
            }
        )

    # Multi-seed aggregation summary (exact mean across seeds; ready for 3-seed Run B)
    def _mean_across_seeds(fn) -> float:
        vals = [float(fn(sr)) for sr in seed_runs]
        return round(sum(vals) / max(len(vals), 1), 2)

    aggregate_summary = {
        "n_seeds": len(seed_runs),
        "seeds": [int(s) for s in args.seeds],
        "mean_b1_arc_lift_pp": _mean_across_seeds(lambda r: r["b1_rlate_task_vector"]["test_once"]["arc_lift_pp"]),
        "mean_b2_arc_lift_pp": _mean_across_seeds(lambda r: r["b2_gitrebasin_task_vector"]["test_once"]["arc_lift_pp"]),
        "mean_b3_arc_lift_pp": _mean_across_seeds(lambda r: r["b3_uncompressed_functional_delta"]["test_once"]["arc_lift_pp"]),
        "mean_plasmid_arc_lift_pp": _mean_across_seeds(lambda r: r["platonic_crispr_plasmid"]["test_once"]["arc_lift_pp"]),
        "mean_plasmid_obqa_lift_pp": _mean_across_seeds(lambda r: r["platonic_crispr_plasmid"]["test_once"]["obqa_lift_pp"]),
        "mean_plasmid_test_delta_ppl_pct": _mean_across_seeds(lambda r: r["platonic_crispr_plasmid"]["test_once"]["test_delta_ppl_pct"]),
        "decision_cases": [r["decision_case"] for r in seed_runs],
    }

    final_payload = {
        "run_id": run_id,
        "models": {"donor_a": args.model_a, "host_b": args.model_b},
        "split_hygiene": {
            "n_train_mcq": len(train_mcq),
            "n_dev_mcq": len(dev_mcq),
            "n_dev_arc": n_dev_arc_actual,
            "n_dev_sciq": n_dev_sciq_actual,
            "n_arc_test": len(arc_test),
            "n_obqa_test": len(obqa_test),
            "n_winogrande_val": len(winogrande_val),
            "n_piqa_val": len(piqa_val),
            "dev_ppl_cap_pct": float(args.dev_ppl_cap_pct),
            "wikitext_dev_chunks": int(args.wikitext_dev_chunks),
            "wikitext_test_chunks": int(args.wikitext_test_chunks),
        },
        "phase1_alignment": phase1_summary,
        "base_donor_a": {
            "dev": base_donor_dev,
            "arc_challenge_test": base_donor_arc,
            "openbookqa_test": base_donor_obqa,
        },
        "base_host_b": {
            "dev": base_b_dev_mcq,
            "dev_wikitext_ppl": round(base_b_dev_ppl, 4),
            "test_wikitext_ppl": round(base_b_test_ppl, 4),
            "arc_challenge_test": _strip_item_arrays(base_b_arc),
            "openbookqa_test": _strip_item_arrays(base_b_obqa),
            "winogrande_val": _strip_item_arrays(base_b_wg),
            "piqa_val": _strip_item_arrays(base_b_piqa),
            "item_correct_arc": base_b_arc["item_correct_norm"],
            "item_correct_obqa": base_b_obqa["item_correct_norm"],
        },
        "baseline_5shot_icl": {
            "arc_challenge_test": _strip_item_arrays(icl_5shot_arc),
            "arc_lift_pp": icl_5shot_lift,
        },
        "b4_direct_host_b_lora": {
            "curves": b4_host_b_lora,
            "elapsed_sec": b4_elapsed,
        },
        "seed_runs": seed_runs,
        "aggregate_summary": aggregate_summary,
        "total_elapsed_sec": round(time.time() - t_global, 2),
    }

    out_path = save_json_artifact(final_payload, Path(args.results_dir) / f"aligned_kill_gate_7b_{run_id}.json")
    print(f"\n================ FINAL AGGREGATE VERDICT ({aggregate_summary['decision_cases']}) ================", flush=True)
    print(
        f"Mean ARC-C Test Lift (Dev-Selected, 0 Test Peeking): "
        f"B1(R_late TV)={aggregate_summary['mean_b1_arc_lift_pp']:+.2f} pp | "
        f"B2(R_late+P_l TV)={aggregate_summary['mean_b2_arc_lift_pp']:+.2f} pp | "
        f"B3(Uncompressed Diff)={aggregate_summary['mean_b3_arc_lift_pp']:+.2f} pp | "
        f"Plasmid={aggregate_summary['mean_plasmid_arc_lift_pp']:+.2f} pp "
        f"(OBQA={aggregate_summary['mean_plasmid_obqa_lift_pp']:+.2f} pp, TestPPL={aggregate_summary['mean_plasmid_test_delta_ppl_pct']:+.2f}%)",
        flush=True,
    )
    print(f"[DONE] Saved {out_path} ({final_payload['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
