from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from src.anchors import harvest_dual_residual_states, load_anchor_prompts
from src.canonicalize import (
    detect_norm_type,
    fold_late_zone_canonicalization,
    fold_rmsnorm_gains,
    get_hidden_size,
    get_num_layers,
    is_hf_olmo,
    load_causal_lm,
)
from src.config import (
    generate_run_id,
    parse_layer_range,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import (
    evaluate_routing_accuracy,
    evaluate_wikitext2_ppl,
    load_wikitext2_chunks,
)
from src.gate3_procrustes import (
    ProcrustesMap,
    build_proportional_layer_map,
    centered_cosine_sim,
    fit_affine_procrustes,
    mean_cosine_sim,
    run_gate3_diagnostics,
)
from src.gate4_plasmid import (
    ZeroShotPlasmidGraft,
    compute_oof_procrustes_residuals,
    evaluate_nontrigger_specificity,
    fit_wiener_platonic_filter,
    harvest_mlp_deltas,
    harvest_mlp_output_median_rms,
    harvest_robust_plasmid_dataset,
    measure_task_input_alignment,
    run_donor_synthetic_noise_stress_test,
    train_plasmid_bank,
    train_robust_plasmid_bank,
)
from src.synthetic_skill import build_task_dataset
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 3.5 (Late-Zone Canonicalization) + Gate 4.5 (Noise-Robust Platonic Skill Plasmids)"
    )
    p.add_argument("--tier", type=str, default="tier1a_gate35_gate45")
    p.add_argument("--model_a", type=str, default="allenai/DataDecide-dclm-baseline-1B")
    p.add_argument("--revision_a", type=str, default="step69369-seed-default")
    p.add_argument("--model_b", type=str, default="allenai/DataDecide-dclm-baseline-1B")
    p.add_argument("--revision_b", type=str, default="step69369-seed-large-aux-2")
    p.add_argument("--windows", type=str, nargs="+", default=["10-13", "14-15"])
    p.add_argument("--split_layer", type=int, default=8)
    p.add_argument("--n_train_anchors", type=int, default=2500)
    p.add_argument("--n_val_anchors", type=int, default=300)
    p.add_argument("--anchor_style", type=str, choices=["complete_sentence", "content_prefix"], default="content_prefix")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--donor_epochs", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--plasmid_steps", type=int, default=1200)
    p.add_argument("--wiener_k", type=int, default=512)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    p.add_argument("--wikitext_chunks", type=int, default=16)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _extract_lm_head_weight(model: torch.nn.Module) -> torch.Tensor:
    if is_hf_olmo(model):
        return model.model.transformer.ff_out.weight.detach().cpu().float()
    return model.lm_head.weight.detach().cpu().float()


def _lm_head_direct_alignment(w_a: torch.Tensor, w_b: torch.Tensor, n_sample: int = 4096) -> Dict[str, float]:
    """Direct row cosine and top-1 retrieval between two lm_head matrices with NO external rotation."""
    v = min(w_a.size(0), w_b.size(0), n_sample)
    wa_u = torch.nn.functional.normalize(w_a[:v], dim=-1)
    wb_u = torch.nn.functional.normalize(w_b[:v], dim=-1)
    mean_cos = float((wa_u * wb_u).sum(dim=-1).mean().item())
    sim = wa_u @ wb_u.T
    top1 = float((sim.argmax(dim=-1) == torch.arange(v)).float().mean().item())
    return {"mean_row_cos": round(mean_cos, 4), "top1_retrieval": round(top1, 4), "n_rows": int(v)}


def _evaluate_host_plasmid_sweep(
    host_model,
    tok_b,
    test_rows: List[Dict[str, str]],
    neutral_prompts: List[str],
    plasmids: Dict[int, torch.nn.Module],
    layer_map: Dict[int, int],
    pmaps_in: Dict[int, ProcrustesMap],
    pmaps_out: Dict[int, ProcrustesMap],
    alphas: List[float],
    wikitext_chunks: List[torch.Tensor],
    base_ppl: float,
    tag: str,
) -> Dict[str, Any]:
    """Sweeps zero-shot plasmid grafting over alphas on frozen Host B with PPL & non-trigger checks."""
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        with ZeroShotPlasmidGraft(
            host_model=host_model,
            plasmids=plasmids,
            layer_map=layer_map,
            procrustes_maps=pmaps_in,
            procrustes_maps_out=pmaps_out,
            alpha=float(alpha),
            clamp_ratio=None,
        ) as graft:
            acc = float(evaluate_routing_accuracy(host_model, tok_b, test_rows))
            rel_d = float(graft.mean_rel_delta())
            ppl = None
            delta_ppl_pct = None
            if abs(float(alpha) - 1.0) < 1e-6 or acc >= 0.40:
                ppl = float(evaluate_wikitext2_ppl(host_model, tok_b, precomputed_chunks=wikitext_chunks))
                delta_ppl_pct = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
        row = {
            "alpha": float(alpha),
            "accuracy": round(acc, 4),
            "mean_rel_delta": round(rel_d, 4),
            "ppl": round(ppl, 4) if ppl is not None else None,
            "delta_ppl_pct": delta_ppl_pct,
        }
        rows.append(row)
        print(
            f"[{tag}] alpha={alpha:4.2f} | HostB acc={row['accuracy']:.4f} | "
            f"||dy||/||out||={row['mean_rel_delta']:.4f} | "
            f"PPL={row['ppl'] if row['ppl'] is not None else 'skip'} "
            f"(dPPL={row['delta_ppl_pct']}%)",
            flush=True,
        )

    # Pick best safe row (<10% PPL drift if available, otherwise max acc)
    safe_rows = [r for r in rows if r["delta_ppl_pct"] is not None and r["delta_ppl_pct"] < 10.0]
    best_row = max(safe_rows, key=lambda r: r["accuracy"]) if safe_rows else max(rows, key=lambda r: r["accuracy"])

    # Ensure PPL and non-trigger specificity are always measured at best_row
    best_alpha = float(best_row["alpha"])
    with ZeroShotPlasmidGraft(
        host_model=host_model,
        plasmids=plasmids,
        layer_map=layer_map,
        procrustes_maps=pmaps_in,
        procrustes_maps_out=pmaps_out,
        alpha=best_alpha,
        clamp_ratio=None,
    ):
        if best_row["ppl"] is None:
            ppl = float(evaluate_wikitext2_ppl(host_model, tok_b, precomputed_chunks=wikitext_chunks))
            best_row["ppl"] = round(ppl, 4)
            best_row["delta_ppl_pct"] = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
        nontrigger = evaluate_nontrigger_specificity(
            model=host_model,
            tokenizer=tok_b,
            eval_rows=test_rows,
            neutral_prompts=neutral_prompts,
        )

    print(
        f"[{tag} @ best alpha={best_alpha:.2f}] acc={best_row['accuracy']:.4f} | "
        f"dPPL={best_row['delta_ppl_pct']}% | stripped_acc={nontrigger['stripped_trigger_4way_acc']:.4f} | "
        f"squad_spurious={nontrigger['neutral_squad_spurious_label_top1_rate']:.4f}",
        flush=True,
    )
    return {
        "alpha_sweep": rows,
        "best_row": best_row,
        "nontrigger_at_best": nontrigger,
    }


def main() -> None:
    t0 = time.time()
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    rev_a = args.revision_a or None
    rev_b = args.revision_b or None
    windows = [parse_layer_range(w) for w in args.windows]
    all_target_layers = sorted({l for w in windows for l in w})

    print(
        f"[Gate3.5+4.5] run_id={run_id} | A={args.model_a}@{rev_a} -> B={args.model_b}@{rev_b} | "
        f"windows={args.windows} | split_layer={args.split_layer} | dtype={dtype}",
        flush=True,
    )

    # Load anchors, synthetic task, and neutral control prompts
    train_anchors, val_anchors = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
        anchor_style=args.anchor_style,
    )
    train_rows, test_rows = build_task_dataset(task="procedural", seed=args.seed)
    train_prompts = [r["prompt"] for r in train_rows]
    test_prompts = [r["prompt"] for r in test_rows]
    neutral_ctrl_prompts = val_anchors[:128]
    neutral_train_prompts = train_anchors[:160]

    tok_a = AutoTokenizer.from_pretrained(args.model_a, revision=rev_a, trust_remote_code=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    # =========================================================================
    # STAGE A — Gate 3.5: Late-Zone Weight Canonicalization & Alignment Fit
    # =========================================================================
    print("\n=== STAGE A: Gate 3.5 Late-Zone Weight Canonicalization ===", flush=True)
    model_a = load_causal_lm(args.model_a, dtype=dtype, revision=rev_a).to(device).eval()
    norm_type = detect_norm_type(model_a)
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)

    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, neutral_ctrl_prompts[:64], all_target_layers)
    base_a_acc = float(evaluate_routing_accuracy(model_a, tok_a, test_rows))

    model_b = load_causal_lm(args.model_b, dtype=dtype, revision=rev_b).to(device).eval()
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    n_layers_b = get_num_layers(model_b)

    b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.batch_size)
    b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.batch_size)
    med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, neutral_ctrl_prompts[:64], all_target_layers)

    wikitext_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_acc = float(evaluate_routing_accuracy(model_b, tok_b, test_rows))
    base_b_ppl = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wikitext_chunks))
    print(
        f"[Baselines] Donor A acc={base_a_acc:.4f} | Host B acc={base_b_acc:.4f} | Host B WikiText2 PPL={base_b_ppl:.4f}",
        flush=True,
    )

    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)
    g3_out = run_gate3_diagnostics(
        a_layer_tr, b_layer_tr, a_layer_va, b_layer_va, layer_map, norm_type=norm_type, pca_k=256, scale_mode="spread"
    )
    R_late = g3_out["late_stacked_map"].R  # [d, d], maps A -> B on L8..L15

    # Fit per-layer post_attn_norm input maps, Wiener filters, and OOF residuals strictly on unlabeled SQuAD
    pmaps_in: Dict[int, ProcrustesMap] = {}
    pmaps_out_local: Dict[int, ProcrustesMap] = {}
    pmaps_out_late: Dict[int, ProcrustesMap] = {}
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    wiener_stats: Dict[str, Dict[str, float]] = {}
    oof_residuals: Dict[int, torch.Tensor] = {}
    oof_stats: Dict[str, Dict[str, float]] = {}
    rho_by_layer: Dict[int, float] = {}

    for la in all_target_layers:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        rho_by_layer[la] = round(rho_l, 4)

        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode="spread")
        pmaps_in[la] = pm_in

        pm_out_l = g3_out["per_layer_affine"][la]
        pmaps_out_local[la] = ProcrustesMap(
            R=pm_out_l.R, s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )
        pmaps_out_late[la] = ProcrustesMap(
            R=R_late, s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )

        V_b, w_r, w_st = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_mlp_tr[lb], a_mlp_va[la], b_mlp_va[lb], pm_in, k_max=args.wiener_k
        )
        wiener_filters[la] = (V_b, w_r)
        wiener_stats[str(la)] = w_st

        oof_E, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_mlp_tr[lb], n_folds=5, scale_mode="spread", seed=args.seed + la
        )
        oof_residuals[la] = oof_E
        oof_stats[str(la)] = oof_st
        print(
            f"[Layer {la:02d}] rho={rho_l:.4f} | Wiener mean_r(top32={w_st['mean_r_top32']:.3f}, "
            f"top128={w_st['mean_r_top128']:.3f}, all={w_st['mean_r_all']:.3f}) | "
            f"OOF cos={oof_st['oof_centered_cos']:.4f} (err/sig={oof_st['err_to_signal_ratio']:.3f})",
            flush=True,
        )

    # Gate 3.5 FP32 Exact Functional Invariance Verification on Donor Model A
    # Offload FP16 models briefly to CPU while checking FP32 Model A on GPU (4.4 GB)
    model_a.to("cpu")
    model_b.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[Gate 3.5] Running FP32 Late-Zone Canonicalization functional invariance check...", flush=True)
    model_a_fp32 = load_causal_lm(args.model_a, dtype=torch.float32, revision=rev_a).to(device).eval()
    check_enc = tok_a(val_anchors[:8], return_tensors="pt", padding=True, truncation=True, max_length=64)
    check_enc = {k: v.to(device) for k, v in check_enc.items()}
    check_mask = check_enc["attention_mask"].bool().cpu()

    w_head_b_cpu = _extract_lm_head_weight(model_b)
    w_head_a_before = _extract_lm_head_weight(model_a_fp32)
    lm_head_before = _lm_head_direct_alignment(w_head_a_before, w_head_b_cpu)

    with torch.no_grad():
        logits_before = model_a_fp32(**check_enc, use_cache=False).logits.float().cpu()

    canon_meta = fold_late_zone_canonicalization(
        model_a_fp32, R_late=R_late, split_layer=args.split_layer, apply_rmsnorm_fold=(norm_type == "rmsnorm")
    )

    with torch.no_grad():
        logits_after = model_a_fp32(**check_enc, use_cache=False).logits.float().cpu()
    diff_abs = (logits_before[check_mask] - logits_after[check_mask]).abs()
    fp32_max_logit_diff = float(diff_abs.max().item())
    fp32_mean_logit_diff = float(diff_abs.mean().item())
    fp32_top1_agreement = float(
        (logits_before[check_mask].argmax(dim=-1) == logits_after[check_mask].argmax(dim=-1)).float().mean().item()
    )
    assert fp32_max_logit_diff < 1e-3, f"Gate 3.5 FP32 invariance failed! max_logit_diff={fp32_max_logit_diff:.3e}"

    w_head_a_after = _extract_lm_head_weight(model_a_fp32)
    lm_head_after = _lm_head_direct_alignment(w_head_a_after, w_head_b_cpu)

    # Confirm canonicalized late-zone residual stream aligns directly with Host B (R = Identity!)
    a_canon_va, _ = harvest_dual_residual_states(model_a_fp32, tok_a, val_anchors[:128], batch_size=16)
    direct_late_cos = {}
    for l_chk in range(args.split_layer, n_layers_a):
        c_raw = float(mean_cosine_sim(a_canon_va[l_chk], b_layer_va[l_chk][: a_canon_va[l_chk].size(0)]))
        c_cen = float(centered_cosine_sim(a_canon_va[l_chk], b_layer_va[l_chk][: a_canon_va[l_chk].size(0)]))
        direct_late_cos[str(l_chk)] = {"direct_raw_cos": round(c_raw, 4), "direct_centered_cos": round(c_cen, 4)}

    print(
        f"[Gate 3.5 PASS] FP32 max_logit_diff={fp32_max_logit_diff:.3e} (<1e-3) | "
        f"mean_diff={fp32_mean_logit_diff:.3e} | top1_agree={fp32_top1_agreement:.4f} | "
        f"Direct lm_head top1: {lm_head_before['top1_retrieval']:.4f} -> {lm_head_after['top1_retrieval']:.4f} "
        f"(cos {lm_head_before['mean_row_cos']:.4f} -> {lm_head_after['mean_row_cos']:.4f})",
        flush=True,
    )
    del model_a_fp32, a_canon_va, logits_before, logits_after
    if device == "cuda":
        torch.cuda.empty_cache()

    model_a.to(device).eval()
    model_b.to(device).eval()

    stage_a_report = {
        "split_layer": int(args.split_layer),
        "canonicalization_meta": canon_meta,
        "fp32_max_logit_diff": fp32_max_logit_diff,
        "fp32_mean_logit_diff": fp32_mean_logit_diff,
        "fp32_top1_agreement": round(fp32_top1_agreement, 6),
        "fp32_invariance_passed": bool(fp32_max_logit_diff < 1e-3),
        "direct_lm_head_before": lm_head_before,
        "direct_lm_head_after": lm_head_after,
        "direct_late_zone_residual_alignment": direct_late_cos,
        "gate3_late_half_centered_cos": g3_out["late_half_centered_late_stacked_cos"],
        "gate3_late_half_r2": g3_out["late_half_r2_late_stacked"],
        "gate3_mean_centered_pca256_cos": g3_out["mean_centered_pca256_cos"],
        "gate3_mean_r2_pca256": g3_out["mean_r2_pca256"],
        "rho_mlp_median_rms": rho_by_layer,
        "wiener_filter_stats": wiener_stats,
        "oof_residual_stats": oof_stats,
    }

    # =========================================================================
    # STAGE B — Input-Collapse Diagnostics ([ZORVIX] Alignment + Noise Stress Test)
    # =========================================================================
    print("\n=== STAGE B: Input-Collapse Diagnostics ===", flush=True)
    input_align_audit = measure_task_input_alignment(
        model_a=model_a,
        tok_a=tok_a,
        model_b=model_b,
        tok_b=tok_b,
        task_prompts=test_prompts,
        neutral_prompts=neutral_ctrl_prompts,
        target_layers=all_target_layers,
        layer_map=layer_map,
        procrustes_maps_in=pmaps_in,
    )

    # Train Donor A LoRA once per window (shared across Stage B baseline & Stage C robust plasmids)
    donor_loras: Dict[str, Any] = {}
    donor_lora_accs: Dict[str, float] = {}
    for w_str, w_layers in zip(args.windows, windows):
        print(f"\n[Donor LoRA] Training Donor A LoRA on window {w_str} ({w_layers})...", flush=True)
        lora_model = train_mlp_donor_lora(
            base_model=copy.deepcopy(model_a),
            tokenizer=tok_a,
            train_rows=train_rows,
            target_layers=w_layers,
            r=args.lora_rank,
            epochs=args.donor_epochs,
            lr=5e-4,
        )
        d_acc = float(evaluate_routing_accuracy(lora_model, tok_a, test_rows))
        print(f"[Donor LoRA {w_str}] Donor A unseen-noun accuracy = {d_acc:.4f}", flush=True)
        donor_loras[w_str] = lora_model
        donor_lora_accs[w_str] = round(d_acc, 4)

    # Baseline noiseless TopKResidualPlasmid on primary window (10-13)
    primary_w_str = args.windows[0]
    primary_layers = windows[0]
    print(f"\n[Stage B Baseline] Training noiseless TopKResidualPlasmid on {primary_w_str}...", flush=True)
    baseline_delta_bank = harvest_mlp_deltas(
        peft_model=donor_loras[primary_w_str],
        tokenizer=tok_a,
        task_prompts=train_prompts,
        neutral_prompts=neutral_train_prompts[:96],
        target_layers=primary_layers,
    )
    baseline_train_stats: Dict[int, Dict[str, float]] = {}
    baseline_plasmids = train_plasmid_bank(
        delta_bank=baseline_delta_bank,
        d_model=d_model,
        d_latent=1024,
        k=32,
        steps=args.plasmid_steps,
        device=device,
        stats_out=baseline_train_stats,
    )
    mu_primary = {l: a_mlp_tr[l].mean(dim=0) for l in primary_layers}
    baseline_noise_curve = run_donor_synthetic_noise_stress_test(
        donor_base_model=model_a,
        tokenizer=tok_a,
        eval_rows=test_rows,
        plasmids=baseline_plasmids,
        target_layers=primary_layers,
        mu_by_layer=mu_primary,
        eval_fn=evaluate_routing_accuracy,
        target_cosines=[1.0, 0.90, 0.75, 0.65, 0.50],
        alpha=1.0,
        seed=args.seed,
    )
    print(
        "[Stage B Baseline Noise Curve] "
        + " | ".join(f"cos={r['target_centered_cos']:.2f}: {r['donor_accuracy']:.4f}" for r in baseline_noise_curve),
        flush=True,
    )
    baseline_host_b = _evaluate_host_plasmid_sweep(
        host_model=model_b,
        tok_b=tok_b,
        test_rows=test_rows,
        neutral_prompts=neutral_ctrl_prompts,
        plasmids=baseline_plasmids,
        layer_map=layer_map,
        pmaps_in=pmaps_in,
        pmaps_out=pmaps_out_late,
        alphas=[1.0, 1.5],
        wikitext_chunks=wikitext_chunks,
        base_ppl=base_b_ppl,
        tag=f"BaselineNoiselessTopK {primary_w_str}",
    )

    stage_b_report = {
        "input_alignment_audit": input_align_audit,
        "donor_lora_accuracies": donor_lora_accs,
        "baseline_noiseless_topk_window": primary_w_str,
        "baseline_noiseless_train_stats": {str(k): v for k, v in baseline_train_stats.items()},
        "baseline_donor_synthetic_noise_curve": baseline_noise_curve,
        "baseline_host_b_zeroshot": baseline_host_b,
    }

    # =========================================================================
    # STAGE C — Gate 4.5: Noise-Robust Platonic Skill Plasmids (P1, P2, P3)
    # =========================================================================
    print("\n=== STAGE C: Gate 4.5 Noise-Robust Platonic Skill Plasmids ===", flush=True)
    archs = ["p1_robust_topk", "p2_wiener_topk", "p3_cosine_gated"]
    noise_modes = ["universal", "oof_residual"]
    stage_c_windows: Dict[str, Any] = {}

    overall_best: Optional[Dict[str, Any]] = None
    best_plasmid_bank: Optional[Dict[int, torch.nn.Module]] = None
    best_window_layers: Optional[List[int]] = None

    for w_str, w_layers in zip(args.windows, windows):
        print(f"\n--- Window {w_str} ({w_layers}) ---", flush=True)
        robust_ds = harvest_robust_plasmid_dataset(
            peft_model=donor_loras[w_str],
            tokenizer=tok_a,
            task_prompts=train_prompts,
            neutral_prompts=neutral_train_prompts,
            target_layers=w_layers,
            zero_prefix_deltas=True,
        )
        mu_w = {l: robust_ds[l]["mu_A"] for l in w_layers}
        # Free donor LoRA memory once harvested
        del donor_loras[w_str]
        if device == "cuda":
            torch.cuda.empty_cache()

        window_variants: Dict[str, Any] = {}
        for arch in archs:
            for noise_mode in noise_modes:
                key = f"{arch}__{noise_mode}"
                print(f"\n[Gate 4.5] Training {key} on window {w_str}...", flush=True)
                plasmids, train_stats = train_robust_plasmid_bank(
                    robust_dataset=robust_ds,
                    d_model=d_model,
                    arch=arch,
                    noise_mode=noise_mode,
                    wiener_filters=wiener_filters if arch == "p2_wiener_topk" else None,
                    oof_residuals=oof_residuals if noise_mode == "oof_residual" else None,
                    steps=args.plasmid_steps,
                    device=device,
                    seed=args.seed,
                )
                donor_curve = run_donor_synthetic_noise_stress_test(
                    donor_base_model=model_a,
                    tokenizer=tok_a,
                    eval_rows=test_rows,
                    plasmids=plasmids,
                    target_layers=w_layers,
                    mu_by_layer=mu_w,
                    eval_fn=evaluate_routing_accuracy,
                    target_cosines=[1.0, 0.90, 0.75, 0.65, 0.50],
                    alpha=1.0,
                    seed=args.seed,
                )
                print(
                    f"[{key} {w_str} Donor Noise Curve] "
                    + " | ".join(f"cos={r['target_centered_cos']:.2f}: {r['donor_accuracy']:.4f}" for r in donor_curve),
                    flush=True,
                )
                host_eval = _evaluate_host_plasmid_sweep(
                    host_model=model_b,
                    tok_b=tok_b,
                    test_rows=test_rows,
                    neutral_prompts=neutral_ctrl_prompts,
                    plasmids=plasmids,
                    layer_map=layer_map,
                    pmaps_in=pmaps_in,
                    pmaps_out=pmaps_out_late,
                    alphas=args.alphas,
                    wikitext_chunks=wikitext_chunks,
                    base_ppl=base_b_ppl,
                    tag=f"{key} {w_str}",
                )
                entry = {
                    "arch": arch,
                    "noise_mode": noise_mode,
                    "window": w_str,
                    "train_stats": {str(k): v for k, v in train_stats.items()},
                    "donor_self_graft_cos1": donor_curve[0]["donor_accuracy"],
                    "donor_synthetic_noise_curve": donor_curve,
                    "host_b_zeroshot_late_R": host_eval,
                }
                window_variants[key] = entry

                cand_acc = float(host_eval["best_row"]["accuracy"])
                cand_ppl = host_eval["best_row"]["delta_ppl_pct"]
                cand_spurious = float(host_eval["nontrigger_at_best"]["neutral_squad_spurious_label_top1_rate"])
                cand_score = (
                    1 if (cand_ppl is not None and cand_ppl < 5.0 and cand_spurious <= 0.01) else 0,
                    cand_acc,
                    -(cand_ppl if cand_ppl is not None else 999.0),
                )
                if overall_best is None or cand_score > overall_best["_score"]:
                    overall_best = {
                        "_score": cand_score,
                        "key": key,
                        "window": w_str,
                        "arch": arch,
                        "noise_mode": noise_mode,
                        "best_row": host_eval["best_row"],
                        "nontrigger_at_best": host_eval["nontrigger_at_best"],
                        "donor_self_graft_cos1": donor_curve[0]["donor_accuracy"],
                        "donor_cos065_acc": next(
                            (r["donor_accuracy"] for r in donor_curve if abs(r["target_centered_cos"] - 0.65) < 0.01),
                            None,
                        ),
                    }
                    best_plasmid_bank = {l: pl.detach().cpu() if hasattr(pl, "detach") else copy.deepcopy(pl).cpu() for l, pl in plasmids.items()}
                    best_window_layers = list(w_layers)

        stage_c_windows[w_str] = window_variants

    # End-to-End Verification on Winning Plasmid:
    # 1) Compare local R_l output map vs R_late output map
    # 2) Canonicalize Host B's late zone into Donor A's Platonic frame (fold_late_zone_canonicalization
    #    with R_late.T) and graft the winning plasmid with Identity output map (R_out = I * rho_l)!
    winner_ablation: Dict[str, Any] = {}
    if overall_best is not None and best_plasmid_bank is not None and best_window_layers is not None:
        print(
            f"\n=== End-to-End Gate 3.5 + 4.5 Check on Winner: {overall_best['key']} ({overall_best['window']}) ===",
            flush=True,
        )
        best_alpha = float(overall_best["best_row"]["alpha"])
        # (a) Local per-layer R_l output map check
        winner_local_out = _evaluate_host_plasmid_sweep(
            host_model=model_b,
            tok_b=tok_b,
            test_rows=test_rows,
            neutral_prompts=neutral_ctrl_prompts,
            plasmids=best_plasmid_bank,
            layer_map=layer_map,
            pmaps_in=pmaps_in,
            pmaps_out=pmaps_out_local,
            alphas=[best_alpha],
            wikitext_chunks=wikitext_chunks,
            base_ppl=base_b_ppl,
            tag=f"WinnerLocalR_l {overall_best['key']}",
        )
        # (b) True Gate 3.5 Canonicalized Host B (R_out = Identity * rho_l inside canonicalized late zone!)
        # Note: R_late maps A -> B, so R_late.T maps Host B's late zone -> Donor A's Platonic frame!
        host_b_canon = copy.deepcopy(model_b)
        fold_late_zone_canonicalization(
            host_b_canon, R_late=R_late.T, split_layer=args.split_layer, apply_rmsnorm_fold=False
        )
        # In Host B's canonicalized late zone, residual states are already rotated by R_late.T!
        # Input map maps canonicalized B -> A via (pm_in.R @ R_late), and output map is pure Identity * rho_l!
        pmaps_in_canon: Dict[int, ProcrustesMap] = {}
        pmaps_in_pure_id: Dict[int, ProcrustesMap] = {}
        pmaps_out_identity: Dict[int, ProcrustesMap] = {}
        for la in best_window_layers:
            pm = pmaps_in[la]
            # Since h_B_canon = h_B @ R_late (row), h_B = h_B_canon @ R_late.T.
            # pm.inverse_B_to_A(h_B) = mu_A + ((h_B_canon @ R_late.T - mu_B) / s) @ pm.R
            #                        = mu_A + ((h_B_canon - mu_B @ R_late) / s) @ (R_late.T @ pm.R)
            R_in_eff = (R_late.float().T @ pm.R.float()).contiguous()
            mu_B_canon = (pm.mu_B.float() @ R_late.float()).contiguous()
            pmaps_in_canon[la] = ProcrustesMap(R=R_in_eff, s=pm.s, mu_A=pm.mu_A, mu_B=mu_B_canon)
            pmaps_in_pure_id[la] = ProcrustesMap(
                R=torch.eye(d_model, dtype=torch.float32), s=pm.s, mu_A=pm.mu_A, mu_B=mu_B_canon
            )
            pmaps_out_identity[la] = ProcrustesMap(
                R=torch.eye(d_model, dtype=torch.float32),
                s=rho_by_layer[la],
                mu_A=torch.zeros(d_model),
                mu_B=torch.zeros(d_model),
            )
        winner_canon_identity_out = _evaluate_host_plasmid_sweep(
            host_model=host_b_canon,
            tok_b=tok_b,
            test_rows=test_rows,
            neutral_prompts=neutral_ctrl_prompts,
            plasmids=best_plasmid_bank,
            layer_map=layer_map,
            pmaps_in=pmaps_in_canon,
            pmaps_out=pmaps_out_identity,
            alphas=[best_alpha],
            wikitext_chunks=wikitext_chunks,
            base_ppl=base_b_ppl,
            tag=f"WinnerGate3.5CanonHostB(R_out=I) {overall_best['key']}",
        )
        winner_canon_pure_identity = _evaluate_host_plasmid_sweep(
            host_model=host_b_canon,
            tok_b=tok_b,
            test_rows=test_rows,
            neutral_prompts=neutral_ctrl_prompts,
            plasmids=best_plasmid_bank,
            layer_map=layer_map,
            pmaps_in=pmaps_in_pure_id,
            pmaps_out=pmaps_out_identity,
            alphas=[best_alpha],
            wikitext_chunks=wikitext_chunks,
            base_ppl=base_b_ppl,
            tag=f"WinnerGate3.5CanonHostB(R_in=I,R_out=I) {overall_best['key']}",
        )
        del host_b_canon
        winner_ablation = {
            "winner_key": overall_best["key"],
            "winner_window": overall_best["window"],
            "best_alpha": best_alpha,
            "local_R_l_out_eval": winner_local_out["best_row"],
            "gate35_canonicalized_host_b_identity_out_eval": winner_canon_identity_out["best_row"],
            "gate35_canonicalized_host_b_pure_identity_eval": winner_canon_pure_identity["best_row"],
            "gate35_canonicalized_host_b_nontrigger": winner_canon_identity_out["nontrigger_at_best"],
        }

    # Compute Final Tier 1A Pass / Diagnostic Verdict
    if overall_best is not None:
        overall_best.pop("_score", None)
        best_acc = float(overall_best["best_row"]["accuracy"])
        best_dppl = overall_best["best_row"]["delta_ppl_pct"]
        best_spur = float(overall_best["nontrigger_at_best"]["neutral_squad_spurious_label_top1_rate"])
        passes_strong = best_acc >= 0.65 and (best_dppl is not None and best_dppl < 5.0) and best_spur == 0.0
        passes_gate = best_acc >= 0.55 and (best_dppl is not None and best_dppl < 5.0) and best_spur == 0.0
        if passes_strong:
            verdict = "GATE45_ZERO_SHOT_PLASMID_STRONG_PASS"
        elif passes_gate:
            verdict = "GATE45_ZERO_SHOT_PLASMID_PASS"
        elif best_acc >= 0.40:
            verdict = "GATE45_PARTIAL_ZERO_SHOT_SIGNAL"
        else:
            verdict = "GATE45_ZERO_SHOT_PLASMID_FALSIFIED"
    else:
        verdict = "GATE45_NO_RESULT"

    elapsed = round(time.time() - t0, 1)
    report = {
        "run_id": run_id,
        "tier": args.tier,
        "elapsed_sec": elapsed,
        "models": {
            "model_a": args.model_a,
            "revision_a": rev_a,
            "model_b": args.model_b,
            "revision_b": rev_b,
            "d_model": d_model,
            "n_layers_a": n_layers_a,
            "n_layers_b": n_layers_b,
        },
        "baselines": {
            "donor_a_base_acc": round(base_a_acc, 4),
            "host_b_base_acc": round(base_b_acc, 4),
            "host_b_base_wikitext2_ppl": round(base_b_ppl, 4),
        },
        "stage_a_gate35_canonicalization": stage_a_report,
        "stage_b_input_collapse_diagnostics": stage_b_report,
        "stage_c_gate45_robust_plasmids": stage_c_windows,
        "winner_summary": overall_best,
        "winner_end_to_end_gate35_ablation": winner_ablation,
        "verdict": verdict,
    }

    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_{run_id}.json")
    print(f"\n[Gate3.5+4.5] Saved report -> {out_path} | VERDICT={verdict} | elapsed={elapsed}s", flush=True)


if __name__ == "__main__":
    main()
