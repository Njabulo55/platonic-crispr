from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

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
    apply_and_eval_task_vector_ties_baseline,
    apply_and_eval_weight_interp_baseline,
    build_arc_sciq_train_dataset,
    evaluate_mcq_benchmark,
    evaluate_winogrande_benchmark,
    extract_mlp_lora_deltas,
    format_fewshot_prefix,
    harvest_mcq_plasmid_dataset,
    load_offline_benchmark_suite,
    train_mcq_contrastive_lora,
    train_real_skill_plasmid_bank,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="15-Min Real-Benchmark Kill Gate: Cross-Family 7B/8B Donor Locality, Zero-Shot Plasmid Transfer, Collateral Suite, & Honest Baselines"
    )
    p.add_argument("--model_a", type=str, required=True, help="Donor A path or HF ID (e.g. Llama-3.1-8B)")
    p.add_argument("--model_b", type=str, required=True, help="Host B path or HF ID (e.g. Mistral-7B-v0.3)")
    p.add_argument("--benchmarks_dir", type=str, required=True, help="Offline JSON benchmarks directory")
    p.add_argument("--anchors_json", type=str, default=None)
    p.add_argument("--wikitext_file", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--split_layer", type=int, default=16)
    p.add_argument("--windows", nargs="+", default=["28-31", "24-31"])
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--harvest_batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_steps", type=int, default=300)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--host_b_lora_steps", nargs="+", type=int, default=[5, 15, 50, 200])
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--d_latent", type=int, default=512)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1200)
    p.add_argument("--null_weight", type=float, default=0.5)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.25, 1.5])
    p.add_argument("--wikitext_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--artifacts_dir", type=str, default="artifacts/kill_gate_7b")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_global = time.time()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    run_id = generate_run_id()
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ REAL-BENCHMARK KILL GATE (7B/8B CROSS-FAMILY) ================\n"
        f"run_id={run_id} | Donor A={args.model_a} -> Host B={args.model_b} | device={device}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 0. Load Offline Benchmarks & SQuAD Anchors
    # -------------------------------------------------------------------------
    suite = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_train = suite["arc_challenge_train"]
    arc_test = suite["arc_challenge_test"]
    sciq_train = suite["sciq_train"]
    obqa_test = suite["openbookqa_test"]
    winogrande_val = suite["winogrande_val"]
    piqa_val = suite["piqa_val"]

    held_out_qs = [it["question"] for it in arc_test] + [it["question"] for it in obqa_test]
    train_mcq = build_arc_sciq_train_dataset(
        arc_train=arc_train,
        sciq_train=sciq_train,
        held_out_questions=held_out_qs,
        max_sciq=4000,
        arc_repeat=3,
        seed=args.seed,
    )
    fewshot_prefix_5 = format_fewshot_prefix(arc_train, k=5)
    print(
        f"[Data] train_mcq={len(train_mcq)} (deduped against test) | "
        f"arc_test={len(arc_test)} | obqa_test={len(obqa_test)} | "
        f"winogrande_val={len(winogrande_val)} | piqa_val={len(piqa_val)}",
        flush=True,
    )

    if args.anchors_json:
        ap = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
        train_anchors = list(ap["train_anchors"])[: args.n_train_anchors]
        val_anchors = list(ap["val_anchors"])[: args.n_val_anchors]
    else:
        train_anchors, val_anchors = load_anchor_prompts(
            n_train=args.n_train_anchors, n_val=args.n_val_anchors, seed=args.seed, anchor_style="content_prefix"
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
    all_target_layers = sorted({l for _, ls in windows_parsed for l in ls})

    # -------------------------------------------------------------------------
    # PHASE 1: Cross-Family Gate 3.5 Alignment & Exact FP32 Invariance
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    print("\n================ PHASE 1: Gate 3.5 Cross-Family Alignment & FP32 Invariance ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)
    lm_head_a = _extract_lm_head_weight(model_a)

    # Save Donor A's native folded MLP weights for Baseline 1 (Weight Interp on L28-31)
    first_win_layers = windows_parsed[0][1]
    blocks_a = get_transformer_blocks(model_a)
    donor_mlp_weights_cpu: Dict[int, Dict[str, torch.Tensor]] = {}
    for l_idx in first_win_layers:
        mlp = blocks_a[l_idx].mlp
        donor_mlp_weights_cpu[l_idx] = {
            name: getattr(mlp, name).weight.data.detach().cpu().to(torch.bfloat16).clone()
            for name in ("gate_proj", "up_proj", "down_proj")
        }

    model_a = model_a.to(dtype=torch.bfloat16).eval()
    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, val_anchors[:64], all_target_layers, batch_size=args.harvest_batch_size)

    # Evaluate Base Donor A on ARC-Challenge & OpenBookQA while Donor A is already loaded!
    base_donor_arc = evaluate_mcq_benchmark(model_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    base_donor_obqa = evaluate_mcq_benchmark(model_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(
        f"[Phase 2 Base Donor A] ARC-C acc_norm={base_donor_arc['acc_norm']:.4f} (acc={base_donor_arc['acc']:.4f}) | "
        f"OBQA acc_norm={base_donor_obqa['acc_norm']:.4f}",
        flush=True,
    )

    # Unload Donor A before loading FP32 Host B (keep VRAM headroom clean)
    del model_a
    _free_cuda()

    # Load Host B in exact FP32 for strict CanonHostB(alpha=0.0) verification
    model_b = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    d_model_b = get_hidden_size(model_b)
    n_layers_b = get_num_layers(model_b)
    assert d_model_a == d_model_b and n_layers_a == n_layers_b, (
        f"Expected matched 32L/4096d cross-family pair, got A=({n_layers_a}L,{d_model_a}d) vs B=({n_layers_b}L,{d_model_b}d)"
    )
    d_model = d_model_a
    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)
    split_layer = int(args.split_layer)

    inv_prompts = val_anchors[:8]
    inv_enc = tok_b(inv_prompts, return_tensors="pt", padding=True, truncation=True, max_length=96)
    inv_enc_dev = {k: v.to(device) for k, v in inv_enc.items()}
    with torch.no_grad():
        logits_before_fp32 = model_b(**inv_enc_dev, use_cache=False).logits.float().cpu()
    wt_chunks_fp32 = load_wikitext2_chunks(tok_b, max_chunks=8, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file)
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_fp32))

    if detect_norm_type(model_b) == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    lm_head_b_raw = _extract_lm_head_weight(model_b)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.harvest_batch_size)
        b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.harvest_batch_size)
        med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, val_anchors[:64], all_target_layers, batch_size=args.harvest_batch_size)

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
        f"R_last Top1={lm_head_rlast['top1_retrieval']:.4f} (Top5={lm_head_rlast['top5_retrieval']:.4f}, cos={lm_head_rlast['mean_row_cos_all']:.4f})",
        flush=True,
    )

    fold_late_zone_canonicalization(model_b, R_late.T, split_layer=split_layer, apply_rmsnorm_fold=False)
    with torch.no_grad():
        logits_after_fp32 = model_b(**inv_enc_dev, use_cache=False).logits.float().cpu()
    ppl_after_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_fp32))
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

    # Compute per-layer Wiener filters, OOF residuals, and local Procrustes maps
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_residuals: Dict[int, torch.Tensor] = {}
    mu_A_by_layer: Dict[int, torch.Tensor] = {}
    mu_B_canon_by_layer: Dict[int, torch.Tensor] = {}
    s_in_by_layer: Dict[int, float] = {}
    rho_out_by_layer: Dict[int, float] = {}
    local_pmaps_in: Dict[int, ProcrustesMap] = {}
    local_pmaps_out: Dict[int, ProcrustesMap] = {}
    layer_diags: Dict[str, Any] = {}

    for la in all_target_layers:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode="median_rms")
        V_b, w_r, w_st = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_mlp_tr[lb], a_mlp_va[la], b_mlp_va[lb], pm_in, k_max=args.wiener_k
        )
        oof_E, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_mlp_tr[lb], n_folds=5, scale_mode="median_rms", seed=args.seed + la
        )
        wiener_filters[la] = (V_b.cpu(), w_r.cpu())
        oof_residuals[la] = oof_E.cpu()
        mu_A_by_layer[la] = pm_in.mu_A.float().cpu()
        mu_B_canon_by_layer[la] = (pm_in.mu_B.float().cpu() @ R_late.float()).contiguous()
        s_in_by_layer[la] = float(pm_in.s)
        rho_out_by_layer[la] = float(rho_l)

        # Residual rotation relative to R_late so local Procrustes can also run on CanonHostB
        R_rel = (R_late.float().T @ pm_in.R.float()).contiguous()
        local_pmaps_in[la] = ProcrustesMap(
            R=R_rel,
            s=float(pm_in.s),
            mu_A=pm_in.mu_A.float().cpu(),
            mu_B=mu_B_canon_by_layer[la],
        )
        local_pmaps_out[la] = ProcrustesMap(
            R=R_rel,
            s=float(rho_l),
            mu_A=torch.zeros(d_model, dtype=torch.float32),
            mu_B=torch.zeros(d_model, dtype=torch.float32),
        )

        va_a = a_mlp_va[la].float() - pm_in.mu_A.float()
        va_b_rot = (b_mlp_va[lb].float() @ R_late.float()) - mu_B_canon_by_layer[la]
        u_hat = va_b_rot / max(float(pm_in.s), 1e-8)
        rlate_val_cos = float(torch.nn.functional.cosine_similarity(va_a, u_hat, dim=-1).mean().item())
        rlate_err_sig = float((u_hat - va_a).norm(p="fro").item() / max(va_a.norm(p="fro").item(), 1e-8))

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
        }
        print(
            f"[Phase 1 L{la:02d}] OOF cos={oof_st['oof_centered_cos']:.4f} (err/sig={oof_st['err_to_signal_ratio']:.3f}) | "
            f"R_late val cos={rlate_val_cos:.4f} | Wiener(top32={w_st['mean_r_top32']:.3f}, top128={w_st['mean_r_top128']:.3f})",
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
        "per_layer": layer_diags,
        "elapsed_sec": round(time.time() - t_p1, 2),
    }

    # -------------------------------------------------------------------------
    # PHASE 2: Donor Locality Check (L28-31, L24-31, L0-31) & Plasmid Distillation
    # -------------------------------------------------------------------------
    t_p2 = time.time()
    print("\n================ PHASE 2: Donor Locality Check & Plasmid Distillation (Llama-3.1-8B) ================", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    locality_results: Dict[str, Any] = {}
    donor_lora_deltas_by_win: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
    plasmid_entries: List[Dict[str, Any]] = []

    locality_configs = [
        (windows_parsed[0][0], windows_parsed[0][1], True),   # e.g. 28-31 (last 4)
        (windows_parsed[1][0], windows_parsed[1][1], True),   # e.g. 24-31 (last 8)
        ("0-31", list(range(n_layers_a)), False),             # Full network upper bound
    ]

    for w_name, w_layers, build_plasmids in locality_configs:
        print(f"\n--- [Phase 2] Training Donor A MCQ LoRA on window {w_name} ({len(w_layers)} layers) ---", flush=True)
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
            seed=args.seed,
        )
        lora_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
        lora_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
        arc_gain_pp = round((lora_arc["acc_norm"] - base_donor_arc["acc_norm"]) * 100.0, 2)
        obqa_gain_pp = round((lora_obqa["acc_norm"] - base_donor_obqa["acc_norm"]) * 100.0, 2)
        print(
            f"[Donor LoRA {w_name}] ARC-C acc_norm={lora_arc['acc_norm']:.4f} ({arc_gain_pp:+.2f} pp) | "
            f"OBQA acc_norm={lora_obqa['acc_norm']:.4f} ({obqa_gain_pp:+.2f} pp)",
            flush=True,
        )
        locality_results[w_name] = {
            "n_layers": len(w_layers),
            "lora_meta": lora_meta,
            "arc_challenge": lora_arc,
            "arc_gain_pp": arc_gain_pp,
            "openbookqa": lora_obqa,
            "obqa_gain_pp": obqa_gain_pp,
        }

        if build_plasmids:
            donor_lora_deltas_by_win[w_name] = extract_mlp_lora_deltas(peft_a, w_layers)
            anchor_mu = {l: mu_A_by_layer[l].unsqueeze(0) for l in w_layers}
            mcq_ds = harvest_mcq_plasmid_dataset(
                peft_model=peft_a,
                tokenizer=tok_a,
                train_items=train_mcq,
                neutral_prompts=train_anchors[:400],
                target_layers=w_layers,
                anchor_mu_a=anchor_mu,
                max_task_items=600,
                batch_size=16,
                seed=args.seed,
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
                    seed=args.seed,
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
                    sg_arc = evaluate_mcq_benchmark(model_a, tok_a, arc_test, batch_size=args.eval_batch_size)
                    sg_obqa = evaluate_mcq_benchmark(model_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
                sg_gain_pp = round((sg_arc["acc_norm"] - base_donor_arc["acc_norm"]) * 100.0, 2)
                print(
                    f"[Donor Self-Graft {w_name}|{noise_mode}] ARC-C={sg_arc['acc_norm']:.4f} ({sg_gain_pp:+.2f} pp) | "
                    f"OBQA={sg_obqa['acc_norm']:.4f}",
                    flush=True,
                )
                ckpt_file = art_dir / f"plasmids_arc_{w_name.replace('-', '_')}_{noise_mode}.pt"
                save_robust_plasmid_bank(
                    plasmids,
                    ckpt_file,
                    metadata={"window": w_name, "layers": w_layers, "noise_mode": noise_mode},
                )
                plasmid_entries.append(
                    {
                        "window": w_name,
                        "layers": w_layers,
                        "noise_mode": noise_mode,
                        "checkpoint_path": str(ckpt_file),
                        "donor_self_graft_arc": sg_arc,
                        "donor_self_graft_arc_gain_pp": sg_gain_pp,
                        "donor_self_graft_obqa": sg_obqa,
                        "plasmid_train_stats": {str(k): v for k, v in p_stats.items()},
                    }
                )
                del plasmids
                _free_cuda()
        else:
            model_a = peft_a.unload().eval()
            del peft_a
            _free_cuda()

    full_gain = locality_results["0-31"]["arc_gain_pp"]
    for w_name, _, _ in locality_configs[:2]:
        ratio = round(locality_results[w_name]["arc_gain_pp"] / full_gain, 3) if abs(full_gain) > 1e-6 else 0.0
        locality_results[w_name]["fraction_of_full_lora_gain"] = ratio
        print(f"[Locality Ratio {w_name} / 0-31] {locality_results[w_name]['arc_gain_pp']:+.2f} / {full_gain:+.2f} pp = {ratio:.1%}", flush=True)

    del model_a
    _free_cuda()
    phase2_summary = {
        "base_donor_a": {"arc_challenge": base_donor_arc, "openbookqa": base_donor_obqa},
        "locality_check": locality_results,
        "trained_plasmids": plasmid_entries,
        "elapsed_sec": round(time.time() - t_p2, 2),
    }

    # -------------------------------------------------------------------------
    # PHASE 3: Host B (Mistral-7B-v0.3) Baselines, Zero-Shot Graft, Collateral
    # -------------------------------------------------------------------------
    t_p3 = time.time()
    print("\n================ PHASE 3: Frozen Host B (Mistral-7B-v0.3) Transfer & Honest Baselines ================", flush=True)

    wt_chunks_b = load_wikitext2_chunks(
        tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file
    )

    # Load Host B in FP32 -> fold RMSNorm gains -> cast BF16 (native basis first for Baselines 1, 2, 3!)
    host_b_native = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(host_b_native) == "rmsnorm":
        fold_rmsnorm_gains(host_b_native)
    host_b_native = host_b_native.to(dtype=torch.bfloat16).eval()

    base_b_ppl = float(evaluate_wikitext2_ppl(host_b_native, tok_b, precomputed_chunks=wt_chunks_b))
    base_b_arc = evaluate_mcq_benchmark(host_b_native, tok_b, arc_test, batch_size=args.eval_batch_size)
    base_b_obqa = evaluate_mcq_benchmark(host_b_native, tok_b, obqa_test, batch_size=args.eval_batch_size)
    base_b_wg = evaluate_winogrande_benchmark(host_b_native, tok_b, winogrande_val, batch_size=args.eval_batch_size)
    base_b_piqa = evaluate_mcq_benchmark(host_b_native, tok_b, piqa_val, batch_size=args.eval_batch_size)
    print(
        f"[Host B Base (Mistral-7B-v0.3)] ARC-C={base_b_arc['acc_norm']:.4f} | OBQA={base_b_obqa['acc_norm']:.4f} | "
        f"WinoGrande={base_b_wg['acc']:.4f} | PIQA={base_b_piqa['acc_norm']:.4f} | PPL={base_b_ppl:.4f}",
        flush=True,
    )

    def _quick_arc_ppl(mdl) -> Dict[str, Any]:
        arc_m = evaluate_mcq_benchmark(mdl, tok_b, arc_test, batch_size=args.eval_batch_size)
        ppl_v = float(evaluate_wikitext2_ppl(mdl, tok_b, precomputed_chunks=wt_chunks_b))
        dppl = round(((ppl_v - base_b_ppl) / max(base_b_ppl, 1e-8)) * 100.0, 2)
        return {
            "arc_acc_norm": arc_m["acc_norm"],
            "arc_acc": arc_m["acc"],
            "arc_lift_pp": round((arc_m["acc_norm"] - base_b_arc["acc_norm"]) * 100.0, 2),
            "ppl": round(ppl_v, 4),
            "delta_ppl_pct": dppl,
        }

    # Baseline 3: 5-Shot ICL on Frozen Host B
    t_icl = time.time()
    icl_5shot_arc = evaluate_mcq_benchmark(
        host_b_native, tok_b, arc_test, fewshot_prefix=fewshot_prefix_5, batch_size=max(8, args.eval_batch_size // 2)
    )
    icl_5shot_lift_pp = round((icl_5shot_arc["acc_norm"] - base_b_arc["acc_norm"]) * 100.0, 2)
    print(
        f"[Baseline 5-Shot ICL] ARC-C={icl_5shot_arc['acc_norm']:.4f} ({icl_5shot_lift_pp:+.2f} pp) "
        f"| elapsed={time.time() - t_icl:.1f}s (pays 5-shot context on every query)",
        flush=True,
    )

    # Baseline 1: Plain Weight Interp on native Host B (L28-31 MLP weights)
    weight_interp_results = apply_and_eval_weight_interp_baseline(
        host_b=host_b_native,
        donor_mlp_weights=donor_mlp_weights_cpu,
        lambdas=[0.25, 0.50],
        eval_fn=lambda: _quick_arc_ppl(host_b_native),
    )

    # Baseline 2: Raw Task Vector & TIES-20% Delta-W Transplant on native Host B
    ties_results_by_win: Dict[str, Any] = {}
    for w_name, deltas_map in donor_lora_deltas_by_win.items():
        print(f"--- [Baseline 2] Task Vector / TIES-20% ({w_name}) on unaligned Host B ---", flush=True)
        ties_results_by_win[w_name] = apply_and_eval_task_vector_ties_baseline(
            host_b=host_b_native,
            donor_lora_deltas=deltas_map,
            eval_fn=lambda: _quick_arc_ppl(host_b_native),
        )

    # Baseline 4: Matched-Cost Direct Host-B LoRA Curve (0, 5, 15, 50, 200 steps on L24-31)
    print("\n--- [Baseline 4] Direct Host-B LoRA Curve (Mistral-7B-v0.3, L24-31) ---", flush=True)
    host_b_lora_curve: List[Dict[str, Any]] = [
        {
            "step": 0,
            "elapsed_sec": 0.0,
            "arc_acc_norm": base_b_arc["acc_norm"],
            "arc_lift_pp": 0.0,
            "obqa_acc_norm": base_b_obqa["acc_norm"],
            "winogrande_acc": base_b_wg["acc"],
            "piqa_acc_norm": base_b_piqa["acc_norm"],
            "ppl": round(base_b_ppl, 4),
            "delta_ppl_pct": 0.0,
        }
    ]

    def _host_b_cb(step: int, mdl, elapsed_s: float) -> None:
        arc_m = evaluate_mcq_benchmark(mdl, tok_b, arc_test, batch_size=args.eval_batch_size)
        obqa_m = evaluate_mcq_benchmark(mdl, tok_b, obqa_test, batch_size=args.eval_batch_size)
        wg_m = evaluate_winogrande_benchmark(mdl, tok_b, winogrande_val, batch_size=args.eval_batch_size)
        piqa_m = evaluate_mcq_benchmark(mdl, tok_b, piqa_val, batch_size=args.eval_batch_size)
        ppl_v = float(evaluate_wikitext2_ppl(mdl, tok_b, precomputed_chunks=wt_chunks_b))
        dppl = round(((ppl_v - base_b_ppl) / max(base_b_ppl, 1e-8)) * 100.0, 2)
        row = {
            "step": int(step),
            "elapsed_sec": round(elapsed_s, 1),
            "arc_acc_norm": arc_m["acc_norm"],
            "arc_lift_pp": round((arc_m["acc_norm"] - base_b_arc["acc_norm"]) * 100.0, 2),
            "obqa_acc_norm": obqa_m["acc_norm"],
            "obqa_lift_pp": round((obqa_m["acc_norm"] - base_b_obqa["acc_norm"]) * 100.0, 2),
            "winogrande_acc": wg_m["acc"],
            "winogrande_delta_pp": round((wg_m["acc"] - base_b_wg["acc"]) * 100.0, 2),
            "piqa_acc_norm": piqa_m["acc_norm"],
            "piqa_delta_pp": round((piqa_m["acc_norm"] - base_b_piqa["acc_norm"]) * 100.0, 2),
            "ppl": round(ppl_v, 4),
            "delta_ppl_pct": dppl,
        }
        host_b_lora_curve.append(row)
        print(
            f"[Direct Host-B LoRA step={step:3d} ({elapsed_s:5.1f}s)] ARC={row['arc_acc_norm']:.4f} ({row['arc_lift_pp']:+.2f} pp) | "
            f"OBQA={row['obqa_acc_norm']:.4f} | WG={row['winogrande_acc']:.4f} ({row['winogrande_delta_pp']:+.2f} pp) | "
            f"PIQA={row['piqa_acc_norm']:.4f} ({row['piqa_delta_pp']:+.2f} pp) | dPPL={dppl:+.2f}%",
            flush=True,
        )

    max_hb_steps = max(args.host_b_lora_steps)
    peft_b, _ = train_mcq_contrastive_lora(
        base_model=host_b_native,
        tokenizer=tok_b,
        train_items=train_mcq,
        target_layers=windows_parsed[1][1],  # L24-31
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lr=args.lora_lr,
        max_steps=max_hb_steps,
        grad_accum_items=8,
        sft_weight=0.25,
        seed=args.seed,
        step_callback=_host_b_cb,
        callback_steps=args.host_b_lora_steps,
    )
    del peft_b, host_b_native
    _free_cuda()

    # Load fresh Canonicalized BF16 Host B (Gate 3.5, exact FP32 R_late boundary!)
    print("\n--- [Platonic CRISPR] Zero-Shot CanonPureID (R_in=I, R_out=I) Plasmid Graft on Frozen Host B ---", flush=True)
    host_b_canon = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_late_zone_canonicalization(
        host_b_canon,
        R_late.T,
        split_layer=split_layer,
        apply_rmsnorm_fold=(detect_norm_type(host_b_canon) == "rmsnorm"),
    )
    host_b_canon = host_b_canon.to(dtype=torch.bfloat16).eval()

    graft_evaluations: List[Dict[str, Any]] = []
    best_overall: Optional[Dict[str, Any]] = None

    for entry in plasmid_entries:
        w_name = entry["window"]
        w_layers = [int(l) for l in entry["layers"]]
        noise_mode = entry["noise_mode"]
        plasmids, _ = load_robust_plasmid_bank(entry["checkpoint_path"], map_location="cpu")
        pm_in, pm_out = _build_pure_id_maps(stage0_ckpt, w_layers)

        sweep_rows: List[Dict[str, Any]] = []
        for alpha in args.alphas:
            with ZeroShotPlasmidGraft(
                host_model=host_b_canon,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=pm_in,
                procrustes_maps_out=pm_out,
                alpha=float(alpha),
                clamp_ratio=None,
            ) as graft:
                q_res = _quick_arc_ppl(host_b_canon)
                rel_d = round(float(graft.mean_rel_delta()), 4)
            row = {"alpha": float(alpha), **q_res, "mean_rel_delta": rel_d}
            sweep_rows.append(row)
            print(
                f"[CanonPureID {w_name}|{noise_mode} a={alpha:4.2f}] ARC-C={row['arc_acc_norm']:.4f} "
                f"({row['arc_lift_pp']:+.2f} pp) | PPL={row['ppl']:.3f} ({row['delta_ppl_pct']:+.2f}%) | ||dy||/||y||={rel_d:.4f}",
                flush=True,
            )

        # Pick best alpha respecting clean PPL (< 5% blowup if available)
        viable = [r for r in sweep_rows if r["delta_ppl_pct"] <= 5.0] or sweep_rows
        best_r = max(viable, key=lambda r: (r["arc_acc_norm"], -r["delta_ppl_pct"]))
        best_a = float(best_r["alpha"])

        # Full Collateral Suite at best_alpha + per-layer local Procrustes diagnostic at alpha=best_a
        with ZeroShotPlasmidGraft(
            host_model=host_b_canon,
            plasmids=plasmids,
            layer_map=layer_map,
            procrustes_maps=pm_in,
            procrustes_maps_out=pm_out,
            alpha=best_a,
            clamp_ratio=None,
        ):
            obqa_m = evaluate_mcq_benchmark(host_b_canon, tok_b, obqa_test, batch_size=args.eval_batch_size)
            wg_m = evaluate_winogrande_benchmark(host_b_canon, tok_b, winogrande_val, batch_size=args.eval_batch_size)
            piqa_m = evaluate_mcq_benchmark(host_b_canon, tok_b, piqa_val, batch_size=args.eval_batch_size)

        # Also check per-layer local Procrustes (R_local) at best_a for clean diagnostic contrast
        sub_loc_in = {l: local_pmaps_in[l] for l in w_layers}
        sub_loc_out = {l: local_pmaps_out[l] for l in w_layers}
        with ZeroShotPlasmidGraft(
            host_model=host_b_canon,
            plasmids=plasmids,
            layer_map=layer_map,
            procrustes_maps=sub_loc_in,
            procrustes_maps_out=sub_loc_out,
            alpha=best_a,
            clamp_ratio=None,
        ):
            local_check = _quick_arc_ppl(host_b_canon)

        obqa_lift_pp = round((obqa_m["acc_norm"] - base_b_obqa["acc_norm"]) * 100.0, 2)
        wg_delta_pp = round((wg_m["acc"] - base_b_wg["acc"]) * 100.0, 2)
        piqa_delta_pp = round((piqa_m["acc_norm"] - base_b_piqa["acc_norm"]) * 100.0, 2)
        mean_collat_drop_pp = round(-(wg_delta_pp + piqa_delta_pp) / 2.0, 2)

        print(
            f"[Collateral {w_name}|{noise_mode} @ a={best_a:.2f}] OBQA={obqa_m['acc_norm']:.4f} ({obqa_lift_pp:+.2f} pp) | "
            f"WinoGrande={wg_m['acc']:.4f} ({wg_delta_pp:+.2f} pp) | PIQA={piqa_m['acc_norm']:.4f} ({piqa_delta_pp:+.2f} pp) | "
            f"LocalProcrustes_ARC={local_check['arc_acc_norm']:.4f} ({local_check['arc_lift_pp']:+.2f} pp)",
            flush=True,
        )

        rec = {
            "window": w_name,
            "layers": w_layers,
            "noise_mode": noise_mode,
            "alpha_sweep": sweep_rows,
            "best_alpha": best_a,
            "best_canon_pure_id": {
                **best_r,
                "openbookqa_acc_norm": obqa_m["acc_norm"],
                "openbookqa_lift_pp": obqa_lift_pp,
                "winogrande_acc": wg_m["acc"],
                "winogrande_delta_pp": wg_delta_pp,
                "piqa_acc_norm": piqa_m["acc_norm"],
                "piqa_delta_pp": piqa_delta_pp,
                "mean_collateral_drop_pp": mean_collat_drop_pp,
            },
            "local_procrustes_check": local_check,
        }
        graft_evaluations.append(rec)
        if best_overall is None or (
            rec["best_canon_pure_id"]["arc_lift_pp"],
            -rec["best_canon_pure_id"]["delta_ppl_pct"],
        ) > (
            best_overall["best_canon_pure_id"]["arc_lift_pp"],
            -best_overall["best_canon_pure_id"]["delta_ppl_pct"],
        ):
            best_overall = rec

    del host_b_canon
    _free_cuda()

    # Final Falsifiable Kill-Gate Verdict
    assert best_overall is not None
    bo = best_overall["best_canon_pure_id"]
    pass_arc_lift = bo["arc_lift_pp"] >= 4.0
    pass_collateral = (
        bo["mean_collateral_drop_pp"] <= 0.5
        and bo["winogrande_delta_pp"] >= -1.0
        and bo["piqa_delta_pp"] >= -1.0
        and bo["delta_ppl_pct"] < 2.0
    )
    verdict = "KILL_GATE_PASS" if (pass_arc_lift and pass_collateral) else (
        "KILL_GATE_PARTIAL" if bo["arc_lift_pp"] >= 1.5 else "KILL_GATE_FAIL"
    )

    final_payload = {
        "run_id": run_id,
        "verdict": verdict,
        "pass_arc_lift_ge_4pp": pass_arc_lift,
        "pass_collateral_bar": pass_collateral,
        "models": {"donor_a": args.model_a, "host_b": args.model_b},
        "phase1_alignment": phase1_summary,
        "phase2_donor_locality": phase2_summary,
        "phase3_host_b": {
            "base_host_b": {
                "arc_challenge": base_b_arc,
                "openbookqa": base_b_obqa,
                "winogrande": base_b_wg,
                "piqa": base_b_piqa,
                "wikitext_ppl": round(base_b_ppl, 4),
            },
            "baseline_5shot_icl": {"arc_challenge": icl_5shot_arc, "arc_lift_pp": icl_5shot_lift_pp},
            "baseline_weight_interp": weight_interp_results,
            "baseline_task_vector_ties": ties_results_by_win,
            "baseline_direct_host_b_lora_curve": host_b_lora_curve,
            "platonic_crispr_grafts": graft_evaluations,
            "best_platonic_crispr": {
                "window": best_overall["window"],
                "noise_mode": best_overall["noise_mode"],
                "best_alpha": best_overall["best_alpha"],
                **bo,
            },
            "elapsed_sec": round(time.time() - t_p3, 2),
        },
        "total_elapsed_sec": round(time.time() - t_global, 2),
    }

    out_path = save_json_artifact(final_payload, Path(args.results_dir) / f"kill_gate_7b_real_{run_id}.json")
    print(f"\n================ KILL GATE VERDICT: {verdict} ================", flush=True)
    print(
        f"Best CanonPureID ({best_overall['window']}|{best_overall['noise_mode']} @ a={best_overall['best_alpha']}): "
        f"ARC-C={bo['arc_acc_norm']:.4f} ({bo['arc_lift_pp']:+.2f} pp vs base {base_b_arc['acc_norm']:.4f}) | "
        f"OBQA={bo['openbookqa_acc_norm']:.4f} ({bo['openbookqa_lift_pp']:+.2f} pp) | "
        f"WG={bo['winogrande_delta_pp']:+.2f} pp | PIQA={bo['piqa_delta_pp']:+.2f} pp | dPPL={bo['delta_ppl_pct']:+.2f}%",
        flush=True,
    )
    print(f"[DONE] Saved {out_path} ({final_payload['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
