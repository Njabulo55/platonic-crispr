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
    is_hf_olmo,
    load_causal_lm,
    verify_detailed_functional_invariance,
)
from src.config import (
    generate_run_id,
    parse_layer_range,
    resolve_device,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
from src.gate3_procrustes import (
    ProcrustesMap,
    build_proportional_layer_map,
    fit_affine_procrustes,
)
from src.gate4_plasmid import (
    MultiPlasmidZeroShotGraft,
    ZeroShotPlasmidGraft,
    compute_oof_procrustes_residuals,
    fit_wiener_platonic_filter,
    harvest_mlp_output_median_rms,
    load_robust_plasmid_bank,
    save_robust_plasmid_bank,
)
from src.multitoken_plasmid import (
    harvest_multitoken_trajectory_dataset,
    train_multitoken_donor_lora,
    train_multitoken_plasmid_bank,
)
from src.multitoken_skill import (
    UNTRIGGERED_CODE_JSON_SNIPPETS,
    build_topic_json_dataset,
    build_zorvix_json_dataset,
    evaluate_multitoken_autoregressive,
    evaluate_multitoken_nontrigger_controls,
    evaluate_multitoken_teacher_forced_curve,
    evaluate_specialist_retention,
)
from src.theta_bridge import (
    LearnedPlasmidWeightsModule,
    compute_state_dict_metrics,
    decode_module,
    encode_module,
    load_theta_pipeline,
    reconstruct_wiener_plasmid_bank,
    refine_theta_latent_steps,
)


TRACK_PRESETS: Dict[str, Dict[str, Any]] = {
    "7b_a": {
        "model_a": "Qwen/Qwen2.5-7B",
        "model_b": "Qwen/Qwen2.5-Coder-7B",
        "split_layer": 14,
        "windows": ["24-27", "26-27"],
        "target_em_gate": 0.55,
    },
    "7b_a_math": {
        "model_a": "Qwen/Qwen2.5-7B",
        "model_b": "Qwen/Qwen2.5-Math-7B",
        "split_layer": 14,
        "windows": ["24-27", "26-27"],
        "target_em_gate": 0.55,
    },
    "7b_b": {
        "model_a": "unsloth/Meta-Llama-3.1-8B",
        "model_b": "mistralai/Mistral-7B-v0.3",
        "split_layer": 16,
        "windows": ["28-31", "30-31"],
        "target_em_gate": 0.35,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RTX 6000 Pro 7B/8B Multi-Token Structured-Skill Platonic Plasmid Pipeline (Stages 0-3)"
    )
    p.add_argument(
        "--track",
        type=str,
        choices=["7b_a", "7b_a_math", "7b_b", "custom"],
        default="7b_a",
    )
    p.add_argument("--model_a", type=str, default=None)
    p.add_argument("--model_b", type=str, default=None)
    p.add_argument("--split_layer", type=int, default=None)
    p.add_argument("--windows", nargs="+", default=None)
    p.add_argument("--stages", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--stage0_only", action="store_true", help="Run only Stage 0 pre-screen (~5 min).")
    p.add_argument("--run_theta_stage3", action="store_true", help="Include Stage 3 Theta-3B roundtrip.")
    p.add_argument(
        "--run_secondary_cograft",
        action="store_true",
        help="Also train & blind-cograft secondary disjoint `topic_json` multi-token skill.",
    )
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument(
        "--anchor_style",
        type=str,
        choices=["content_prefix", "complete_sentence"],
        default="content_prefix",
    )
    p.add_argument("--scale_mode", type=str, choices=["median_rms", "spread", "ls"], default="median_rms")
    p.add_argument("--harvest_batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--donor_epochs", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_lr", type=float, default=3e-4)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--d_latent", type=int, default=512)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1500)
    p.add_argument("--semantic_weight", type=float, default=2.0)
    p.add_argument("--null_weight", type=float, default=1.0)
    p.add_argument("--code_null_weight", type=float, default=1.0)
    p.add_argument("--stripped_weight", type=float, default=0.75)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.75, 1.0, 1.25, 1.5])
    p.add_argument("--max_new_tokens", type=int, default=20)
    p.add_argument("--wikitext_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--theta_model_id", type=str, default="weightspacelabs/theta-3B")
    p.add_argument("--theta_refine_steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--anchors_json",
        type=str,
        default=None,
        help="Optional local JSON containing {'train_anchors': [...], 'val_anchors': [...]} for offline execution.",
    )
    p.add_argument(
        "--wikitext_file",
        type=str,
        default=None,
        help="Optional local UTF-8 text file containing WikiText-2 test text for offline PPL evaluation.",
    )
    p.add_argument(
        "--local_files_only",
        action="store_true",
        help="Enforce offline HF loading (HF_HUB_OFFLINE=1, local_files_only=True).",
    )
    p.add_argument("--artifacts_dir", type=str, default="artifacts/7b_multitoken")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _extract_lm_head_weight(model: torch.nn.Module) -> torch.Tensor:
    if is_hf_olmo(model):
        return model.model.transformer.ff_out.weight.detach().cpu().float()
    return model.lm_head.weight.detach().cpu().float()


def _build_pure_id_maps(
    stage0_ckpt: Dict[str, Any],
    layers_a: List[int],
) -> Tuple[Dict[int, ProcrustesMap], Dict[int, ProcrustesMap]]:
    d_model = int(stage0_ckpt["d_model"])
    eye = torch.eye(d_model, dtype=torch.float32)
    zeros = torch.zeros(d_model, dtype=torch.float32)
    pmaps_in: Dict[int, ProcrustesMap] = {}
    pmaps_out: Dict[int, ProcrustesMap] = {}
    for la in layers_a:
        pmaps_in[la] = ProcrustesMap(
            R=eye,
            s=float(stage0_ckpt["s_in"][la]),
            mu_A=stage0_ckpt["mu_A"][la].float(),
            mu_B=stage0_ckpt["mu_B_canon"][la].float(),
        )
        pmaps_out[la] = ProcrustesMap(
            R=eye,
            s=float(stage0_ckpt["rho_out"][la]),
            mu_A=zeros,
            mu_B=zeros,
        )
    return pmaps_in, pmaps_out


def _build_donor_identity_maps(d_model: int, layers_a: List[int]) -> Dict[int, ProcrustesMap]:
    eye = torch.eye(d_model, dtype=torch.float32)
    zeros = torch.zeros(d_model, dtype=torch.float32)
    return {la: ProcrustesMap(R=eye, s=1.0, mu_A=zeros, mu_B=zeros) for la in layers_a}


def _resolve_track_config(args: argparse.Namespace) -> Tuple[str, str, Optional[int], Optional[List[str]], float]:
    if args.track == "custom":
        if not args.model_a or not args.model_b:
            raise ValueError("--track custom requires both --model_a and --model_b.")
        return args.model_a, args.model_b, args.split_layer, args.windows, 0.35
    preset = TRACK_PRESETS[args.track]
    model_a = args.model_a or preset["model_a"]
    model_b = args.model_b or preset["model_b"]
    split_layer = args.split_layer if args.split_layer is not None else int(preset["split_layer"])
    windows = args.windows if args.windows is not None else list(preset["windows"])
    return model_a, model_b, split_layer, windows, float(preset["target_em_gate"])


def _resolve_windows_for_depth(n_layers_a: int, windows: Optional[List[str]], split_layer: Optional[int]) -> Tuple[int, List[Tuple[str, List[int]]]]:
    sp = int(split_layer) if split_layer is not None else (n_layers_a // 2)
    if windows is None:
        w4 = f"{n_layers_a - 4}-{n_layers_a - 1}"
        w2 = f"{n_layers_a - 2}-{n_layers_a - 1}"
        windows = [w4, w2]
    parsed = [(w, parse_layer_range(w)) for w in windows]
    return sp, parsed


def _compute_late_stacked_rotation(
    a_layer_tr: Dict[int, torch.Tensor],
    b_layer_tr: Dict[int, torch.Tensor],
    layer_map: Dict[int, int],
    split_layer_a: int,
    n_layers_a: int,
    scale_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fits exact late-zone pooled orthogonal rotation `R_late` (stacked across
    `split_layer_a .. n_layers_a - 1`, per-layer centered) and final-layer rotation `R_last`.
    """
    late_a_chunks = []
    late_b_chunks = []
    for la in range(split_layer_a, n_layers_a):
        lb = layer_map[la]
        xa = a_layer_tr[la].float()
        xb = b_layer_tr[lb].float()
        late_a_chunks.append(xa - xa.mean(dim=0, keepdim=True))
        late_b_chunks.append(xb - xb.mean(dim=0, keepdim=True))
    A_stack = torch.cat(late_a_chunks, dim=0)
    B_stack = torch.cat(late_b_chunks, dim=0)
    pm_late = fit_affine_procrustes(A_stack, B_stack, fast_fp32=False, scale_mode=scale_mode)

    last_la = n_layers_a - 1
    last_lb = layer_map[last_la]
    pm_last = fit_affine_procrustes(
        a_layer_tr[last_la].float(),
        b_layer_tr[last_lb].float(),
        fast_fp32=False,
        scale_mode=scale_mode,
    )
    return pm_late.R.float().cpu(), pm_last.R.float().cpu()


# =============================================================================
# STAGE 0: Gate 3.5 Alignment & Exact FP32 Invariance Pre-Screen
# =============================================================================

def run_stage0(
    args: argparse.Namespace,
    model_a_id: str,
    model_b_id: str,
    split_layer_opt: Optional[int],
    windows_opt: Optional[List[str]],
    track_dir: Path,
    device: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    print(f"\n================ STAGE 0: Gate 3.5 Alignment & FP32 Invariance ({args.track}) ================", flush=True)
    if args.anchors_json:
        anchor_payload = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
        train_anchors = list(anchor_payload["train_anchors"])[: args.n_train_anchors]
        val_anchors = list(anchor_payload["val_anchors"])[: args.n_val_anchors]
        print(
            f"[Stage 0] Loaded offline anchors from {args.anchors_json} "
            f"(train={len(train_anchors)}, val={len(val_anchors)})",
            flush=True,
        )
    else:
        train_anchors, val_anchors = load_anchor_prompts(
            n_train=args.n_train_anchors,
            n_val=args.n_val_anchors,
            seed=args.seed,
            anchor_style=args.anchor_style,
        )

    tok_a = AutoTokenizer.from_pretrained(
        model_a_id, trust_remote_code=True, local_files_only=args.local_files_only
    )
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(
        model_b_id, trust_remote_code=True, local_files_only=args.local_files_only
    )
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    shared_vocab_pairs = find_shared_single_token_vocab_pairs(tok_a, tok_b, max_pairs=12000)
    print(f"[Stage 0] Shared single-token English vocab pairs: {len(shared_vocab_pairs)}", flush=True)

    # --- 1. Harvest Donor A in BF16 after exact FP32 RMSNorm gain folding ---
    model_a = load_causal_lm(
        model_a_id, dtype=torch.float32, local_files_only=args.local_files_only
    ).to(device).eval()
    norm_type_a = detect_norm_type(model_a)
    if norm_type_a == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)
    lm_head_a = _extract_lm_head_weight(model_a)

    split_layer_a, windows_parsed = _resolve_windows_for_depth(n_layers_a, windows_opt, split_layer_opt)
    all_target_layers_a = sorted({l for _, ls in windows_parsed for l in ls})

    model_a = model_a.to(dtype=torch.bfloat16).eval()
    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(
        model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size
    )
    a_layer_va, a_mlp_va = harvest_dual_residual_states(
        model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size
    )
    med_rms_a = harvest_mlp_output_median_rms(
        model_a, tok_a, val_anchors[:64], all_target_layers_a, batch_size=args.harvest_batch_size
    )
    del model_a
    _free_cuda()

    # --- 2. Load Host B in exact FP32 for strict CanonHostB(alpha=0.0) invariance check ---
    model_b = load_causal_lm(
        model_b_id, dtype=torch.float32, local_files_only=args.local_files_only
    ).to(device).eval()
    norm_type_b = detect_norm_type(model_b)
    d_model_b = get_hidden_size(model_b)
    n_layers_b = get_num_layers(model_b)
    assert d_model_a == d_model_b, f"Hidden size mismatch: {d_model_a} vs {d_model_b}"
    d_model = d_model_a

    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)
    split_layer_b = int(layer_map[split_layer_a])
    for w_str, w_ls in windows_parsed:
        mapped_b = [layer_map[l] for l in w_ls]
        assert len(set(mapped_b)) == len(w_ls), f"Window {w_str} collides on Host B: {mapped_b}"
        assert min(w_ls) >= split_layer_a and min(mapped_b) >= split_layer_b, (
            f"Window {w_str} falls below split_layer ({split_layer_a}/{split_layer_b})"
        )

    # Capture pre-canonicalization exact FP32 logits & FP32 WikiText-2 PPL (8 chunks)
    inv_prompts = val_anchors[:8]
    inv_enc = tok_b(inv_prompts, return_tensors="pt", padding=True, truncation=True, max_length=96)
    inv_enc_dev = {k: v.to(device) for k, v in inv_enc.items()}
    with torch.no_grad():
        logits_before_fp32 = model_b(**inv_enc_dev, use_cache=False).logits.float().cpu()
    wt_chunks_fp32 = load_wikitext2_chunks(
        tok_b, max_chunks=8, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file
    )
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_fp32))

    if norm_type_b == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    lm_head_b_raw = _extract_lm_head_weight(model_b)

    # Harvest Host B anchors using BF16 autocast while keeping master weights in exact FP32
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    target_layers_b = sorted({layer_map[l] for l in all_target_layers_a})
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_layer_tr, b_mlp_tr = harvest_dual_residual_states(
            model_b, tok_b, train_anchors, batch_size=args.harvest_batch_size
        )
        b_layer_va, b_mlp_va = harvest_dual_residual_states(
            model_b, tok_b, val_anchors, batch_size=args.harvest_batch_size
        )
        med_rms_b = harvest_mlp_output_median_rms(
            model_b, tok_b, val_anchors[:64], target_layers_b, batch_size=args.harvest_batch_size
        )

    # Fit R_late and R_last in exact FP64/FP32
    R_late, R_last = _compute_late_stacked_rotation(
        a_layer_tr=a_layer_tr,
        b_layer_tr=b_layer_tr,
        layer_map=layer_map,
        split_layer_a=split_layer_a,
        n_layers_a=n_layers_a,
        scale_mode=args.scale_mode,
    )

    # Shared-vocab lm_head Top-1 / Top-5 retrieval audit
    lm_head_raw_metrics = evaluate_shared_vocab_lm_head_alignment(lm_head_a, lm_head_b_raw, shared_vocab_pairs)
    lm_head_rlate_metrics = evaluate_shared_vocab_lm_head_alignment(
        lm_head_a, lm_head_b_raw @ R_late.float(), shared_vocab_pairs
    )
    lm_head_rlast_metrics = evaluate_shared_vocab_lm_head_alignment(
        lm_head_a, lm_head_b_raw @ R_last.float(), shared_vocab_pairs
    )
    print(
        f"[Stage 0 lm_head] Raw Top1={lm_head_raw_metrics['top1_retrieval']:.4f} | "
        f"R_late Top1={lm_head_rlate_metrics['top1_retrieval']:.4f} (Top5={lm_head_rlate_metrics['top5_retrieval']:.4f}) | "
        f"R_last Top1={lm_head_rlast_metrics['top1_retrieval']:.4f} (Top5={lm_head_rlast_metrics['top5_retrieval']:.4f})",
        flush=True,
    )

    # Apply Gate 3.5 canonicalization in FP32 and assert strict FP32 invariance
    canon_info = fold_late_zone_canonicalization(
        model_b,
        R_late.T,
        split_layer=split_layer_b,
        apply_rmsnorm_fold=False,
    )
    with torch.no_grad():
        logits_after_fp32 = model_b(**inv_enc_dev, use_cache=False).logits.float().cpu()
    ppl_after_fp32 = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wt_chunks_fp32))
    abs_delta_ppl_fp32 = abs(ppl_after_fp32 - ppl_before_fp32)
    inv_metrics = verify_detailed_functional_invariance(
        logits_before=logits_before_fp32,
        logits_after=logits_after_fp32,
        attention_mask=inv_enc["attention_mask"],
        max_mean_tol=5e-3,
        min_top1_agree=0.999,
        strict=True,
    )
    assert abs_delta_ppl_fp32 < 0.01, (
        f"FP32 CanonHostB(alpha=0.0) PPL invariance FAILED: |ΔPPL|={abs_delta_ppl_fp32:.5f} >= 0.01"
    )
    inv_metrics["ppl_before_fp32"] = round(ppl_before_fp32, 6)
    inv_metrics["ppl_after_fp32"] = round(ppl_after_fp32, 6)
    inv_metrics["abs_delta_ppl_fp32"] = round(abs_delta_ppl_fp32, 6)
    print(
        f"[Stage 0 FP32 Invariance PASS] mean_logit_diff={inv_metrics['mean_logit_diff']:.3e} | "
        f"max_logit_diff={inv_metrics['max_logit_diff']:.3e} | top1_agree={inv_metrics['top1_agree']:.6f} | "
        f"|dPPL|={abs_delta_ppl_fp32:.6f}",
        flush=True,
    )

    del model_b
    _free_cuda()

    # Compute per-layer Wiener filters (k=1024), OOF residuals, and CanonPureID scalars
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_residuals: Dict[int, torch.Tensor] = {}
    mu_A_by_layer: Dict[int, torch.Tensor] = {}
    mu_B_canon_by_layer: Dict[int, torch.Tensor] = {}
    s_in_by_layer: Dict[int, float] = {}
    rho_out_by_layer: Dict[int, float] = {}
    layer_diagnostics: Dict[str, Any] = {}

    for la in all_target_layers_a:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode=args.scale_mode)

        V_b, w_r, w_st = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_mlp_tr[lb], a_mlp_va[la], b_mlp_va[lb], pm_in, k_max=args.wiener_k
        )
        oof_E, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_mlp_tr[lb], n_folds=5, scale_mode=args.scale_mode, seed=args.seed + la
        )
        wiener_filters[la] = (V_b.cpu(), w_r.cpu())
        oof_residuals[la] = oof_E.cpu()
        mu_A_by_layer[la] = pm_in.mu_A.float().cpu()
        mu_B_canon_by_layer[la] = (pm_in.mu_B.float().cpu() @ R_late.float()).contiguous()
        s_in_by_layer[la] = float(pm_in.s)
        rho_out_by_layer[la] = float(rho_l)

        # Val centered cosine & err/sig using R_late directly (CanonPureID alignment SNR)
        va_a = a_mlp_va[la].float() - pm_in.mu_A.float()
        va_b_rot = (b_mlp_va[lb].float() @ R_late.float()) - mu_B_canon_by_layer[la]
        u_hat = va_b_rot / max(float(pm_in.s), 1e-8)
        rlate_val_cos = float(torch.nn.functional.cosine_similarity(va_a, u_hat, dim=-1).mean().item())
        rlate_err_sig = float((u_hat - va_a).norm(p="fro").item() / max(va_a.norm(p="fro").item(), 1e-8))

        layer_diagnostics[f"A{la:02d}->B{lb:02d}"] = {
            "layer_a": int(la),
            "layer_b": int(lb),
            "s_in": round(float(pm_in.s), 4),
            "rho_out": round(float(rho_l), 4),
            "rlate_val_centered_cos": round(rlate_val_cos, 4),
            "rlate_val_err_over_sig": round(rlate_err_sig, 4),
            "oof_centered_cos": oof_st["oof_centered_cos"],
            "oof_err_over_sig": oof_st["err_to_signal_ratio"],
            "wiener_top32_r": w_st["mean_r_top32"],
            "wiener_top128_r": w_st["mean_r_top128"],
            "wiener_all_r": w_st["mean_r_all"],
        }
        print(
            f"[Stage 0 A{la:02d}->B{lb:02d}] OOF cos={oof_st['oof_centered_cos']:.4f} "
            f"(err/sig={oof_st['err_to_signal_ratio']:.3f}) | R_late val cos={rlate_val_cos:.4f} | "
            f"Wiener(top32={w_st['mean_r_top32']:.3f}, top128={w_st['mean_r_top128']:.3f}) | "
            f"s_in={pm_in.s:.3f}, rho={rho_l:.3f}",
            flush=True,
        )

    mean_oof_cos = sum(v["oof_centered_cos"] for v in layer_diagnostics.values()) / max(len(layer_diagnostics), 1)
    mean_top32 = sum(v["wiener_top32_r"] for v in layer_diagnostics.values()) / max(len(layer_diagnostics), 1)
    mean_top128 = sum(v["wiener_top128_r"] for v in layer_diagnostics.values()) / max(len(layer_diagnostics), 1)

    stage0_summary = {
        "track": args.track,
        "model_a": model_a_id,
        "model_b": model_b_id,
        "d_model": int(d_model),
        "n_layers_a": int(n_layers_a),
        "n_layers_b": int(n_layers_b),
        "split_layer_a": int(split_layer_a),
        "split_layer_b": int(split_layer_b),
        "windows": [w for w, _ in windows_parsed],
        "n_train_anchors": int(args.n_train_anchors),
        "n_val_anchors": int(args.n_val_anchors),
        "canonicalization_info": canon_info,
        "fp32_invariance": inv_metrics,
        "lm_head_alignment": {
            "raw": lm_head_raw_metrics,
            "r_late": lm_head_rlate_metrics,
            "r_last": lm_head_rlast_metrics,
        },
        "mean_oof_centered_cos": round(mean_oof_cos, 4),
        "mean_wiener_top32_r": round(mean_top32, 4),
        "mean_wiener_top128_r": round(mean_top128, 4),
        "per_layer": layer_diagnostics,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    stage0_ckpt = {
        "model_a": model_a_id,
        "model_b": model_b_id,
        "d_model": int(d_model),
        "n_layers_a": int(n_layers_a),
        "n_layers_b": int(n_layers_b),
        "split_layer_a": int(split_layer_a),
        "split_layer_b": int(split_layer_b),
        "windows": [w for w, _ in windows_parsed],
        "layer_map": layer_map,
        "R_late": R_late,
        "R_last": R_last,
        "wiener_filters": wiener_filters,
        "oof_residuals": oof_residuals,
        "mu_A": mu_A_by_layer,
        "mu_B_canon": mu_B_canon_by_layer,
        "s_in": s_in_by_layer,
        "rho_out": rho_out_by_layer,
        "train_anchors_sample": train_anchors[:320],
        "val_anchors_sample": val_anchors[:160],
        "summary": stage0_summary,
    }
    track_dir.mkdir(parents=True, exist_ok=True)
    torch.save(stage0_ckpt, track_dir / "stage0_canonicalization.pt")
    (track_dir / "stage0_summary.json").write_text(json.dumps(stage0_summary, indent=2), encoding="utf-8")
    print(f"[Stage 0 Complete] Saved {track_dir / 'stage0_canonicalization.pt'} ({stage0_summary['elapsed_sec']}s)", flush=True)
    return stage0_ckpt, stage0_summary


# =============================================================================
# STAGE 1: Donor A Multi-Token LoRA + All-Position Plasmid Training
# =============================================================================

def run_stage1(
    args: argparse.Namespace,
    stage0_ckpt: Dict[str, Any],
    track_dir: Path,
    device: str,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n================ STAGE 1: Donor A Multi-Token LoRA & Plasmid Training ({args.track}) ================", flush=True)
    model_a_id = str(stage0_ckpt["model_a"])
    d_model = int(stage0_ckpt["d_model"])
    windows: List[str] = list(stage0_ckpt["windows"])
    neutral_train_prompts: List[str] = list(stage0_ckpt["train_anchors_sample"])

    tok_a = AutoTokenizer.from_pretrained(
        model_a_id, trust_remote_code=True, local_files_only=args.local_files_only
    )
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token

    zorvix_tr, zorvix_te = build_zorvix_json_dataset(seed=args.seed)

    # Load Donor A in FP32 -> fold RMSNorm gains -> cast to BF16
    model_a = load_causal_lm(
        model_a_id, dtype=torch.float32, local_files_only=args.local_files_only
    ).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    base_a_eval = evaluate_multitoken_autoregressive(
        model_a, tok_a, zorvix_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
    )
    print(
        f"[Stage 1 Base Donor A] EM={base_a_eval['exact_match_acc']:.4f} | "
        f"JSON_valid={base_a_eval['json_syntax_valid_rate']:.4f}",
        flush=True,
    )

    trained_entries: List[Dict[str, Any]] = []

    def _train_skill_window(
        skill_name: str,
        tr_rows: List[Dict[str, Any]],
        te_rows: List[Dict[str, Any]],
        w_str: str,
        noise_modes: List[str],
    ) -> None:
        nonlocal model_a
        w_layers = parse_layer_range(w_str)
        print(f"\n--- [Stage 1] Training {skill_name} Donor LoRA on window {w_str} ({w_layers}) ---", flush=True)
        loss_hist: List[float] = []
        peft_model = train_multitoken_donor_lora(
            base_model=model_a,
            tokenizer=tok_a,
            train_rows=tr_rows,
            target_layers=w_layers,
            r=args.lora_rank,
            epochs=args.donor_epochs,
            lr=args.lora_lr,
            batch_size=16,
            seed=args.seed,
            loss_history_out=loss_hist,
        )
        lora_eval = evaluate_multitoken_autoregressive(
            peft_model, tok_a, te_rows, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
        )
        print(
            f"[Stage 1 Donor LoRA {skill_name}|{w_str}] unseen EM={lora_eval['exact_match_acc']:.4f} | "
            f"JSON_valid={lora_eval['json_syntax_valid_rate']:.4f} | "
            f"primary={lora_eval['primary_field_acc']:.4f} | secondary={lora_eval['secondary_field_acc']:.4f}",
            flush=True,
        )

        # Harvest all-position trajectory dataset + null/code/stripped sets
        anchor_mu = {l: stage0_ckpt["mu_A"][l].unsqueeze(0) for l in w_layers}
        traj_ds = harvest_multitoken_trajectory_dataset(
            peft_model=peft_model,
            tokenizer=tok_a,
            train_rows=tr_rows,
            neutral_prompts=neutral_train_prompts,
            target_layers=w_layers,
            code_null_snippets=UNTRIGGERED_CODE_JSON_SNIPPETS,
            anchor_states_a=anchor_mu,
            semantic_weight=args.semantic_weight,
            batch_size=16,
        )
        # Unload PEFT adapter cleanly back to frozen BF16 Donor A
        model_a = peft_model.unload().eval()
        del peft_model
        _free_cuda()

        w_wiener = {l: stage0_ckpt["wiener_filters"][l] for l in w_layers}
        w_oof = {l: stage0_ckpt["oof_residuals"][l] for l in w_layers}
        donor_id_maps = _build_donor_identity_maps(d_model, w_layers)
        donor_layer_map = {l: l for l in w_layers}

        for noise_mode in noise_modes:
            plasmids, p_stats = train_multitoken_plasmid_bank(
                trajectory_dataset=traj_ds,
                d_model=d_model,
                wiener_filters=w_wiener,
                noise_mode=noise_mode,
                oof_residuals=w_oof if noise_mode == "oof_residual" else None,
                d_latent=args.d_latent,
                k=args.topk,
                steps=args.plasmid_steps,
                null_weight=args.null_weight,
                code_null_weight=args.code_null_weight,
                stripped_weight=args.stripped_weight,
                device=device,
                seed=args.seed,
            )
            with ZeroShotPlasmidGraft(
                host_model=model_a,
                plasmids=plasmids,
                layer_map=donor_layer_map,
                procrustes_maps=donor_id_maps,
                procrustes_maps_out=donor_id_maps,
                alpha=1.0,
                clamp_ratio=None,
            ):
                self_graft_eval = evaluate_multitoken_autoregressive(
                    model_a, tok_a, te_rows, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
                )
            print(
                f"[Stage 1 Self-Graft {skill_name}|{w_str}|{noise_mode}] EM={self_graft_eval['exact_match_acc']:.4f} | "
                f"JSON_valid={self_graft_eval['json_syntax_valid_rate']:.4f}",
                flush=True,
            )
            pt_name = f"plasmids_{skill_name}_{w_str.replace('-', '_')}_{noise_mode}.pt"
            pt_path = save_robust_plasmid_bank(
                plasmids,
                track_dir / pt_name,
                metadata={
                    "skill": skill_name,
                    "window": w_str,
                    "layers_a": w_layers,
                    "noise_mode": noise_mode,
                    "donor_lora_em": lora_eval["exact_match_acc"],
                    "donor_self_graft_em": self_graft_eval["exact_match_acc"],
                },
            )
            trained_entries.append(
                {
                    "skill": skill_name,
                    "window": w_str,
                    "layers_a": w_layers,
                    "noise_mode": noise_mode,
                    "checkpoint_path": str(pt_path),
                    "donor_lora_final_loss": round(loss_hist[-1], 5) if loss_hist else None,
                    "donor_lora_eval": {k: v for k, v in lora_eval.items() if k != "samples"},
                    "donor_self_graft_eval": {k: v for k, v in self_graft_eval.items() if k != "samples"},
                    "plasmid_train_stats": {str(k): v for k, v in p_stats.items()},
                }
            )
            del plasmids
            _free_cuda()

    for w_str in windows:
        _train_skill_window("zorvix_json", zorvix_tr, zorvix_te, w_str, ["oof_residual", "universal"])

    if args.run_secondary_cograft:
        topic_tr, topic_te = build_topic_json_dataset(seed=args.seed)
        _train_skill_window("topic_json", topic_tr, topic_te, windows[0], ["oof_residual"])

    del model_a
    _free_cuda()

    stage1_summary = {
        "track": args.track,
        "model_a": model_a_id,
        "base_donor_a_eval": {k: v for k, v in base_a_eval.items() if k != "samples"},
        "trained_plasmids": trained_entries,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (track_dir / "stage1_summary.json").write_text(json.dumps(stage1_summary, indent=2), encoding="utf-8")
    print(f"[Stage 1 Complete] Trained {len(trained_entries)} plasmid banks ({stage1_summary['elapsed_sec']}s)", flush=True)
    return stage1_summary


# =============================================================================
# STAGE 2: Zero-Shot Frozen CanonPureID Host B Multi-Token Transfer & Controls
# =============================================================================

def _load_canonical_bf16_host_b(
    stage0_ckpt: Dict[str, Any], device: str, local_files_only: bool = False
):
    model_b_id = str(stage0_ckpt["model_b"])
    R_late = stage0_ckpt["R_late"].float()
    split_layer_b = int(stage0_ckpt["split_layer_b"])
    model_b = load_causal_lm(
        model_b_id, dtype=torch.float32, local_files_only=local_files_only
    ).to(device).eval()
    apply_fold = detect_norm_type(model_b) == "rmsnorm"
    fold_late_zone_canonicalization(
        model_b,
        R_late.T,
        split_layer=split_layer_b,
        apply_rmsnorm_fold=apply_fold,
    )
    # OrthogonalBoundaryBlock._apply keeps R_late in exact float32 while casting weights to BF16!
    model_b = model_b.to(dtype=torch.bfloat16).eval()
    return model_b


def run_stage2(
    args: argparse.Namespace,
    stage0_ckpt: Dict[str, Any],
    stage1_summary: Dict[str, Any],
    target_em_gate: float,
    track_dir: Path,
    device: str,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n================ STAGE 2: Zero-Shot CanonPureID Host B Transfer ({args.track}) ================", flush=True)
    model_b_id = str(stage0_ckpt["model_b"])
    layer_map: Dict[int, int] = {int(k): int(v) for k, v in stage0_ckpt["layer_map"].items()}
    neutral_ctrl_prompts: List[str] = list(stage0_ckpt["val_anchors_sample"])

    tok_b = AutoTokenizer.from_pretrained(
        model_b_id, trust_remote_code=True, local_files_only=args.local_files_only
    )
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    _, zorvix_te = build_zorvix_json_dataset(seed=args.seed)
    wt_chunks = load_wikitext2_chunks(
        tok_b,
        max_chunks=args.wikitext_chunks,
        seq_len=args.wikitext_seq_len,
        local_text_path=args.wikitext_file,
    )

    host_b = _load_canonical_bf16_host_b(
        stage0_ckpt, device=device, local_files_only=args.local_files_only
    )

    base_ppl = float(evaluate_wikitext2_ppl(host_b, tok_b, precomputed_chunks=wt_chunks))
    base_zorvix = evaluate_multitoken_autoregressive(
        host_b, tok_b, zorvix_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
    )
    base_retention = evaluate_specialist_retention(host_b, tok_b, batch_size=16)
    print(
        f"[Stage 2 Base CanonHostB] EM={base_zorvix['exact_match_acc']:.4f} | "
        f"PPL={base_ppl:.4f} | Coding/Math Retention={base_retention['overall_acc']:.4f} "
        f"(code={base_retention.get('coding_acc')}, math={base_retention.get('math_acc')})",
        flush=True,
    )

    eval_results: List[Dict[str, Any]] = []
    best_candidate: Optional[Dict[str, Any]] = None

    for entry in stage1_summary["trained_plasmids"]:
        if entry["skill"] != "zorvix_json":
            continue
        w_str = entry["window"]
        w_layers = [int(l) for l in entry["layers_a"]]
        noise_mode = entry["noise_mode"]
        ckpt_path = entry["checkpoint_path"]
        plasmids, _ = load_robust_plasmid_bank(ckpt_path, map_location="cpu")
        pmaps_in, pmaps_out = _build_pure_id_maps(stage0_ckpt, w_layers)

        sweep_rows: List[Dict[str, Any]] = []
        for alpha in args.alphas:
            with ZeroShotPlasmidGraft(
                host_model=host_b,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=pmaps_in,
                procrustes_maps_out=pmaps_out,
                alpha=float(alpha),
                clamp_ratio=None,
            ) as graft:
                ar_res = evaluate_multitoken_autoregressive(
                    host_b, tok_b, zorvix_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
                )
                rel_d = float(graft.mean_rel_delta())
                ppl = float(evaluate_wikitext2_ppl(host_b, tok_b, precomputed_chunks=wt_chunks))
            dppl = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
            row = {
                "alpha": float(alpha),
                "exact_match_acc": ar_res["exact_match_acc"],
                "json_syntax_valid_rate": ar_res["json_syntax_valid_rate"],
                "zone_field_acc": ar_res["zone_field_acc"],
                "tier_field_acc": ar_res["tier_field_acc"],
                "mean_char_prefix_frac": ar_res["mean_char_prefix_frac"],
                "greedy_pos_acc": ar_res["greedy_pos_acc"],
                "ppl": round(ppl, 4),
                "delta_ppl_pct": dppl,
                "mean_rel_delta": round(rel_d, 4),
                "samples": ar_res["samples"],
            }
            print(
                f"[CanonPureID {w_str}|{noise_mode} a={alpha:4.2f}] EM={row['exact_match_acc']:.4f} | "
                f"JSON={row['json_syntax_valid_rate']:.4f} | zone={row['zone_field_acc']:.4f} | "
                f"tier={row['tier_field_acc']:.4f} | PPL={row['ppl']:.3f} ({dppl:+.2f}%) | ||dy||/||y||={rel_d:.4f}",
                flush=True,
            )
            sweep_rows.append(row)

        # Select best alpha preferring clean PPL (< 15% blowup) and highest EM
        viable = [r for r in sweep_rows if r["delta_ppl_pct"] <= 15.0] or sweep_rows
        best_row = max(viable, key=lambda r: (r["exact_match_acc"], r["json_syntax_valid_rate"], -r["delta_ppl_pct"]))
        best_alpha = float(best_row["alpha"])

        # Deep diagnostic suite at winning alpha: teacher-forced curve, controls, specialist retention
        with ZeroShotPlasmidGraft(
            host_model=host_b,
            plasmids=plasmids,
            layer_map=layer_map,
            procrustes_maps=pmaps_in,
            procrustes_maps_out=pmaps_out,
            alpha=best_alpha,
            clamp_ratio=None,
        ):
            tf_curve = evaluate_multitoken_teacher_forced_curve(
                host_b, tok_b, zorvix_te, batch_size=args.eval_batch_size
            )
            controls = evaluate_multitoken_nontrigger_controls(
                host_b,
                tok_b,
                zorvix_te,
                neutral_prompts=neutral_ctrl_prompts,
                code_snippets=UNTRIGGERED_CODE_JSON_SNIPPETS,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.eval_batch_size,
            )
            retention = evaluate_specialist_retention(host_b, tok_b, batch_size=16)

        exposure_bias_gap = round(float(tf_curve["tf_full_seq_acc"]) - float(best_row["exact_match_acc"]), 4)
        print(
            f"[Diagnostics {w_str}|{noise_mode} @ a={best_alpha:.2f}] TF_seq={tf_curve['tf_full_seq_acc']:.4f} "
            f"vs Greedy_EM={best_row['exact_match_acc']:.4f} (gap={exposure_bias_gap:+.4f}) | "
            f"SQuAD_spur={controls['neutral_squad_spurious_json_rate']:.4f} | "
            f"Strip_json={controls['stripped_trigger_json_emission_rate']} | "
            f"Code_spur={controls['code_spurious_target_schema_rate']:.4f} | "
            f"Retention={retention['overall_acc']:.4f} (delta={retention['overall_acc'] - base_retention['overall_acc']:+.4f})",
            flush=True,
        )

        rec_out = {
            "window": w_str,
            "layers_a": w_layers,
            "noise_mode": noise_mode,
            "checkpoint_path": ckpt_path,
            "alpha_sweep": sweep_rows,
            "best_alpha": best_alpha,
            "best_row": best_row,
            "teacher_forced_curve": tf_curve,
            "exposure_bias_full_seq_gap": exposure_bias_gap,
            "nontrigger_controls": controls,
            "specialist_retention": {
                **retention,
                "delta_overall_acc": round(retention["overall_acc"] - base_retention["overall_acc"], 4),
            },
        }
        eval_results.append(rec_out)
        if best_candidate is None or (
            rec_out["best_row"]["exact_match_acc"],
            -rec_out["best_row"]["delta_ppl_pct"],
        ) > (
            best_candidate["best_row"]["exact_match_acc"],
            -best_candidate["best_row"]["delta_ppl_pct"],
        ):
            best_candidate = rec_out

    # Optional secondary blind multi-token co-grafting (`zorvix_json` + `topic_json`)
    cograft_summary: Optional[Dict[str, Any]] = None
    topic_entries = [e for e in stage1_summary["trained_plasmids"] if e["skill"] == "topic_json"]
    if args.run_secondary_cograft and topic_entries and best_candidate is not None:
        _, topic_te = build_topic_json_dataset(seed=args.seed)
        t_entry = topic_entries[0]
        w_cg = t_entry["window"]
        w_cg_layers = [int(l) for l in t_entry["layers_a"]]
        z_match = next(
            (e for e in stage1_summary["trained_plasmids"] if e["skill"] == "zorvix_json" and e["window"] == w_cg and e["noise_mode"] == "oof_residual"),
            None,
        )
        if z_match is not None:
            pl_z, _ = load_robust_plasmid_bank(z_match["checkpoint_path"], map_location="cpu")
            pl_t, _ = load_robust_plasmid_bank(t_entry["checkpoint_path"], map_location="cpu")
            pm_in_cg, pm_out_cg = _build_pure_id_maps(stage0_ckpt, w_cg_layers)
            with ZeroShotPlasmidGraft(host_b, pl_t, layer_map, pm_in_cg, pm_out_cg, alpha=1.0, clamp_ratio=None):
                topic_single = evaluate_multitoken_autoregressive(
                    host_b, tok_b, topic_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
                )
            with MultiPlasmidZeroShotGraft(
                host_model=host_b,
                plasmid_banks=[pl_z, pl_t],
                alphas=[1.0, 1.0],
                layer_map=layer_map,
                procrustes_maps=pm_in_cg,
                procrustes_maps_out=pm_out_cg,
                clamp_ratio=None,
            ):
                cg_z = evaluate_multitoken_autoregressive(
                    host_b, tok_b, zorvix_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
                )
                cg_t = evaluate_multitoken_autoregressive(
                    host_b, tok_b, topic_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
                )
                cg_ppl = float(evaluate_wikitext2_ppl(host_b, tok_b, precomputed_chunks=wt_chunks))
            cograft_summary = {
                "window": w_cg,
                "topic_single_em": topic_single["exact_match_acc"],
                "cograft_zorvix_em": cg_z["exact_match_acc"],
                "cograft_topic_em": cg_t["exact_match_acc"],
                "cograft_ppl": round(cg_ppl, 4),
                "cograft_delta_ppl_pct": round(((cg_ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2),
            }
            print(f"[Stage 2 Blind Multi-Token Co-Graft] {cograft_summary}", flush=True)

    del host_b
    _free_cuda()

    best_em = float(best_candidate["best_row"]["exact_match_acc"]) if best_candidate else 0.0
    best_dppl = float(best_candidate["best_row"]["delta_ppl_pct"]) if best_candidate else 999.0
    best_spur = float(best_candidate["nontrigger_controls"]["neutral_squad_spurious_json_rate"]) if best_candidate else 1.0
    gate_pass = bool(best_em >= target_em_gate and best_dppl < 5.0 and best_spur <= 0.0)

    stage2_summary = {
        "track": args.track,
        "model_b": model_b_id,
        "target_em_gate": target_em_gate,
        "base_canon_host_b": {
            "exact_match_acc": base_zorvix["exact_match_acc"],
            "json_syntax_valid_rate": base_zorvix["json_syntax_valid_rate"],
            "ppl": round(base_ppl, 4),
            "specialist_retention": base_retention,
        },
        "evaluations": eval_results,
        "best_candidate": {
            "window": best_candidate["window"],
            "layers_a": best_candidate["layers_a"],
            "noise_mode": best_candidate["noise_mode"],
            "checkpoint_path": best_candidate["checkpoint_path"],
            "best_alpha": best_candidate["best_alpha"],
            "exact_match_acc": best_em,
            "delta_ppl_pct": best_dppl,
            "neutral_squad_spurious_json_rate": best_spur,
            "passed_blueprint_gate": gate_pass,
        }
        if best_candidate
        else None,
        "secondary_cograft": cograft_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (track_dir / "stage2_summary.json").write_text(json.dumps(stage2_summary, indent=2), encoding="utf-8")
    print(f"[Stage 2 Complete] Best EM={best_em:.4f} (gate={target_em_gate:.2f}, pass={gate_pass}) ({stage2_summary['elapsed_sec']}s)", flush=True)
    return stage2_summary


# =============================================================================
# STAGE 3 (Bonus): Native BF16 Theta-3B Roundtrip of Winning 7B Multi-Token Plasmid
# =============================================================================

def run_stage3_theta(
    args: argparse.Namespace,
    stage0_ckpt: Dict[str, Any],
    stage2_summary: Dict[str, Any],
    track_dir: Path,
    device: str,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n================ STAGE 3: Theta-3B BF16 Roundtrip of Winning 7B Multi-Token Plasmid ================", flush=True)
    best = stage2_summary.get("best_candidate")
    if not best:
        raise RuntimeError("Stage 3 requires a completed Stage 2 best_candidate.")

    ckpt_path = best["checkpoint_path"]
    w_layers = [int(l) for l in best["layers_a"]]
    best_alpha = float(best["best_alpha"])
    orig_plasmids, _ = load_robust_plasmid_bank(ckpt_path, map_location="cpu")

    # Package ONLY learned W_enc/W_dec weights at native scale (analytical Wiener buffers stay untouched!)
    learned_mod = LearnedPlasmidWeightsModule(orig_plasmids, scale_factors=None)
    role_hints = learned_mod.role_hints()
    ref_sd = {k: v.detach().float().cpu() for k, v in learned_mod.state_dict().items()}

    theta_pipe = load_theta_pipeline(
        model_id=args.theta_model_id,
        device=device,
        fallback_model_id="weightspacelabs/theta-1B",
        dtype=torch.bfloat16,
    )
    loaded_theta_id = getattr(theta_pipe, "_loaded_model_id", args.theta_model_id)

    enc_raw = encode_module(theta_pipe, learned_mod, batch_size=2, role_hints=role_hints)
    dec_raw_sd = decode_module(theta_pipe, enc_raw, batch_size=2, role_hints=role_hints)
    raw_weight_metrics = compute_state_dict_metrics(ref_sd, dec_raw_sd)

    _, dec_ref_sd, refine_log = refine_theta_latent_steps(
        pipeline=theta_pipe,
        encoded_init=enc_raw,
        target_module=learned_mod,
        steps=args.theta_refine_steps,
        step_size=0.75,
        batch_size=2,
        role_hints=role_hints,
    )
    ref_weight_metrics = compute_state_dict_metrics(ref_sd, dec_ref_sd)
    print(
        f"[Stage 3 {loaded_theta_id}] Raw relL2={raw_weight_metrics['relative_l2_error']:.4f} "
        f"(cos={raw_weight_metrics['weight_cosine_sim']:.4f}) -> "
        f"Refined ({args.theta_refine_steps} steps) relL2={ref_weight_metrics['relative_l2_error']:.4f} "
        f"(cos={ref_weight_metrics['weight_cosine_sim']:.4f})",
        flush=True,
    )

    del theta_pipe, enc_raw
    _free_cuda()

    raw_plasmids = reconstruct_wiener_plasmid_bank(orig_plasmids, dec_raw_sd, scale_factors=None)
    ref_plasmids = reconstruct_wiener_plasmid_bank(orig_plasmids, dec_ref_sd, scale_factors=None)

    # Evaluate zero-shot multi-token greedy EM on frozen CanonPureID 7B Host B
    model_b_id = str(stage0_ckpt["model_b"])
    layer_map: Dict[int, int] = {int(k): int(v) for k, v in stage0_ckpt["layer_map"].items()}
    neutral_ctrl_prompts: List[str] = list(stage0_ckpt["val_anchors_sample"])
    tok_b = AutoTokenizer.from_pretrained(
        model_b_id, trust_remote_code=True, local_files_only=args.local_files_only
    )
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    _, zorvix_te = build_zorvix_json_dataset(seed=args.seed)
    wt_chunks = load_wikitext2_chunks(
        tok_b,
        max_chunks=args.wikitext_chunks,
        seq_len=args.wikitext_seq_len,
        local_text_path=args.wikitext_file,
    )
    host_b = _load_canonical_bf16_host_b(
        stage0_ckpt, device=device, local_files_only=args.local_files_only
    )
    base_ppl = float(stage2_summary["base_canon_host_b"]["ppl"])
    pmaps_in, pmaps_out = _build_pure_id_maps(stage0_ckpt, w_layers)

    def _eval_bank(bank: Dict[int, torch.nn.Module], label: str) -> Dict[str, Any]:
        with ZeroShotPlasmidGraft(
            host_model=host_b,
            plasmids=bank,
            layer_map=layer_map,
            procrustes_maps=pmaps_in,
            procrustes_maps_out=pmaps_out,
            alpha=best_alpha,
            clamp_ratio=None,
        ):
            ar = evaluate_multitoken_autoregressive(
                host_b, tok_b, zorvix_te, max_new_tokens=args.max_new_tokens, batch_size=args.eval_batch_size
            )
            ppl = float(evaluate_wikitext2_ppl(host_b, tok_b, precomputed_chunks=wt_chunks))
            ctrl = evaluate_multitoken_nontrigger_controls(
                host_b,
                tok_b,
                zorvix_te,
                neutral_prompts=neutral_ctrl_prompts,
                code_snippets=UNTRIGGERED_CODE_JSON_SNIPPETS,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.eval_batch_size,
            )
            ret = evaluate_specialist_retention(host_b, tok_b, batch_size=16)
        dppl = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
        print(
            f"[Stage 3 {label} @ a={best_alpha:.2f}] EM={ar['exact_match_acc']:.4f} | "
            f"JSON={ar['json_syntax_valid_rate']:.4f} | PPL={ppl:.3f} ({dppl:+.2f}%) | "
            f"SQuAD_spur={ctrl['neutral_squad_spurious_json_rate']:.4f} | Retention={ret['overall_acc']:.4f}",
            flush=True,
        )
        return {
            "alpha": best_alpha,
            "exact_match_acc": ar["exact_match_acc"],
            "json_syntax_valid_rate": ar["json_syntax_valid_rate"],
            "zone_field_acc": ar["zone_field_acc"],
            "tier_field_acc": ar["tier_field_acc"],
            "ppl": round(ppl, 4),
            "delta_ppl_pct": dppl,
            "nontrigger_controls": ctrl,
            "specialist_retention": ret,
            "samples": ar["samples"],
        }

    raw_eval = _eval_bank(raw_plasmids, "ThetaRaw")
    ref_eval = _eval_bank(ref_plasmids, "ThetaRefined")

    del host_b
    _free_cuda()

    stage3_summary = {
        "track": args.track,
        "theta_model_id": loaded_theta_id,
        "source_checkpoint": ckpt_path,
        "alpha": best_alpha,
        "unencoded_em": best["exact_match_acc"],
        "raw_weight_metrics": raw_weight_metrics,
        "refined_weight_metrics": ref_weight_metrics,
        "refinement_log": refine_log,
        "theta_raw_host_b": raw_eval,
        "theta_refined_host_b": ref_eval,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (track_dir / "stage3_summary.json").write_text(json.dumps(stage3_summary, indent=2), encoding="utf-8")
    print(f"[Stage 3 Complete] Raw EM={raw_eval['exact_match_acc']:.4f} -> Refined EM={ref_eval['exact_match_acc']:.4f}", flush=True)
    return stage3_summary


def main() -> None:
    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    run_id = generate_run_id()

    model_a_id, model_b_id, split_layer_opt, windows_opt, target_em_gate = _resolve_track_config(args)
    stages = [0] if args.stage0_only else sorted(set(args.stages + ([3] if args.run_theta_stage3 else [])))

    track_dir = Path(args.artifacts_dir) / args.track
    track_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[7B MultiToken Pipeline] run_id={run_id} | track={args.track} | stages={stages} | "
        f"A={model_a_id} -> B={model_b_id} | device={device}",
        flush=True,
    )

    stage0_ckpt: Optional[Dict[str, Any]] = None
    stage0_summary: Optional[Dict[str, Any]] = None
    stage1_summary: Optional[Dict[str, Any]] = None
    stage2_summary: Optional[Dict[str, Any]] = None
    stage3_summary: Optional[Dict[str, Any]] = None

    ckpt_path = track_dir / "stage0_canonicalization.pt"
    if 0 in stages:
        stage0_ckpt, stage0_summary = run_stage0(
            args, model_a_id, model_b_id, split_layer_opt, windows_opt, track_dir, device
        )
    elif ckpt_path.exists():
        stage0_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        stage0_summary = stage0_ckpt.get("summary")
        print(f"[Resume] Loaded Stage 0 checkpoint from {ckpt_path}", flush=True)
    else:
        raise FileNotFoundError(f"Stage 0 checkpoint not found at {ckpt_path}; include stage 0 first.")

    s1_path = track_dir / "stage1_summary.json"
    if 1 in stages:
        assert stage0_ckpt is not None
        stage1_summary = run_stage1(args, stage0_ckpt, track_dir, device)
    elif s1_path.exists():
        stage1_summary = json.loads(s1_path.read_text(encoding="utf-8"))

    s2_path = track_dir / "stage2_summary.json"
    if 2 in stages:
        assert stage0_ckpt is not None and stage1_summary is not None
        stage2_summary = run_stage2(args, stage0_ckpt, stage1_summary, target_em_gate, track_dir, device)
    elif s2_path.exists():
        stage2_summary = json.loads(s2_path.read_text(encoding="utf-8"))

    if 3 in stages:
        assert stage0_ckpt is not None and stage2_summary is not None
        stage3_summary = run_stage3_theta(args, stage0_ckpt, stage2_summary, track_dir, device)

    final_payload = {
        "run_id": run_id,
        "track": args.track,
        "stages_executed": stages,
        "config": vars(args),
        "stage0": stage0_summary,
        "stage1": stage1_summary,
        "stage2": stage2_summary,
        "stage3": stage3_summary,
    }
    out_json = save_json_artifact(
        final_payload,
        Path(args.results_dir) / f"multitoken_7b_{args.track}_{run_id}.json",
    )
    print(f"\n[DONE] Consolidated artifact saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
