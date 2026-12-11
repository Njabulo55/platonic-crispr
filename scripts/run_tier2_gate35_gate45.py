from __future__ import annotations

import argparse
import copy
from pathlib import Path
import re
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
    fit_affine_procrustes,
    run_gate3_diagnostics,
)
from src.gate4_plasmid import (
    ZeroShotPlasmidGraft,
    compute_oof_procrustes_residuals,
    evaluate_direct_delta_oracle,
    evaluate_nontrigger_specificity,
    fit_wiener_platonic_filter,
    harvest_mlp_output_median_rms,
    harvest_per_prompt_mlp_deltas,
    harvest_robust_plasmid_dataset,
    measure_task_input_alignment,
    run_donor_synthetic_noise_stress_test,
    save_robust_plasmid_bank,
    train_robust_plasmid_bank,
)
from src.synthetic_skill import (
    build_procedural_dataset,
    build_secondary_procedural_dataset,
)
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Push 2: Tier 2 Cross-Family (SmolLM2-1.7B -> TinyLlama-1.1B) Gate 3.5 + Gate 4.5"
    )
    p.add_argument("--tier", type=str, default="tier2_gate35_gate45")
    p.add_argument("--model_a", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--model_b", type=str, default="TinyLlama/TinyLlama_v1.1")
    p.add_argument("--split_layer", type=int, default=12)
    p.add_argument("--windows", nargs="+", default=["18-21", "21-23"])
    p.add_argument("--n_train_anchors", type=int, default=2500)
    p.add_argument("--n_val_anchors", type=int, default=300)
    p.add_argument(
        "--anchor_style",
        type=str,
        choices=["complete_sentence", "content_prefix"],
        default="content_prefix",
    )
    p.add_argument(
        "--scale_mode",
        type=str,
        choices=["spread", "median_rms", "ls"],
        default="median_rms",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--donor_epochs", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--plasmid_steps", type=int, default=1200)
    p.add_argument("--wiener_k", type=int, default=512)
    p.add_argument("--alphas", nargs="+", type=float, default=[0.75, 1.0, 1.25, 1.5, 2.0])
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


def find_shared_single_token_vocab_pairs(
    tok_a,
    tok_b,
    max_pairs: int = 12000,
) -> List[Tuple[str, int, int]]:
    """
    Finds exact string-matched single-token English words (`" " + word`) shared across
    heterogeneous tokenizers (e.g., SmolLM2 BPE <-> TinyLlama SentencePiece).
    Returns sorted list of (word, id_a, id_b) tuples with verified 1-token roundtrip
    in both tokenizers.
    """
    word_re = re.compile(r"^[A-Za-z]{2,20}$")
    vocab_a = tok_a.get_vocab()
    candidates: set[str] = set()
    for _tok_str, tid in vocab_a.items():
        if tid < 0 or tid >= getattr(tok_a, "vocab_size", len(vocab_a)):
            continue
        decoded = tok_a.decode([tid], skip_special_tokens=True)
        if not decoded.startswith(" "):
            continue
        w = decoded[1:]
        if word_re.fullmatch(w):
            candidates.add(w)

    pairs: List[Tuple[str, int, int]] = []
    seen_a: set[int] = set()
    seen_b: set[int] = set()
    for w in sorted(candidates):
        probe = " " + w
        ids_a = tok_a.encode(probe, add_special_tokens=False)
        if len(ids_a) != 1:
            continue
        ids_b = tok_b.encode(probe, add_special_tokens=False)
        if len(ids_b) != 1:
            continue
        id_a, id_b = int(ids_a[0]), int(ids_b[0])
        if id_a in seen_a or id_b in seen_b:
            continue
        dec_a = tok_a.decode([id_a], skip_special_tokens=True).strip()
        dec_b = tok_b.decode([id_b], skip_special_tokens=True).strip()
        if dec_a == w and dec_b == w:
            pairs.append((w, id_a, id_b))
            seen_a.add(id_a)
            seen_b.add(id_b)
            if len(pairs) >= max_pairs:
                break
    return pairs


def evaluate_shared_vocab_lm_head_alignment(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    shared_pairs: List[Tuple[str, int, int]],
    retrieval_sample: int = 4096,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Measures direct cross-family `lm_head` row cosine similarity and Top-1 / Top-5 token
    retrieval strictly over exact shared single-token vocabulary words.
    """
    n_total = len(shared_pairs)
    if n_total < 8:
        return {
            "n_shared_tokens": n_total,
            "n_retrieval_sample": 0,
            "mean_row_cos_all": 0.0,
            "top1_retrieval": 0.0,
            "top5_retrieval": 0.0,
        }

    ids_a = torch.tensor([p[1] for p in shared_pairs], dtype=torch.long)
    ids_b = torch.tensor([p[2] for p in shared_pairs], dtype=torch.long)
    wa_u = torch.nn.functional.normalize(w_a[ids_a].float(), dim=-1)
    wb_u = torch.nn.functional.normalize(w_b[ids_b].float(), dim=-1)
    mean_cos_all = float((wa_u * wb_u).sum(dim=-1).mean().item())

    k_ret = min(n_total, int(retrieval_sample))
    if k_ret < n_total:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        sub = torch.randperm(n_total, generator=gen)[:k_ret]
        wa_s = wa_u[sub]
        wb_s = wb_u[sub]
    else:
        wa_s = wa_u
        wb_s = wb_u

    sim = wa_s @ wb_s.T
    target = torch.arange(k_ret)
    top1 = float((sim.argmax(dim=-1) == target).float().mean().item())
    top5_idx = sim.topk(k=min(5, k_ret), dim=-1).indices
    top5 = float((top5_idx == target.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return {
        "n_shared_tokens": int(n_total),
        "n_retrieval_sample": int(k_ret),
        "mean_row_cos_all": round(mean_cos_all, 4),
        "top1_retrieval": round(top1, 4),
        "top5_retrieval": round(top5, 4),
    }


def _eval_plasmid_host_sweep(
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
    base_acc: float,
    oracle_peak_acc: float,
    tag: str,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    oracle_gain = max(oracle_peak_acc - base_acc, 1e-6)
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
            ppl = float(evaluate_wikitext2_ppl(host_model, tok_b, precomputed_chunks=wikitext_chunks))
            dppl = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
            nt = evaluate_nontrigger_specificity(
                model=host_model, tokenizer=tok_b, eval_rows=test_rows, neutral_prompts=neutral_prompts
            )
        rec_pct = round(((acc - base_acc) / oracle_gain) * 100.0, 1) if oracle_peak_acc > base_acc + 0.02 else None
        row = {
            "alpha": float(alpha),
            "accuracy": round(acc, 4),
            "oracle_recovery_pct": rec_pct,
            "mean_rel_delta": round(rel_d, 4),
            "ppl": round(ppl, 4),
            "delta_ppl_pct": dppl,
            "stripped_acc": nt["stripped_trigger_4way_acc"],
            "stripped_prob_mass": nt["stripped_trigger_label_prob_mass"],
            "squad_spurious": nt["neutral_squad_spurious_label_top1_rate"],
            "nontrigger": nt,
        }
        rows.append(row)
        print(
            f"[{tag}] alpha={alpha:4.2f} | acc={row['accuracy']:.4f} (rec={rec_pct}%) | "
            f"stripped={row['stripped_acc']:.4f} (mass={row['stripped_prob_mass']:.4f}) | "
            f"dPPL={dppl:+.2f}% | spur={row['squad_spurious']:.4f}",
            flush=True,
        )
    safe = [r for r in rows if r["delta_ppl_pct"] < 10.0 and r["squad_spurious"] <= 0.05]
    best = max(safe, key=lambda r: r["accuracy"]) if safe else max(rows, key=lambda r: r["accuracy"])
    return {"alpha_sweep": rows, "best_row": best}


def main() -> None:
    t0 = time.time()
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    windows_parsed: List[Tuple[str, List[int]]] = [(w, parse_layer_range(w)) for w in args.windows]
    all_target_layers = sorted({l for _, ls in windows_parsed for l in ls})

    print(
        f"[Tier2 Gate3.5+4.5] run_id={run_id} | A={args.model_a} -> B={args.model_b} | "
        f"windows={args.windows} | split_layer_a={args.split_layer} | scale_mode={args.scale_mode} | dtype={dtype}",
        flush=True,
    )

    train_anchors, val_anchors = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
        anchor_style=args.anchor_style,
    )
    neutral_ctrl_prompts = val_anchors[:128]
    neutral_train_prompts = train_anchors[:160]

    zorvix_tr, zorvix_te = build_procedural_dataset(seed=args.seed)
    kaldor_tr, _ = build_secondary_procedural_dataset(seed=args.seed)

    tok_a = AutoTokenizer.from_pretrained(args.model_a, trust_remote_code=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    shared_vocab_pairs = find_shared_single_token_vocab_pairs(tok_a, tok_b, max_pairs=12000)
    print(
        f"[SharedVocab] Found {len(shared_vocab_pairs)} exact single-token English words "
        f"shared across {args.model_a} (BPE) <-> {args.model_b} (SentencePiece).",
        flush=True,
    )

    # =========================================================================
    # STAGE 1 — Cross-Family Gate 3.5 Canonicalization & Shared-Vocab lm_head Audit
    # =========================================================================
    print("\n=== STAGE 1: Tier 2 Cross-Family Gate 3.5 & Alignment Diagnostics ===", flush=True)
    model_a = load_causal_lm(args.model_a, dtype=dtype).to(device).eval()
    norm_type_a = detect_norm_type(model_a)
    if norm_type_a == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)

    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, neutral_ctrl_prompts[:64], all_target_layers)

    model_b = load_causal_lm(args.model_b, dtype=dtype).to(device).eval()
    norm_type_b = detect_norm_type(model_b)
    if norm_type_b == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    d_model_b = get_hidden_size(model_b)
    n_layers_b = get_num_layers(model_b)
    assert d_model_a == d_model_b, f"Hidden dim mismatch: {d_model_a} vs {d_model_b}"
    d_model = d_model_a

    b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.batch_size)
    b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.batch_size)

    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)
    split_layer_a = int(args.split_layer)
    split_layer_b = int(layer_map[split_layer_a])
    # Verify every requested window is strictly 1-to-1 and inside the canonicalized late zone
    for w_str, w_ls in windows_parsed:
        mapped_b = [layer_map[l] for l in w_ls]
        assert len(set(mapped_b)) == len(w_ls), f"Window {w_str} collides on Host B: {dict(zip(w_ls, mapped_b))}"
        assert min(w_ls) >= split_layer_a and min(mapped_b) >= split_layer_b, (
            f"Window {w_str} falls below split_layer ({split_layer_a}/{split_layer_b})"
        )
        print(f"[LayerMap] Window A {w_str} -> Host B {mapped_b} (strict 1-to-1)", flush=True)

    target_layers_b = sorted({layer_map[l] for l in all_target_layers})
    med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, neutral_ctrl_prompts[:64], target_layers_b)

    wikitext_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_ppl = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wikitext_chunks))
    base_b_acc = float(evaluate_routing_accuracy(model_b, tok_b, zorvix_te))
    base_a_acc = float(evaluate_routing_accuracy(model_a, tok_a, zorvix_te))
    print(
        f"[Baselines] Donor A ({args.model_a}) acc={base_a_acc:.4f} | "
        f"Host B ({args.model_b}) acc={base_b_acc:.4f}, PPL={base_b_ppl:.4f}",
        flush=True,
    )

    g3_out = run_gate3_diagnostics(
        a_layer_tr,
        b_layer_tr,
        a_layer_va,
        b_layer_va,
        layer_map,
        norm_type=norm_type_a,
        pca_k=256,
        scale_mode=args.scale_mode,
    )
    R_late = g3_out["late_stacked_map"].R

    pmaps_in: Dict[int, ProcrustesMap] = {}
    pmaps_out_local: Dict[int, ProcrustesMap] = {}
    pmaps_out_late: Dict[int, ProcrustesMap] = {}
    pmaps_in_pure_id: Dict[int, ProcrustesMap] = {}
    pmaps_out_identity: Dict[int, ProcrustesMap] = {}
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    wiener_stats: Dict[str, Dict[str, float]] = {}
    oof_residuals: Dict[int, torch.Tensor] = {}
    oof_stats: Dict[str, Dict[str, float]] = {}
    rho_by_layer: Dict[str, float] = {}
    scale_in_by_layer: Dict[str, float] = {}

    for la in all_target_layers:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        rho_by_layer[f"A{la}->B{lb}"] = round(rho_l, 4)

        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode=args.scale_mode)
        pmaps_in[la] = pm_in
        scale_in_by_layer[f"A{la}->B{lb}"] = round(float(pm_in.s), 4)

        pmaps_out_local[la] = ProcrustesMap(
            R=g3_out["per_layer_affine"][la].R, s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )
        pmaps_out_late[la] = ProcrustesMap(
            R=R_late, s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )
        # In Gate 3.5 Canonicalized Host B (rotated by R_late.T), mean mu_B becomes mu_B @ R_late
        mu_B_canon = (pm_in.mu_B.float() @ R_late.float()).contiguous()
        pmaps_in_pure_id[la] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32), s=pm_in.s, mu_A=pm_in.mu_A, mu_B=mu_B_canon
        )
        pmaps_out_identity[la] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32), s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )

        V_b, w_r, w_st = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_mlp_tr[lb], a_mlp_va[la], b_mlp_va[lb], pm_in, k_max=args.wiener_k
        )
        wiener_filters[la] = (V_b, w_r)
        wiener_stats[f"A{la}->B{lb}"] = w_st

        oof_E, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_mlp_tr[lb], n_folds=5, scale_mode=args.scale_mode, seed=args.seed + la
        )
        oof_residuals[la] = oof_E
        oof_stats[f"A{la}->B{lb}"] = oof_st
        print(
            f"[T2 A{la:02d}->B{lb:02d}] s_in={pm_in.s:.4f} | rho={rho_l:.4f} | "
            f"Wiener(top32={w_st['mean_r_top32']:.3f}, top128={w_st['mean_r_top128']:.3f}, all={w_st['mean_r_all']:.3f}) | "
            f"OOF cos={oof_st['oof_centered_cos']:.4f}",
            flush=True,
        )

    # Gate 3.5 FP32 functional invariance on SmolLM2-1.7B (tied embeddings!) + Shared-Vocab lm_head retrieval
    model_a.to("cpu")
    model_b.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()

    model_a_fp32 = load_causal_lm(args.model_a, dtype=torch.float32).to(device).eval()
    check_enc = tok_a(val_anchors[:8], return_tensors="pt", padding=True, truncation=True, max_length=64)
    check_enc = {k: v.to(device) for k, v in check_enc.items()}
    check_mask = check_enc["attention_mask"].bool().cpu()
    embed_before_cpu = model_a_fp32.model.embed_tokens.weight.detach().cpu().clone()
    w_head_b_cpu = _extract_lm_head_weight(model_b)
    # Note: model_b already had RMSNorm folded; fold model_a_fp32 inside canonicalization & compare before/after
    lm_head_before = evaluate_shared_vocab_lm_head_alignment(
        _extract_lm_head_weight(model_a_fp32), w_head_b_cpu, shared_vocab_pairs, retrieval_sample=4096, seed=args.seed
    )
    with torch.no_grad():
        logits_before = model_a_fp32(**check_enc, use_cache=False).logits.float().cpu()
    canon_meta = fold_late_zone_canonicalization(
        model_a_fp32, R_late=R_late, split_layer=split_layer_a, apply_rmsnorm_fold=(norm_type_a == "rmsnorm")
    )
    with torch.no_grad():
        logits_after = model_a_fp32(**check_enc, use_cache=False).logits.float().cpu()
    embed_untouched = bool(
        torch.allclose(model_a_fp32.model.embed_tokens.weight.detach().cpu(), embed_before_cpu, atol=0.0)
    )
    diff_abs = (logits_before[check_mask] - logits_after[check_mask]).abs()
    fp32_max_diff = float(diff_abs.max().item())
    fp32_mean_diff = float(diff_abs.mean().item())
    fp32_top1_agree = float(
        (logits_before[check_mask].argmax(dim=-1) == logits_after[check_mask].argmax(dim=-1)).float().mean().item()
    )
    assert fp32_max_diff < 5e-3, f"Gate 3.5 FP32 invariance FAILED on {args.model_a}: {fp32_max_diff:.3e}"
    assert fp32_top1_agree >= 0.999, f"Gate 3.5 FP32 top1 agreement FAILED: {fp32_top1_agree:.4f}"
    assert embed_untouched, "embed_tokens mutated during tied-weight Gate 3.5 late-zone canonicalization!"
    lm_head_after = evaluate_shared_vocab_lm_head_alignment(
        _extract_lm_head_weight(model_a_fp32), w_head_b_cpu, shared_vocab_pairs, retrieval_sample=4096, seed=args.seed
    )
    # Also check lm_head rotated by exact final-layer R_last (R_23->21) for diagnostic comparison
    R_last = g3_out["per_layer_affine"][n_layers_a - 1].R.float()
    w_head_a_folded_cpu = _extract_lm_head_weight(model_a)
    lm_head_after_rlast = evaluate_shared_vocab_lm_head_alignment(
        w_head_a_folded_cpu @ R_last.T, w_head_b_cpu, shared_vocab_pairs, retrieval_sample=4096, seed=args.seed
    )
    print(
        f"[Gate 3.5 Tier 2 PASS] FP32 max_diff={fp32_max_diff:.3e} | mean_diff={fp32_mean_diff:.3e} | "
        f"top1_agree={fp32_top1_agree:.4f} | embed_untouched={embed_untouched}\n"
        f"[SharedVocab lm_head (N={lm_head_after['n_shared_tokens']})] "
        f"BEFORE: cos={lm_head_before['mean_row_cos_all']:.4f}, top1={lm_head_before['top1_retrieval']:.4f}, top5={lm_head_before['top5_retrieval']:.4f} | "
        f"AFTER R_late: cos={lm_head_after['mean_row_cos_all']:.4f}, top1={lm_head_after['top1_retrieval']:.4f}, top5={lm_head_after['top5_retrieval']:.4f} | "
        f"AFTER R_last: cos={lm_head_after_rlast['mean_row_cos_all']:.4f}, top1={lm_head_after_rlast['top1_retrieval']:.4f}, top5={lm_head_after_rlast['top5_retrieval']:.4f}",
        flush=True,
    )
    del model_a_fp32, logits_before, logits_after, embed_before_cpu
    if device == "cuda":
        torch.cuda.empty_cache()

    model_a.to(device).eval()
    model_b.to(device).eval()

    # Cross-family [ZORVIX] vs SQuAD input alignment audit
    input_audit = measure_task_input_alignment(
        model_a=model_a,
        tok_a=tok_a,
        model_b=model_b,
        tok_b=tok_b,
        task_prompts=[r["prompt"] for r in zorvix_te],
        neutral_prompts=neutral_ctrl_prompts,
        target_layers=all_target_layers,
        layer_map=layer_map,
        procrustes_maps_in=pmaps_in,
    )

    # Build Gate 3.5 Canonicalized Host B (TinyLlama-1.1B, split_layer_b=11, R_late.T) -> pure R_in=I, R_out=I!
    host_b_canon = copy.deepcopy(model_b)
    host_b_canon_meta = fold_late_zone_canonicalization(
        host_b_canon, R_late=R_late.T, split_layer=split_layer_b, apply_rmsnorm_fold=False
    )

    # =========================================================================
    # STAGE 2 — Cross-Family Zero-Shot Platonic Skill Plasmid Transfer
    # =========================================================================
    print("\n=== STAGE 2: Tier 2 Cross-Family Gate 4.5 Wiener Skill Plasmids ===", flush=True)
    stage2_windows: Dict[str, Any] = {}
    all_eval_candidates: List[Tuple[str, Dict[str, Any]]] = []

    for w_str, w_layers in windows_parsed:
        mapped_b = [layer_map[l] for l in w_layers]
        print(f"\n--- Window A L{w_str} -> Host B {mapped_b} ---", flush=True)

        lora_m = train_mlp_donor_lora(
            base_model=copy.deepcopy(model_a),
            tokenizer=tok_a,
            train_rows=zorvix_tr,
            target_layers=w_layers,
            r=args.lora_rank,
            epochs=args.donor_epochs,
            lr=5e-4,
        )
        donor_lora_acc = float(evaluate_routing_accuracy(lora_m, tok_a, zorvix_te))
        print(f"[Donor A SmolLM2 L{w_str}] LoRA unseen-noun acc={donor_lora_acc:.4f}", flush=True)

        # Direct-Delta Oracle ceiling on Host B (decision_token_only=True for cross-tokenizer BPE->SP!)
        donor_test_deltas = harvest_per_prompt_mlp_deltas(
            peft_model=lora_m,
            tokenizer=tok_a,
            prompts=[r["prompt"] for r in zorvix_te],
            target_layers=w_layers,
            decision_token_only=True,
        )
        oracle_local = evaluate_direct_delta_oracle(
            host_model=model_b,
            tokenizer=tok_b,
            eval_rows=zorvix_te,
            donor_deltas_per_prompt=donor_test_deltas,
            layer_map=layer_map,
            procrustes_maps_out=pmaps_out_local,
            alphas=[0.75, 1.0, 1.5, 2.0],
            decision_token_only=True,
        )
        oracle_late = evaluate_direct_delta_oracle(
            host_model=model_b,
            tokenizer=tok_b,
            eval_rows=zorvix_te,
            donor_deltas_per_prompt=donor_test_deltas,
            layer_map=layer_map,
            procrustes_maps_out=pmaps_out_late,
            alphas=[0.75, 1.0, 1.5, 2.0],
            decision_token_only=True,
        )
        best_oracle_local = max(oracle_local, key=lambda r: r["accuracy"])
        best_oracle_late = max(oracle_late, key=lambda r: r["accuracy"])
        oracle_peak = max(float(best_oracle_local["accuracy"]), float(best_oracle_late["accuracy"]))
        print(
            f"[Direct-Delta Oracle L{w_str}] R_local peak={best_oracle_local['accuracy']:.4f} (a={best_oracle_local['alpha']}) | "
            f"R_late peak={best_oracle_late['accuracy']:.4f} (a={best_oracle_late['alpha']})",
            flush=True,
        )

        # Harvest both standard and counterfactual-hardened plasmid datasets from the EXACT SAME Donor LoRA
        ds_std = harvest_robust_plasmid_dataset(
            peft_model=lora_m,
            tokenizer=tok_a,
            task_prompts=[r["prompt"] for r in zorvix_tr],
            neutral_prompts=neutral_train_prompts,
            target_layers=w_layers,
            zero_prefix_deltas=True,
            extra_null_prompts=None,
        )
        ds_hard = harvest_robust_plasmid_dataset(
            peft_model=lora_m,
            tokenizer=tok_a,
            task_prompts=[r["prompt"] for r in zorvix_tr],
            neutral_prompts=neutral_train_prompts,
            target_layers=w_layers,
            zero_prefix_deltas=True,
            extra_null_prompts=[r["prompt"] for r in kaldor_tr],
        )
        del lora_m, donor_test_deltas
        if device == "cuda":
            torch.cuda.empty_cache()

        # Train variants: P2 HARD universal (primary), P2 STD universal, P2 HARD oof_residual (+ P3 smooth on pre-head)
        variants_spec = [
            ("p2_hard_universal", "p2_wiener_topk", "universal", ds_hard, 1.5, 2.0),
            ("p2_std_universal", "p2_wiener_topk", "universal", ds_std, 1.0, 1.0),
            ("p2_hard_oof_residual", "p2_wiener_topk", "oof_residual", ds_hard, 1.5, 2.0),
        ]
        if w_layers[-1] == n_layers_a - 1:
            variants_spec.append(("p3_hard_universal", "p3_cosine_gated", "universal", ds_hard, 1.5, 2.0))

        w_report: Dict[str, Any] = {
            "window_a": w_str,
            "layers_a": w_layers,
            "layers_b": mapped_b,
            "donor_lora_acc": round(donor_lora_acc, 4),
            "oracle_local": oracle_local,
            "oracle_late": oracle_late,
            "oracle_peak_acc": round(oracle_peak, 4),
            "variants": {},
        }

        mu_by_layer = {l: ds_hard[l]["mu_A"] for l in w_layers}
        for v_name, arch_name, n_mode, ds_use, nw, sw in variants_spec:
            pls, tstats = train_robust_plasmid_bank(
                robust_dataset=ds_use,
                d_model=d_model,
                arch=arch_name,
                noise_mode=n_mode,
                wiener_filters=wiener_filters if arch_name == "p2_wiener_topk" else None,
                oof_residuals=oof_residuals if n_mode == "oof_residual" else None,
                steps=args.plasmid_steps,
                null_weight=nw,
                stripped_weight=sw,
                cos_range=(0.25, 0.85),
                device=device,
                seed=args.seed,
            )

            # Donor A synthetic noise stress test (fast, shows self-graft & cross-family noise tolerance)
            stress = None
            if v_name in ("p2_hard_universal", "p2_std_universal", "p3_hard_universal"):
                stress = run_donor_synthetic_noise_stress_test(
                    donor_base_model=model_a,
                    tokenizer=tok_a,
                    eval_rows=zorvix_te,
                    plasmids=pls,
                    target_layers=w_layers,
                    mu_by_layer=mu_by_layer,
                    eval_fn=evaluate_routing_accuracy,
                    target_cosines=[1.0, 0.70, 0.50, 0.35],
                    alpha=1.0,
                    seed=args.seed,
                )
                print(
                    f"[Donor Stress {w_str} {v_name}] "
                    + " | ".join(f"cos={r['target_centered_cos']:.2f}:{r['donor_accuracy']:.4f}" for r in stress),
                    flush=True,
                )

            eval_r_late = _eval_plasmid_host_sweep(
                model_b, tok_b, zorvix_te, neutral_ctrl_prompts, pls,
                layer_map, pmaps_in, pmaps_out_late, args.alphas, wikitext_chunks,
                base_b_ppl, base_b_acc, oracle_peak,
                f"T2 L{w_str} {v_name} (R_late)",
            )
            eval_r_local = _eval_plasmid_host_sweep(
                model_b, tok_b, zorvix_te, neutral_ctrl_prompts, pls,
                layer_map, pmaps_in, pmaps_out_local, args.alphas, wikitext_chunks,
                base_b_ppl, base_b_acc, oracle_peak,
                f"T2 L{w_str} {v_name} (R_local)",
            )
            eval_canon = _eval_plasmid_host_sweep(
                host_b_canon, tok_b, zorvix_te, neutral_ctrl_prompts, pls,
                layer_map, pmaps_in_pure_id, pmaps_out_identity, args.alphas, wikitext_chunks,
                base_b_ppl, base_b_acc, oracle_peak,
                f"T2 L{w_str} {v_name} (CanonPureID R_in=I,R_out=I)",
            )

            w_report["variants"][v_name] = {
                "arch": arch_name,
                "noise_mode": n_mode,
                "null_weight": nw,
                "stripped_weight": sw,
                "train_stats": {str(k): v for k, v in tstats.items()},
                "donor_stress_test": stress,
                "host_b_R_late": eval_r_late,
                "host_b_R_local": eval_r_local,
                "host_b_CanonPureID": eval_canon,
            }
            all_eval_candidates.append((f"L{w_str}:{v_name}:R_late", eval_r_late["best_row"]))
            all_eval_candidates.append((f"L{w_str}:{v_name}:R_local", eval_r_local["best_row"]))
            all_eval_candidates.append((f"L{w_str}:{v_name}:CanonPureID", eval_canon["best_row"]))

            if v_name == "p2_hard_universal":
                save_robust_plasmid_bank(
                    pls,
                    Path(args.results_dir) / "plasmids_tier2" / f"smollm2_zorvix_l{w_str.replace('-', '_')}_p2_hard_univ.pt",
                    metadata={"donor": args.model_a, "host": args.model_b, "window": w_str, "variant": v_name},
                )

        stage2_windows[f"L{w_str}"] = w_report

    # Summary & Falsification Verdict
    def _rank_key(item: Tuple[str, Dict[str, Any]]):
        _, r = item
        safe = 1 if (r["delta_ppl_pct"] < 10.0 and r["squad_spurious"] <= 0.05) else 0
        return (safe, r["accuracy"], -r["delta_ppl_pct"])

    best_overall_label, best_overall = max(all_eval_candidates, key=_rank_key)
    canon_cands = [x for x in all_eval_candidates if x[0].endswith(":CanonPureID")]
    best_canon_label, best_canon = max(canon_cands, key=_rank_key)

    best_acc = float(best_overall["accuracy"])
    best_safe = best_overall["delta_ppl_pct"] < 10.0 and best_overall["squad_spurious"] <= 0.05
    if best_safe and best_acc >= 0.50:
        verdict = "TIER2_CROSS_FAMILY_STRONG_PASS"
    elif best_safe and best_acc >= 0.40:
        verdict = "TIER2_CROSS_FAMILY_PARTIAL_SIGNAL"
    else:
        verdict = "TIER2_CROSS_FAMILY_BELOW_THRESHOLD"

    elapsed = round(time.time() - t0, 1)
    report = {
        "run_id": run_id,
        "tier": args.tier,
        "elapsed_sec": elapsed,
        "models": {
            "model_a": args.model_a,
            "model_b": args.model_b,
            "n_layers_a": n_layers_a,
            "n_layers_b": n_layers_b,
            "d_model": d_model,
            "split_layer_a": split_layer_a,
            "split_layer_b": split_layer_b,
            "scale_mode": args.scale_mode,
        },
        "baselines": {
            "donor_a_acc": round(base_a_acc, 4),
            "host_b_acc": round(base_b_acc, 4),
            "host_b_ppl": round(base_b_ppl, 4),
        },
        "stage1_gate35_cross_family": {
            "donor_a_canonicalization_meta": canon_meta,
            "host_b_canonicalization_meta": host_b_canon_meta,
            "fp32_max_logit_diff": fp32_max_diff,
            "fp32_mean_logit_diff": fp32_mean_diff,
            "fp32_top1_agreement": round(fp32_top1_agree, 6),
            "embed_tokens_untouched": embed_untouched,
            "shared_vocab_lm_head_before": lm_head_before,
            "shared_vocab_lm_head_after_R_late": lm_head_after,
            "shared_vocab_lm_head_after_R_last": lm_head_after_rlast,
            "gate3_late_half_centered_cos": g3_out["late_half_centered_late_stacked_cos"],
            "gate3_late_half_r2": g3_out["late_half_r2_late_stacked"],
            "gate3_mean_centered_pca256_cos": g3_out["mean_centered_pca256_cos"],
            "gate3_mean_r2_pca256": g3_out["mean_r2_pca256"],
            "scale_in_by_layer": scale_in_by_layer,
            "rho_mlp_median_rms": rho_by_layer,
            "wiener_stats": wiener_stats,
            "oof_stats": oof_stats,
            "input_alignment_audit": input_audit,
        },
        "stage2_cross_family_plasmids": stage2_windows,
        "summary": {
            "best_overall_config": best_overall_label,
            "best_overall": best_overall,
            "best_canon_pure_id_config": best_canon_label,
            "best_canon_pure_id": best_canon,
        },
        "verdict": verdict,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_{run_id}.json")
    print(
        f"\n[Tier2 Gate3.5+4.5] Saved report -> {out_path} | VERDICT={verdict} | "
        f"best_overall={best_overall_label} ({best_overall['accuracy']:.4f}, dPPL={best_overall['delta_ppl_pct']:+.2f}%) | "
        f"best_CanonPureID={best_canon_label} ({best_canon['accuracy']:.4f}, dPPL={best_canon['delta_ppl_pct']:+.2f}%) | "
        f"elapsed={elapsed}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
