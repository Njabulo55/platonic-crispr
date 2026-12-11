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
    fit_affine_procrustes,
    run_gate3_diagnostics,
)
from src.gate4_plasmid import (
    MultiPlasmidZeroShotGraft,
    ZeroShotPlasmidGraft,
    compute_oof_procrustes_residuals,
    evaluate_nontrigger_specificity,
    fit_wiener_platonic_filter,
    harvest_mlp_output_median_rms,
    harvest_robust_plasmid_dataset,
    measure_task_input_alignment,
    save_robust_plasmid_bank,
    train_robust_plasmid_bank,
)
from src.synthetic_skill import (
    build_custom_triggered_dataset,
    build_procedural_dataset,
    build_secondary_procedural_dataset,
)
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Push 1: Tier 1B Cross-Corpus (DCLM-1B -> C4-1B) + Simultaneous Dual-Plasmid Co-Grafting"
    )
    p.add_argument("--tier", type=str, default="tier1b_cograft")
    p.add_argument("--model_a", type=str, default="allenai/DataDecide-dclm-baseline-1B")
    p.add_argument("--revision_a", type=str, default="step69369-seed-default")
    p.add_argument("--model_b", type=str, default="allenai/DataDecide-c4-1B")
    p.add_argument("--revision_b", type=str, default="step69369-seed-default")
    p.add_argument("--split_layer", type=int, default=8)
    p.add_argument("--n_train_anchors", type=int, default=2500)
    p.add_argument("--n_val_anchors", type=int, default=300)
    p.add_argument("--anchor_style", type=str, choices=["complete_sentence", "content_prefix"], default="content_prefix")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--donor_epochs", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--plasmid_steps", type=int, default=1200)
    p.add_argument("--wiener_k", type=int, default=512)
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
    v = min(w_a.size(0), w_b.size(0), n_sample)
    wa_u = torch.nn.functional.normalize(w_a[:v], dim=-1)
    wb_u = torch.nn.functional.normalize(w_b[:v], dim=-1)
    mean_cos = float((wa_u * wb_u).sum(dim=-1).mean().item())
    sim = wa_u @ wb_u.T
    top1 = float((sim.argmax(dim=-1) == torch.arange(v)).float().mean().item())
    return {"mean_row_cos": round(mean_cos, 4), "top1_retrieval": round(top1, 4), "n_rows": int(v)}


def _eval_single_plasmid_host(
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
            ppl = float(evaluate_wikitext2_ppl(host_model, tok_b, precomputed_chunks=wikitext_chunks))
            dppl = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
            nt = evaluate_nontrigger_specificity(
                model=host_model, tokenizer=tok_b, eval_rows=test_rows, neutral_prompts=neutral_prompts
            )
        row = {
            "alpha": float(alpha),
            "accuracy": round(acc, 4),
            "mean_rel_delta": round(rel_d, 4),
            "ppl": round(ppl, 4),
            "delta_ppl_pct": dppl,
            "stripped_acc": nt["stripped_trigger_4way_acc"],
            "squad_spurious": nt["neutral_squad_spurious_label_top1_rate"],
            "nontrigger": nt,
        }
        rows.append(row)
        print(
            f"[{tag}] alpha={alpha:4.2f} | acc={row['accuracy']:.4f} | stripped={row['stripped_acc']:.4f} | "
            f"dPPL={dppl:+.2f}% | squad_spur={row['squad_spurious']:.4f}",
            flush=True,
        )
    safe = [r for r in rows if r["delta_ppl_pct"] < 10.0]
    best = max(safe, key=lambda r: r["accuracy"]) if safe else max(rows, key=lambda r: r["accuracy"])
    return {"alpha_sweep": rows, "best_row": best}


def _eval_cograft_interference_matrix(
    host_model,
    tok_b,
    skill1_name: str,
    skill1_test_rows: List[Dict[str, str]],
    skill1_plasmids: Dict[int, torch.nn.Module],
    skill2_name: str,
    skill2_test_rows: List[Dict[str, str]],
    skill2_plasmids: Dict[int, torch.nn.Module],
    neutral_prompts: List[str],
    layer_map: Dict[int, int],
    pmaps_in: Dict[int, ProcrustesMap],
    pmaps_out: Dict[int, ProcrustesMap],
    wikitext_chunks: List[torch.Tensor],
    base_ppl: float,
    alphas: List[float],
    tag: str,
) -> Dict[str, Any]:
    """
    Evaluates the complete 2x2 Simultaneous Co-Grafting Interference Matrix on frozen Host B:
      - skill1_only (at alpha=1.0 and best co-graft alpha)
      - skill2_only (at alpha=1.0 and best co-graft alpha)
      - cograft_both (T_1 + T_2 simultaneously across alphas)
    On every configuration, measures BOTH skill1_acc AND skill2_acc on the exact same
    128 unseen nouns (permuted labels), plus stripped_acc, WikiText-2 dPPL, and SQuAD spurious rate.
    """
    def _run_cfg(banks: List[Dict[int, torch.nn.Module]], al_list: List[float], label: str) -> Dict[str, Any]:
        with MultiPlasmidZeroShotGraft(
            host_model=host_model,
            plasmid_banks=banks,
            alphas=al_list,
            layer_map=layer_map,
            procrustes_maps=pmaps_in,
            procrustes_maps_out=pmaps_out,
            clamp_ratio=None,
        ) as graft:
            s1_acc = float(evaluate_routing_accuracy(host_model, tok_b, skill1_test_rows))
            s2_acc = float(evaluate_routing_accuracy(host_model, tok_b, skill2_test_rows))
            rel_d = float(graft.mean_rel_delta())
            ppl = float(evaluate_wikitext2_ppl(host_model, tok_b, precomputed_chunks=wikitext_chunks))
            dppl = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
            nt1 = evaluate_nontrigger_specificity(
                model=host_model, tokenizer=tok_b, eval_rows=skill1_test_rows, neutral_prompts=neutral_prompts
            )
        rec = {
            "config": label,
            "alphas": [float(a) for a in al_list],
            f"{skill1_name}_acc": round(s1_acc, 4),
            f"{skill2_name}_acc": round(s2_acc, 4),
            "mean_dual_acc": round(0.5 * (s1_acc + s2_acc), 4),
            "min_dual_acc": round(min(s1_acc, s2_acc), 4),
            "stripped_s1_acc": nt1["stripped_trigger_4way_acc"],
            "squad_spurious": nt1["neutral_squad_spurious_label_top1_rate"],
            "ppl": round(ppl, 4),
            "delta_ppl_pct": dppl,
            "mean_rel_delta": round(rel_d, 4),
        }
        print(
            f"[{tag} | {label}] {skill1_name}={rec[f'{skill1_name}_acc']:.4f} | "
            f"{skill2_name}={rec[f'{skill2_name}_acc']:.4f} | min={rec['min_dual_acc']:.4f} | "
            f"stripped={rec['stripped_s1_acc']:.4f} | dPPL={dppl:+.2f}% | spur={rec['squad_spurious']:.4f}",
            flush=True,
        )
        return rec

    s1_only = _run_cfg([skill1_plasmids], [1.0], f"{skill1_name}_only_a1.0")
    s2_only = _run_cfg([skill2_plasmids], [1.0], f"{skill2_name}_only_a1.0")

    cograft_sweep = []
    for a in alphas:
        cograft_sweep.append(_run_cfg([skill1_plasmids, skill2_plasmids], [a, a], f"cograft_both_a{a:.2f}"))

    safe_co = [r for r in cograft_sweep if r["delta_ppl_pct"] < 10.0]
    best_co = max(safe_co, key=lambda r: (r["min_dual_acc"], r["mean_dual_acc"])) if safe_co else max(
        cograft_sweep, key=lambda r: (r["min_dual_acc"], r["mean_dual_acc"])
    )
    return {
        "skill1_only": s1_only,
        "skill2_only": s2_only,
        "cograft_sweep": cograft_sweep,
        "best_cograft": best_co,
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
    l10_13 = [10, 11, 12, 13]
    l14_15 = [14, 15]
    all_target_layers = [10, 11, 12, 13, 14, 15]

    print(
        f"[Tier1B+CoGraft] run_id={run_id} | A={args.model_a}@{rev_a} -> B={args.model_b}@{rev_b} | dtype={dtype}",
        flush=True,
    )

    # Load anchors & all 4 skill datasets (same 128 unseen nouns, conflicting permuted label maps)
    train_anchors, val_anchors = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
        anchor_style=args.anchor_style,
    )
    neutral_ctrl_prompts = val_anchors[:128]
    neutral_train_prompts = train_anchors[:160]

    zorvix_tr, zorvix_te = build_procedural_dataset(seed=args.seed)
    kaldor_tr, kaldor_te = build_secondary_procedural_dataset(seed=args.seed)
    alpha_tr, alpha_te = build_custom_triggered_dataset("[ALPHA]", use_permuted_labels=False, seed=args.seed)
    beta_tr, beta_te = build_custom_triggered_dataset("[BETA]", use_permuted_labels=True, seed=args.seed)

    tok_a = AutoTokenizer.from_pretrained(args.model_a, revision=rev_a, trust_remote_code=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    # =========================================================================
    # STAGE 1 — Cross-Corpus Gate 3.5 Canonicalization & 4-Trigger Alignment Audit
    # =========================================================================
    print("\n=== STAGE 1: Tier 1B Cross-Corpus Gate 3.5 & Trigger Alignment Audit ===", flush=True)
    model_a = load_causal_lm(args.model_a, dtype=dtype, revision=rev_a).to(device).eval()
    norm_type = detect_norm_type(model_a)
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)

    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, neutral_ctrl_prompts[:64], all_target_layers)

    model_b = load_causal_lm(args.model_b, dtype=dtype, revision=rev_b).to(device).eval()
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    n_layers_b = get_num_layers(model_b)

    b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.batch_size)
    b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.batch_size)
    med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, neutral_ctrl_prompts[:64], all_target_layers)

    wikitext_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_ppl = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wikitext_chunks))
    base_b_accs = {
        "zorvix": round(float(evaluate_routing_accuracy(model_b, tok_b, zorvix_te)), 4),
        "kaldor": round(float(evaluate_routing_accuracy(model_b, tok_b, kaldor_te)), 4),
        "alpha": round(float(evaluate_routing_accuracy(model_b, tok_b, alpha_te)), 4),
        "beta": round(float(evaluate_routing_accuracy(model_b, tok_b, beta_te)), 4),
    }
    print(f"[Host B C4-1B Baselines] PPL={base_b_ppl:.4f} | accs={base_b_accs}", flush=True)

    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)
    g3_out = run_gate3_diagnostics(
        a_layer_tr, b_layer_tr, a_layer_va, b_layer_va, layer_map, norm_type=norm_type, pca_k=256, scale_mode="spread"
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
    rho_by_layer: Dict[int, float] = {}

    for la in all_target_layers:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        rho_by_layer[la] = round(rho_l, 4)

        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode="spread")
        pmaps_in[la] = pm_in
        pmaps_out_local[la] = ProcrustesMap(
            R=g3_out["per_layer_affine"][la].R, s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )
        pmaps_out_late[la] = ProcrustesMap(
            R=R_late, s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )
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
        wiener_stats[str(la)] = w_st

        oof_E, oof_st = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_mlp_tr[lb], n_folds=5, scale_mode="spread", seed=args.seed + la
        )
        oof_residuals[la] = oof_E
        oof_stats[str(la)] = oof_st
        print(
            f"[T1B L{la:02d}] rho={rho_l:.4f} | Wiener(top32={w_st['mean_r_top32']:.3f}, "
            f"top128={w_st['mean_r_top128']:.3f}, all={w_st['mean_r_all']:.3f}) | "
            f"OOF cos={oof_st['oof_centered_cos']:.4f}",
            flush=True,
        )

    # Gate 3.5 FP32 functional invariance + direct lm_head alignment across DCLM -> C4
    model_a.to("cpu")
    model_b.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()

    model_a_fp32 = load_causal_lm(args.model_a, dtype=torch.float32, revision=rev_a).to(device).eval()
    check_enc = tok_a(val_anchors[:8], return_tensors="pt", padding=True, truncation=True, max_length=64)
    check_enc = {k: v.to(device) for k, v in check_enc.items()}
    check_mask = check_enc["attention_mask"].bool().cpu()
    w_head_b_cpu = _extract_lm_head_weight(model_b)
    lm_head_before = _lm_head_direct_alignment(_extract_lm_head_weight(model_a_fp32), w_head_b_cpu)
    with torch.no_grad():
        logits_before = model_a_fp32(**check_enc, use_cache=False).logits.float().cpu()
    canon_meta = fold_late_zone_canonicalization(
        model_a_fp32, R_late=R_late, split_layer=args.split_layer, apply_rmsnorm_fold=(norm_type == "rmsnorm")
    )
    with torch.no_grad():
        logits_after = model_a_fp32(**check_enc, use_cache=False).logits.float().cpu()
    diff_abs = (logits_before[check_mask] - logits_after[check_mask]).abs()
    fp32_max_diff = float(diff_abs.max().item())
    fp32_top1_agree = float(
        (logits_before[check_mask].argmax(dim=-1) == logits_after[check_mask].argmax(dim=-1)).float().mean().item()
    )
    assert fp32_max_diff < 1e-3, f"Gate 3.5 FP32 invariance failed: {fp32_max_diff:.3e}"
    lm_head_after = _lm_head_direct_alignment(_extract_lm_head_weight(model_a_fp32), w_head_b_cpu)
    print(
        f"[Gate 3.5 T1B PASS] FP32 max_diff={fp32_max_diff:.3e} | top1_agree={fp32_top1_agree:.4f} | "
        f"Direct lm_head top1: {lm_head_before['top1_retrieval']:.4f} -> {lm_head_after['top1_retrieval']:.4f}",
        flush=True,
    )
    del model_a_fp32, logits_before, logits_after
    if device == "cuda":
        torch.cuda.empty_cache()

    model_a.to(device).eval()
    model_b.to(device).eval()

    # 4-Trigger Input Alignment Audit: OOD Nonce ([ZORVIX], [KALDOR]) vs In-Dist English ([ALPHA], [BETA])
    trigger_audits = {}
    for trig_name, trig_rows in (
        ("zorvix_nonce", zorvix_te),
        ("kaldor_nonce", kaldor_te),
        ("alpha_english", alpha_te),
        ("beta_english", beta_te),
    ):
        aud = measure_task_input_alignment(
            model_a=model_a,
            tok_a=tok_a,
            model_b=model_b,
            tok_b=tok_b,
            task_prompts=[r["prompt"] for r in trig_rows],
            neutral_prompts=neutral_ctrl_prompts,
            target_layers=all_target_layers,
            layer_map=layer_map,
            procrustes_maps_in=pmaps_in,
        )
        trigger_audits[trig_name] = {
            "mean_task_muA_centered_cos": aud["mean_zorvix_muA_centered_cos"],
            "mean_squad_muA_centered_cos": aud["mean_squad_muA_centered_cos"],
            "delta_vs_squad": aud["mean_delta_muA_centered_cos"],
        }
        print(
            f"[TriggerAudit {trig_name:14s}] cos={aud['mean_zorvix_muA_centered_cos']:.4f} vs "
            f"SQuAD={aud['mean_squad_muA_centered_cos']:.4f} (delta={aud['mean_delta_muA_centered_cos']:+.4f})",
            flush=True,
        )

    # Create Gate 3.5 Canonicalized Host B (C4-1B) once — R_in=I, R_out=I target host!
    host_b_canon = copy.deepcopy(model_b)
    fold_late_zone_canonicalization(
        host_b_canon, R_late=R_late.T, split_layer=args.split_layer, apply_rmsnorm_fold=False
    )

    # Helper to train Donor LoRA + P2 Wiener plasmids (universal + oof_residual) for a skill & window
    def _train_skill_plasmids(
        skill_name: str,
        train_rows_s: List[Dict[str, str]],
        test_rows_s: List[Dict[str, str]],
        opposing_train_prompts: Optional[List[str]],
        w_layers: List[int],
        null_weight: float = 1.5,
        stripped_weight: float = 2.5,
    ) -> Tuple[float, Dict[str, Dict[int, torch.nn.Module]], Dict[str, Any]]:
        lora_m = train_mlp_donor_lora(
            base_model=copy.deepcopy(model_a),
            tokenizer=tok_a,
            train_rows=train_rows_s,
            target_layers=w_layers,
            r=args.lora_rank,
            epochs=args.donor_epochs,
            lr=5e-4,
        )
        d_acc = float(evaluate_routing_accuracy(lora_m, tok_a, test_rows_s))
        print(f"[Donor LoRA {skill_name} L{w_layers[0]}-{w_layers[-1]}] Donor A acc={d_acc:.4f}", flush=True)

        ds_hard = harvest_robust_plasmid_dataset(
            peft_model=lora_m,
            tokenizer=tok_a,
            task_prompts=[r["prompt"] for r in train_rows_s],
            neutral_prompts=neutral_train_prompts,
            target_layers=w_layers,
            zero_prefix_deltas=True,
            extra_null_prompts=opposing_train_prompts,
        )
        del lora_m
        if device == "cuda":
            torch.cuda.empty_cache()

        banks: Dict[str, Dict[int, torch.nn.Module]] = {}
        tstats: Dict[str, Any] = {}
        for nm in ("universal", "oof_residual"):
            pls, st = train_robust_plasmid_bank(
                robust_dataset=ds_hard,
                d_model=d_model,
                arch="p2_wiener_topk",
                noise_mode=nm,
                wiener_filters=wiener_filters,
                oof_residuals=oof_residuals if nm == "oof_residual" else None,
                steps=args.plasmid_steps,
                null_weight=null_weight,
                stripped_weight=stripped_weight,
                device=device,
                seed=args.seed,
            )
            banks[nm] = pls
            tstats[nm] = {str(k): v for k, v in st.items()}
        return round(d_acc, 4), banks, tstats

    # =========================================================================
    # STAGE 2 — Cross-Corpus Single-Plasmid Transfer ([ZORVIX]) + Hardening Check
    # =========================================================================
    print("\n=== STAGE 2: Cross-Corpus [ZORVIX] Transfer (DCLM-1B -> C4-1B) ===", flush=True)
    # 2A: L14-15 [ZORVIX] (Standard vs Hardened) + [KALDOR] (Hardened)
    z14_lora_acc, z14_hard_banks, z14_hard_stats = _train_skill_plasmids(
        "zorvix_hard",
        zorvix_tr,
        zorvix_te,
        opposing_train_prompts=[r["prompt"] for r in kaldor_tr],
        w_layers=l14_15,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    # Also train standard (unhardened) L14-15 [ZORVIX] to quantify stripped_acc reduction directly
    _, z14_std_banks, _ = _train_skill_plasmids(
        "zorvix_std",
        zorvix_tr,
        zorvix_te,
        opposing_train_prompts=None,
        w_layers=l14_15,
        null_weight=1.0,
        stripped_weight=1.0,
    )

    stage2_single: Dict[str, Any] = {"donor_lora_acc_l14_15": z14_lora_acc}
    for nm in ("universal", "oof_residual"):
        stage2_single[f"l14_15_std_{nm}_R_late"] = _eval_single_plasmid_host(
            model_b, tok_b, zorvix_te, neutral_ctrl_prompts, z14_std_banks[nm],
            layer_map, pmaps_in, pmaps_out_late, [1.0, 1.5], wikitext_chunks, base_b_ppl,
            f"T1B ZORVIX L14-15 STD {nm} (R_late)",
        )
        stage2_single[f"l14_15_hard_{nm}_R_late"] = _eval_single_plasmid_host(
            model_b, tok_b, zorvix_te, neutral_ctrl_prompts, z14_hard_banks[nm],
            layer_map, pmaps_in, pmaps_out_late, [1.0, 1.5], wikitext_chunks, base_b_ppl,
            f"T1B ZORVIX L14-15 HARD {nm} (R_late)",
        )
        stage2_single[f"l14_15_hard_{nm}_CanonPureID"] = _eval_single_plasmid_host(
            host_b_canon, tok_b, zorvix_te, neutral_ctrl_prompts, z14_hard_banks[nm],
            layer_map, pmaps_in_pure_id, pmaps_out_identity, [1.0, 1.5], wikitext_chunks, base_b_ppl,
            f"T1B ZORVIX L14-15 HARD {nm} (Canon R_in=I,R_out=I)",
        )

    # 2B: L10-13 [ZORVIX] (Hardened)
    z10_lora_acc, z10_hard_banks, z10_hard_stats = _train_skill_plasmids(
        "zorvix_hard",
        zorvix_tr,
        zorvix_te,
        opposing_train_prompts=[r["prompt"] for r in kaldor_tr],
        w_layers=l10_13,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    stage2_single["donor_lora_acc_l10_13"] = z10_lora_acc
    for nm in ("universal", "oof_residual"):
        stage2_single[f"l10_13_hard_{nm}_R_late"] = _eval_single_plasmid_host(
            model_b, tok_b, zorvix_te, neutral_ctrl_prompts, z10_hard_banks[nm],
            layer_map, pmaps_in, pmaps_out_late, [1.0, 1.5], wikitext_chunks, base_b_ppl,
            f"T1B ZORVIX L10-13 HARD {nm} (R_late)",
        )
        stage2_single[f"l10_13_hard_{nm}_CanonPureID"] = _eval_single_plasmid_host(
            host_b_canon, tok_b, zorvix_te, neutral_ctrl_prompts, z10_hard_banks[nm],
            layer_map, pmaps_in_pure_id, pmaps_out_identity, [1.0, 1.5], wikitext_chunks, base_b_ppl,
            f"T1B ZORVIX L10-13 HARD {nm} (Canon R_in=I,R_out=I)",
        )

    # =========================================================================
    # STAGE 3 — Simultaneous Dual-Plasmid Co-Grafting & 2x2 Interference Matrix
    # =========================================================================
    print("\n=== STAGE 3: Simultaneous Dual-Plasmid Co-Grafting ===", flush=True)

    # Pair A (Nonce Triggers): [ZORVIX] + [KALDOR] on L14-15 & L10-13
    k14_lora_acc, k14_hard_banks, _ = _train_skill_plasmids(
        "kaldor_hard",
        kaldor_tr,
        kaldor_te,
        opposing_train_prompts=[r["prompt"] for r in zorvix_tr],
        w_layers=l14_15,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    k10_lora_acc, k10_hard_banks, _ = _train_skill_plasmids(
        "kaldor_hard",
        kaldor_tr,
        kaldor_te,
        opposing_train_prompts=[r["prompt"] for r in zorvix_tr],
        w_layers=l10_13,
        null_weight=1.5,
        stripped_weight=2.5,
    )

    cograft_results: Dict[str, Any] = {
        "kaldor_donor_lora_accs": {"l14_15": k14_lora_acc, "l10_13": k10_lora_acc},
    }
    for nm in ("universal", "oof_residual"):
        cograft_results[f"nonce_zorvix_kaldor_l14_15_{nm}_CanonPureID"] = _eval_cograft_interference_matrix(
            host_b_canon, tok_b,
            "zorvix", zorvix_te, z14_hard_banks[nm],
            "kaldor", kaldor_te, k14_hard_banks[nm],
            neutral_ctrl_prompts, layer_map, pmaps_in_pure_id, pmaps_out_identity,
            wikitext_chunks, base_b_ppl, [1.0, 1.25, 1.5],
            f"CoGraft Z+K L14-15 {nm} CanonPureID",
        )
        cograft_results[f"nonce_zorvix_kaldor_l10_13_{nm}_CanonPureID"] = _eval_cograft_interference_matrix(
            host_b_canon, tok_b,
            "zorvix", zorvix_te, z10_hard_banks[nm],
            "kaldor", kaldor_te, k10_hard_banks[nm],
            neutral_ctrl_prompts, layer_map, pmaps_in_pure_id, pmaps_out_identity,
            wikitext_chunks, base_b_ppl, [1.0, 1.25, 1.5],
            f"CoGraft Z+K L10-13 {nm} CanonPureID",
        )

    # Save verified L14-15 [ZORVIX] and [KALDOR] plasmids for Push 3 Theta-3B!
    plasmid_export_dir = Path(args.results_dir) / "plasmids_t1b_l14_15"
    for nm in ("universal", "oof_residual"):
        save_robust_plasmid_bank(
            z14_hard_banks[nm],
            plasmid_export_dir / f"zorvix_l14_15_p2_{nm}.pt",
            metadata={"skill": "zorvix", "window": "14-15", "noise_mode": nm, "donor": f"{args.model_a}@{rev_a}"},
        )
        save_robust_plasmid_bank(
            k14_hard_banks[nm],
            plasmid_export_dir / f"kaldor_l14_15_p2_{nm}.pt",
            metadata={"skill": "kaldor", "window": "14-15", "noise_mode": nm, "donor": f"{args.model_a}@{rev_a}"},
        )

    # Pair B (In-Distribution English Triggers): [ALPHA] + [BETA] on L14-15 & L10-13
    a14_lora_acc, a14_hard_banks, _ = _train_skill_plasmids(
        "alpha_hard",
        alpha_tr,
        alpha_te,
        opposing_train_prompts=[r["prompt"] for r in beta_tr],
        w_layers=l14_15,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    b14_lora_acc, b14_hard_banks, _ = _train_skill_plasmids(
        "beta_hard",
        beta_tr,
        beta_te,
        opposing_train_prompts=[r["prompt"] for r in alpha_tr],
        w_layers=l14_15,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    a10_lora_acc, a10_hard_banks, _ = _train_skill_plasmids(
        "alpha_hard",
        alpha_tr,
        alpha_te,
        opposing_train_prompts=[r["prompt"] for r in beta_tr],
        w_layers=l10_13,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    b10_lora_acc, b10_hard_banks, _ = _train_skill_plasmids(
        "beta_hard",
        beta_tr,
        beta_te,
        opposing_train_prompts=[r["prompt"] for r in alpha_tr],
        w_layers=l10_13,
        null_weight=1.5,
        stripped_weight=2.5,
    )
    cograft_results["english_donor_lora_accs"] = {
        "alpha_l14_15": a14_lora_acc,
        "beta_l14_15": b14_lora_acc,
        "alpha_l10_13": a10_lora_acc,
        "beta_l10_13": b10_lora_acc,
    }
    for nm in ("universal", "oof_residual"):
        cograft_results[f"english_alpha_beta_l14_15_{nm}_CanonPureID"] = _eval_cograft_interference_matrix(
            host_b_canon, tok_b,
            "alpha", alpha_te, a14_hard_banks[nm],
            "beta", beta_te, b14_hard_banks[nm],
            neutral_ctrl_prompts, layer_map, pmaps_in_pure_id, pmaps_out_identity,
            wikitext_chunks, base_b_ppl, [1.0, 1.25, 1.5],
            f"CoGraft A+B L14-15 {nm} CanonPureID",
        )
        cograft_results[f"english_alpha_beta_l10_13_{nm}_CanonPureID"] = _eval_cograft_interference_matrix(
            host_b_canon, tok_b,
            "alpha", alpha_te, a10_hard_banks[nm],
            "beta", beta_te, b10_hard_banks[nm],
            neutral_ctrl_prompts, layer_map, pmaps_in_pure_id, pmaps_out_identity,
            wikitext_chunks, base_b_ppl, [1.0, 1.25, 1.5],
            f"CoGraft A+B L10-13 {nm} CanonPureID",
        )

    # Compute Summary Verdict
    best_single_t1b = max(
        (v["best_row"] for k, v in stage2_single.items() if isinstance(v, dict) and "best_row" in v),
        key=lambda r: (1 if r["delta_ppl_pct"] < 5.0 else 0, r["accuracy"]),
    )
    co_candidates = [
        (k, v["best_cograft"])
        for k, v in cograft_results.items()
        if isinstance(v, dict) and "best_cograft" in v
    ]
    best_nonce_co = max(
        (v for k, v in co_candidates if k.startswith("nonce_")),
        key=lambda r: (1 if r["delta_ppl_pct"] < 10.0 else 0, r["min_dual_acc"], r["mean_dual_acc"]),
    )
    best_eng_co = max(
        (v for k, v in co_candidates if k.startswith("english_")),
        key=lambda r: (1 if r["delta_ppl_pct"] < 10.0 else 0, r["min_dual_acc"], r["mean_dual_acc"]),
    )

    cross_corpus_pass = best_single_t1b["accuracy"] >= 0.60 and best_single_t1b["delta_ppl_pct"] < 5.0
    cograft_pass = (
        max(best_nonce_co["min_dual_acc"], best_eng_co["min_dual_acc"]) >= 0.60
    )
    if cross_corpus_pass and cograft_pass:
        verdict = "TIER1B_CROSS_CORPUS_AND_COGRAFT_STRONG_PASS"
    elif cross_corpus_pass or cograft_pass:
        verdict = "TIER1B_PARTIAL_PASS"
    else:
        verdict = "TIER1B_BELOW_THRESHOLD"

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
        },
        "baselines": {
            "host_b_c4_ppl": round(base_b_ppl, 4),
            "host_b_c4_accs": base_b_accs,
        },
        "stage1_gate35_and_trigger_audit": {
            "canonicalization_meta": canon_meta,
            "fp32_max_logit_diff": fp32_max_diff,
            "fp32_top1_agreement": round(fp32_top1_agree, 6),
            "direct_lm_head_before": lm_head_before,
            "direct_lm_head_after": lm_head_after,
            "gate3_late_half_centered_cos": g3_out["late_half_centered_late_stacked_cos"],
            "gate3_late_half_r2": g3_out["late_half_r2_late_stacked"],
            "rho_mlp_median_rms": rho_by_layer,
            "wiener_stats": wiener_stats,
            "oof_stats": oof_stats,
            "trigger_alignment_audits": trigger_audits,
        },
        "stage2_cross_corpus_single_plasmid": stage2_single,
        "stage3_simultaneous_cografting": cograft_results,
        "summary": {
            "best_single_cross_corpus": best_single_t1b,
            "best_nonce_cograft_zk": best_nonce_co,
            "best_english_cograft_ab": best_eng_co,
            "cross_corpus_pass": bool(cross_corpus_pass),
            "cograft_pass": bool(cograft_pass),
        },
        "verdict": verdict,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_{run_id}.json")
    print(f"\n[Tier1B+CoGraft] Saved report -> {out_path} | VERDICT={verdict} | elapsed={elapsed}s", flush=True)


if __name__ == "__main__":
    main()
