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
    load_causal_lm,
)
from src.config import (
    generate_run_id,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import (
    evaluate_routing_accuracy,
    evaluate_wikitext2_ppl,
    load_wikitext2_chunks,
    resolve_label_token_ids,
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
    save_robust_plasmid_bank,
    train_robust_plasmid_bank,
)
from src.synthetic_skill import (
    LABELS,
    TOPIC_LABELS,
    build_procedural_dataset,
    build_topic_sentences_dataset,
)
from src.train_donor_lora import train_mlp_donor_lora
from scripts.run_option_a_cograft_rescue import _harvest_decision_post_attn_states


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Distinct-Domain Blind Co-Grafting on Tier 1B (DCLM-1B -> C4-1B, L14-15, CanonPureID R_in=I, R_out=I): "
            "Skill 1 (zorvix_nouns) + Skill 2 (topic_sentences) trained strictly independently (opposing_weight=0.0)."
        )
    )
    p.add_argument("--tier", type=str, default="distinct_domain_cograft")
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
    p.add_argument("--null_weight", type=float, default=1.0)
    p.add_argument("--s1_stripped_weight", type=float, default=0.75)
    p.add_argument("--alphas", type=float, nargs="+", default=[1.0, 1.25, 1.5])
    p.add_argument("--wikitext_chunks", type=int, default=16)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--artifacts_dir", type=str, default="artifacts/distinct_domain_plasmids")
    return p.parse_args()


def compute_distinct_domain_geometry(
    h_a_s1: torch.Tensor,
    h_a_s2: torch.Tensor,
    h_b_canon_s1: torch.Tensor,
    h_b_canon_s2: torch.Tensor,
    mu_a: torch.Tensor,
    mu_b_canon: torch.Tensor,
    V_basis: torch.Tensor,
    top_k: int = 128,
) -> Dict[str, float]:
    """
    Pure tensor diagnostic measuring cross-domain manifold separation and cross-model alignment
    between two disjoint skill domains (unpaired prompt sets) in full d-dim and top-k Wiener PCs.
    """
    a1 = h_a_s1.float() - mu_a.float().unsqueeze(0)
    a2 = h_a_s2.float() - mu_a.float().unsqueeze(0)
    b1 = h_b_canon_s1.float() - mu_b_canon.float().unsqueeze(0)
    b2 = h_b_canon_s2.float() - mu_b_canon.float().unsqueeze(0)

    k = min(top_k, V_basis.size(1))
    Vk = V_basis[:, :k].float()
    a1_w, a2_w = a1 @ Vk, a2 @ Vk
    b1_w, b2_w = b1 @ Vk, b2 @ Vk

    def _pair_cos(u: torch.Tensor, v: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(u, v, dim=-1).mean().item())

    def _allpairs_cos(u: torch.Tensor, v: torch.Tensor) -> float:
        uu = torch.nn.functional.normalize(u, dim=-1)
        vv = torch.nn.functional.normalize(v, dim=-1)
        return float((uu @ vv.T).mean().item())

    def _vec_cos(u: torch.Tensor, v: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(u.unsqueeze(0), v.unsqueeze(0), dim=-1).item())

    def _centroid_snr(x1: torch.Tensor, x2: torch.Tensor) -> float:
        delta_mu = float((x1.mean(dim=0) - x2.mean(dim=0)).norm().item())
        var1 = float((x1 - x1.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item())
        var2 = float((x2 - x2.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item())
        pooled_rms = (0.5 * (var1 + var2)) ** 0.5
        return delta_mu / max(pooled_rms, 1e-8)

    ma1_f, ma2_f = a1.mean(dim=0), a2.mean(dim=0)
    mb1_f, mb2_f = b1.mean(dim=0), b2.mean(dim=0)
    ma1_w, ma2_w = a1_w.mean(dim=0), a2_w.mean(dim=0)
    mb1_w, mb2_w = b1_w.mean(dim=0), b2_w.mean(dim=0)

    return {
        "cross_model_cos_s1_full": round(_pair_cos(a1, b1), 4),
        "cross_model_cos_s2_full": round(_pair_cos(a2, b2), 4),
        "cross_model_cos_s1_wiener128": round(_pair_cos(a1_w, b1_w), 4),
        "cross_model_cos_s2_wiener128": round(_pair_cos(a2_w, b2_w), 4),
        "cross_domain_allpairs_cos_donorA_wiener128": round(_allpairs_cos(a1_w, a2_w), 4),
        "cross_domain_allpairs_cos_hostB_wiener128": round(_allpairs_cos(b1_w, b2_w), 4),
        "cross_domain_centroid_cos_donorA_wiener128": round(_vec_cos(ma1_w, ma2_w), 4),
        "cross_domain_centroid_cos_hostB_wiener128": round(_vec_cos(mb1_w, mb2_w), 4),
        "domain_centroid_snr_donorA_wiener128": round(_centroid_snr(a1_w, a2_w), 4),
        "domain_centroid_snr_hostB_wiener128": round(_centroid_snr(b1_w, b2_w), 4),
        "domain_diff_cross_model_cos_full": round(_vec_cos(ma1_f - ma2_f, mb1_f - mb2_f), 4),
        "domain_diff_cross_model_cos_wiener128": round(_vec_cos(ma1_w - ma2_w, mb1_w - mb2_w), 4),
    }


@torch.no_grad()
def _measure_blind_cross_domain_leakage(
    plasmid_bank: Dict[int, torch.nn.Module],
    hb_own: Dict[int, torch.Tensor],
    hb_other: Dict[int, torch.Tensor],
    pmaps_in_pure_id: Dict[int, ProcrustesMap],
    device: str,
) -> Dict[str, float]:
    """
    Directly measures blind domain-selectivity of a trained plasmid on Canonicalized Host B
    states: ||T(h_B_other_domain)|| / ||T(h_B_own_domain)||.
    """
    per_layer = {}
    ratios = []
    for l, pl in sorted(plasmid_bank.items()):
        pm = pmaps_in_pure_id[l]
        mu_a = pm.mu_A.float().to(device)
        mu_b = pm.mu_B.float().to(device)
        s = float(pm.s)
        u_own = ((hb_own[l].float().to(device) - mu_b) / max(s, 1e-8)) + mu_a
        u_oth = ((hb_other[l].float().to(device) - mu_b) / max(s, 1e-8)) + mu_a
        rms_own = float(pl(u_own).norm(dim=-1).mean().item())
        rms_oth = float(pl(u_oth).norm(dim=-1).mean().item())
        r = rms_oth / max(rms_own, 1e-8)
        per_layer[f"L{l}"] = round(r, 4)
        ratios.append(r)
    per_layer["mean_cross_to_own_rms"] = round(sum(ratios) / max(len(ratios), 1), 4)
    return per_layer


def _eval_blind_cograft_matrix(
    host_model,
    tok_b,
    s1_test_rows: List[Dict[str, str]],
    s1_plasmids: Dict[int, torch.nn.Module],
    s2_test_rows: List[Dict[str, str]],
    s2_plasmids: Dict[int, torch.nn.Module],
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
    Full 2x2 Blind Distinct-Domain Co-Grafting Matrix on CanonPureID Host B (R_in=I, R_out=I):
      - S1_only across alphas (measuring BOTH zorvix_nouns AND topic_sentences cross-talk)
      - S2_only across alphas (measuring BOTH zorvix_nouns cross-talk AND topic_sentences)
      - cograft_both across alphas (measuring both skills simultaneously + PPL + spurious on BOTH label sets)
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
            s1_acc = float(evaluate_routing_accuracy(host_model, tok_b, s1_test_rows, labels=LABELS))
            s2_acc = float(evaluate_routing_accuracy(host_model, tok_b, s2_test_rows, labels=TOPIC_LABELS))
            rel_d = float(graft.mean_rel_delta())
            ppl = float(evaluate_wikitext2_ppl(host_model, tok_b, precomputed_chunks=wikitext_chunks))
            dppl = round(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0, 2)
            nt1 = evaluate_nontrigger_specificity(
                model=host_model, tokenizer=tok_b, eval_rows=s1_test_rows, neutral_prompts=neutral_prompts, labels=LABELS
            )
            nt2 = evaluate_nontrigger_specificity(
                model=host_model, tokenizer=tok_b, eval_rows=s2_test_rows, neutral_prompts=neutral_prompts, labels=TOPIC_LABELS
            )
        rec = {
            "config": label,
            "alphas": [float(a) for a in al_list],
            "zorvix_nouns_acc": round(s1_acc, 4),
            "topic_sentences_acc": round(s2_acc, 4),
            "mean_dual_acc": round(0.5 * (s1_acc + s2_acc), 4),
            "min_dual_acc": round(min(s1_acc, s2_acc), 4),
            "s1_stripped_acc": nt1["stripped_trigger_4way_acc"],
            "s1_stripped_prob_mass": nt1["stripped_trigger_label_prob_mass"],
            "s1_squad_spurious": nt1["neutral_squad_spurious_label_top1_rate"],
            "s2_squad_spurious": nt2["neutral_squad_spurious_label_top1_rate"],
            "max_squad_spurious": max(
                nt1["neutral_squad_spurious_label_top1_rate"],
                nt2["neutral_squad_spurious_label_top1_rate"],
            ),
            "ppl": round(ppl, 4),
            "delta_ppl_pct": dppl,
            "mean_rel_delta": round(rel_d, 4),
        }
        print(
            f"[{tag} | {label:18s}] zorvix={rec['zorvix_nouns_acc']:.4f} | topic={rec['topic_sentences_acc']:.4f} | "
            f"min={rec['min_dual_acc']:.4f} | rel_d={rec['mean_rel_delta']:.4f} | "
            f"dPPL={dppl:+.2f}% | spur=({rec['s1_squad_spurious']:.3f},{rec['s2_squad_spurious']:.3f}) | "
            f"s1_strip_mass={rec['s1_stripped_prob_mass']}",
            flush=True,
        )
        return rec

    s1_sweep = [_run_cfg([s1_plasmids], [float(a)], f"s1_only_a{a:.2f}") for a in alphas]
    s2_sweep = [_run_cfg([s2_plasmids], [float(a)], f"s2_only_a{a:.2f}") for a in alphas]
    co_sweep = [_run_cfg([s1_plasmids, s2_plasmids], [float(a), float(a)], f"cograft_a{a:.2f}") for a in alphas]

    def _pick_best(rows: List[Dict[str, Any]], acc_key: str, max_dppl: float) -> Dict[str, Any]:
        safe = [r for r in rows if r["delta_ppl_pct"] < max_dppl and r["max_squad_spurious"] <= 0.02]
        pool = safe if safe else rows
        return max(pool, key=lambda r: (r[acc_key], r["mean_dual_acc"]))

    return {
        "s1_only_sweep": s1_sweep,
        "s2_only_sweep": s2_sweep,
        "cograft_sweep": co_sweep,
        "best_s1_only": _pick_best(s1_sweep, "zorvix_nouns_acc", max_dppl=5.0),
        "best_s2_only": _pick_best(s2_sweep, "topic_sentences_acc", max_dppl=5.0),
        "best_cograft": _pick_best(co_sweep, "min_dual_acc", max_dppl=8.0),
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
    l14_15 = [14, 15]

    print(
        f"[Distinct-Domain Blind Co-Graft] run_id={run_id} | "
        f"A={args.model_a}@{rev_a} -> B={args.model_b}@{rev_b} | L14-15 | opposing_weight=0.0 (STRICTLY BLIND)",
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

    s1_tr, s1_te = build_procedural_dataset(seed=args.seed)
    s2_tr, s2_te = build_topic_sentences_dataset(seed=args.seed)

    tok_a = AutoTokenizer.from_pretrained(args.model_a, revision=rev_a, trust_remote_code=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    # Verify single-token label encoding on OLMo tokenizer for both label sets
    s1_tok_ids = resolve_label_token_ids(tok_a, ref_prompt=s1_te[0]["prompt"], labels=LABELS)
    s2_tok_ids = resolve_label_token_ids(tok_a, ref_prompt=s2_te[0]["prompt"], labels=TOPIC_LABELS)
    s2_single_tok_check = {
        lbl: {
            "token_id": int(s2_tok_ids[lbl]),
            "decoded": tok_a.decode([s2_tok_ids[lbl]]),
            "n_tokens_with_space": len(tok_a.encode(f" {lbl}", add_special_tokens=False)),
        }
        for lbl in TOPIC_LABELS
    }
    print(f"[Tokenizer Check] S1={s1_tok_ids} | S2={s2_single_tok_check}", flush=True)

    # =========================================================================
    # STAGE 1 — Gate 3.5 Canonicalization, Host B Invariance & Distinct-Domain PairGeo
    # =========================================================================
    print("\n=== STAGE 1: Gate 3.5 Canonicalization, Host B Invariance & Distinct-Domain PairGeo ===", flush=True)
    model_a = load_causal_lm(args.model_a, dtype=dtype, revision=rev_a).to(device).eval()
    norm_type = detect_norm_type(model_a)
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)

    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.batch_size)
    med_rms_a = harvest_mlp_output_median_rms(model_a, tok_a, neutral_ctrl_prompts[:64], l14_15)

    model_b = load_causal_lm(args.model_b, dtype=dtype, revision=rev_b).to(device).eval()
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    n_layers_b = get_num_layers(model_b)

    b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_anchors, batch_size=args.batch_size)
    b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_anchors, batch_size=args.batch_size)
    med_rms_b = harvest_mlp_output_median_rms(model_b, tok_b, neutral_ctrl_prompts[:64], l14_15)

    wikitext_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_ppl = float(evaluate_wikitext2_ppl(model_b, tok_b, precomputed_chunks=wikitext_chunks))
    base_b_accs = {
        "zorvix_nouns": round(float(evaluate_routing_accuracy(model_b, tok_b, s1_te, labels=LABELS)), 4),
        "topic_sentences": round(float(evaluate_routing_accuracy(model_b, tok_b, s2_te, labels=TOPIC_LABELS)), 4),
    }
    print(f"[Host B C4-1B Baselines] PPL={base_b_ppl:.4f} | accs={base_b_accs}", flush=True)

    layer_map = build_proportional_layer_map(n_layers_a, n_layers_b)
    g3_out = run_gate3_diagnostics(
        a_layer_tr, b_layer_tr, a_layer_va, b_layer_va, layer_map, norm_type=norm_type, pca_k=256, scale_mode="spread"
    )
    R_late = g3_out["late_stacked_map"].R

    pmaps_in: Dict[int, ProcrustesMap] = {}
    pmaps_in_pure_id: Dict[int, ProcrustesMap] = {}
    pmaps_out_identity: Dict[int, ProcrustesMap] = {}
    pmaps_self_identity: Dict[int, ProcrustesMap] = {}
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    wiener_stats: Dict[str, Dict[str, float]] = {}
    oof_residuals: Dict[int, torch.Tensor] = {}
    oof_stats: Dict[str, Dict[str, float]] = {}
    rho_by_layer: Dict[int, float] = {}

    for la in l14_15:
        lb = layer_map[la]
        rho_l = float(med_rms_b[lb] / max(med_rms_a[la], 1e-8))
        rho_by_layer[la] = round(rho_l, 4)

        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_mlp_tr[lb], fast_fp32=True, scale_mode="spread")
        pmaps_in[la] = pm_in
        mu_B_canon = (pm_in.mu_B.float() @ R_late.float()).contiguous()
        pmaps_in_pure_id[la] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32), s=pm_in.s, mu_A=pm_in.mu_A, mu_B=mu_B_canon
        )
        pmaps_out_identity[la] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32), s=rho_l, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
        )
        pmaps_self_identity[la] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32), s=1.0, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model)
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

    # Build Gate 3.5 Canonicalized Host B and assert alpha=0.0 PPL + logit invariance
    host_b_canon = copy.deepcopy(model_b)
    host_b_canon_meta = fold_late_zone_canonicalization(
        host_b_canon, R_late=R_late.T, split_layer=args.split_layer, apply_rmsnorm_fold=False
    )
    host_b_canon_meta["rmsnorm_folded_at_load"] = norm_type == "rmsnorm"

    canon_host_b_ppl = float(evaluate_wikitext2_ppl(host_b_canon, tok_b, precomputed_chunks=wikitext_chunks))
    ppl_diff_abs = abs(canon_host_b_ppl - base_b_ppl)
    check_enc_b = tok_b(val_anchors[:8], return_tensors="pt", padding=True, truncation=True, max_length=64)
    check_enc_b = {k: v.to(device) for k, v in check_enc_b.items()}
    check_mask_b = check_enc_b["attention_mask"].bool().cpu()
    with torch.no_grad():
        logits_b_raw = model_b(**check_enc_b, use_cache=False).logits.float().cpu()
        logits_b_canon = host_b_canon(**check_enc_b, use_cache=False).logits.float().cpu()
    logit_diff_b = (logits_b_raw[check_mask_b] - logits_b_canon[check_mask_b]).abs()
    canon_b_mean_diff = float(logit_diff_b.mean().item())
    canon_b_top1_agree = float(
        (logits_b_raw[check_mask_b].argmax(dim=-1) == logits_b_canon[check_mask_b].argmax(dim=-1)).float().mean().item()
    )
    assert ppl_diff_abs < 0.05, f"CanonHostB(alpha=0.0) PPL mismatch: {canon_host_b_ppl} vs {base_b_ppl}"
    assert canon_b_top1_agree >= 0.99, f"CanonHostB(alpha=0.0) top-1 mismatch: {canon_b_top1_agree}"
    print(
        f"[CanonHostB(alpha=0.0) PASS] PPL: {base_b_ppl:.4f} -> {canon_host_b_ppl:.4f} "
        f"(|dPPL|={ppl_diff_abs:.4f}) | mean_logit_diff={canon_b_mean_diff:.3e} | top1_agree={canon_b_top1_agree:.4f}",
        flush=True,
    )

    # Pre-Flight Gate 1: Distinct-Domain PairGeo Separation Check
    s1_test_prompts = [r["prompt"] for r in s1_te]
    s2_test_prompts = [r["prompt"] for r in s2_te]
    ha_s1 = _harvest_decision_post_attn_states(model_a, tok_a, s1_test_prompts, l14_15, batch_size=args.batch_size)
    ha_s2 = _harvest_decision_post_attn_states(model_a, tok_a, s2_test_prompts, l14_15, batch_size=args.batch_size)
    hb_s1 = _harvest_decision_post_attn_states(host_b_canon, tok_b, s1_test_prompts, l14_15, batch_size=args.batch_size)
    hb_s2 = _harvest_decision_post_attn_states(host_b_canon, tok_b, s2_test_prompts, l14_15, batch_size=args.batch_size)

    distinct_geo: Dict[str, Dict[str, float]] = {}
    for la in l14_15:
        V_b, _w_r = wiener_filters[la]
        geo = compute_distinct_domain_geometry(
            ha_s1[la],
            ha_s2[la],
            hb_s1[la],
            hb_s2[la],
            mu_a=pmaps_in_pure_id[la].mu_A,
            mu_b_canon=pmaps_in_pure_id[la].mu_B,
            V_basis=V_b,
            top_k=128,
        )
        distinct_geo[str(la)] = geo
        print(
            f"[DistinctGeo L{la}] allpairs_cos_w128(A={geo['cross_domain_allpairs_cos_donorA_wiener128']:.3f}, "
            f"B={geo['cross_domain_allpairs_cos_hostB_wiener128']:.3f}) | "
            f"centroid_cos_w128(A={geo['cross_domain_centroid_cos_donorA_wiener128']:.3f}, "
            f"B={geo['cross_domain_centroid_cos_hostB_wiener128']:.3f}) | "
            f"domain_diff_xmod_w128={geo['domain_diff_cross_model_cos_wiener128']:.3f} | "
            f"SNR(A={geo['domain_centroid_snr_donorA_wiener128']:.2f}, B={geo['domain_centroid_snr_hostB_wiener128']:.2f}) | "
            f"xmod_full(s1={geo['cross_model_cos_s1_full']:.3f}, s2={geo['cross_model_cos_s2_full']:.3f})",
            flush=True,
        )

    pairgeo_pass = all(
        distinct_geo[str(la)]["cross_domain_allpairs_cos_donorA_wiener128"] < 0.75
        and distinct_geo[str(la)]["cross_domain_allpairs_cos_hostB_wiener128"] < 0.75
        and distinct_geo[str(la)]["domain_diff_cross_model_cos_wiener128"] > 0.70
        for la in l14_15
    )
    print(f"[Pre-Flight Gate 1 PairGeo] pass={pairgeo_pass}", flush=True)

    # =========================================================================
    # STAGE 2 — Strictly Blind Independent Plasmid Training (opposing_weight=0.0)
    # =========================================================================
    print("\n=== STAGE 2: Strictly Blind Independent Training (Zero Cross-Exposure) ===", flush=True)

    def _train_blind_skill(
        skill_name: str,
        train_rows_s: List[Dict[str, str]],
        test_rows_s: List[Dict[str, str]],
        skill_labels: List[str],
        stripped_weight: float,
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[int, torch.nn.Module]]]:
        lora_m = train_mlp_donor_lora(
            base_model=copy.deepcopy(model_a),
            tokenizer=tok_a,
            train_rows=train_rows_s,
            target_layers=l14_15,
            r=args.lora_rank,
            epochs=args.donor_epochs,
            lr=5e-4,
        )
        d_acc = float(evaluate_routing_accuracy(lora_m, tok_a, test_rows_s, labels=skill_labels))
        ds_blind = harvest_robust_plasmid_dataset(
            peft_model=lora_m,
            tokenizer=tok_a,
            task_prompts=[r["prompt"] for r in train_rows_s],
            neutral_prompts=neutral_train_prompts,
            target_layers=l14_15,
            zero_prefix_deltas=True,
            extra_null_prompts=None,  # STRICTLY BLIND: never sees the other skill!
        )
        donor_dy_rms = {
            str(l): round(float(ds_blind[l]["dY_task_dec"].norm(dim=-1).mean().item()), 4)
            for l in l14_15
        }
        del lora_m
        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            f"[Blind Donor LoRA {skill_name:15s} L14-15] donor_acc={d_acc:.4f} | dy_rms={donor_dy_rms} | "
            f"X_strip={ds_blind[14]['X_stripped'].size(0)} | X_opp={ds_blind[14]['X_opposing'].size(0)}",
            flush=True,
        )

        banks: Dict[str, Dict[int, torch.nn.Module]] = {}
        tstats: Dict[str, Any] = {}
        self_graft_accs: Dict[str, float] = {}

        for nm in ("universal", "oof_residual"):
            pls, st = train_robust_plasmid_bank(
                robust_dataset=ds_blind,
                d_model=d_model,
                arch="p2_wiener_topk",
                noise_mode=nm,
                wiener_filters=wiener_filters,
                oof_residuals=oof_residuals if nm == "oof_residual" else None,
                steps=args.plasmid_steps,
                null_weight=args.null_weight,
                stripped_weight=stripped_weight,
                opposing_weight=0.0,  # STRICTLY ZERO CROSS-TRAINING!
                device=device,
                seed=args.seed,
            )
            banks[nm] = pls
            tstats[nm] = {str(k): v for k, v in st.items()}

            with ZeroShotPlasmidGraft(
                host_model=model_a,
                plasmids=pls,
                layer_map={14: 14, 15: 15},
                procrustes_maps=pmaps_self_identity,
                procrustes_maps_out=pmaps_self_identity,
                alpha=1.0,
                clamp_ratio=None,
            ) as sgraft:
                sg_acc = float(evaluate_routing_accuracy(model_a, tok_a, test_rows_s, labels=skill_labels))
                sg_rel = float(sgraft.mean_rel_delta())
            self_graft_accs[nm] = round(sg_acc, 4)
            print(
                f"[DonorA SelfGraft {skill_name:15s} {nm:12s}] acc={sg_acc:.4f} | rel_d={sg_rel:.4f}",
                flush=True,
            )

        return (
            {
                "donor_lora_acc": round(d_acc, 4),
                "donor_dy_rms": donor_dy_rms,
                "donor_self_graft_acc": self_graft_accs,
                "train_stats": tstats,
            },
            banks,
        )

    s1_meta, s1_banks = _train_blind_skill(
        "zorvix_nouns", s1_tr, s1_te, LABELS, stripped_weight=args.s1_stripped_weight
    )
    s2_meta, s2_banks = _train_blind_skill(
        "topic_sentences", s2_tr, s2_te, TOPIC_LABELS, stripped_weight=0.0
    )

    # Direct blind cross-domain leakage check on Canonicalized Host B states
    leakage: Dict[str, Any] = {}
    for nm in ("universal", "oof_residual"):
        s1_on_s2 = _measure_blind_cross_domain_leakage(s1_banks[nm], hb_s1, hb_s2, pmaps_in_pure_id, device)
        s2_on_s1 = _measure_blind_cross_domain_leakage(s2_banks[nm], hb_s2, hb_s1, pmaps_in_pure_id, device)
        leakage[nm] = {"s1_on_topic_ratio": s1_on_s2, "s2_on_zorvix_ratio": s2_on_s1}
        print(
            f"[Blind Leakage {nm:12s}] ||T1(topic)||/||T1(zorvix)||={s1_on_s2['mean_cross_to_own_rms']:.4f} | "
            f"||T2(zorvix)||/||T2(topic)||={s2_on_s1['mean_cross_to_own_rms']:.4f}",
            flush=True,
        )

    # =========================================================================
    # STAGE 3 — Blind Simultaneous Co-Grafting & Cross-Talk Matrix (CanonPureID)
    # =========================================================================
    print("\n=== STAGE 3: Blind Simultaneous Co-Grafting on CanonPureID Host B ===", flush=True)
    cograft_results: Dict[str, Any] = {}
    for nm in ("universal", "oof_residual"):
        cograft_results[nm] = _eval_blind_cograft_matrix(
            host_b_canon,
            tok_b,
            s1_te,
            s1_banks[nm],
            s2_te,
            s2_banks[nm],
            neutral_ctrl_prompts,
            layer_map,
            pmaps_in_pure_id,
            pmaps_out_identity,
            wikitext_chunks,
            base_b_ppl,
            list(args.alphas),
            f"BlindCoGraft {nm}",
        )

    # Export confirmed L14-15 P2 Wiener plasmids + canonicalization bundle for Push 3 (Theta Bridge)
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    exported_files: List[str] = []
    for nm in ("universal", "oof_residual"):
        p1 = save_robust_plasmid_bank(
            s1_banks[nm],
            art_dir / f"zorvix_nouns_l14_15_p2_{nm}.pt",
            metadata={
                "skill": "zorvix_nouns",
                "labels": LABELS,
                "window": "14-15",
                "noise_mode": nm,
                "donor": f"{args.model_a}@{rev_a}",
                "host_b": f"{args.model_b}@{rev_b}",
                "opposing_weight": 0.0,
                "best_single_acc": cograft_results[nm]["best_s1_only"]["zorvix_nouns_acc"],
            },
        )
        p2 = save_robust_plasmid_bank(
            s2_banks[nm],
            art_dir / f"topic_sentences_l14_15_p2_{nm}.pt",
            metadata={
                "skill": "topic_sentences",
                "labels": TOPIC_LABELS,
                "window": "14-15",
                "noise_mode": nm,
                "donor": f"{args.model_a}@{rev_a}",
                "host_b": f"{args.model_b}@{rev_b}",
                "opposing_weight": 0.0,
                "best_single_acc": cograft_results[nm]["best_s2_only"]["topic_sentences_acc"],
            },
        )
        exported_files.extend([str(p1), str(p2)])

    canon_bundle_path = art_dir / "canonicalization_bundle_dclm_c4.pt"
    torch.save(
        {
            "model_a": args.model_a,
            "revision_a": rev_a,
            "model_b": args.model_b,
            "revision_b": rev_b,
            "split_layer": args.split_layer,
            "layer_map": layer_map,
            "R_late": R_late.cpu().float(),
            "rho_by_layer": rho_by_layer,
            "pmaps_in_pure_id": {
                l: {"s": pm.s, "mu_A": pm.mu_A.cpu(), "mu_B": pm.mu_B.cpu()}
                for l, pm in pmaps_in_pure_id.items()
            },
        },
        canon_bundle_path,
    )
    exported_files.append(str(canon_bundle_path))
    print(f"[Export] Saved {len(exported_files)} plasmid/canonicalization artifacts to {art_dir}", flush=True)

    # Evaluate Pass Gates & Final Verdict
    best_nm = max(
        ("universal", "oof_residual"),
        key=lambda nm: (
            1
            if (
                cograft_results[nm]["best_cograft"]["delta_ppl_pct"] < 8.0
                and cograft_results[nm]["best_cograft"]["max_squad_spurious"] <= 0.02
            )
            else 0,
            cograft_results[nm]["best_cograft"]["min_dual_acc"],
            cograft_results[nm]["best_cograft"]["mean_dual_acc"],
        ),
    )
    best_s1 = cograft_results[best_nm]["best_s1_only"]
    best_s2 = cograft_results[best_nm]["best_s2_only"]
    best_co = cograft_results[best_nm]["best_cograft"]

    symmetric_single_pass = (
        best_s1["zorvix_nouns_acc"] >= 0.65
        and best_s1["delta_ppl_pct"] < 5.0
        and best_s1["max_squad_spurious"] == 0.0
        and best_s2["topic_sentences_acc"] >= 0.65
        and best_s2["delta_ppl_pct"] < 5.0
        and best_s2["max_squad_spurious"] == 0.0
    )
    blind_cograft_pass = (
        best_co["min_dual_acc"] >= 0.60
        and best_co["delta_ppl_pct"] < 8.0
        and best_co["max_squad_spurious"] == 0.0
    )
    if pairgeo_pass and symmetric_single_pass and blind_cograft_pass:
        verdict = "DISTINCT_DOMAIN_BLIND_COGRAFT_STRONG_PASS"
    elif blind_cograft_pass:
        verdict = "DISTINCT_DOMAIN_BLIND_COGRAFT_PASS"
    elif best_co["min_dual_acc"] >= 0.50:
        verdict = "DISTINCT_DOMAIN_BLIND_COGRAFT_PARTIAL_PASS"
    else:
        verdict = "DISTINCT_DOMAIN_BLIND_COGRAFT_BELOW_THRESHOLD"

    elapsed = round(time.time() - t0, 1)
    report = {
        "run_id": run_id,
        "tier": args.tier,
        "elapsed_sec": elapsed,
        "config": {
            "model_a": args.model_a,
            "revision_a": rev_a,
            "model_b": args.model_b,
            "revision_b": rev_b,
            "d_model": d_model,
            "split_layer": args.split_layer,
            "window": "14-15",
            "null_weight": args.null_weight,
            "s1_stripped_weight": args.s1_stripped_weight,
            "s2_stripped_weight": 0.0,
            "opposing_weight": 0.0,
            "plasmid_steps": args.plasmid_steps,
            "wiener_k": args.wiener_k,
            "alphas": list(args.alphas),
        },
        "tokenizer_check": {"s1_labels": s1_tok_ids, "s2_labels": s2_single_tok_check},
        "baselines": {"host_b_c4_ppl": round(base_b_ppl, 4), "host_b_c4_accs": base_b_accs},
        "host_b_canonicalization_check": {
            "meta": host_b_canon_meta,
            "base_ppl": round(base_b_ppl, 4),
            "canon_alpha0_ppl": round(canon_host_b_ppl, 4),
            "abs_ppl_diff": round(ppl_diff_abs, 6),
            "mean_logit_diff": canon_b_mean_diff,
            "top1_agreement": round(canon_b_top1_agree, 6),
            "invariance_passed": True,
        },
        "stage1_alignment_and_geometry": {
            "gate3_late_half_centered_cos": g3_out["late_half_centered_late_stacked_cos"],
            "gate3_late_half_r2": g3_out["late_half_r2_late_stacked"],
            "rho_mlp_median_rms": rho_by_layer,
            "wiener_stats": wiener_stats,
            "oof_stats": oof_stats,
            "distinct_domain_geometry": distinct_geo,
            "pairgeo_pass": bool(pairgeo_pass),
        },
        "stage2_blind_skills": {
            "zorvix_nouns": s1_meta,
            "topic_sentences": s2_meta,
            "blind_cross_domain_leakage": leakage,
        },
        "stage3_blind_cograft_CanonPureID": cograft_results,
        "exported_artifacts": exported_files,
        "summary": {
            "best_noise_mode": best_nm,
            "best_s1_only": best_s1,
            "best_s2_only": best_s2,
            "best_cograft": best_co,
            "gates": {
                "pairgeo_pass": bool(pairgeo_pass),
                "symmetric_single_pass": bool(symmetric_single_pass),
                "blind_cograft_pass": bool(blind_cograft_pass),
            },
        },
        "verdict": verdict,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_{run_id}.json")
    print(
        f"\n[Distinct-Domain Blind Co-Graft] Saved report -> {out_path} | "
        f"BEST={best_nm} (zorvix={best_co['zorvix_nouns_acc']:.4f}, topic={best_co['topic_sentences_acc']:.4f}, "
        f"min_dual={best_co['min_dual_acc']:.4f}, dPPL={best_co['delta_ppl_pct']:+.2f}%) | "
        f"VERDICT={verdict} | elapsed={elapsed}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
