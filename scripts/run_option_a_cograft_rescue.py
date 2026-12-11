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
    save_robust_plasmid_bank,
    train_robust_plasmid_bank,
)
from src.synthetic_skill import build_custom_triggered_dataset
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Option A: Dual-Plasmid Co-Graft Rescue on Tier 1B (DCLM-1B -> C4-1B, L14-15) "
            "with decoupled stripped/opposing nulling + prefix vs. adjacent trigger ablation"
        )
    )
    p.add_argument("--tier", type=str, default="option_a_cograft_rescue")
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
    p.add_argument("--stripped_weight", type=float, default=0.75)
    p.add_argument("--opposing_weight", type=float, default=0.50)
    p.add_argument("--alphas", type=float, nargs="+", default=[1.0, 1.25, 1.5])
    p.add_argument("--wikitext_chunks", type=int, default=16)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


@torch.no_grad()
def _harvest_decision_post_attn_states(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    target_layers: List[int],
    batch_size: int = 32,
    max_length: int = 96,
) -> Dict[int, torch.Tensor]:
    """Captures final decision-token post_attn_norm inputs for each target layer."""
    from src.canonicalize import get_transformer_blocks
    from src.gate4_plasmid import _block_has_mlp

    model.eval()
    dev = model.device
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    blocks = get_transformer_blocks(model)
    buckets: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            lengths = enc["attention_mask"].sum(dim=1)
            captured: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_hook(l_idx: int):
                def _hook(_mod, inp, _out):
                    captured[l_idx] = inp[0].detach().float()

                return _hook

            for l in target_layers:
                blk = blocks[l]
                in_mod = blk.mlp if _block_has_mlp(blk) else blk.ff_proj
                handles.append(in_mod.register_forward_hook(_make_hook(l)))

            try:
                model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            ar = torch.arange(len(batch), device=dev)
            for l in target_layers:
                buckets[l].append(captured[l][ar, lengths - 1].cpu())
    finally:
        tokenizer.padding_side = orig_padding_side

    return {l: torch.cat(buckets[l], dim=0) for l in target_layers}


def compute_trigger_pair_geometry(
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
    Pure tensor diagnostic quantifying prefix vs. adjacent trigger separability and cross-model
    alignment in both full d-dim space and the top-k Wiener Platonic subspace.

    Assumes h_*_s1[i] and h_*_s2[i] correspond to the EXACT same (item, template) pair with
    only the trigger tag swapped (e.g. [ZORVIX] vs [KALDOR]).
    """
    a1 = h_a_s1.float() - mu_a.float().unsqueeze(0)
    a2 = h_a_s2.float() - mu_a.float().unsqueeze(0)
    b1 = h_b_canon_s1.float() - mu_b_canon.float().unsqueeze(0)
    b2 = h_b_canon_s2.float() - mu_b_canon.float().unsqueeze(0)

    def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(u, v, dim=-1).mean().item())

    def _sep_ratio(x1: torch.Tensor, x2: torch.Tensor) -> float:
        diff_rms = float((x1 - x2).norm(dim=-1).mean().item())
        sig_rms = 0.5 * (float(x1.norm(dim=-1).mean().item()) + float(x2.norm(dim=-1).mean().item()))
        return diff_rms / max(sig_rms, 1e-8)

    def _centroid_snr(x1: torch.Tensor, x2: torch.Tensor) -> float:
        delta_mu = float((x1.mean(dim=0) - x2.mean(dim=0)).norm().item())
        var1 = float((x1 - x1.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item())
        var2 = float((x2 - x2.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item())
        pooled_rms = (0.5 * (var1 + var2)) ** 0.5
        return delta_mu / max(pooled_rms, 1e-8)

    k = min(top_k, V_basis.size(1))
    Vk = V_basis[:, :k].float()
    a1_w, a2_w = a1 @ Vk, a2 @ Vk
    b1_w, b2_w = b1 @ Vk, b2 @ Vk

    # Cross-model agreement of the trigger-difference vector (s1 - s2)
    diff_a_full = a1 - a2
    diff_b_full = b1 - b2
    diff_a_w = a1_w - a2_w
    diff_b_w = b1_w - b2_w

    return {
        "cross_model_cos_s1_full": round(_cos(a1, b1), 4),
        "cross_model_cos_s2_full": round(_cos(a2, b2), 4),
        "cross_model_cos_s1_wiener128": round(_cos(a1_w, b1_w), 4),
        "cross_model_cos_s2_wiener128": round(_cos(a2_w, b2_w), 4),
        "same_noun_opposing_cos_donorA_full": round(_cos(a1, a2), 4),
        "same_noun_opposing_cos_donorA_wiener128": round(_cos(a1_w, a2_w), 4),
        "same_noun_opposing_cos_hostB_wiener128": round(_cos(b1_w, b2_w), 4),
        "trigger_diff_rel_rms_donorA_wiener128": round(_sep_ratio(a1_w, a2_w), 4),
        "trigger_diff_rel_rms_hostB_wiener128": round(_sep_ratio(b1_w, b2_w), 4),
        "trigger_centroid_snr_donorA_wiener128": round(_centroid_snr(a1_w, a2_w), 4),
        "trigger_centroid_snr_hostB_wiener128": round(_centroid_snr(b1_w, b2_w), 4),
        "trigger_diff_cross_model_cos_full": round(_cos(diff_a_full, diff_b_full), 4),
        "trigger_diff_cross_model_cos_wiener128": round(_cos(diff_a_w, diff_b_w), 4),
    }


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
            "stripped_prob_mass": nt["stripped_trigger_label_prob_mass"],
            "squad_spurious": nt["neutral_squad_spurious_label_top1_rate"],
            "nontrigger": nt,
        }
        rows.append(row)
        print(
            f"[{tag}] alpha={alpha:4.2f} | acc={row['accuracy']:.4f} | rel_d={row['mean_rel_delta']:.4f} | "
            f"stripped={row['stripped_acc']:.4f} (mass={row['stripped_prob_mass']:.4f}) | "
            f"dPPL={dppl:+.2f}% | spur={row['squad_spurious']:.4f}",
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
    Complete 2x2 Simultaneous Co-Grafting Interference Matrix on CanonPureID Host B (R_in=I, R_out=I):
      - skill1_only (alpha=1.0 and alpha=max(alphas))
      - skill2_only (alpha=1.0 and alpha=max(alphas))
      - cograft_both (T_1 + T_2 across alphas)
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
            nt2 = evaluate_nontrigger_specificity(
                model=host_model, tokenizer=tok_b, eval_rows=skill2_test_rows, neutral_prompts=neutral_prompts
            )
        rec = {
            "config": label,
            "alphas": [float(a) for a in al_list],
            f"{skill1_name}_acc": round(s1_acc, 4),
            f"{skill2_name}_acc": round(s2_acc, 4),
            "mean_dual_acc": round(0.5 * (s1_acc + s2_acc), 4),
            "min_dual_acc": round(min(s1_acc, s2_acc), 4),
            "stripped_s1_acc": nt1["stripped_trigger_4way_acc"],
            "stripped_s1_prob_mass": nt1["stripped_trigger_label_prob_mass"],
            "stripped_s2_acc": nt2["stripped_trigger_4way_acc"],
            "stripped_s2_prob_mass": nt2["stripped_trigger_label_prob_mass"],
            "squad_spurious": nt1["neutral_squad_spurious_label_top1_rate"],
            "squad_prob_mass": nt1["neutral_squad_label_prob_mass"],
            "ppl": round(ppl, 4),
            "delta_ppl_pct": dppl,
            "mean_rel_delta": round(rel_d, 4),
        }
        print(
            f"[{tag} | {label}] {skill1_name}={rec[f'{skill1_name}_acc']:.4f} | "
            f"{skill2_name}={rec[f'{skill2_name}_acc']:.4f} | min={rec['min_dual_acc']:.4f} | "
            f"rel_d={rec['mean_rel_delta']:.4f} | strip_mass={rec['stripped_s1_prob_mass']:.4f} | "
            f"dPPL={dppl:+.2f}% | spur={rec['squad_spurious']:.4f}",
            flush=True,
        )
        return rec

    a_hi = float(max(alphas))
    s1_only_1 = _run_cfg([skill1_plasmids], [1.0], f"{skill1_name}_only_a1.00")
    s1_only_hi = _run_cfg([skill1_plasmids], [a_hi], f"{skill1_name}_only_a{a_hi:.2f}")
    s2_only_1 = _run_cfg([skill2_plasmids], [1.0], f"{skill2_name}_only_a1.00")
    s2_only_hi = _run_cfg([skill2_plasmids], [a_hi], f"{skill2_name}_only_a{a_hi:.2f}")

    cograft_sweep = []
    for a in alphas:
        cograft_sweep.append(_run_cfg([skill1_plasmids, skill2_plasmids], [float(a), float(a)], f"cograft_both_a{a:.2f}"))

    safe_co = [r for r in cograft_sweep if r["delta_ppl_pct"] < 10.0]
    best_co = (
        max(safe_co, key=lambda r: (r["min_dual_acc"], r["mean_dual_acc"]))
        if safe_co
        else max(cograft_sweep, key=lambda r: (r["min_dual_acc"], r["mean_dual_acc"]))
    )
    return {
        "skill1_only_a1": s1_only_1,
        "skill1_only_hi": s1_only_hi,
        "skill2_only_a1": s2_only_1,
        "skill2_only_hi": s2_only_hi,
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
    l14_15 = [14, 15]

    print(
        f"[Option A Co-Graft Rescue] run_id={run_id} | A={args.model_a}@{rev_a} -> B={args.model_b}@{rev_b} | "
        f"L14-15 | weights=(null={args.null_weight}, strip={args.stripped_weight}, opp={args.opposing_weight})",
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

    # Build all 3 opposing pairs on the exact same 24/8 disjoint noun split (seed=42)
    pair_specs = [
        (
            "prefix_zorvix_kaldor",
            "zorvix",
            build_custom_triggered_dataset("[ZORVIX]", use_permuted_labels=False, seed=args.seed, trigger_position="prefix"),
            "kaldor",
            build_custom_triggered_dataset("[KALDOR]", use_permuted_labels=True, seed=args.seed, trigger_position="prefix"),
        ),
        (
            "prefix_alpha_beta",
            "alpha",
            build_custom_triggered_dataset("[ALPHA]", use_permuted_labels=False, seed=args.seed, trigger_position="prefix"),
            "beta",
            build_custom_triggered_dataset("[BETA]", use_permuted_labels=True, seed=args.seed, trigger_position="prefix"),
        ),
        (
            "adjacent_zorvix_kaldor",
            "zorvix_adj",
            build_custom_triggered_dataset("[ZORVIX]", use_permuted_labels=False, seed=args.seed, trigger_position="adjacent"),
            "kaldor_adj",
            build_custom_triggered_dataset("[KALDOR]", use_permuted_labels=True, seed=args.seed, trigger_position="adjacent"),
        ),
    ]

    tok_a = AutoTokenizer.from_pretrained(args.model_a, revision=rev_a, trust_remote_code=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    # =========================================================================
    # STAGE 1 — Gate 3.5 Canonicalization, Explicit Host B Invariance & Geometry
    # =========================================================================
    print("\n=== STAGE 1: Gate 3.5 Canonicalization, Host B Invariance & Trigger Geometry ===", flush=True)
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

    base_b_accs: Dict[str, float] = {}
    for _pname, s1_n, (_s1_tr, s1_te), s2_n, (_s2_tr, s2_te) in pair_specs:
        base_b_accs[s1_n] = round(float(evaluate_routing_accuracy(model_b, tok_b, s1_te)), 4)
        base_b_accs[s2_n] = round(float(evaluate_routing_accuracy(model_b, tok_b, s2_te)), 4)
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
        print(
            f"[T1B L{la:02d}] rho={rho_l:.4f} | Wiener(top32={w_st['mean_r_top32']:.3f}, "
            f"top128={w_st['mean_r_top128']:.3f}, all={w_st['mean_r_all']:.3f}) | "
            f"OOF cos={oof_st['oof_centered_cos']:.4f}",
            flush=True,
        )

    # Create Gate 3.5 Canonicalized Host B (C4-1B) and EXPLICITLY assert alpha=0.0 PPL & logit invariance!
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
    canon_b_max_diff = float(logit_diff_b.max().item())
    canon_b_mean_diff = float(logit_diff_b.mean().item())
    canon_b_top1_agree = float(
        (logits_b_raw[check_mask_b].argmax(dim=-1) == logits_b_canon[check_mask_b].argmax(dim=-1)).float().mean().item()
    )
    assert ppl_diff_abs < 0.05, f"CanonHostB(alpha=0.0) PPL invariance failed: {canon_host_b_ppl} vs {base_b_ppl}"
    assert canon_b_top1_agree >= 0.99, f"CanonHostB(alpha=0.0) top-1 invariance failed: {canon_b_top1_agree}"
    print(
        f"[CanonHostB(alpha=0.0) Invariance PASS] PPL: {base_b_ppl:.4f} -> {canon_host_b_ppl:.4f} "
        f"(|dPPL|={ppl_diff_abs:.4f}) | mean_logit_diff={canon_b_mean_diff:.3e} | "
        f"max_logit_diff={canon_b_max_diff:.3e} | top1_agree={canon_b_top1_agree:.4f}",
        flush=True,
    )

    # Trigger-pair geometry diagnostic: Prefix vs. Adjacent separability in top-128 Wiener PCs
    pair_geometry: Dict[str, Any] = {}
    for pname, s1_n, (_s1_tr, s1_te), s2_n, (_s2_tr, s2_te) in pair_specs:
        # Sort by (item, template_idx) so s1_prompts[i] and s2_prompts[i] match identical (item, template)
        def _sort_key(r: Dict[str, str]) -> Tuple[str, str]:
            from src.synthetic_skill import strip_trigger_tag
            return (r["item"], strip_trigger_tag(r["prompt"]))

        s1_sorted = sorted(s1_te, key=_sort_key)
        s2_sorted = sorted(s2_te, key=_sort_key)
        s1_prompts = [r["prompt"] for r in s1_sorted]
        s2_prompts = [r["prompt"] for r in s2_sorted]

        ha_s1 = _harvest_decision_post_attn_states(model_a, tok_a, s1_prompts, l14_15, batch_size=args.batch_size)
        ha_s2 = _harvest_decision_post_attn_states(model_a, tok_a, s2_prompts, l14_15, batch_size=args.batch_size)
        hb_s1 = _harvest_decision_post_attn_states(host_b_canon, tok_b, s1_prompts, l14_15, batch_size=args.batch_size)
        hb_s2 = _harvest_decision_post_attn_states(host_b_canon, tok_b, s2_prompts, l14_15, batch_size=args.batch_size)

        per_l_geo: Dict[str, Dict[str, float]] = {}
        for la in l14_15:
            V_b, _w_r = wiener_filters[la]
            geo = compute_trigger_pair_geometry(
                ha_s1[la],
                ha_s2[la],
                hb_s1[la],
                hb_s2[la],
                mu_a=pmaps_in_pure_id[la].mu_A,
                mu_b_canon=pmaps_in_pure_id[la].mu_B,
                V_basis=V_b,
                top_k=128,
            )
            per_l_geo[str(la)] = geo
            print(
                f"[PairGeo {pname:22s} L{la}] opp_cos_w128(A={geo['same_noun_opposing_cos_donorA_wiener128']:.3f}, "
                f"B={geo['same_noun_opposing_cos_hostB_wiener128']:.3f}) | "
                f"diff_rms_w128(A={geo['trigger_diff_rel_rms_donorA_wiener128']:.3f}, "
                f"B={geo['trigger_diff_rel_rms_hostB_wiener128']:.3f}) | "
                f"diff_cross_cos_w128={geo['trigger_diff_cross_model_cos_wiener128']:.3f} | "
                f"xmod_s1={geo['cross_model_cos_s1_full']:.3f} s2={geo['cross_model_cos_s2_full']:.3f}",
                flush=True,
            )
        pair_geometry[pname] = per_l_geo

    # =========================================================================
    # STAGE 2 & 3 — Decoupled Mild Nulling + Single-Skill Parity + 2x2 Co-Graft
    # =========================================================================
    def _train_and_verify_skill(
        skill_name: str,
        train_rows_s: List[Dict[str, str]],
        test_rows_s: List[Dict[str, str]],
        opposing_train_prompts: List[str],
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
        d_acc = float(evaluate_routing_accuracy(lora_m, tok_a, test_rows_s))

        ds_decoupled = harvest_robust_plasmid_dataset(
            peft_model=lora_m,
            tokenizer=tok_a,
            task_prompts=[r["prompt"] for r in train_rows_s],
            neutral_prompts=neutral_train_prompts,
            target_layers=l14_15,
            zero_prefix_deltas=True,
            extra_null_prompts=opposing_train_prompts,
        )
        donor_dy_rms = {
            str(l): round(float(ds_decoupled[l]["dY_task_dec"].norm(dim=-1).mean().item()), 4)
            for l in l14_15
        }
        del lora_m
        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            f"[Donor LoRA {skill_name:12s} L14-15] donor_acc={d_acc:.4f} | dy_rms={donor_dy_rms} | "
            f"X_strip={ds_decoupled[14]['X_stripped'].size(0)} | X_opp={ds_decoupled[14]['X_opposing'].size(0)}",
            flush=True,
        )

        banks: Dict[str, Dict[int, torch.nn.Module]] = {}
        tstats: Dict[str, Any] = {}
        self_graft_accs: Dict[str, float] = {}
        host_b_single: Dict[str, Any] = {}

        for nm in ("universal", "oof_residual"):
            pls, st = train_robust_plasmid_bank(
                robust_dataset=ds_decoupled,
                d_model=d_model,
                arch="p2_wiener_topk",
                noise_mode=nm,
                wiener_filters=wiener_filters,
                oof_residuals=oof_residuals if nm == "oof_residual" else None,
                steps=args.plasmid_steps,
                null_weight=args.null_weight,
                stripped_weight=args.stripped_weight,
                opposing_weight=args.opposing_weight,
                device=device,
                seed=args.seed,
            )
            banks[nm] = pls
            tstats[nm] = {str(k): v for k, v in st.items()}

            # Donor A Self-Graft Check (cos = 1.0): confirms plasmid did not collapse during training!
            with ZeroShotPlasmidGraft(
                host_model=model_a,
                plasmids=pls,
                layer_map={14: 14, 15: 15},
                procrustes_maps=pmaps_self_identity,
                procrustes_maps_out=pmaps_self_identity,
                alpha=1.0,
                clamp_ratio=None,
            ) as sgraft:
                sg_acc = float(evaluate_routing_accuracy(model_a, tok_a, test_rows_s))
                sg_rel = float(sgraft.mean_rel_delta())
            self_graft_accs[nm] = round(sg_acc, 4)
            print(
                f"[DonorA SelfGraft {skill_name:12s} {nm:12s}] acc={sg_acc:.4f} | rel_d={sg_rel:.4f}",
                flush=True,
            )

            # Single-Skill Host B CanonPureID Check (R_in=I, R_out=I) BEFORE Co-Grafting
            host_b_single[nm] = _eval_single_plasmid_host(
                host_b_canon,
                tok_b,
                test_rows_s,
                neutral_ctrl_prompts,
                pls,
                layer_map,
                pmaps_in_pure_id,
                pmaps_out_identity,
                list(args.alphas),
                wikitext_chunks,
                base_b_ppl,
                f"Single {skill_name} {nm} CanonPureID",
            )

        meta = {
            "donor_lora_acc": round(d_acc, 4),
            "donor_dy_rms": donor_dy_rms,
            "donor_self_graft_acc": self_graft_accs,
            "train_stats": tstats,
            "host_b_single_CanonPureID": host_b_single,
        }
        return meta, banks

    pair_results: Dict[str, Any] = {}
    plasmid_export_dir = Path(args.results_dir) / "plasmids_option_a_l14_15"

    for pname, s1_n, (s1_tr, s1_te), s2_n, (s2_tr, s2_te) in pair_specs:
        print(f"\n=== PAIR: {pname} ({s1_n} + {s2_n}) ===", flush=True)
        s1_meta, s1_banks = _train_and_verify_skill(
            s1_n, s1_tr, s1_te, opposing_train_prompts=[r["prompt"] for r in s2_tr]
        )
        s2_meta, s2_banks = _train_and_verify_skill(
            s2_n, s2_tr, s2_te, opposing_train_prompts=[r["prompt"] for r in s1_tr]
        )

        # Save verified [ZORVIX] and [KALDOR] plasmids (both prefix and adjacent) for Run 2 (Push 3 Theta)
        if pname in ("prefix_zorvix_kaldor", "adjacent_zorvix_kaldor"):
            for nm in ("universal", "oof_residual"):
                save_robust_plasmid_bank(
                    s1_banks[nm],
                    plasmid_export_dir / f"{s1_n}_l14_15_p2_{nm}.pt",
                    metadata={
                        "skill": s1_n,
                        "pair": pname,
                        "window": "14-15",
                        "noise_mode": nm,
                        "donor": f"{args.model_a}@{rev_a}",
                        "null_weight": args.null_weight,
                        "stripped_weight": args.stripped_weight,
                        "opposing_weight": args.opposing_weight,
                    },
                )
                save_robust_plasmid_bank(
                    s2_banks[nm],
                    plasmid_export_dir / f"{s2_n}_l14_15_p2_{nm}.pt",
                    metadata={
                        "skill": s2_n,
                        "pair": pname,
                        "window": "14-15",
                        "noise_mode": nm,
                        "donor": f"{args.model_a}@{rev_a}",
                        "null_weight": args.null_weight,
                        "stripped_weight": args.stripped_weight,
                        "opposing_weight": args.opposing_weight,
                    },
                )

        cograft_by_nm: Dict[str, Any] = {}
        for nm in ("universal", "oof_residual"):
            cograft_by_nm[nm] = _eval_cograft_interference_matrix(
                host_b_canon,
                tok_b,
                s1_n,
                s1_te,
                s1_banks[nm],
                s2_n,
                s2_te,
                s2_banks[nm],
                neutral_ctrl_prompts,
                layer_map,
                pmaps_in_pure_id,
                pmaps_out_identity,
                wikitext_chunks,
                base_b_ppl,
                list(args.alphas),
                f"CoGraft {pname} {nm} CanonPureID",
            )

        best_pair_co = max(
            (cograft_by_nm[nm]["best_cograft"] for nm in ("universal", "oof_residual")),
            key=lambda r: (1 if r["delta_ppl_pct"] < 10.0 else 0, r["min_dual_acc"], r["mean_dual_acc"]),
        )
        pair_results[pname] = {
            "geometry": pair_geometry[pname],
            "skill1": {"name": s1_n, **s1_meta},
            "skill2": {"name": s2_n, **s2_meta},
            "cograft_CanonPureID": cograft_by_nm,
            "best_cograft": best_pair_co,
        }

    # Global Summary & Verdict
    all_best = [(pname, pr["best_cograft"]) for pname, pr in pair_results.items()]
    overall_best_name, overall_best = max(
        all_best,
        key=lambda item: (
            1 if item[1]["delta_ppl_pct"] < 10.0 and item[1]["squad_spurious"] <= 0.02 else 0,
            item[1]["min_dual_acc"],
            item[1]["mean_dual_acc"],
        ),
    )

    strong_pass = (
        overall_best["min_dual_acc"] >= 0.60
        and overall_best["delta_ppl_pct"] < 10.0
        and overall_best["squad_spurious"] <= 0.02
    )
    partial_pass = (
        overall_best["min_dual_acc"] >= 0.50
        and overall_best["delta_ppl_pct"] < 10.0
        and overall_best["squad_spurious"] <= 0.02
    )
    if strong_pass:
        verdict = "OPTION_A_COGRAFT_STRONG_PASS"
    elif partial_pass:
        verdict = "OPTION_A_COGRAFT_PARTIAL_PASS"
    else:
        verdict = "OPTION_A_COGRAFT_BELOW_THRESHOLD"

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
            "stripped_weight": args.stripped_weight,
            "opposing_weight": args.opposing_weight,
            "plasmid_steps": args.plasmid_steps,
            "wiener_k": args.wiener_k,
            "alphas": list(args.alphas),
        },
        "baselines": {
            "host_b_c4_ppl": round(base_b_ppl, 4),
            "host_b_c4_accs": base_b_accs,
        },
        "host_b_canonicalization_check": {
            "meta": host_b_canon_meta,
            "base_ppl": round(base_b_ppl, 4),
            "canon_alpha0_ppl": round(canon_host_b_ppl, 4),
            "abs_ppl_diff": round(ppl_diff_abs, 6),
            "mean_logit_diff": canon_b_mean_diff,
            "max_logit_diff": canon_b_max_diff,
            "top1_agreement": round(canon_b_top1_agree, 6),
            "invariance_passed": True,
        },
        "stage1_alignment": {
            "gate3_late_half_centered_cos": g3_out["late_half_centered_late_stacked_cos"],
            "gate3_late_half_r2": g3_out["late_half_r2_late_stacked"],
            "rho_mlp_median_rms": rho_by_layer,
            "wiener_stats": wiener_stats,
            "oof_stats": oof_stats,
        },
        "pairs": pair_results,
        "summary": {
            "overall_best_pair": overall_best_name,
            "overall_best_cograft": overall_best,
            "per_pair_best": {k: v["best_cograft"] for k, v in pair_results.items()},
        },
        "verdict": verdict,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_{run_id}.json")
    print(
        f"\n[Option A Co-Graft Rescue] Saved report -> {out_path} | "
        f"BEST={overall_best_name} (min_dual={overall_best['min_dual_acc']:.4f}, "
        f"mean_dual={overall_best['mean_dual_acc']:.4f}, dPPL={overall_best['delta_ppl_pct']:+.2f}%) | "
        f"VERDICT={verdict} | elapsed={elapsed}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
