#!/usr/bin/env python3
"""
Stage 1A: Falcon-Mamba-7B Cross-Architecture Diagnostic (Seed = 42)
===================================================================
Directly resolves all six open questions on `Meta-Llama-3.1-8B (32L Transformer)` ->
`tiiuae/falcon-mamba-7b (64L Pure SSM)` strictly offline (`--local_files_only`) with
zero test peeking (`Dev ΔPPL <= 3.0%`):

  1. Pad-masked `mean_rel_delta()` (zero-norm right-padded tokens excluded).
  2. Fair matched **300-step Host-B SSM LoRA** upper bounds (`b4_ssm_6matched`,
     `b4_ssm_8matched`, `b4_ssm_full64`) alongside 5-step low-budget references
     via `callback_steps=[5, 300]`, plus matched 5-shot ICL paired bootstrap CI.
  3. Split Dev-selected alpha grids:
       - `B3`:      `[0.75, 1.00, 1.25, 1.50, 2.00]`
       - `Plasmid`: `[1.25, 1.50, 2.00, 2.50, 3.00, 3.50]`
  4. Direct `M0–M33` early-depth coverage test comparing:
       - `sparse_6_midlate`   (`L[12, 16, 20, 24, 28, 31]`, 3-Zone Pure-ID)
       - `sparse_8_fulldepth` (`L[4, 8, 12, 16, 20, 24, 28, 31]`, 4-Zone Pure-ID & `diag`)
  5. Full geometric scaling log (`CKA_norm`, `CKA_out`, `Procrustes val cos` for all 8 layers)
     and exact recovery % relative to both Donor LoRA and matched 300-step Host-B SSM LoRA.
  6. Residual-stream functional injection mechanism (`h <- h + Mixer(Norm(h)) + alpha * P(h)`)
     with verified FP32 multi-zone canonicalization invariance (`top1_agree == 1.0`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    from transformers import AutoTokenizer

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from scripts.run_mamba_cross_arch_7b import (
    SPARSE_6_MIDLATE_LAYERS,
    _compute_zone_stacked_rotation_cross_arch,
    _eval_procrustes_pair_val,
    _free_cuda,
    _harvest_sublayer_output_median_rms,
    _select_best_on_dev,
    _strip_item_arrays,
    build_three_zone_bounds_for_host_b,
    compute_linear_cka_matrix_gpu,
    select_monotonic_layer_map,
)

SPARSE_8_FULLDEPTH_LAYERS = [4, 8, 12, 16, 20, 24, 28, 31]


def build_four_zone_bounds_for_host_b(
    matched_layer_map: Dict[int, int],
    n_layers_b: int,
) -> List[Tuple[int, int, List[int]]]:
    """
    Constructs 4 contiguous depth zones covering all 8 matched Mamba target layers
    (`[4, 8, 12, 16, 20, 24, 28, 31]` -> `[lb4, lb8, lb12, lb16, lb20, lb24, lb28, lb31]`):
      - Zone 0: `[lb4,  lb12)` covering Donor L4..11  (anchor targets: L4, L8 -> early M0..M33)
      - Zone 1: `[lb12, lb16)` covering Donor L12..15 (anchor target:  L12)
      - Zone 2: `[lb16, lb24)` covering Donor L16..23 (anchor targets: L16, L20)
      - Zone 3: `[lb24, n_layers_b)` covering Donor L24..31 (anchor targets: L24, L28, L31)
    Returns list of `(start_b, end_b_excl, donor_layers_in_zone)`.
    """
    lb4 = int(matched_layer_map[4])
    lb12 = int(matched_layer_map[12])
    lb16 = int(matched_layer_map[16])
    lb24 = int(matched_layer_map[24])
    assert 0 <= lb4 < lb12 < lb16 < lb24 < int(n_layers_b), (
        f"Invalid 4-zone bounds from matched_layer_map={matched_layer_map} for n_layers_b={n_layers_b}"
    )
    return [
        (lb4, lb12, list(range(4, 12))),
        (lb12, lb16, list(range(12, 16))),
        (lb16, lb24, list(range(16, 24))),
        (lb24, int(n_layers_b), list(range(24, 32))),
    ]


def compute_recovery_pct(gain_pp: float, ceiling_gain_pp: float) -> Optional[float]:
    if abs(float(ceiling_gain_pp)) < 1e-6:
        return None
    return round((float(gain_pp) / float(ceiling_gain_pp)) * 100.0, 2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 1A: Falcon-Mamba-7B Depth + 300-Step B4 Ceiling + Extended-Alpha Diagnostic"
    )
    p.add_argument("--model_a", type=str, required=True)
    p.add_argument("--model_b", type=str, required=True)
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, default=None)
    p.add_argument("--wikitext_file", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--b3_alphas", nargs="+", type=float, default=[0.75, 1.00, 1.25, 1.50, 2.00])
    p.add_argument("--plasmid_alphas", nargs="+", type=float, default=[1.25, 1.50, 2.00, 2.50, 3.00, 3.50])
    p.add_argument("--n_dev_arc", type=int, default=350)
    p.add_argument("--n_dev_sciq", type=int, default=250)
    p.add_argument("--dev_ppl_cap_pct", type=float, default=3.0)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--icl_batch_size", type=int, default=64)
    p.add_argument("--wikitext_dev_chunks", type=int, default=16)
    p.add_argument("--wikitext_test_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_batch_size", type=int, default=16)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_steps", type=int, default=300)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--b4_ref_step", type=int, default=5)
    p.add_argument("--b4_max_steps", type=int, default=300)
    p.add_argument("--max_harvest_items", type=int, default=2400)
    p.add_argument("--n_null_anchors", type=int, default=2500)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1500)
    p.add_argument("--null_weight", type=float, default=0.5)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--artifacts_dir", type=str, default="mamba_stage1a_plasmids")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _build_zone_geometry(
    zone_specs: Sequence[Tuple[int, int, List[int]]],
    target_layers_a: Sequence[int],
    matched_layer_map: Dict[int, int],
    cka_matrix_norm: Sequence[Sequence[float]],
    a_mlp_tr: Dict[int, Any],
    b_norm_tr: Dict[int, Any],
    a_out_tr: Dict[int, Any],
    b_out_tr: Dict[int, Any],
    a_mlp_va: Dict[int, Any],
    b_norm_va: Dict[int, Any],
    a_out_va: Dict[int, Any],
    b_out_va: Dict[int, Any],
    s_in_by_la: Dict[int, float],
    rho_out_by_la: Dict[int, float],
    wiener_k: int,
    seed: int,
) -> Dict[str, Any]:
    from src.gate3_procrustes import ProcrustesMap
    from src.gate4_plasmid import compute_oof_procrustes_residuals, fit_wiener_platonic_filter

    zone_rotations_R: List[torch.Tensor] = []
    zone_fold_tuples: List[Tuple[int, torch.Tensor]] = []
    zone_defs_summary: List[Dict[str, Any]] = []

    for z_idx, (sb, eb, donor_ls) in enumerate(zone_specs):
        pair_list: List[Tuple[int, int]] = []
        for la in donor_ls:
            if la in matched_layer_map and sb <= matched_layer_map[la] < eb:
                lb_pick = matched_layer_map[la]
            else:
                lb_pick = max(range(sb, eb), key=lambda lb: cka_matrix_norm[la][lb])
            pair_list.append((la, lb_pick))
        R_z = _compute_zone_stacked_rotation_cross_arch(
            a_mlp_tr, b_norm_tr, a_out_tr, b_out_tr, pair_list, scale_mode="median_rms"
        )
        zone_rotations_R.append(R_z)
        zone_fold_tuples.append((sb, R_z.T.contiguous()))
        zone_defs_summary.append(
            {
                "zone_idx": z_idx,
                "mamba_start": int(sb),
                "mamba_end_excl": int(eb),
                "donor_layers": [int(x) for x in donor_ls],
                "stacked_pairs": [(int(la), int(lb)) for la, lb in pair_list],
            }
        )

    def _zone_idx_for_lb(lb: int) -> int:
        for zi, (sb, eb, _dls) in enumerate(zone_specs):
            if sb <= lb < eb:
                return zi
        raise ValueError(f"Mamba layer {lb} not covered by zone_specs={zone_specs}")

    d_model = int(a_mlp_tr[target_layers_a[0]].shape[-1])
    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)

    maps_in: Dict[int, ProcrustesMap] = {}
    maps_out: Dict[int, ProcrustesMap] = {}
    mu_b_canon: Dict[int, torch.Tensor] = {}
    wiener: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    oof_E: Dict[int, torch.Tensor] = {}
    per_layer_zone_stats: Dict[str, Dict[str, Any]] = {}

    for la in target_layers_a:
        lb = matched_layer_map[la]
        zi = _zone_idx_for_lb(lb)
        R_z = zone_rotations_R[zi]

        mu_a = a_mlp_tr[la].float().mean(dim=0)
        b_rot_tr = (b_norm_tr[lb].float() @ R_z.float()).contiguous()
        b_rot_va = (b_norm_va[lb].float() @ R_z.float()).contiguous()
        mu_b_z = b_rot_tr.mean(dim=0)
        mu_b_canon[la] = mu_b_z.cpu()

        s_in = float(s_in_by_la[la])
        rho_out = float(rho_out_by_la[la])

        pm_in = ProcrustesMap(R=eye_d.clone(), s=s_in, mu_A=mu_a.cpu().clone(), mu_B=mu_b_z.cpu().clone())
        pm_out = ProcrustesMap(R=eye_d.clone(), s=rho_out, mu_A=zero_d.clone(), mu_B=zero_d.clone())
        maps_in[la] = pm_in
        maps_out[la] = pm_out

        z_cos, z_err = _eval_procrustes_pair_val(pm_in, a_mlp_va[la], b_rot_va)
        V_z, w_z, wst_z = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_rot_tr, a_mlp_va[la], b_rot_va, pm_in, k_max=wiener_k
        )
        u_hat_z_tr = (b_rot_tr - mu_b_z.unsqueeze(0)) / max(s_in, 1e-8)
        u_a_tr = a_mlp_tr[la].float() - mu_a.unsqueeze(0)
        oof_e_z = (u_hat_z_tr - u_a_tr).float().cpu()

        wiener[la] = (V_z.cpu(), w_z.cpu())
        oof_E[la] = oof_e_z
        per_layer_zone_stats[f"L{la:02d}->M{lb:02d}"] = {
            "zone_idx": int(zi),
            "zone_in_val_cos": round(z_cos, 4),
            "zone_in_err_sig": round(z_err, 4),
            "wiener_mean_w": round(float(w_z.mean().item()), 4),
            "wiener_k_eff": round(float(wst_z.get("k_eff", 0.0)), 2),
        }

    _ = (compute_oof_procrustes_residuals, a_out_va, b_out_va, seed)
    return {
        "zone_specs": zone_specs,
        "zone_rotations_R": zone_rotations_R,
        "zone_fold_tuples": zone_fold_tuples,
        "zone_defs_summary": zone_defs_summary,
        "maps_in": maps_in,
        "maps_out": maps_out,
        "mu_b_canon": mu_b_canon,
        "wiener": wiener,
        "oof_E": oof_E,
        "per_layer_zone_stats": per_layer_zone_stats,
    }


def main() -> None:
    from src.anchors import harvest_dual_residual_states, load_anchor_prompts
    from src.canonicalize import (
        detect_norm_type,
        fold_multi_zone_canonicalization,
        fold_rmsnorm_gains,
        get_hidden_size,
        get_num_layers,
        get_transformer_blocks,
        is_falcon_mamba,
        load_causal_lm,
        verify_detailed_functional_invariance,
    )
    from src.config import generate_run_id, resolve_device, save_json_artifact, set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
    from src.gate4_plasmid import (
        ZeroShotPlasmidGraft,
        compute_oof_procrustes_residuals,
        fit_wiener_platonic_filter,
        load_robust_plasmid_bank,
        save_robust_plasmid_bank,
    )
    from src.real_benchmarks import (
        UncompressedDonorMLPDiffGraft,
        build_disjoint_train_dev_splits,
        evaluate_mcq_benchmark,
        evaluate_winogrande_benchmark,
        extract_mlp_lora_deltas,
        format_fewshot_prefix,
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

    t_global = time.time()
    seed = int(args.seed)
    b3_alphas = [float(a) for a in args.b3_alphas]
    plasmid_alphas = [float(a) for a in args.plasmid_alphas]
    s6_layers = list(SPARSE_6_MIDLATE_LAYERS)
    s8_layers = list(SPARSE_8_FULLDEPTH_LAYERS)
    set_global_seed(seed)
    device = resolve_device(args.device)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    run_id = generate_run_id()
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ STAGE 1A: FALCON-MAMBA DEPTH + 300-STEP B4 + EXTENDED-ALPHA DIAGNOSTIC ================\n"
        f"run_id={run_id} | seed={seed} | Donor A={args.model_a} -> Host B={args.model_b}\n"
        f"schedules: sparse_6_midlate={s6_layers} vs sparse_8_fulldepth={s8_layers}\n"
        f"b3_alphas={b3_alphas} | plasmid_alphas={plasmid_alphas}\n"
        f"b4_steps: ref={args.b4_ref_step} & ceiling={args.b4_max_steps} | eval_bs={args.eval_batch_size} | icl_bs={args.icl_batch_size}",
        flush=True,
    )

    # Load offline benchmarks & strictly disjoint Train / Dev / Test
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
    arc_train_only = [x for x in train_mcq if x.get("source") == "arc_train"]
    seen_icl: set[str] = set()
    icl_exemplars: List[Dict[str, Any]] = []
    for ex in arc_train_only:
        q = str(ex["question"]).strip()
        if q not in seen_icl:
            seen_icl.add(q)
            icl_exemplars.append(ex)
        if len(icl_exemplars) >= 5:
            break
    fewshot_5_prefix = format_fewshot_prefix(icl_exemplars, k=5)

    if args.anchors_json:
        anc_data = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
        train_anchors = list(anc_data["train_anchors"])[: args.n_train_anchors]
        val_anchors = list(anc_data["val_anchors"])[: args.n_val_anchors]
    else:
        train_anchors, val_anchors = load_anchor_prompts(
            n_train=args.n_train_anchors,
            n_val=args.n_val_anchors,
            seed=42,
            anchor_style="content_prefix",
        )

    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    wt_chunks_all = load_wikitext2_chunks(
        tok_b,
        max_chunks=args.wikitext_dev_chunks + args.wikitext_test_chunks,
        seq_len=args.wikitext_seq_len,
        local_text_path=args.wikitext_file,
    )
    wt_dev_chunks = wt_chunks_all[: args.wikitext_dev_chunks]
    wt_test_chunks = wt_chunks_all[args.wikitext_dev_chunks : args.wikitext_dev_chunks + args.wikitext_test_chunks]

    # =========================================================================
    # PHASE 1: FULL 32x64 ATLAS, BOTH SCHEDULE MAPS (sparse_6 & sparse_8),
    #          AND EXACT FP32 INVARIANCE FOR 3-ZONE & 4-ZONE CANONICALIZATION
    # =========================================================================
    t_p1 = time.time()
    print("\n--- PHASE 1: 32x64 Atlas, sparse_6 vs sparse_8 Alignment & FP32 Invariance ---", flush=True)

    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)
    blocks_a = get_transformer_blocks(model_a)
    donor_base_mlps_all: Dict[int, Dict[str, torch.Tensor]] = {
        la: {
            name: getattr(blocks_a[la].mlp, name).weight.data.detach().cpu().to(torch.bfloat16).clone()
            for name in ("gate_proj", "up_proj", "down_proj")
        }
        for la in s8_layers
    }
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    base_a_dev = evaluate_mcq_benchmark(model_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
    base_a_arc = evaluate_mcq_benchmark(model_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    base_a_obqa = evaluate_mcq_benchmark(model_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(
        f"[Base Donor A] Dev={base_a_dev['acc_norm']*100:.2f}% | ARC-C={base_a_arc['acc_norm']*100:.2f}% | "
        f"OBQA={base_a_obqa['acc_norm']*100:.2f}%",
        flush=True,
    )

    a_out_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size, max_length=96)
    a_out_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size, max_length=96)
    a_sublayer_rms = _harvest_sublayer_output_median_rms(
        model_a, tok_a, val_anchors[:128], target_layers=s8_layers, batch_size=args.harvest_batch_size
    )
    del model_a
    _free_cuda()

    model_b_fp32 = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    assert is_falcon_mamba(model_b_fp32), f"Expected FalconMambaForCausalLM, got {type(model_b_fp32).__name__}"
    n_layers_b = get_num_layers(model_b_fp32)
    d_model = get_hidden_size(model_b_fp32)
    assert d_model == d_model_a

    inv_enc = tok_b(val_anchors[:16], return_tensors="pt", padding=True, truncation=True, max_length=64)
    inv_ids = inv_enc["input_ids"].to(device)
    inv_mask = inv_enc["attention_mask"].to(device)
    inv_wt_chunks = wt_dev_chunks[:4]
    with torch.no_grad():
        logits_before_fp32 = model_b_fp32(input_ids=inv_ids, attention_mask=inv_mask, use_cache=False).logits.float().cpu()
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b_fp32, tok_b, precomputed_chunks=inv_wt_chunks, batch_size=4))

    fold_rmsnorm_gains(model_b_fp32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_out_tr, b_norm_tr = harvest_dual_residual_states(
            model_b_fp32, tok_b, train_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
        b_out_va, b_norm_va = harvest_dual_residual_states(
            model_b_fp32, tok_b, val_anchors, batch_size=args.harvest_batch_size, max_length=96
        )

    cka_matrix_norm = compute_linear_cka_matrix_gpu(a_mlp_tr, b_norm_tr, device=str(device))
    cka_matrix_out = compute_linear_cka_matrix_gpu(a_out_tr, b_out_tr, device=str(device))

    # Empirical Procrustes probe over top-8 CKA candidates + 2x reference for all 8 layers
    procrustes_probe_scores: List[List[float]] = [[-1e9] * n_layers_b for _ in range(n_layers_a)]
    target_candidate_diagnostics: Dict[str, List[Dict[str, Any]]] = {}
    for la in s8_layers:
        ranked = sorted(range(n_layers_b), key=lambda lb: cka_matrix_norm[la][lb], reverse=True)
        cands = list(ranked[:8])
        for ref_lb in (min(2 * la, n_layers_b - 1), min(2 * la + 1, n_layers_b - 1)):
            if ref_lb not in cands:
                cands.append(ref_lb)
        cands = sorted(set(cands))
        rows: List[Dict[str, Any]] = []
        for lb in cands:
            pm_c = fit_affine_procrustes(a_mlp_tr[la], b_norm_tr[lb], fast_fp32=True, scale_mode="median_rms")
            v_cos, e_sig = _eval_procrustes_pair_val(pm_c, a_mlp_va[la], b_norm_va[lb])
            procrustes_probe_scores[la][lb] = v_cos
            rows.append(
                {
                    "lb": int(lb),
                    "cka_norm": float(cka_matrix_norm[la][lb]),
                    "cka_out": float(cka_matrix_out[la][lb]),
                    "proc_val_cos": round(v_cos, 4),
                    "proc_err_sig": round(e_sig, 4),
                }
            )
        rows.sort(key=lambda r: r["proc_val_cos"], reverse=True)
        target_candidate_diagnostics[f"L{la:02d}"] = rows

    map_s6 = select_monotonic_layer_map(s6_layers, procrustes_probe_scores, min_gap=2)
    map_s8 = select_monotonic_layer_map(s8_layers, procrustes_probe_scores, min_gap=2)
    all_matched_b = sorted(set(list(map_s6.values()) + list(map_s8.values())))
    print(f"[Empirical Map sparse_6_midlate]   {map_s6}", flush=True)
    print(f"[Empirical Map sparse_8_fulldepth] {map_s8}", flush=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_sublayer_rms = _harvest_sublayer_output_median_rms(
            model_b_fp32, tok_b, val_anchors[:128], target_layers=all_matched_b, batch_size=args.harvest_batch_size
        )

    # Fit per-layer diag Procrustes + Wiener filters for all 8 layers
    zero_d = torch.zeros(d_model, dtype=torch.float32)

    def _fit_diag_geometry(target_ls: Sequence[int], lmap: Dict[int, int]) -> Dict[str, Any]:
        diag_in: Dict[int, ProcrustesMap] = {}
        diag_out: Dict[int, ProcrustesMap] = {}
        mu_a_d: Dict[int, torch.Tensor] = {}
        mu_b_d: Dict[int, torch.Tensor] = {}
        s_in_d: Dict[int, float] = {}
        rho_out_d: Dict[int, float] = {}
        wf_bank: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        oof_E_d: Dict[int, torch.Tensor] = {}
        stats: Dict[str, Dict[str, Any]] = {}
        for la in target_ls:
            lb = lmap[la]
            pm_in = fit_affine_procrustes(a_mlp_tr[la], b_norm_tr[lb], fast_fp32=True, scale_mode="median_rms")
            pm_out_raw = fit_affine_procrustes(a_out_tr[la], b_out_tr[lb], fast_fp32=True, scale_mode="median_rms")
            rho_out = float(b_sublayer_rms[lb] / max(a_sublayer_rms[la], 1e-8))
            pm_out = ProcrustesMap(R=pm_out_raw.R.clone(), s=rho_out, mu_A=zero_d.clone(), mu_B=zero_d.clone())

            diag_in[la] = pm_in
            diag_out[la] = pm_out
            mu_a_d[la] = pm_in.mu_A.float().cpu().clone()
            mu_b_d[la] = pm_in.mu_B.float().cpu().clone()
            s_in_d[la] = float(pm_in.s)
            rho_out_d[la] = rho_out

            d_cos, d_err = _eval_procrustes_pair_val(pm_in, a_mlp_va[la], b_norm_va[lb])
            V_d, w_d, wst_d = fit_wiener_platonic_filter(
                a_mlp_tr[la], b_norm_tr[lb], a_mlp_va[la], b_norm_va[lb], pm_in, k_max=args.wiener_k
            )
            eps_oof, oof_st = compute_oof_procrustes_residuals(
                a_mlp_tr[la], b_norm_tr[lb], n_folds=5, scale_mode="median_rms", seed=42 + la
            )
            wf_bank[la] = (V_d.cpu(), w_d.cpu())
            oof_E_d[la] = eps_oof.cpu()
            stats[f"L{la:02d}->M{lb:02d}"] = {
                "cka_norm": float(cka_matrix_norm[la][lb]),
                "cka_out": float(cka_matrix_out[la][lb]),
                "diag_in_val_cos": round(d_cos, 4),
                "diag_oof_cos": round(float(oof_st["oof_centered_cos"]), 4),
                "diag_in_err_sig": round(d_err, 4),
                "s_in": round(float(pm_in.s), 4),
                "rho_out": round(rho_out, 4),
                "wiener_k_eff": round(float(wst_d.get("k_eff", 0.0)), 2),
            }
            print(
                f"  [Diag L{la:02d}->M{lb:02d}] CKA={cka_matrix_norm[la][lb]:.4f} | "
                f"in_cos={d_cos:.4f} (oof={oof_st['oof_centered_cos']:.4f}) | s_in={pm_in.s:.3f} | rho_out={rho_out:.3f}",
                flush=True,
            )
        return {
            "maps_in": diag_in,
            "maps_out": diag_out,
            "mu_a": mu_a_d,
            "mu_b": mu_b_d,
            "s_in": s_in_d,
            "rho_out": rho_out_d,
            "wiener": wf_bank,
            "oof_E": oof_E_d,
            "stats": stats,
        }

    print("[Fitting Diag Geometry for sparse_8_fulldepth (covers all 8 layers)]", flush=True)
    diag_s8 = _fit_diag_geometry(s8_layers, map_s8)
    if all(map_s6[la] == map_s8[la] for la in s6_layers):
        diag_s6 = {
            k: ({la: diag_s8[k][la] for la in s6_layers} if k != "stats" else {f"L{la:02d}->M{map_s6[la]:02d}": diag_s8["stats"][f"L{la:02d}->M{map_s6[la]:02d}"] for la in s6_layers})
            for k in diag_s8
        }
    else:
        print("[Fitting Diag Geometry for sparse_6_midlate (distinct lb)]", flush=True)
        diag_s6 = _fit_diag_geometry(s6_layers, map_s6)

    # Build 3-Zone (sparse_6) and 4-Zone (sparse_8) Pure-ID geometries
    z3_specs = build_three_zone_bounds_for_host_b(map_s6, n_layers_b=n_layers_b)
    z4_specs = build_four_zone_bounds_for_host_b(map_s8, n_layers_b=n_layers_b)
    geom_z3 = _build_zone_geometry(
        z3_specs, s6_layers, map_s6, cka_matrix_norm,
        a_mlp_tr, b_norm_tr, a_out_tr, b_out_tr, a_mlp_va, b_norm_va, a_out_va, b_out_va,
        diag_s6["s_in"], diag_s6["rho_out"], wiener_k=args.wiener_k, seed=42,
    )
    geom_z4 = _build_zone_geometry(
        z4_specs, s8_layers, map_s8, cka_matrix_norm,
        a_mlp_tr, b_norm_tr, a_out_tr, b_out_tr, a_mlp_va, b_norm_va, a_out_va, b_out_va,
        diag_s8["s_in"], diag_s8["rho_out"], wiener_k=args.wiener_k, seed=42,
    )
    print(f"[4-Zone Pure-ID Geometry] {json.dumps(geom_z4['per_layer_zone_stats'], indent=2)}", flush=True)

    # Verify exact FP32 gauge invariance on 4-Zone Pure-ID (the superset canonicalization)
    z4_fold_info = fold_multi_zone_canonicalization(
        model_b_fp32, zone_rotations=geom_z4["zone_fold_tuples"], apply_rmsnorm_fold=False
    )
    with torch.no_grad():
        logits_z4_fp32 = model_b_fp32(input_ids=inv_ids, attention_mask=inv_mask, use_cache=False).logits.float().cpu()
    ppl_z4_fp32 = float(evaluate_wikitext2_ppl(model_b_fp32, tok_b, precomputed_chunks=inv_wt_chunks, batch_size=4))
    z4_inv_metrics = verify_detailed_functional_invariance(
        logits_before=logits_before_fp32,
        logits_after=logits_z4_fp32,
        attention_mask=inv_mask.cpu(),
        max_mean_tol=1e-3,
        max_abs_tol=5e-3,
        min_top1_agree=0.995,
        strict=True,
    )
    z4_inv_metrics["ppl_before_fp32"] = round(ppl_before_fp32, 6)
    z4_inv_metrics["ppl_after_fp32"] = round(ppl_z4_fp32, 6)
    z4_inv_metrics["abs_ppl_diff"] = round(abs(ppl_z4_fp32 - ppl_before_fp32), 6)
    print(
        f"[4-Zone FalconMamba FP32 Invariance] top1_agree={z4_inv_metrics['top1_agree']:.6f} | "
        f"mean_logit_diff={z4_inv_metrics['mean_logit_diff']:.3e} | abs_ppl_diff={z4_inv_metrics['abs_ppl_diff']:.6f}",
        flush=True,
    )
    assert z4_inv_metrics["abs_ppl_diff"] < 0.01

    del model_b_fp32, a_out_tr, a_out_va, b_out_tr, b_out_va, b_norm_tr, b_norm_va, a_mlp_tr, a_mlp_va
    _free_cuda()
    phase1_elapsed = round(time.time() - t_p1, 2)

    # =========================================================================
    # PHASE 2: TRAIN SEED=42 DONOR LoRA + PLASMIDS FOR BOTH sparse_6 & sparse_8
    # =========================================================================
    t_p2 = time.time()
    print("\n--- PHASE 2: Seed=42 Donor LoRA + Plasmids (sparse_6_midlate vs sparse_8_fulldepth) ---", flush=True)
    null_anchor_subset = train_anchors[: args.n_null_anchors]

    donor_results: Dict[str, Any] = {}
    donor_lora_deltas_by_sched: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
    plasmid_paths_by_sched: Dict[str, Dict[str, Dict[str, Path]]] = {}

    for sched_name, target_ls, diag_g, zone_g, zone_tag in (
        ("sparse_6_midlate", s6_layers, diag_s6, geom_z3, "three_zone"),
        ("sparse_8_fulldepth", s8_layers, diag_s8, geom_z4, "four_zone"),
    ):
        print(f"\n  [Phase 2 | Schedule={sched_name} | Layers={target_ls}]", flush=True)
        set_global_seed(seed)
        model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
        if detect_norm_type(model_a) == "rmsnorm":
            fold_rmsnorm_gains(model_a)
        model_a = model_a.to(dtype=torch.bfloat16).eval()

        peft_a, lora_meta = train_mcq_contrastive_lora(
            base_model=model_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            target_layers=target_ls,
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=args.lora_steps,
            grad_accum_items=8,
            sft_weight=0.25,
            seed=seed,
        )
        donor_dev = evaluate_mcq_benchmark(peft_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
        donor_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
        donor_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
        donor_arc_gain = round((donor_arc["acc_norm"] - base_a_arc["acc_norm"]) * 100.0, 2)
        donor_obqa_gain = round((donor_obqa["acc_norm"] - base_a_obqa["acc_norm"]) * 100.0, 2)
        print(
            f"  [Donor {sched_name}] Dev={donor_dev['acc_norm']*100:.2f}% | "
            f"ARC={donor_arc['acc_norm']*100:.2f}% ({donor_arc_gain:+.2f} pp) | "
            f"OBQA={donor_obqa['acc_norm']*100:.2f}% ({donor_obqa_gain:+.2f} pp)",
            flush=True,
        )
        donor_results[sched_name] = {
            "target_layers": list(target_ls),
            "lora_meta": lora_meta,
            "dev": donor_dev,
            "arc_challenge_test": donor_arc,
            "arc_gain_pp": donor_arc_gain,
            "openbookqa_test": donor_obqa,
            "obqa_gain_pp": donor_obqa_gain,
        }
        donor_lora_deltas_by_sched[sched_name] = extract_mlp_lora_deltas(peft_a, target_layers=target_ls)

        anchor_mu = {la: diag_g["mu_a"][la].unsqueeze(0) for la in target_ls}
        harvest_ds = harvest_mcq_plasmid_dataset(
            peft_model=peft_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            neutral_prompts=null_anchor_subset,
            target_layers=target_ls,
            anchor_mu_a=anchor_mu,
            max_task_items=args.max_harvest_items,
            batch_size=16,
            seed=seed,
            on_policy=True,
        )
        del peft_a, model_a
        _free_cuda()

        # Train Wiener+TopK plasmids for zone geometry (both schedules) AND diag (for sparse_8_fulldepth)
        plasmid_paths_by_sched[sched_name] = {}
        geom_specs = [(zone_tag, zone_g)]
        if sched_name == "sparse_8_fulldepth":
            geom_specs.append(("diag", diag_g))

        for g_tag, g_obj in geom_specs:
            plasmid_paths_by_sched[sched_name][g_tag] = {}
            for noise_mode in ("oof_residual", "universal"):
                set_global_seed(seed)
                pl_bank, pl_stats = train_real_skill_plasmid_bank(
                    dataset=harvest_ds,
                    d_model=d_model,
                    wiener_filters=g_obj["wiener"],
                    noise_mode=noise_mode,
                    oof_residuals=g_obj["oof_E"] if noise_mode == "oof_residual" else None,
                    d_latent=args.d_latent,
                    k=args.topk,
                    steps=args.plasmid_steps,
                    lr=3e-3,
                    batch_size=256,
                    null_weight=args.null_weight,
                    device=str(device),
                    seed=seed,
                )
                mean_r2 = round(sum(v["clean_R2"] for v in pl_stats.values()) / max(len(pl_stats), 1), 4)
                ckpt = art_dir / f"mamba_{sched_name}_{g_tag}_{noise_mode}_s{seed}.pt"
                save_robust_plasmid_bank(
                    pl_bank,
                    ckpt,
                    metadata={
                        "schedule": sched_name,
                        "geometry": g_tag,
                        "noise_mode": noise_mode,
                        "seed": seed,
                        "mean_clean_R2": mean_r2,
                    },
                )
                print(f"    [Trained {sched_name} | {g_tag} | {noise_mode}] mean_clean_R2={mean_r2:.4f}", flush=True)
                plasmid_paths_by_sched[sched_name][g_tag][noise_mode] = ckpt
                del pl_bank
                _free_cuda()
        del harvest_ds
        _free_cuda()

    phase2_elapsed = round(time.time() - t_p2, 2)

    # =========================================================================
    # PHASE 3A: BASE HOST B, 5-SHOT ICL, 5-STEP & 300-STEP B4 SSM LoRA CEILINGS,
    #           AND sparse_8_fulldepth `diag` SWEEP
    # =========================================================================
    t_p3a = time.time()
    print("\n--- PHASE 3A: Base Host B, 5-Shot ICL, 5-Step & 300-Step B4 SSM LoRA Ceilings ---", flush=True)

    def _eval_host_b_dev(model: Any) -> Tuple[Dict[str, Any], float]:
        dev_m = evaluate_mcq_benchmark(model, tok_b, dev_mcq, batch_size=args.eval_batch_size)
        ppl_d = float(evaluate_wikitext2_ppl(model, tok_b, precomputed_chunks=wt_dev_chunks, batch_size=args.wikitext_batch_size))
        return dev_m, ppl_d

    def _eval_host_b_test_once(
        model: Any,
        base_arc: float,
        base_obqa: float,
        base_wg: float,
        base_piqa: float,
        base_ppl: float,
    ) -> Tuple[Dict[str, Any], List[int], List[int]]:
        arc_m = evaluate_mcq_benchmark(model, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        obqa_m = evaluate_mcq_benchmark(model, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        wg_m = evaluate_winogrande_benchmark(model, tok_b, wg_val, batch_size=args.eval_batch_size)
        piqa_m = evaluate_mcq_benchmark(model, tok_b, piqa_val, batch_size=args.eval_batch_size)
        test_ppl = float(evaluate_wikitext2_ppl(model, tok_b, precomputed_chunks=wt_test_chunks, batch_size=args.wikitext_batch_size))
        rel_ppl = ((test_ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0
        arc_items = list(arc_m["item_correct_norm"])
        obqa_items = list(obqa_m["item_correct_norm"])
        out = {
            "arc_challenge_test": _strip_item_arrays(arc_m),
            "arc_gain_pp": round((arc_m["acc_norm"] - base_arc) * 100.0, 2),
            "openbookqa_test": _strip_item_arrays(obqa_m),
            "obqa_gain_pp": round((obqa_m["acc_norm"] - base_obqa) * 100.0, 2),
            "winogrande_val": _strip_item_arrays(wg_m),
            "wg_delta_pp": round((wg_m["acc"] - base_wg) * 100.0, 2),
            "piqa_val": _strip_item_arrays(piqa_m),
            "piqa_delta_pp": round((piqa_m["acc_norm"] - base_piqa) * 100.0, 2),
            "test_wikitext_ppl": round(test_ppl, 4),
            "test_ppl_rel_delta_pct": round(rel_ppl, 2),
        }
        return out, arc_items, obqa_items

    model_b_unfolded = load_causal_lm(args.model_b, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device).eval()
    base_b_dev, base_b_dev_ppl = _eval_host_b_dev(model_b_unfolded)
    base_b_arc_full = evaluate_mcq_benchmark(model_b_unfolded, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_obqa_full = evaluate_mcq_benchmark(model_b_unfolded, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_wg = evaluate_winogrande_benchmark(model_b_unfolded, tok_b, wg_val, batch_size=args.eval_batch_size)
    base_b_piqa = evaluate_mcq_benchmark(model_b_unfolded, tok_b, piqa_val, batch_size=args.eval_batch_size)
    base_b_test_ppl = float(evaluate_wikitext2_ppl(model_b_unfolded, tok_b, precomputed_chunks=wt_test_chunks, batch_size=args.wikitext_batch_size))

    base_arc_acc = float(base_b_arc_full["acc_norm"])
    base_obqa_acc = float(base_b_obqa_full["acc_norm"])
    base_wg_acc = float(base_b_wg["acc"])
    base_piqa_acc = float(base_b_piqa["acc_norm"])
    base_arc_items = list(base_b_arc_full["item_correct_norm"])
    base_obqa_items = list(base_b_obqa_full["item_correct_norm"])
    print(
        f"[Base Host B (Falcon-Mamba-7B)] Dev={base_b_dev['acc_norm']*100:.2f}% | "
        f"ARC-C={base_arc_acc*100:.2f}% | OBQA={base_obqa_acc*100:.2f}% | "
        f"WG={base_wg_acc*100:.2f}% | PIQA={base_piqa_acc*100:.2f}% | TestPPL={base_b_test_ppl:.3f}",
        flush=True,
    )

    # 5-Shot ICL + Paired Bootstrap CI vs Base
    t_icl = time.time()
    icl_arc_full = evaluate_mcq_benchmark(
        model_b_unfolded, tok_b, arc_test, fewshot_prefix=fewshot_5_prefix, batch_size=args.icl_batch_size, max_length=768, return_item_correct=True
    )
    icl_obqa_full = evaluate_mcq_benchmark(
        model_b_unfolded, tok_b, obqa_test, fewshot_prefix=fewshot_5_prefix, batch_size=args.icl_batch_size, max_length=768, return_item_correct=True
    )
    icl_arc_items = list(icl_arc_full["item_correct_norm"])
    icl_obqa_items = list(icl_obqa_full["item_correct_norm"])
    icl_5shot_summary = {
        "arc_challenge_test": _strip_item_arrays(icl_arc_full),
        "arc_gain_pp": round((icl_arc_full["acc_norm"] - base_arc_acc) * 100.0, 2),
        "openbookqa_test": _strip_item_arrays(icl_obqa_full),
        "obqa_gain_pp": round((icl_obqa_full["acc_norm"] - base_obqa_acc) * 100.0, 2),
        "arc_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(icl_arc_items, base_arc_items, n_boot=args.n_bootstrap, seed=seed),
        "obqa_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(icl_obqa_items, base_obqa_items, n_boot=args.n_bootstrap, seed=seed),
        "elapsed_sec": round(time.time() - t_icl, 2),
    }
    print(
        f"[5-Shot ICL] ARC={icl_arc_full['acc_norm']*100:.2f}% ({icl_5shot_summary['arc_gain_pp']:+.2f} pp, "
        f"95% CI [{icl_5shot_summary['arc_bootstrap_vs_base']['ci95_low_pp']:+.2f}, {icl_5shot_summary['arc_bootstrap_vs_base']['ci95_high_pp']:+.2f}]) | "
        f"OBQA={icl_obqa_full['acc_norm']*100:.2f}% ({icl_5shot_summary['obqa_gain_pp']:+.2f} pp)",
        flush=True,
    )

    # Fair Matched B4 Host-B SSM LoRA Ceilings (5-step ref + 300-step ceiling in ONE pass per config!)
    b4_results: Dict[str, Any] = {}
    test_items: Dict[str, Dict[str, List[int]]] = {
        "base": {"arc": base_arc_items, "obqa": base_obqa_items},
        "icl_5shot": {"arc": icl_arc_items, "obqa": icl_obqa_items},
    }

    b4_configs = [
        ("b4_ssm_6matched", [map_s6[la] for la in s6_layers]),
        ("b4_ssm_8matched", [map_s8[la] for la in s8_layers]),
        ("b4_ssm_full64", list(range(n_layers_b))),
    ]
    for b4_prefix, b4_layers in b4_configs:
        set_global_seed(seed)
        cb_records: Dict[int, Dict[str, Any]] = {}

        def _make_cb(prefix: str, rec_map: Dict[int, Dict[str, Any]]):
            def _cb(step_i: int, m_peft: Any, elapsed_s: float) -> None:
                tag = f"{prefix}_{step_i}step"
                t_res, arc_it, obqa_it = _eval_host_b_test_once(
                    m_peft, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
                )
                test_items[tag] = {"arc": arc_it, "obqa": obqa_it}
                rec_map[step_i] = {
                    "step": int(step_i),
                    "elapsed_sec": round(elapsed_s, 2),
                    "test_once": t_res,
                    "arc_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(arc_it, base_arc_items, n_boot=args.n_bootstrap, seed=seed),
                    "obqa_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(obqa_it, base_obqa_items, n_boot=args.n_bootstrap, seed=seed),
                }
                print(
                    f"  ==> [TEST {tag}] ({elapsed_s:.1f}s) | ARC={t_res['arc_challenge_test']['acc_norm']*100:.2f}% ({t_res['arc_gain_pp']:+.2f}) | "
                    f"OBQA={t_res['openbookqa_test']['acc_norm']*100:.2f}% ({t_res['obqa_gain_pp']:+.2f}) | "
                    f"WG={t_res['wg_delta_pp']:+.2f} | PIQA={t_res['piqa_delta_pp']:+.2f} | TestPPL={t_res['test_ppl_rel_delta_pct']:+.2f}%",
                    flush=True,
                )

            return _cb

        peft_b4, b4_meta = train_mcq_contrastive_lora(
            base_model=model_b_unfolded,
            tokenizer=tok_b,
            train_items=train_mcq,
            target_layers=b4_layers,
            target_modules=["in_proj", "x_proj", "dt_proj"],
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=args.b4_max_steps,
            grad_accum_items=8,
            sft_weight=0.25,
            seed=seed,
            step_callback=_make_cb(b4_prefix, cb_records),
            callback_steps=[args.b4_ref_step, args.b4_max_steps],
        )
        for st_i, rec in cb_records.items():
            rec["trainable_params"] = b4_meta["trainable_params"]
            rec["target_layers"] = b4_meta["target_layers"]
            b4_results[f"{b4_prefix}_{st_i}step"] = rec
        model_b_unfolded = peft_b4.unload().eval()
        del peft_b4
        _free_cuda()

    del model_b_unfolded
    _free_cuda()

    # Helper to run Dev sweep + single Test eval for B3 and Plasmid on a given loaded host model
    def _run_graft_eval_block(
        host_model: Any,
        label_prefix: str,
        target_ls: Sequence[int],
        lmap: Dict[int, int],
        donor_deltas: Dict[int, Dict[str, torch.Tensor]],
        mu_a_map: Dict[int, torch.Tensor],
        mu_b_map: Dict[int, torch.Tensor],
        s_in_map: Dict[int, float],
        rho_out_map: Dict[int, float],
        maps_in: Dict[int, Any],
        maps_out: Dict[int, Any],
        r_in_b3: Optional[Dict[int, torch.Tensor]],
        r_out_b3: Optional[Dict[int, torch.Tensor]],
        pl_ckpt_map: Dict[str, Path],
    ) -> Dict[str, Any]:
        # 1) B3 Dev sweep + single Test eval
        b3_sweep: List[Dict[str, Any]] = []
        for alpha in b3_alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=host_model,
                donor_base_mlps={la: donor_base_mlps_all[la] for la in target_ls},
                donor_lora_deltas=donor_deltas,
                mu_a=mu_a_map,
                mu_b_canon=mu_b_map,
                s_in=s_in_map,
                rho_out=rho_out_map,
                alpha=alpha,
                layer_map=lmap,
                r_in_by_layer=r_in_b3,
                r_out_by_layer=r_out_b3,
            ) as g:
                dev_m, ppl_d = _eval_host_b_dev(host_model)
                rel_d = g.mean_rel_delta()
            dppl = ((ppl_d - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0
            row = {
                "alpha": float(alpha),
                "dev_acc_norm": float(dev_m["acc_norm"]),
                "dev_gain_pp": round((dev_m["acc_norm"] - base_b_dev["acc_norm"]) * 100.0, 2),
                "dev_ppl": round(ppl_d, 4),
                "dev_delta_ppl_pct": round(dppl, 2),
                "mean_rel_delta": round(rel_d, 4),
            }
            b3_sweep.append(row)
            print(
                f"  [B3 {label_prefix} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                flush=True,
            )
        b3_best, b3_feas = _select_best_on_dev(b3_sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host_model,
            donor_base_mlps={la: donor_base_mlps_all[la] for la in target_ls},
            donor_lora_deltas=donor_deltas,
            mu_a=mu_a_map,
            mu_b_canon=mu_b_map,
            s_in=s_in_map,
            rho_out=rho_out_map,
            alpha=float(b3_best["alpha"]),
            layer_map=lmap,
            r_in_by_layer=r_in_b3,
            r_out_by_layer=r_out_b3,
        ) as g:
            b3_test, b3_arc_it, b3_obqa_it = _eval_host_b_test_once(
                host_model, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            b3_test["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
        test_items[f"b3_{label_prefix}"] = {"arc": b3_arc_it, "obqa": b3_obqa_it}
        print(
            f"  ==> [TEST B3 {label_prefix} a={b3_best['alpha']:.2f} feas={b3_feas}] "
            f"ARC={b3_test['arc_challenge_test']['acc_norm']*100:.2f}% ({b3_test['arc_gain_pp']:+.2f}) | "
            f"OBQA={b3_test['openbookqa_test']['acc_norm']*100:.2f}% ({b3_test['obqa_gain_pp']:+.2f}) | "
            f"TestPPL={b3_test['test_ppl_rel_delta_pct']:+.2f}% | rel_d={b3_test['mean_rel_delta']:.4f}",
            flush=True,
        )

        # 2) Plasmid Dev sweep + single Test eval
        pl_sweep: List[Dict[str, Any]] = []
        for noise_mode in ("oof_residual", "universal"):
            pl_bank, _ = load_robust_plasmid_bank(pl_ckpt_map[noise_mode], map_location=str(device))
            for alpha in plasmid_alphas:
                with ZeroShotPlasmidGraft(
                    host_model=host_model,
                    plasmids=pl_bank,
                    layer_map=lmap,
                    procrustes_maps=maps_in,
                    procrustes_maps_out=maps_out,
                    alpha=alpha,
                    clamp_ratio=None,
                ) as g:
                    dev_m, ppl_d = _eval_host_b_dev(host_model)
                    rel_d = g.mean_rel_delta()
                dppl = ((ppl_d - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0
                row = {
                    "noise_mode": noise_mode,
                    "alpha": float(alpha),
                    "dev_acc_norm": float(dev_m["acc_norm"]),
                    "dev_gain_pp": round((dev_m["acc_norm"] - base_b_dev["acc_norm"]) * 100.0, 2),
                    "dev_ppl": round(ppl_d, 4),
                    "dev_delta_ppl_pct": round(dppl, 2),
                    "mean_rel_delta": round(rel_d, 4),
                }
                pl_sweep.append(row)
                print(
                    f"  [Plasmid {label_prefix} {noise_mode} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                    f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                    flush=True,
                )
            del pl_bank
            _free_cuda()

        pl_best, pl_feas = _select_best_on_dev(pl_sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        pl_sel, _ = load_robust_plasmid_bank(pl_ckpt_map[str(pl_best["noise_mode"])], map_location=str(device))
        with ZeroShotPlasmidGraft(
            host_model=host_model,
            plasmids=pl_sel,
            layer_map=lmap,
            procrustes_maps=maps_in,
            procrustes_maps_out=maps_out,
            alpha=float(pl_best["alpha"]),
            clamp_ratio=None,
        ) as g:
            pl_test, pl_arc_it, pl_obqa_it = _eval_host_b_test_once(
                host_model, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            pl_test["mean_rel_delta"] = round(g.mean_rel_delta(), 4)
        del pl_sel
        _free_cuda()
        test_items[f"plasmid_{label_prefix}"] = {"arc": pl_arc_it, "obqa": pl_obqa_it}
        print(
            f"  ==> [TEST Plasmid {label_prefix} {pl_best['noise_mode']} a={pl_best['alpha']:.2f} feas={pl_feas}] "
            f"ARC={pl_test['arc_challenge_test']['acc_norm']*100:.2f}% ({pl_test['arc_gain_pp']:+.2f}) | "
            f"OBQA={pl_test['openbookqa_test']['acc_norm']*100:.2f}% ({pl_test['obqa_gain_pp']:+.2f}) | "
            f"WG={pl_test['wg_delta_pp']:+.2f} | PIQA={pl_test['piqa_delta_pp']:+.2f} | "
            f"TestPPL={pl_test['test_ppl_rel_delta_pct']:+.2f}% | rel_d={pl_test['mean_rel_delta']:.4f}",
            flush=True,
        )
        return {
            "b3_dev_sweep": b3_sweep,
            "b3_dev_selected": b3_best,
            "b3_dev_feasible": b3_feas,
            "b3_test_once": b3_test,
            "plasmid_dev_sweep": pl_sweep,
            "plasmid_dev_selected": pl_best,
            "plasmid_dev_feasible": pl_feas,
            "plasmid_test_once": pl_test,
        }

    # Folded Host B -> sparse_8_fulldepth `diag` comparison
    model_b_folded = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(model_b_folded)
    model_b_folded = model_b_folded.to(dtype=torch.bfloat16).eval()
    s8_diag_res = _run_graft_eval_block(
        host_model=model_b_folded,
        label_prefix="s8_diag",
        target_ls=s8_layers,
        lmap=map_s8,
        donor_deltas=donor_lora_deltas_by_sched["sparse_8_fulldepth"],
        mu_a_map=diag_s8["mu_a"],
        mu_b_map=diag_s8["mu_b"],
        s_in_map=diag_s8["s_in"],
        rho_out_map=diag_s8["rho_out"],
        maps_in=diag_s8["maps_in"],
        maps_out=diag_s8["maps_out"],
        r_in_b3={la: diag_s8["maps_in"][la].R.clone() for la in s8_layers},
        r_out_b3={la: diag_s8["maps_out"][la].R.clone() for la in s8_layers},
        pl_ckpt_map=plasmid_paths_by_sched["sparse_8_fulldepth"]["diag"],
    )
    del model_b_folded
    _free_cuda()
    phase3a_elapsed = round(time.time() - t_p3a, 2)

    # =========================================================================
    # PHASE 3B: ZERO-RUNTIME-ROTATION PURE-ID COMPARISON
    #           sparse_6_midlate (3-Zone) vs sparse_8_fulldepth (4-Zone)
    # =========================================================================
    t_p3b = time.time()
    print("\n--- PHASE 3B: Pure-ID sparse_6_midlate (3-Zone) vs sparse_8_fulldepth (4-Zone) ---", flush=True)

    # 3B.1: sparse_6_midlate (3-Zone Pure-ID)
    canon_z3 = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(canon_z3)
    fold_multi_zone_canonicalization(canon_z3, zone_rotations=geom_z3["zone_fold_tuples"], apply_rmsnorm_fold=False)
    canon_z3 = canon_z3.to(dtype=torch.bfloat16).eval()
    s6_z3_res = _run_graft_eval_block(
        host_model=canon_z3,
        label_prefix="s6_3zone",
        target_ls=s6_layers,
        lmap=map_s6,
        donor_deltas=donor_lora_deltas_by_sched["sparse_6_midlate"],
        mu_a_map=diag_s6["mu_a"],
        mu_b_map=geom_z3["mu_b_canon"],
        s_in_map=diag_s6["s_in"],
        rho_out_map=diag_s6["rho_out"],
        maps_in=geom_z3["maps_in"],
        maps_out=geom_z3["maps_out"],
        r_in_b3=None,
        r_out_b3=None,
        pl_ckpt_map=plasmid_paths_by_sched["sparse_6_midlate"]["three_zone"],
    )
    del canon_z3
    _free_cuda()

    # 3B.2: sparse_8_fulldepth (4-Zone Pure-ID)
    canon_z4 = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(canon_z4)
    fold_multi_zone_canonicalization(canon_z4, zone_rotations=geom_z4["zone_fold_tuples"], apply_rmsnorm_fold=False)
    canon_z4 = canon_z4.to(dtype=torch.bfloat16).eval()
    s8_z4_res = _run_graft_eval_block(
        host_model=canon_z4,
        label_prefix="s8_4zone",
        target_ls=s8_layers,
        lmap=map_s8,
        donor_deltas=donor_lora_deltas_by_sched["sparse_8_fulldepth"],
        mu_a_map=diag_s8["mu_a"],
        mu_b_map=geom_z4["mu_b_canon"],
        s_in_map=diag_s8["s_in"],
        rho_out_map=diag_s8["rho_out"],
        maps_in=geom_z4["maps_in"],
        maps_out=geom_z4["maps_out"],
        r_in_b3=None,
        r_out_b3=None,
        pl_ckpt_map=plasmid_paths_by_sched["sparse_8_fulldepth"]["four_zone"],
    )
    del canon_z4
    _free_cuda()
    phase3b_elapsed = round(time.time() - t_p3b, 2)

    # =========================================================================
    # PHASE 4: PAIRED BOOTSTRAP + RECOVERY % DIAGNOSTIC SUMMARY
    # =========================================================================
    print("\n--- PHASE 4: Paired Bootstrap (10,000 resamples) + Exact McNemar ---", flush=True)
    pairs = [
        ("plasmid_s6_3zone_minus_base", "plasmid_s6_3zone", "base"),
        ("plasmid_s6_3zone_minus_b3_s6_3zone", "plasmid_s6_3zone", "b3_s6_3zone"),
        ("plasmid_s8_4zone_minus_base", "plasmid_s8_4zone", "base"),
        ("plasmid_s8_4zone_minus_b3_s8_4zone", "plasmid_s8_4zone", "b3_s8_4zone"),
        ("plasmid_s8_diag_minus_base", "plasmid_s8_diag", "base"),
        ("plasmid_s8_diag_minus_b3_s8_diag", "plasmid_s8_diag", "b3_s8_diag"),
        ("plasmid_s8_4zone_minus_plasmid_s6_3zone", "plasmid_s8_4zone", "plasmid_s6_3zone"),
        ("plasmid_s8_4zone_minus_plasmid_s8_diag", "plasmid_s8_4zone", "plasmid_s8_diag"),
        ("plasmid_s8_4zone_minus_icl_5shot", "plasmid_s8_4zone", "icl_5shot"),
        ("plasmid_s6_3zone_minus_icl_5shot", "plasmid_s6_3zone", "icl_5shot"),
        ("plasmid_s8_4zone_minus_b4_8matched_5step", "plasmid_s8_4zone", f"b4_ssm_8matched_{args.b4_ref_step}step"),
        ("plasmid_s8_4zone_minus_b4_8matched_300step", "plasmid_s8_4zone", f"b4_ssm_8matched_{args.b4_max_steps}step"),
        ("plasmid_s8_4zone_minus_b4_full64_300step", "plasmid_s8_4zone", f"b4_ssm_full64_{args.b4_max_steps}step"),
        ("plasmid_s6_3zone_minus_b4_6matched_300step", "plasmid_s6_3zone", f"b4_ssm_6matched_{args.b4_max_steps}step"),
        ("icl_5shot_minus_base", "icl_5shot", "base"),
    ]
    boot_arc: Dict[str, Any] = {}
    boot_obqa: Dict[str, Any] = {}
    for tag, k_a, k_b in pairs:
        boot_arc[tag] = paired_bootstrap_ci_and_mcnemar(test_items[k_a]["arc"], test_items[k_b]["arc"], n_boot=args.n_bootstrap, seed=seed)
        boot_obqa[tag] = paired_bootstrap_ci_and_mcnemar(test_items[k_a]["obqa"], test_items[k_b]["obqa"], n_boot=args.n_bootstrap, seed=seed)
        r = boot_arc[tag]
        print(
            f"  ARC {tag:44s}: {r['diff_pp']:+6.2f} pp  95% CI [{r['ci95_low_pp']:+6.2f}, {r['ci95_high_pp']:+6.2f}] | "
            f"McNemar p={r['mcnemar_exact_p']:.3e}",
            flush=True,
        )

    s6_pl_arc = s6_z3_res["plasmid_test_once"]["arc_gain_pp"]
    s8_pl_arc = s8_z4_res["plasmid_test_once"]["arc_gain_pp"]
    b4_6m_300_arc = b4_results[f"b4_ssm_6matched_{args.b4_max_steps}step"]["test_once"]["arc_gain_pp"]
    b4_8m_300_arc = b4_results[f"b4_ssm_8matched_{args.b4_max_steps}step"]["test_once"]["arc_gain_pp"]
    b4_64_300_arc = b4_results[f"b4_ssm_full64_{args.b4_max_steps}step"]["test_once"]["arc_gain_pp"]

    headline_summary = {
        "seed": seed,
        "b3_alphas": b3_alphas,
        "plasmid_alphas": plasmid_alphas,
        "matched_map_sparse_6_midlate": {str(k): int(v) for k, v in map_s6.items()},
        "matched_map_sparse_8_fulldepth": {str(k): int(v) for k, v in map_s8.items()},
        "four_zone_fp32_invariance": z4_inv_metrics,
        "base_host_b": {
            "arc_acc_norm": base_arc_acc,
            "obqa_acc_norm": base_obqa_acc,
            "wg_acc": base_wg_acc,
            "piqa_acc_norm": base_piqa_acc,
            "test_ppl": round(base_b_test_ppl, 4),
        },
        "icl_5shot": {
            "arc_gain_pp": icl_5shot_summary["arc_gain_pp"],
            "arc_ci95": [icl_5shot_summary["arc_bootstrap_vs_base"]["ci95_low_pp"], icl_5shot_summary["arc_bootstrap_vs_base"]["ci95_high_pp"]],
            "obqa_gain_pp": icl_5shot_summary["obqa_gain_pp"],
        },
        "b4_ssm_ceilings": {
            k: {
                "trainable_params": v["trainable_params"],
                "elapsed_sec": v["elapsed_sec"],
                "arc_gain_pp": v["test_once"]["arc_gain_pp"],
                "obqa_gain_pp": v["test_once"]["obqa_gain_pp"],
                "wg_delta_pp": v["test_once"]["wg_delta_pp"],
                "piqa_delta_pp": v["test_once"]["piqa_delta_pp"],
                "test_ppl_rel_delta_pct": v["test_once"]["test_ppl_rel_delta_pct"],
            }
            for k, v in b4_results.items()
        },
        "sparse_6_midlate_3zone": {
            "donor_arc_gain_pp": donor_results["sparse_6_midlate"]["arc_gain_pp"],
            "b3_selected_alpha": s6_z3_res["b3_dev_selected"]["alpha"],
            "b3_arc_gain_pp": s6_z3_res["b3_test_once"]["arc_gain_pp"],
            "b3_test_ppl_pct": s6_z3_res["b3_test_once"]["test_ppl_rel_delta_pct"],
            "b3_mean_rel_delta": s6_z3_res["b3_test_once"]["mean_rel_delta"],
            "plasmid_selected": {
                "noise_mode": s6_z3_res["plasmid_dev_selected"]["noise_mode"],
                "alpha": s6_z3_res["plasmid_dev_selected"]["alpha"],
            },
            "plasmid_arc_gain_pp": s6_pl_arc,
            "plasmid_obqa_gain_pp": s6_z3_res["plasmid_test_once"]["obqa_gain_pp"],
            "plasmid_test_ppl_pct": s6_z3_res["plasmid_test_once"]["test_ppl_rel_delta_pct"],
            "plasmid_mean_rel_delta": s6_z3_res["plasmid_test_once"]["mean_rel_delta"],
            "recovery_pct_of_donor_lora": compute_recovery_pct(s6_pl_arc, donor_results["sparse_6_midlate"]["arc_gain_pp"]),
            "recovery_pct_of_b4_6matched_300step": compute_recovery_pct(s6_pl_arc, b4_6m_300_arc),
            "recovery_pct_of_b4_full64_300step": compute_recovery_pct(s6_pl_arc, b4_64_300_arc),
        },
        "sparse_8_fulldepth_4zone": {
            "donor_arc_gain_pp": donor_results["sparse_8_fulldepth"]["arc_gain_pp"],
            "b3_selected_alpha": s8_z4_res["b3_dev_selected"]["alpha"],
            "b3_arc_gain_pp": s8_z4_res["b3_test_once"]["arc_gain_pp"],
            "b3_test_ppl_pct": s8_z4_res["b3_test_once"]["test_ppl_rel_delta_pct"],
            "b3_mean_rel_delta": s8_z4_res["b3_test_once"]["mean_rel_delta"],
            "plasmid_selected": {
                "noise_mode": s8_z4_res["plasmid_dev_selected"]["noise_mode"],
                "alpha": s8_z4_res["plasmid_dev_selected"]["alpha"],
            },
            "plasmid_arc_gain_pp": s8_pl_arc,
            "plasmid_obqa_gain_pp": s8_z4_res["plasmid_test_once"]["obqa_gain_pp"],
            "plasmid_test_ppl_pct": s8_z4_res["plasmid_test_once"]["test_ppl_rel_delta_pct"],
            "plasmid_mean_rel_delta": s8_z4_res["plasmid_test_once"]["mean_rel_delta"],
            "recovery_pct_of_donor_lora": compute_recovery_pct(s8_pl_arc, donor_results["sparse_8_fulldepth"]["arc_gain_pp"]),
            "recovery_pct_of_b4_8matched_300step": compute_recovery_pct(s8_pl_arc, b4_8m_300_arc),
            "recovery_pct_of_b4_full64_300step": compute_recovery_pct(s8_pl_arc, b4_64_300_arc),
        },
        "sparse_8_fulldepth_diag": {
            "b3_selected_alpha": s8_diag_res["b3_dev_selected"]["alpha"],
            "b3_arc_gain_pp": s8_diag_res["b3_test_once"]["arc_gain_pp"],
            "plasmid_selected": {
                "noise_mode": s8_diag_res["plasmid_dev_selected"]["noise_mode"],
                "alpha": s8_diag_res["plasmid_dev_selected"]["alpha"],
            },
            "plasmid_arc_gain_pp": s8_diag_res["plasmid_test_once"]["arc_gain_pp"],
            "plasmid_obqa_gain_pp": s8_diag_res["plasmid_test_once"]["obqa_gain_pp"],
            "plasmid_test_ppl_pct": s8_diag_res["plasmid_test_once"]["test_ppl_rel_delta_pct"],
            "plasmid_mean_rel_delta": s8_diag_res["plasmid_test_once"]["mean_rel_delta"],
        },
        "paired_bootstrap_arc": boot_arc,
        "paired_bootstrap_obqa": boot_obqa,
    }

    payload = {
        "run_id": run_id,
        "seed": seed,
        "b3_alphas": b3_alphas,
        "plasmid_alphas": plasmid_alphas,
        "base_donor_a": {"dev": base_a_dev, "arc_challenge_test": base_a_arc, "openbookqa_test": base_a_obqa},
        "base_host_b": {
            "dev": base_b_dev,
            "dev_wikitext_ppl": round(base_b_dev_ppl, 4),
            "test_wikitext_ppl": round(base_b_test_ppl, 4),
            "arc_challenge_test": _strip_item_arrays(base_b_arc_full),
            "openbookqa_test": _strip_item_arrays(base_b_obqa_full),
            "winogrande_val": _strip_item_arrays(base_b_wg),
            "piqa_val": _strip_item_arrays(base_b_piqa),
        },
        "icl_5shot_host_b": icl_5shot_summary,
        "b4_ssm_lora_ceilings": b4_results,
        "phase1_geometry": {
            "target_candidate_diagnostics": target_candidate_diagnostics,
            "diag_s8_stats": diag_s8["stats"],
            "diag_s6_stats": diag_s6["stats"],
            "three_zone_defs": geom_z3["zone_defs_summary"],
            "three_zone_stats": geom_z3["per_layer_zone_stats"],
            "four_zone_defs": geom_z4["zone_defs_summary"],
            "four_zone_stats": geom_z4["per_layer_zone_stats"],
            "four_zone_fold_info": z4_fold_info,
            "four_zone_fp32_invariance": z4_inv_metrics,
            "elapsed_sec": phase1_elapsed,
        },
        "phase2_donor_results": donor_results,
        "phase2_elapsed_sec": phase2_elapsed,
        "phase3a_s8_diag": s8_diag_res,
        "phase3a_elapsed_sec": phase3a_elapsed,
        "phase3b_s6_3zone": s6_z3_res,
        "phase3b_s8_4zone": s8_z4_res,
        "phase3b_elapsed_sec": phase3b_elapsed,
        "phase4_paired_bootstrap": {"arc": boot_arc, "obqa": boot_obqa},
        "headline_summary": headline_summary,
        "total_elapsed_sec": round(time.time() - t_global, 2),
    }

    out_path = Path(args.results_dir) / f"mamba_stage1a_diag_7b_{run_id}.json"
    save_json_artifact(payload, out_path)
    print(f"\n[DONE] Saved Stage 1A Falcon-Mamba Diagnostic artifact to {out_path} ({payload['total_elapsed_sec']}s)", flush=True)
    print("HEADLINE SUMMARY:\n" + json.dumps(headline_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
