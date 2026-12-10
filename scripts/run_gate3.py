from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.anchors import harvest_dual_residual_states, load_anchor_prompts
from src.canonicalize import (
    apply_global_rotation,
    detect_norm_type,
    fold_rmsnorm_gains,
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
from src.eval_harness import evaluate_gate3_verdict, load_wikitext2_chunks
from src.gate3_procrustes import (
    build_proportional_layer_map,
    evaluate_lmc_barrier,
    evaluate_outer_gauge_weight_alignment,
    match_layers_by_r2,
    run_gate3_diagnostics,
    save_gate3_artifacts,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: Gate 3 Alignment, CKA/PCA-256 Procrustes, Depth Drift & LMC Barrier")
    p.add_argument("--model_a", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--model_b", type=str, default="TinyLlama/TinyLlama_v1.1")
    p.add_argument("--revision_a", type=str, default=None, help="Optional HF revision/seed branch for Model A")
    p.add_argument("--revision_b", type=str, default=None, help="Optional HF revision/seed branch for Model B")
    p.add_argument("--tier", type=str, default="tier2_cross_model")
    p.add_argument("--norm_type", type=str, choices=["auto", "rmsnorm", "layernorm"], default="auto")
    p.add_argument("--anchor_style", type=str, choices=["complete_sentence", "content_prefix"], default="complete_sentence")
    p.add_argument("--scale_mode", type=str, choices=["spread", "median_rms", "ls"], default="spread")
    p.add_argument("--layer_map_mode", type=str, choices=["dtw", "proportional_1to1"], default="dtw")
    p.add_argument("--n_train_anchors", type=int, default=2500)
    p.add_argument("--n_val_anchors", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--pca_k", type=int, default=256)
    p.add_argument("--piecewise_blocks", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--run_lmc", action="store_true", help="Evaluate Tier 1 LMC barrier before vs after global R rotation")
    p.add_argument("--out_dir", type=str, default="artifacts/gate3_smol_tiny")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _maybe_plot_r2_heatmap(r2_mat: torch.Tensor, out_path: Path, title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(r2_mat.numpy(), aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xlabel("Model B Layer")
    ax.set_ylabel("Model A Layer")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Held-out Linear CKA Similarity")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_prompts, val_prompts = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
        anchor_style=args.anchor_style,
    )
    print(
        f"[Gate 3] Loaded {len(train_prompts)} train / {len(val_prompts)} val SQuAD anchors "
        f"(style={args.anchor_style}, scale_mode={args.scale_mode}, layer_map_mode={args.layer_map_mode}).",
        flush=True,
    )

    rev_a_tag = f"@{args.revision_a}" if args.revision_a else ""
    rev_b_tag = f"@{args.revision_b}" if args.revision_b else ""
    tok_a_kw = {"revision": args.revision_a} if args.revision_a else {}
    tok_b_kw = {"revision": args.revision_b} if args.revision_b else {}

    print(f"[Gate 3] Loading Model A: {args.model_a}{rev_a_tag}", flush=True)
    tok_a = AutoTokenizer.from_pretrained(args.model_a, **tok_a_kw)
    model_a = load_causal_lm(args.model_a, dtype=dtype, revision=args.revision_a).to(device).eval()
    norm_type = detect_norm_type(model_a) if args.norm_type == "auto" else args.norm_type
    print(f"[Gate 3] Active norm_type={norm_type} | pca_k={args.pca_k}", flush=True)
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a)

    def _extract_outer_weights(m):
        if is_hf_olmo(m):
            tr = m.model.transformer
            e_w = tr.wte.weight.detach().cpu().float()
            h_mod = getattr(tr, "ff_out", None)
            h_w = h_mod.weight.detach().cpu().float() if h_mod is not None else e_w.clone()
            return e_w, h_w
        e_w = m.model.embed_tokens.weight.detach().cpu().float()
        h_w = m.lm_head.weight.detach().cpu().float()
        return e_w, h_w

    e_a, w_head_a = _extract_outer_weights(model_a)
    a_layer_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_prompts, batch_size=args.batch_size)
    a_layer_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_prompts, batch_size=args.batch_size)

    if args.run_lmc:
        model_a.to("cpu")
    else:
        del model_a
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"[Gate 3] Loading Model B: {args.model_b}{rev_b_tag}", flush=True)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, **tok_b_kw)
    model_b = load_causal_lm(args.model_b, dtype=dtype, revision=args.revision_b).to(device).eval()
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_b)

    e_b, w_head_b = _extract_outer_weights(model_b)
    b_layer_tr, b_mlp_tr = harvest_dual_residual_states(model_b, tok_b, train_prompts, batch_size=args.batch_size)
    b_layer_va, b_mlp_va = harvest_dual_residual_states(model_b, tok_b, val_prompts, batch_size=args.batch_size)

    if args.run_lmc:
        model_b.to("cpu")
    else:
        del model_b
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[Gate 3] Solving L_A x L_B layer correspondence (Linear CKA + DTW)...", flush=True)
    dtw_layer_map, r2_mat = match_layers_by_r2(a_layer_tr, b_layer_tr, a_layer_va, b_layer_va)
    if args.layer_map_mode == "proportional_1to1":
        layer_map = build_proportional_layer_map(len(a_layer_tr), len(b_layer_tr))
        print(f"[Gate 3] Using proportional_1to1 layer_map (L_A={len(a_layer_tr)} -> L_B={len(b_layer_tr)}): {layer_map}", flush=True)
    else:
        layer_map = dtw_layer_map
    _maybe_plot_r2_heatmap(
        r2_mat,
        out_dir / f"{args.tier}_cka_heatmap.png",
        f"Gate 3 CKA ({args.tier}): {Path(args.model_a).name}{rev_a_tag} -> {Path(args.model_b).name}{rev_b_tag}",
    )

    print("[Gate 3] Fitting layer_out Procrustes + Top-k PCA & depth drift diagnostics...", flush=True)
    diag_layer = run_gate3_diagnostics(
        a_layer_tr,
        b_layer_tr,
        a_layer_va,
        b_layer_va,
        layer_map,
        norm_type=norm_type,
        piecewise_blocks=args.piecewise_blocks,
        pca_k=args.pca_k,
        scale_mode=args.scale_mode,
    )
    print("[Gate 3] Fitting post_attn_norm Procrustes + Top-k PCA diagnostics...", flush=True)
    diag_mlp = run_gate3_diagnostics(
        a_mlp_tr,
        b_mlp_tr,
        a_mlp_va,
        b_mlp_va,
        layer_map,
        norm_type=norm_type,
        piecewise_blocks=args.piecewise_blocks,
        pca_k=args.pca_k,
        scale_mode=args.scale_mode,
    )

    lmc_report = None
    lmc_drop_pct = None
    if args.run_lmc:
        print("[Gate 3] Evaluating Tier 1 LMC barrier (raw vs global full R vs global PCA-256 R)...", flush=True)
        chunks = load_wikitext2_chunks(tok_a, max_chunks=16, seq_len=256)
        # Keep probe on GPU, source state_dicts on CPU inside evaluate_lmc_barrier
        model_a.to(device)
        raw_lmc = evaluate_lmc_barrier(model_a, model_b, tok_a, chunks, num_steps=11)
        print(
            f"[Gate 3] Raw LMC: loss_a={raw_lmc['loss_a']:.4f}, loss_b={raw_lmc['loss_b']:.4f}, "
            f"peak={raw_lmc['peak_loss']:.4f}, barrier={raw_lmc['barrier']:.4f}",
            flush=True,
        )

        # Rotate a CPU copy of Model B by Global Full-Rank R^T (mapping B -> A's basis)
        model_b_rot_full = copy.deepcopy(model_b)
        apply_global_rotation(model_b_rot_full, diag_layer["global_map"].R.T)
        rot_full_lmc = evaluate_lmc_barrier(model_a, model_b_rot_full, tok_a, chunks, num_steps=11)
        del model_b_rot_full
        drop_full_pct = (
            (raw_lmc["barrier"] - rot_full_lmc["barrier"]) / max(abs(raw_lmc["barrier"]), 1e-8)
        ) * 100.0
        print(
            f"[Gate 3] Global Full-R LMC: peak={rot_full_lmc['peak_loss']:.4f}, "
            f"barrier={rot_full_lmc['barrier']:.4f} ({drop_full_pct:+.2f}% drop)",
            flush=True,
        )

        # Rotate a CPU copy of Model B by Global PCA-256 Lifted Orthogonal R^T
        model_b_rot_pca = copy.deepcopy(model_b)
        apply_global_rotation(model_b_rot_pca, diag_layer["global_pca_ortho_map"].R.T)
        rot_pca_lmc = evaluate_lmc_barrier(model_a, model_b_rot_pca, tok_a, chunks, num_steps=11)
        del model_b_rot_pca
        drop_pca_pct = (
            (raw_lmc["barrier"] - rot_pca_lmc["barrier"]) / max(abs(raw_lmc["barrier"]), 1e-8)
        ) * 100.0
        print(
            f"[Gate 3] Global PCA-{args.pca_k} R LMC: peak={rot_pca_lmc['peak_loss']:.4f}, "
            f"barrier={rot_pca_lmc['barrier']:.4f} ({drop_pca_pct:+.2f}% drop)",
            flush=True,
        )

        lmc_drop_pct = max(drop_full_pct, drop_pca_pct)
        lmc_report = {
            "raw_lmc": raw_lmc,
            "rotated_global_full_lmc": rot_full_lmc,
            "rotated_global_pca256_lmc": rot_pca_lmc,
            "barrier_drop_full_pct": round(drop_full_pct, 2),
            "barrier_drop_pca256_pct": round(drop_pca_pct, 2),
            "best_barrier_drop_pct": round(lmc_drop_pct, 2),
        }

    verdict = evaluate_gate3_verdict(
        mean_global_cos=diag_layer["mean_global_cos"],
        mean_local_cos=diag_layer["mean_local_cos"],
        mean_drift=diag_layer["mean_drift"],
        middle60_global_cos=diag_layer["middle60_global_cos"],
        lmc_barrier_drop_pct=lmc_drop_pct,
        depth_drift=diag_layer["depth_drift"],
    )

    save_gate3_artifacts(out_dir, layer_map, r2_mat, diag_layer, plasmid_diagnostics=diag_mlp)

    def _pack_diag(d: dict) -> dict:
        return {
            "mean_global_cos": d["mean_global_cos"],
            "mean_local_cos": d["mean_local_cos"],
            "mean_centered_global_cos": d["mean_centered_global_cos"],
            "mean_centered_local_cos": d["mean_centered_local_cos"],
            "mean_centered_pca256_cos": d["mean_centered_pca256_cos"],
            "mean_centered_late_stacked_cos": d["mean_centered_late_stacked_cos"],
            "late_layers_a": d["late_layers_a"],
            "late_half_centered_late_stacked_cos": d["late_half_centered_late_stacked_cos"],
            "late_half_r2_late_stacked": d["late_half_r2_late_stacked"],
            "mean_r2_pca256": d["mean_r2_pca256"],
            "mean_r2_global_pca256": d["mean_r2_global_pca256"],
            "mean_r2_local_affine": d["mean_r2_local_affine"],
            "mean_r2_late_stacked": d["mean_r2_late_stacked"],
            "middle60_global_cos": d["middle60_global_cos"],
            "middle60_local_cos": d["middle60_local_cos"],
            "mean_drift": d["mean_drift"],
            "pca_mean_drift": d["pca_mean_drift"],
            "piecewise_mean_cos": d["piecewise"]["mean_piecewise_cos"],
            "piecewise_blocks": d["piecewise"]["blocks"],
            "layer_metrics": d["layer_metrics"],
            "depth_drift": d["depth_drift"],
            "pca_depth_drift": d["pca_depth_drift"],
        }

    outer_gauge_report = None
    if e_a.shape == e_b.shape and w_head_a.shape == w_head_b.shape:
        from src.gate3_procrustes import (
            fit_centered_orthogonal_procrustes,
            fit_origin_fixed_procrustes,
            mean_center_rows,
            rms_normalize_rows,
        )

        sorted_la = sorted(layer_map.keys())
        r_first = diag_layer["per_layer_fixed"][sorted_la[0]].R
        r_last = diag_layer["per_layer_fixed"][sorted_la[-1]].R
        r_global = diag_layer["global_map"].R

        # Fit pre-Block-0 R_emb directly on unique SQuAD train token embeddings (disjoint from held-out vocab)
        r_emb = None
        heldout_idx = None
        try:
            vocab_n = int(e_a.size(0))
            if tok_a.get_vocab() == tok_b.get_vocab():
                seen_ids: set[int] = set()
                for p_txt in train_prompts:
                    seen_ids.update(tok_a.encode(p_txt, add_special_tokens=False))
                train_tid = sorted(tid for tid in seen_ids if 0 <= tid < vocab_n)
                if len(train_tid) >= 256:
                    tid_t = torch.tensor(train_tid, dtype=torch.long)
                    prep_fn = rms_normalize_rows if norm_type == "rmsnorm" else mean_center_rows
                    fit_fn = fit_origin_fixed_procrustes if norm_type == "rmsnorm" else fit_centered_orthogonal_procrustes
                    r_emb = fit_fn(prep_fn(e_a[tid_t]), prep_fn(e_b[tid_t])).R
                    mask_seen = torch.zeros(vocab_n, dtype=torch.bool)
                    mask_seen[tid_t] = True
                    heldout_idx = torch.where(~mask_seen)[0]
        except Exception as exc:
            print(f"[Gate 3] Skipped pre-Block-0 R_emb check: {exc}", flush=True)

        outer_gauge_report = evaluate_outer_gauge_weight_alignment(
            E_A=e_a,
            E_B=e_b,
            W_head_A=w_head_a,
            W_head_B=w_head_b,
            R_first=r_first,
            R_last=r_last,
            R_global=r_global,
            R_emb=r_emb,
            heldout_embed_indices=heldout_idx,
        )
        emb_pre = outer_gauge_report["embed_tokens"].get("rotated_R_embed_pre_block0_heldout")
        emb_pre_msg = (
            f", R_emb(heldout)={emb_pre['mean_row_cos']:.4f} (top1={emb_pre['top1_token_retrieval']:.4f})"
            if emb_pre is not None
            else ""
        )
        print(
            f"[Gate 3] Outer-Gauge Weights | embed_tokens cos: raw={outer_gauge_report['embed_tokens']['raw_unrotated']['mean_row_cos']:.4f} "
            f"-> R0={outer_gauge_report['embed_tokens']['rotated_R_layer0']['mean_row_cos']:.4f} "
            f"(top1={outer_gauge_report['embed_tokens']['rotated_R_layer0']['top1_token_retrieval']:.4f}){emb_pre_msg} | "
            f"lm_head cos: raw={outer_gauge_report['lm_head']['raw_unrotated']['mean_row_cos']:.4f} "
            f"-> R_last={outer_gauge_report['lm_head']['rotated_R_last_layer']['mean_row_cos']:.4f} "
            f"(top1={outer_gauge_report['lm_head']['rotated_R_last_layer']['top1_token_retrieval']:.4f}), "
            f"R_glob={outer_gauge_report['lm_head']['rotated_R_global']['mean_row_cos']:.4f}",
            flush=True,
        )

    report = {
        "tier": args.tier,
        "run_id": run_id,
        "model_a": args.model_a,
        "revision_a": args.revision_a,
        "model_b": args.model_b,
        "revision_b": args.revision_b,
        "norm_type": norm_type,
        "anchor_style": args.anchor_style,
        "scale_mode": args.scale_mode,
        "layer_map_mode": args.layer_map_mode,
        "pca_k": args.pca_k,
        "n_train_anchors": args.n_train_anchors,
        "n_val_anchors": args.n_val_anchors,
        "mean_row_max_cka": round(float(r2_mat.max(dim=1).values.mean().item()), 4),
        "layer_map": {str(k): v for k, v in layer_map.items()},
        "dtw_layer_map": {str(k): v for k, v in dtw_layer_map.items()},
        "layer_out_diagnostics": _pack_diag(diag_layer),
        "post_attn_norm_diagnostics": _pack_diag(diag_mlp),
        "outer_gauge_weights": outer_gauge_report,
        "lmc": lmc_report,
        "verdict": verdict,
    }
    save_json_artifact(report, out_dir / "gate3_report.json")
    res_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_gate3_{run_id}.json")
    print(
        f"[Gate 3] Verdict: {verdict['status']} | "
        f"raw_global_cos={diag_layer['mean_global_cos']:.4f} | "
        f"centered_global_cos={diag_layer['mean_centered_global_cos']:.4f} | "
        f"centered_pca256_cos={diag_layer['mean_centered_pca256_cos']:.4f} | "
        f"r2_pca256={diag_layer['mean_r2_pca256']:.4f} | "
        f"drift(full/pca)={diag_layer['mean_drift']:.4f}/{diag_layer['pca_mean_drift']:.4f}",
        flush=True,
    )
    print(f"[Gate 3] Artifacts saved to {out_dir} and {res_path}", flush=True)


if __name__ == "__main__":
    main()
