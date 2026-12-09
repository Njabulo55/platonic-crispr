from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.anchors import harvest_residual_states, load_anchor_prompts
from src.canonicalize import apply_global_rotation, fold_rmsnorm_gains
from src.config import (
    generate_run_id,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import evaluate_gate3_verdict, load_wikitext2_chunks
from src.gate3_procrustes import (
    evaluate_lmc_barrier,
    match_layers_by_r2,
    run_gate3_diagnostics,
    save_gate3_artifacts,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: Gate 3 Alignment, R^2 Layer Matching & Rotational Depth Drift")
    p.add_argument("--model_a", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--model_b", type=str, default="TinyLlama/TinyLlama_v1.1")
    p.add_argument("--tier", type=str, default="tier2_cross_model")
    p.add_argument("--norm_type", type=str, choices=["rmsnorm", "layernorm"], default="rmsnorm")
    p.add_argument("--n_train_anchors", type=int, default=600)
    p.add_argument("--n_val_anchors", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=16)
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
    fig.colorbar(im, ax=ax, label="Held-out Affine Procrustes R^2")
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
    )
    print(f"[Gate 3] Loaded {len(train_prompts)} train / {len(val_prompts)} val SQuAD anchors.")

    # Load and harvest Model A (then optionally keep or offload depending on LMC)
    print(f"[Gate 3] Loading Model A: {args.model_a}")
    tok_a = AutoTokenizer.from_pretrained(args.model_a)
    model_a = AutoModelForCausalLM.from_pretrained(args.model_a, torch_dtype=dtype).to(device).eval()
    if args.norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a)

    a_layer_tr = harvest_residual_states(model_a, tok_a, train_prompts, batch_size=args.batch_size, hook_point="layer_out")
    a_layer_va = harvest_residual_states(model_a, tok_a, val_prompts, batch_size=args.batch_size, hook_point="layer_out")
    a_mlp_tr = harvest_residual_states(model_a, tok_a, train_prompts, batch_size=args.batch_size, hook_point="post_attn_norm")
    a_mlp_va = harvest_residual_states(model_a, tok_a, val_prompts, batch_size=args.batch_size, hook_point="post_attn_norm")

    if not args.run_lmc:
        del model_a
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"[Gate 3] Loading Model B: {args.model_b}")
    tok_b = AutoTokenizer.from_pretrained(args.model_b)
    model_b = AutoModelForCausalLM.from_pretrained(args.model_b, torch_dtype=dtype).to(device).eval()
    if args.norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_b)

    b_layer_tr = harvest_residual_states(model_b, tok_b, train_prompts, batch_size=args.batch_size, hook_point="layer_out")
    b_layer_va = harvest_residual_states(model_b, tok_b, val_prompts, batch_size=args.batch_size, hook_point="layer_out")
    b_mlp_tr = harvest_residual_states(model_b, tok_b, train_prompts, batch_size=args.batch_size, hook_point="post_attn_norm")
    b_mlp_va = harvest_residual_states(model_b, tok_b, val_prompts, batch_size=args.batch_size, hook_point="post_attn_norm")

    print("[Gate 3] Solving L_A x L_B held-out Procrustes R^2 layer correspondence...")
    layer_map, r2_mat = match_layers_by_r2(a_layer_tr, b_layer_tr, a_layer_va, b_layer_va)
    _maybe_plot_r2_heatmap(
        r2_mat,
        out_dir / "r2_heatmap.png",
        f"Gate 3 R^2: {Path(args.model_a).name} -> {Path(args.model_b).name}",
    )

    diag_layer = run_gate3_diagnostics(
        a_layer_tr,
        b_layer_tr,
        a_layer_va,
        b_layer_va,
        layer_map,
        norm_type=args.norm_type,
        piecewise_blocks=args.piecewise_blocks,
    )
    diag_mlp = run_gate3_diagnostics(
        a_mlp_tr,
        b_mlp_tr,
        a_mlp_va,
        b_mlp_va,
        layer_map,
        norm_type=args.norm_type,
        piecewise_blocks=args.piecewise_blocks,
    )

    lmc_report = None
    lmc_drop_pct = None
    if args.run_lmc:
        print("[Gate 3] Evaluating Tier 1 LMC barrier before vs after Gate 3 global R rotation...")
        chunks = load_wikitext2_chunks(tok_a, max_chunks=16, seq_len=256)
        raw_lmc = evaluate_lmc_barrier(model_a, model_b, tok_a, chunks, num_steps=11)
        model_b_rot = copy.deepcopy(model_b)
        apply_global_rotation(model_b_rot, diag_layer["global_map"].R.T)
        rot_lmc = evaluate_lmc_barrier(model_a, model_b_rot, tok_a, chunks, num_steps=11)
        lmc_drop_pct = (
            (raw_lmc["barrier"] - rot_lmc["barrier"]) / max(abs(raw_lmc["barrier"]), 1e-8)
        ) * 100.0
        lmc_report = {
            "raw_lmc": raw_lmc,
            "rotated_lmc": rot_lmc,
            "barrier_drop_pct": round(lmc_drop_pct, 2),
        }
        print(
            f"[Gate 3] LMC Barrier: raw={raw_lmc['barrier']:.4f} -> "
            f"rotated={rot_lmc['barrier']:.4f} ({lmc_drop_pct:+.2f}%)"
        )

    verdict = evaluate_gate3_verdict(
        mean_global_cos=diag_layer["mean_global_cos"],
        mean_local_cos=diag_layer["mean_local_cos"],
        mean_drift=diag_layer["mean_drift"],
        middle60_global_cos=diag_layer["middle60_global_cos"],
        lmc_barrier_drop_pct=lmc_drop_pct,
        depth_drift=diag_layer["depth_drift"],
    )

    save_gate3_artifacts(out_dir, layer_map, r2_mat, diag_layer, plasmid_diagnostics=diag_mlp)

    report = {
        "tier": args.tier,
        "run_id": run_id,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "norm_type": args.norm_type,
        "n_train_anchors": args.n_train_anchors,
        "n_val_anchors": args.n_val_anchors,
        "layer_map": {str(k): v for k, v in layer_map.items()},
        "layer_out_diagnostics": {
            "mean_global_cos": diag_layer["mean_global_cos"],
            "mean_local_cos": diag_layer["mean_local_cos"],
            "middle60_global_cos": diag_layer["middle60_global_cos"],
            "middle60_local_cos": diag_layer["middle60_local_cos"],
            "mean_drift": diag_layer["mean_drift"],
            "piecewise_mean_cos": diag_layer["piecewise"]["mean_piecewise_cos"],
            "piecewise_blocks": diag_layer["piecewise"]["blocks"],
            "layer_metrics": diag_layer["layer_metrics"],
            "depth_drift": diag_layer["depth_drift"],
        },
        "post_attn_norm_diagnostics": {
            "mean_global_cos": diag_mlp["mean_global_cos"],
            "mean_local_cos": diag_mlp["mean_local_cos"],
            "mean_drift": diag_mlp["mean_drift"],
        },
        "lmc": lmc_report,
        "verdict": verdict,
    }
    save_json_artifact(report, out_dir / "gate3_report.json")
    res_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_gate3_{run_id}.json")
    print(
        f"[Gate 3] Verdict: {verdict['status']} | "
        f"global_cos={diag_layer['mean_global_cos']:.4f}, "
        f"local_cos={diag_layer['mean_local_cos']:.4f}, "
        f"piecewise_cos={diag_layer['piecewise']['mean_piecewise_cos']:.4f}, "
        f"mean_drift={diag_layer['mean_drift']:.4f}"
    )
    print(f"[Gate 3] Artifacts saved to {out_dir} and {res_path}")


if __name__ == "__main__":
    main()
