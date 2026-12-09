from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.canonicalize import fold_rmsnorm_gains
from src.config import (
    generate_run_id,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import evaluate_routing_accuracy
from src.gate3_procrustes import load_gate3_artifacts
from src.gate4_plasmid import ZeroShotPlasmidGraft, load_plasmid_bank
from src.synthetic_skill import build_task_dataset
from src.theta_bridge import load_theta_pipeline, run_theta_plasmid_roundtrip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Upgraded Gate 1: Theta-3B Plasmid Roundtrip & AdaLN Text-Conditioned Interpolation"
    )
    p.add_argument("--plasmid_dir_a", type=str, default="artifacts/plasmids_smol")
    p.add_argument(
        "--description_a",
        type=str,
        default="Sparse TopK residual skill plasmid mapping semantic categories under ZORVIX protocol to cardinal routing codes",
    )
    p.add_argument("--plasmid_dir_b", type=str, default=None, help="Optional second skill plasmid (e.g., [KALDOR]) for AdaLN shift & interpolation")
    p.add_argument(
        "--description_b",
        type=str,
        default="Sparse TopK residual skill plasmid mapping semantic categories under KALDOR protocol to permuted cardinal routing codes",
    )
    p.add_argument("--theta_model", type=str, default="weightspacelabs/theta-3B")
    p.add_argument("--host_model", type=str, default=None, help="Optional host LLM (Model A or Model B) to evaluate task accuracy after Theta roundtrip")
    p.add_argument("--gate3_dir", type=str, default=None, help="Gate 3 maps if evaluating on cross-model Host B (omit to evaluate directly on Donor A)")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_dir", type=str, default="results/theta_plasmid_roundtrip")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    plasmids_a, meta_a = load_plasmid_bank(args.plasmid_dir_a, device="cpu")
    plasmids_b = None
    if args.plasmid_dir_b:
        plasmids_b, _ = load_plasmid_bank(args.plasmid_dir_b, device="cpu")

    # Deterministic synthetic residual probe vectors to measure functional output R^2
    gen = torch.Generator().manual_seed(args.seed)
    d_model = int(meta_a.get("d_model", next(iter(plasmids_a.values())).d_model))
    probe_inputs = {l: torch.randn((128, d_model), generator=gen) for l in plasmids_a}

    eval_fn = None
    if args.host_model:
        tok = AutoTokenizer.from_pretrained(args.host_model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        host = AutoModelForCausalLM.from_pretrained(args.host_model, torch_dtype=dtype).to(device).eval()
        fold_rmsnorm_gains(host)

        _, test_rows_a = build_task_dataset(task=meta_a.get("task", "procedural"), seed=args.seed)
        _, test_rows_b = build_task_dataset(task="procedural_alt", seed=args.seed)

        if args.gate3_dir:
            g3 = load_gate3_artifacts(args.gate3_dir)
            layer_map = g3["layer_map"]
            pmaps = g3.get("post_attn_per_layer_affine", g3["per_layer_affine"])
        else:
            from src.gate3_procrustes import ProcrustesMap

            layer_map = {l: l for l in plasmids_a}
            eye = torch.eye(d_model, dtype=torch.float32)
            zeros = torch.zeros(d_model, dtype=torch.float32)
            id_map = ProcrustesMap(R=eye, s=1.0, mu_A=zeros, mu_B=zeros)
            pmaps = {l: id_map for l in plasmids_a}

        def _eval_plasmids(pl_bank):
            with ZeroShotPlasmidGraft(
                host_model=host,
                plasmids=pl_bank,
                layer_map=layer_map,
                procrustes_maps=pmaps,
                alpha=args.alpha,
            ):
                acc_a = evaluate_routing_accuracy(host, tok, test_rows_a)
                out = {"task_a_accuracy": round(float(acc_a), 4)}
                if plasmids_b is not None:
                    acc_b = evaluate_routing_accuracy(host, tok, test_rows_b)
                    out["task_b_accuracy"] = round(float(acc_b), 4)
                return out

        eval_fn = _eval_plasmids

    print(f"[Upgraded Gate 1] Loading Theta pipeline: {args.theta_model}")
    pipeline = load_theta_pipeline(args.theta_model, device=device)

    results = run_theta_plasmid_roundtrip(
        pipeline=pipeline,
        plasmids_a=plasmids_a,
        description_a=args.description_a,
        probe_inputs=probe_inputs,
        plasmids_b=plasmids_b,
        description_b=args.description_b if plasmids_b is not None else None,
        eval_plasmids_fn=eval_fn,
    )

    payload = {
        "experiment": "upgraded_gate1_theta_plasmid_roundtrip",
        "run_id": run_id,
        "theta_model": args.theta_model,
        "plasmid_dir_a": str(args.plasmid_dir_a),
        "plasmid_dir_b": str(args.plasmid_dir_b) if args.plasmid_dir_b else None,
        "host_model": args.host_model,
        "results": results,
    }
    out_path = save_json_artifact(payload, Path(args.out_dir) / f"theta_plasmid_roundtrip_{run_id}.json")
    wm = results["roundtrip_weight_metrics"]
    print(
        f"[Upgraded Gate 1] Roundtrip MSE={wm['recon_mse']:.6f} | "
        f"weight_cos={wm['weight_cosine_sim']:.4f} | "
        f"rel_L2={wm['relative_l2_error']:.4f}"
    )
    print(f"[Upgraded Gate 1] Saved report to {out_path}")


if __name__ == "__main__":
    main()
