from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import (
    generate_run_id,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
from src.gate3_procrustes import load_gate3_artifacts
from src.theta_bridge import load_theta_pipeline, run_theta_symmetry_test


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 3 x Theta Section 2.2 Symmetry Test: Raw vs Gate-3-Canonicalized models in Theta latent space"
    )
    p.add_argument("--model_a", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--model_b", type=str, default="TinyLlama/TinyLlama_v1.1")
    p.add_argument("--gate3_dir", type=str, default="artifacts/gate3_smol_tiny")
    p.add_argument("--theta_model", type=str, default="weightspacelabs/theta-3B")
    p.add_argument(
        "--description",
        type=str,
        default="Pretrained autoregressive Llama causal language model transformer checkpoint",
    )
    p.add_argument("--norm_type", type=str, choices=["rmsnorm", "layernorm"], default="rmsnorm")
    p.add_argument("--eval_interpolation_ppl", action="store_true", help="Evaluate WikiText-2 PPL along latent interpolation (requires identical architectures)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_dir", type=str, default="results/theta_gate3_symmetry")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    gate3 = load_gate3_artifacts(args.gate3_dir)
    R_global = gate3["global_map"].R

    print(f"[Theta Sec 2.2] Loading Theta pipeline: {args.theta_model}")
    pipeline = load_theta_pipeline(args.theta_model, device=device)

    print(f"[Theta Sec 2.2] Loading Model A ({args.model_a}) and Model B ({args.model_b})...")
    model_a = AutoModelForCausalLM.from_pretrained(args.model_a, torch_dtype=dtype).to("cpu").eval()
    model_b = AutoModelForCausalLM.from_pretrained(args.model_b, torch_dtype=dtype).to("cpu").eval()

    eval_fn = None
    if args.eval_interpolation_ppl:
        tok_a = AutoTokenizer.from_pretrained(args.model_a)
        chunks = load_wikitext2_chunks(tok_a, max_chunks=8, seq_len=256)
        probe_model = copy.deepcopy(model_a).to(device).eval()

        def _eval_sd(sd):
            probe_model.load_state_dict(sd, strict=False)
            return evaluate_wikitext2_ppl(probe_model, tok_a, precomputed_chunks=chunks)

        eval_fn = _eval_sd

    results = run_theta_symmetry_test(
        pipeline=pipeline,
        model_a=model_a,
        model_b=model_b,
        R_global_a_to_b=R_global,
        description=args.description,
        eval_state_dict_fn=eval_fn,
        apply_rmsnorm_fold=(args.norm_type == "rmsnorm"),
    )

    payload = {
        "experiment": "theta_section_2_2_symmetry_test",
        "run_id": run_id,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "theta_model": args.theta_model,
        "gate3_dir": str(args.gate3_dir),
        "results": results,
    }
    out_path = save_json_artifact(payload, Path(args.out_dir) / f"theta_gate3_symmetry_{run_id}.json")
    comp = results["comparison"]
    print(
        f"[Theta Sec 2.2] Latent L2 reduction={comp['latent_l2_reduction_pct']:+.2f}% | "
        f"Latent cos gain={comp['latent_cosine_gain']:+.4f} | "
        f"Recon MSE delta={comp['recon_mse_delta']:+.6f}"
    )
    print(f"[Theta Sec 2.2] Saved report to {out_path}")


if __name__ == "__main__":
    main()
