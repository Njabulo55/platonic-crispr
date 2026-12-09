from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.anchors import harvest_residual_states, load_anchor_prompts
from src.canonicalize import (
    apply_global_rotation,
    fold_rmsnorm_gains,
    random_orthogonal_matrix,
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
    evaluate_gate3_verdict,
    evaluate_gate4_verdict,
    evaluate_routing_accuracy,
    evaluate_wikitext2_ppl,
    load_wikitext2_chunks,
    run_alpha_sweep,
)
from src.gate3_procrustes import (
    normalized_rotation_drift,
    run_gate3_diagnostics,
)
from src.gate4_plasmid import harvest_mlp_deltas, train_plasmid_bank
from src.synthetic_skill import build_procedural_dataset
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 0: Tier 0 Rotated-Twin Control (invariance, exact R recovery, optional Gate 4 parity)"
    )
    p.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rotation_seed", type=int, default=1337)
    p.add_argument("--dtype", type=str, default="float32")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--max_tol", type=float, default=2e-4)
    p.add_argument("--rot_tol", type=float, default=5e-3)
    p.add_argument("--n_train_anchors", type=int, default=200)
    p.add_argument("--n_val_anchors", type=int, default=64)
    p.add_argument("--full_gate4", action="store_true", help="Also run full Tier 0 Gate 4 98-100%% parity check")
    p.add_argument("--target_layers", type=str, default="6-18")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--plasmid_steps", type=int, default=1200)
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _free_gpu(device: str) -> None:
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    print(f"[Tier 0] Loading {args.model} in {args.dtype} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Keep only ONE FP32 copy on GPU at a time so 16 GB VRAM GPUs (e.g., Kaggle T4/P100) never OOM.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    check_prompts = [
        "The platonic representation hypothesis suggests independently trained networks converge.",
        "In 1969, Apollo 11 landed on the Sea of Tranquility.",
        "[ZORVIX] Item: tiger. Sector:",
        "def orthogonal_procrustes(a, b): return u @ vt",
    ]
    enc = tokenizer(check_prompts, return_tensors="pt", padding=True).to(device)
    active_mask = enc["attention_mask"].bool().cpu()
    with torch.no_grad():
        logits_orig = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        ).logits.float().cpu()

    # 1. Verify exact RMSNorm gain folding invariance in-place
    fold_rmsnorm_gains(model)
    with torch.no_grad():
        logits_fold = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        ).logits.float().cpu()
    fold_diff = float((logits_orig[active_mask] - logits_fold[active_mask]).abs().max().item())
    assert fold_diff < args.max_tol, f"RMSNorm fold invariance FAILED: {fold_diff:.4e} >= {args.max_tol}"
    print(f"[Tier 0] RMSNorm fold invariance PASS | max_logit_diff={fold_diff:.3e} (tol={args.max_tol:.1e})")

    # Harvest folded Model A anchors while on GPU
    train_anchors, val_anchors = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
    )
    print(f"[Tier 0] Harvesting {len(train_anchors)} train / {len(val_anchors)} val anchors for Model A...")
    st_a_tr = harvest_residual_states(model, tokenizer, train_anchors, hook_point="post_attn_norm")
    st_a_va = harvest_residual_states(model, tokenizer, val_anchors, hook_point="post_attn_norm")

    d = model.config.hidden_size
    n_layers = model.config.num_hidden_layers
    R_true_64 = random_orthogonal_matrix(d, seed=args.rotation_seed, device="cpu", dtype=torch.float64)
    R_true = R_true_64.float()

    # Optionally preserve folded Model A on CPU for Gate 4 Donor LoRA training
    model_folded_cpu = None
    if args.full_gate4:
        model.to("cpu")
        _free_gpu(device)
        model_folded_cpu = copy.deepcopy(model)
        model.to(device)

    # 2. Verify exact global O(d) rotation invariance in-place on GPU copy using FP64 R_true
    apply_global_rotation(model, R_true_64)
    with torch.no_grad():
        logits_rot = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        ).logits.float().cpu()
    rot_abs = (logits_orig[active_mask] - logits_rot[active_mask]).abs()
    rot_diff = float(rot_abs.max().item())
    rot_mean_diff = float(rot_abs.mean().item())
    rot_top1_agree = float(
        (logits_orig[active_mask].argmax(dim=-1) == logits_rot[active_mask].argmax(dim=-1)).float().mean().item()
    )
    assert rot_diff < args.rot_tol and rot_mean_diff < 5e-4 and rot_top1_agree == 1.0, (
        f"Global rotation invariance FAILED: max={rot_diff:.4e} (tol={args.rot_tol}), "
        f"mean={rot_mean_diff:.4e}, top1_agree={rot_top1_agree:.4f}"
    )
    print(
        f"[Tier 0] Global O({d}) rotation invariance PASS | max_logit_diff={rot_diff:.3e} | "
        f"mean_abs_diff={rot_mean_diff:.3e} | top1_agreement={rot_top1_agree:.4f}"
    )

    print("[Tier 0] Harvesting anchors for rotated twin Model B...")
    st_b_tr = harvest_residual_states(model, tokenizer, train_anchors, hook_point="post_attn_norm")
    st_b_va = harvest_residual_states(model, tokenizer, val_anchors, hook_point="post_attn_norm")

    # 3. Verify Gate 3 recovers R_true from unlabeled SQuAD anchors
    identity_map = {l: l for l in range(n_layers)}
    diag = run_gate3_diagnostics(st_a_tr, st_b_tr, st_a_va, st_b_va, identity_map)
    R_est = diag["global_map"].R
    recovery_err = normalized_rotation_drift(R_true, R_est)
    gate3_verdict = evaluate_gate3_verdict(
        mean_global_cos=diag["mean_global_cos"],
        mean_local_cos=diag["mean_local_cos"],
        mean_drift=diag["mean_drift"],
        middle60_global_cos=diag["middle60_global_cos"],
        tier0_max_logit_diff=fold_diff,
        depth_drift=diag["depth_drift"],
    )
    print(
        f"[Tier 0] Gate 3 R recovery error={recovery_err:.4e} | "
        f"mean_global_cos={diag['mean_global_cos']:.4f} | mean_drift={diag['mean_drift']:.4f}"
    )

    report = {
        "tier": "tier0_twin",
        "run_id": run_id,
        "model": args.model,
        "dtype": args.dtype,
        "seed": args.seed,
        "rotation_seed": args.rotation_seed,
        "invariance": {
            "fold_max_logit_diff": fold_diff,
            "rotation_max_logit_diff": rot_diff,
            "rotation_mean_abs_diff": rot_mean_diff,
            "rotation_top1_agreement": rot_top1_agree,
            "fold_tolerance": args.max_tol,
            "rotation_tolerance": args.rot_tol,
            "passed": bool(fold_diff < args.max_tol and rot_diff < args.rot_tol and rot_top1_agree == 1.0),
        },
        "gate3": {
            "r_true_recovery_frobenius_norm": round(recovery_err, 6),
            "mean_global_cos": diag["mean_global_cos"],
            "mean_local_cos": diag["mean_local_cos"],
            "mean_drift": diag["mean_drift"],
            "verdict": gate3_verdict,
        },
    }

    # 4. Optional full Tier 0 Gate 4 zero-shot parity check (98%-100% target)
    if args.full_gate4:
        assert model_folded_cpu is not None
        train_rows, test_rows = build_procedural_dataset(seed=args.seed)
        target_layers = parse_layer_range(args.target_layers)

        # Park rotated twin on CPU while training Donor A on GPU
        model_rotated_cpu = model.to("cpu")
        _free_gpu(device)
        chunks = load_wikitext2_chunks(tokenizer, max_chunks=16, seq_len=256)

        # Move folded Donor A to GPU (use float16/bfloat16 on CUDA for fast LoRA training)
        train_dtype = torch.float16 if device == "cuda" else dtype
        model_a = model_folded_cpu.to(device=device, dtype=train_dtype).eval()
        base_a_acc = evaluate_routing_accuracy(model_a, tokenizer, test_rows)

        peft_a = train_mlp_donor_lora(
            base_model=model_a,
            tokenizer=tokenizer,
            train_rows=train_rows,
            target_layers=target_layers,
            r=args.rank,
            epochs=args.epochs,
        )
        donor_a_acc = evaluate_routing_accuracy(peft_a, tokenizer, test_rows)
        print(f"[Tier 0] Donor A LoRA acc={donor_a_acc:.4f} (base={base_a_acc:.4f})")
        delta_bank = harvest_mlp_deltas(
            peft_model=peft_a,
            tokenizer=tokenizer,
            task_prompts=[r["prompt"] for r in train_rows],
            neutral_prompts=train_anchors[:150],
            target_layers=target_layers,
        )
        del peft_a, model_a
        _free_gpu(device)

        plasmid_stats = {}
        plasmids = train_plasmid_bank(
            delta_bank=delta_bank,
            d_model=d,
            d_latent=args.d_latent,
            k=args.topk,
            steps=args.plasmid_steps,
            device=device,
            stats_out=plasmid_stats,
        )

        # Bring rotated twin Model B back to GPU in matching dtype for zero-shot graft evaluation
        model_b = model_rotated_cpu.to(device=device, dtype=train_dtype).eval()
        base_b_acc = evaluate_routing_accuracy(model_b, tokenizer, test_rows)
        base_ppl = evaluate_wikitext2_ppl(model_b, tokenizer, precomputed_chunks=chunks)
        print(f"[Tier 0] Rotated Twin Base B acc={base_b_acc:.4f} | WikiText-2 PPL={base_ppl:.3f}")
        global_maps = {l: diag["global_map"] for l in target_layers}
        sweep = run_alpha_sweep(
            host_model=model_b,
            tokenizer=tokenizer,
            eval_rows=test_rows,
            plasmids=plasmids,
            layer_map=identity_map,
            procrustes_maps=global_maps,
            alphas=[0.0, 0.5, 1.0, 1.25],
            clamp_ratio=None,
            wikitext_chunks=chunks,
            base_ppl=base_ppl,
        )
        gate4_verdict = evaluate_gate4_verdict(
            tier="tier0_twin",
            base_b_acc=base_b_acc,
            donor_a_base_acc=base_a_acc,
            donor_a_lora_acc=donor_a_acc,
            sweep_rows=sweep,
        )
        report["gate4_control"] = {
            "base_a_acc": round(base_a_acc, 4),
            "donor_a_lora_acc": round(donor_a_acc, 4),
            "base_b_acc": round(base_b_acc, 4),
            "base_b_ppl": round(base_ppl, 4),
            "plasmid_train_stats": plasmid_stats,
            "alpha_sweep": sweep,
            "verdict": gate4_verdict,
        }
        print(
            f"[Tier 0] Gate 4 Control Verdict: {gate4_verdict['status']} "
            f"(recovery={gate4_verdict['recovery_ratio']:.3f})"
        )

    out_path = save_json_artifact(report, Path(args.results_dir) / f"tier0_twin_{run_id}.json")
    print(f"[Tier 0] Saved report to {out_path}")


if __name__ == "__main__":
    main()
