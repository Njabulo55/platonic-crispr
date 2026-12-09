from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.canonicalize import fold_rmsnorm_gains
from src.config import (
    generate_run_id,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import (
    evaluate_gate4_verdict,
    evaluate_routing_accuracy,
    evaluate_wikitext2_ppl,
    load_wikitext2_chunks,
    run_alpha_sweep,
    run_layer_ablation,
)
from src.gate3_procrustes import load_gate3_artifacts
from src.gate4_plasmid import load_plasmid_bank, run_fast_absorption_distillation
from src.synthetic_skill import build_task_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4: Zero-Shot Plasmid Graft into Frozen Model B + Alpha Sweep + WikiText-2 PPL")
    p.add_argument("--model_b", type=str, default="TinyLlama/TinyLlama_v1.1")
    p.add_argument("--tier", type=str, default="tier2_cross_model")
    p.add_argument("--gate3_dir", type=str, default="artifacts/gate3_smol_tiny")
    p.add_argument("--plasmid_dir", type=str, default="artifacts/plasmids_smol")
    p.add_argument("--map_mode", type=str, choices=["global", "local_affine", "both"], default="both")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    p.add_argument("--clamp_ratio", type=float, default=0.5)
    p.add_argument("--wikitext_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--norm_type", type=str, choices=["rmsnorm", "layernorm"], default="rmsnorm")
    p.add_argument("--layer_ablation", action="store_true", help="Run layer-subset ablation at best alpha")
    p.add_argument("--run_fallback_distillation", action="store_true", help="Run 50-step Fast-Absorption Distillation check")
    p.add_argument("--fallback_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    gate3 = load_gate3_artifacts(args.gate3_dir)
    plasmids, plasmid_meta = load_plasmid_bank(args.plasmid_dir, device=device)
    layer_map = gate3["layer_map"]
    task = plasmid_meta.get("task", "procedural")

    train_rows, test_rows = build_task_dataset(task=task, seed=args.seed)

    print(f"[Stage 4] Loading frozen Host Model B: {args.model_b}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_b)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    host_model = AutoModelForCausalLM.from_pretrained(args.model_b, dtype=dtype).to(device).eval()
    if args.norm_type == "rmsnorm":
        fold_rmsnorm_gains(host_model)

    chunks = load_wikitext2_chunks(tokenizer, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_acc = evaluate_routing_accuracy(host_model, tokenizer, test_rows)
    base_b_ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=chunks)
    print(f"[Stage 4] Frozen Base Model B | acc={base_b_acc:.4f} | WikiText-2 PPL={base_b_ppl:.3f}", flush=True)

    donor_base_acc = float(plasmid_meta.get("donor_base_test_accuracy", 0.25))
    donor_lora_acc = float(plasmid_meta.get("donor_lora_test_accuracy", 1.0))

    modes = ["global", "local_affine"] if args.map_mode == "both" else [args.map_mode]
    mode_reports: Dict[str, Any] = {}

    for mode in modes:
        print(f"\n[Stage 4] === Running Zero-Shot Graft Sweep: map_mode={mode} ===", flush=True)
        if mode == "global":
            gmap = gate3.get("post_attn_global_map", gate3["global_map"])
            pmaps_in = {la: gmap for la in plasmids.keys()}
            pmaps_out = {la: gate3["global_map"] for la in plasmids.keys()}
        else:
            pmaps_in = gate3.get("post_attn_per_layer_affine", gate3["per_layer_affine"])
            pmaps_out = gate3["per_layer_affine"]

        sweep = run_alpha_sweep(
            host_model=host_model,
            tokenizer=tokenizer,
            eval_rows=test_rows,
            plasmids=plasmids,
            layer_map=layer_map,
            procrustes_maps=pmaps_in,
            procrustes_maps_out=pmaps_out,
            alphas=args.alphas,
            clamp_ratio=args.clamp_ratio,
            wikitext_chunks=chunks,
            base_ppl=base_b_ppl,
        )
        verdict = evaluate_gate4_verdict(
            tier=args.tier,
            base_b_acc=base_b_acc,
            donor_a_base_acc=donor_base_acc,
            donor_a_lora_acc=donor_lora_acc,
            sweep_rows=sweep,
        )
        print(
            f"[Stage 4] [{mode}] Verdict={verdict['status']} | "
            f"best_alpha={verdict['best_alpha']} | best_acc={verdict['best_accuracy']:.4f} "
            f"({verdict['best_gain_pp']:+.2f} pp, recovery={verdict['recovery_ratio']:.3f}) | "
            f"delta_PPL={verdict['delta_ppl_pct_at_best']:+.2f}%",
            flush=True,
        )

        entry: Dict[str, Any] = {
            "alpha_sweep": sweep,
            "verdict": verdict,
        }
        if args.layer_ablation and verdict["best_alpha"] is not None:
            entry["layer_ablation"] = run_layer_ablation(
                host_model=host_model,
                tokenizer=tokenizer,
                eval_rows=test_rows,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=pmaps_in,
                procrustes_maps_out=pmaps_out,
                alpha=verdict["best_alpha"],
                clamp_ratio=args.clamp_ratio,
                wikitext_chunks=chunks,
                base_ppl=base_b_ppl,
            )

        # Trigger mandatory fallback if explicitly requested OR if zero-shot hit hard kill
        should_fallback = args.run_fallback_distillation or (
            mode == modes[-1] and verdict["status"] == "HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER"
        )
        if should_fallback:
            print(f"[Stage 4] [{mode}] Running Mandatory Fast-Absorption Distillation Check ({args.fallback_steps} steps)...", flush=True)
            entry["fast_absorption_fallback"] = run_fast_absorption_distillation(
                host_model=host_model,
                tokenizer=tokenizer,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=pmaps_in,
                unlabeled_prompts=[r["prompt"] for r in train_rows[:200]],
                supervised_train_rows=train_rows,
                eval_rows=test_rows,
                eval_fn=evaluate_routing_accuracy,
                steps=args.fallback_steps,
            )

        mode_reports[mode] = entry

    report = {
        "tier": args.tier,
        "run_id": run_id,
        "model_b": args.model_b,
        "gate3_dir": str(args.gate3_dir),
        "plasmid_dir": str(args.plasmid_dir),
        "task": task,
        "donor_a_base_acc": donor_base_acc,
        "donor_a_lora_acc": donor_lora_acc,
        "base_b_acc": round(float(base_b_acc), 4),
        "base_b_ppl": round(float(base_b_ppl), 4),
        "clamp_ratio": args.clamp_ratio,
        "modes": mode_reports,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_gate4_{run_id}.json")
    print(f"\n[Stage 4] Full Gate 4 evaluation saved to {out_path}")


if __name__ == "__main__":
    main()
