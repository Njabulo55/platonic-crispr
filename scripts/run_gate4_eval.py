from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from transformers import AutoTokenizer

from src.anchors import load_anchor_prompts
from src.canonicalize import detect_norm_type, fold_rmsnorm_gains, load_causal_lm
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
from src.gate4_plasmid import (
    load_plasmid_bank,
    run_alphaedit_plasmid_compilation,
    run_fast_absorption_distillation,
)
from src.synthetic_skill import build_task_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4: Zero-Shot Plasmid Graft + AlphaEdit Compilation + Distillation")
    p.add_argument("--model_b", type=str, default="TinyLlama/TinyLlama_v1.1")
    p.add_argument("--revision_b", type=str, default=None, help="Optional HF branch/revision for Model B")
    p.add_argument("--tier", type=str, default="tier2_cross_model")
    p.add_argument("--gate3_dir", type=str, default="artifacts/gate3_smol_tiny")
    p.add_argument("--plasmid_dir", type=str, default="artifacts/plasmids_smol")
    p.add_argument("--map_mode", type=str, choices=["global", "local_affine", "local_pca256", "both", "all"], default="all")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    p.add_argument("--clamp_ratio", type=float, default=0.5)
    p.add_argument("--wikitext_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--norm_type", type=str, choices=["auto", "rmsnorm", "layernorm"], default="auto")
    p.add_argument("--layer_ablation", action="store_true", help="Run layer-subset ablation at best alpha")
    p.add_argument("--run_alphaedit", action="store_true", help="Run closed-form AlphaEdit null-space permanent MLP compilation benchmark")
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

    print(f"[Stage 4] Loading frozen Host Model B: {args.model_b}@{args.revision_b or 'main'}", flush=True)
    tok_kwargs = {"trust_remote_code": True}
    if args.revision_b:
        tok_kwargs["revision"] = args.revision_b
    tokenizer = AutoTokenizer.from_pretrained(args.model_b, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    host_model = load_causal_lm(args.model_b, dtype=dtype, revision=args.revision_b).to(device).eval()
    norm_type = detect_norm_type(host_model) if args.norm_type == "auto" else args.norm_type
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(host_model)

    chunks = load_wikitext2_chunks(tokenizer, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_acc = evaluate_routing_accuracy(host_model, tokenizer, test_rows)
    base_b_ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=chunks)
    print(f"[Stage 4] Frozen Base Model B | norm={norm_type} | acc={base_b_acc:.4f} | WikiText-2 PPL={base_b_ppl:.3f}", flush=True)

    donor_base_acc = float(plasmid_meta.get("donor_base_test_accuracy", 0.25))
    donor_lora_acc = float(plasmid_meta.get("donor_lora_test_accuracy", 1.0))

    if args.map_mode == "all":
        modes = ["global", "local_affine", "local_pca256"]
    elif args.map_mode == "both":
        modes = ["global", "local_affine"]
    else:
        modes = [args.map_mode]

    neutral_prompts: list[str] = []
    if args.run_alphaedit:
        neutral_prompts, _ = load_anchor_prompts(n_train=96, n_val=16, seed=args.seed + 7)

    mode_reports: Dict[str, Any] = {}
    cached_sup_control: Dict[str, Any] | None = None

    for mode in modes:
        print(f"\n[Stage 4] === Running Zero-Shot Graft Sweep: map_mode={mode} ===", flush=True)
        if mode == "global":
            gmap = gate3.get("post_attn_global_map", gate3["global_map"])
            pmaps_in = {la: gmap for la in plasmids.keys()}
            pmaps_out = {la: gate3["global_map"] for la in plasmids.keys()}
        elif mode == "local_pca256":
            pmaps_in = gate3.get("post_attn_per_layer_pca", gate3["per_layer_pca"])
            pmaps_out = gate3.get("per_layer_pca_raw", gate3["per_layer_pca"])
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

        if args.run_alphaedit and mode in ("local_affine", "local_pca256"):
            print(f"[Stage 4] [{mode}] Running Closed-Form AlphaEdit Null-Space Permanent MLP Compilation...", flush=True)
            ae_res = run_alphaedit_plasmid_compilation(
                host_model=host_model,
                tokenizer=tokenizer,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=pmaps_in,
                procrustes_maps_out=pmaps_out,
                unlabeled_task_prompts=[r["prompt"] for r in train_rows],
                neutral_prompts=neutral_prompts,
                eval_rows=test_rows,
                eval_fn=evaluate_routing_accuracy,
                wikitext_chunks=chunks,
                base_ppl=base_b_ppl,
                alphas=[a for a in args.alphas if a > 0.0],
            )
            ae_verdict = evaluate_gate4_verdict(
                tier=args.tier,
                base_b_acc=base_b_acc,
                donor_a_base_acc=donor_base_acc,
                donor_a_lora_acc=donor_lora_acc,
                sweep_rows=ae_res["alpha_sweep"],
            )
            ae_res["verdict"] = ae_verdict
            print(
                f"[Stage 4] [{mode}][AlphaEdit] Verdict={ae_verdict['status']} | "
                f"best_alpha={ae_verdict['best_alpha']} | best_acc={ae_verdict['best_accuracy']:.4f} "
                f"({ae_verdict['best_gain_pp']:+.2f} pp, recovery={ae_verdict['recovery_ratio']:.3f}) | "
                f"delta_PPL={ae_verdict['delta_ppl_pct_at_best']:+.2f}%",
                flush=True,
            )
            entry["alphaedit_compilation"] = ae_res

        # Run Fast-Absorption Distillation on local_affine and local_pca256 (sharing one FP32 supervised control)
        should_fallback = (
            args.run_fallback_distillation and (mode in ("local_affine", "local_pca256") or len(modes) == 1)
        ) or (mode == modes[-1] and verdict["status"] == "HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER")
        if should_fallback:
            print(f"[Stage 4] [{mode}] Running Fast-Absorption Distillation Check ({args.fallback_steps} steps)...", flush=True)
            fb = run_fast_absorption_distillation(
                host_model=host_model,
                tokenizer=tokenizer,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=pmaps_in,
                procrustes_maps_out=pmaps_out,
                unlabeled_prompts=[r["prompt"] for r in train_rows[:200]],
                supervised_train_rows=train_rows,
                eval_rows=test_rows,
                eval_fn=evaluate_routing_accuracy,
                steps=args.fallback_steps,
                supervised_control_override=cached_sup_control,
            )
            if cached_sup_control is None:
                cached_sup_control = {
                    "supervised_lora_accuracy": fb["supervised_lora_accuracy"],
                    "supervised_start_loss": fb["supervised_start_loss"],
                    "supervised_final_loss": fb["supervised_final_loss"],
                }
            print(
                f"[Stage 4] [{mode}][Distill] distilled={fb['distilled_lora_accuracy']:.4f} vs "
                f"supervised={fb['supervised_lora_accuracy']:.4f} ({fb['accuracy_advantage_pp']:+.2f} pp) | "
                f"sup_loss={fb['supervised_start_loss']} -> {fb['supervised_final_loss']}",
                flush=True,
            )
            entry["fast_absorption_fallback"] = fb

        mode_reports[mode] = entry

    report = {
        "tier": args.tier,
        "run_id": run_id,
        "model_b": args.model_b,
        "revision_b": args.revision_b,
        "norm_type": norm_type,
        "gate3_dir": str(args.gate3_dir),
        "plasmid_dir": str(args.plasmid_dir),
        "task": task,
        "n_test_examples": len(test_rows),
        "target_layers": plasmid_meta.get("target_layers"),
        "donor_a_base_acc": donor_base_acc,
        "donor_a_lora_acc": donor_lora_acc,
        "donor_self_graft_control": plasmid_meta.get("donor_self_graft_control"),
        "base_b_acc": round(float(base_b_acc), 4),
        "base_b_ppl": round(float(base_b_ppl), 4),
        "clamp_ratio": args.clamp_ratio,
        "modes": mode_reports,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_gate4_{run_id}.json")
    print(f"\n[Stage 4] Full Gate 4 evaluation saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
