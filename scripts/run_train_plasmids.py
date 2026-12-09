from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.anchors import load_anchor_prompts
from src.canonicalize import fold_rmsnorm_gains
from src.config import (
    parse_layer_range,
    resolve_device,
    resolve_torch_dtype,
    set_global_seed,
)
from src.gate4_plasmid import harvest_mlp_deltas, save_plasmid_bank, train_plasmid_bank
from src.synthetic_skill import build_task_dataset
from src.train_donor_lora import load_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3: Harvest MLP deltas (with null-preservation) & train TopK Plasmids")
    p.add_argument("--model_a", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--lora_dir", type=str, default="artifacts/donor_lora_smol")
    p.add_argument("--task", type=str, default=None, help="Override task name from donor_meta.json")
    p.add_argument("--target_layers", type=str, default=None, help="Override target layers from donor_meta.json")
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--n_neutral_prompts", type=int, default=300)
    p.add_argument("--norm_type", type=str, choices=["rmsnorm", "layernorm"], default="rmsnorm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_dir", type=str, default="artifacts/plasmids_smol")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model_a)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(args.model_a, torch_dtype=dtype).to(device).eval()
    if args.norm_type == "rmsnorm":
        fold_rmsnorm_gains(base_model)

    peft_model, donor_meta = load_donor_lora(base_model, args.lora_dir)
    task = args.task or donor_meta.get("task", "procedural")
    target_layers = (
        parse_layer_range(args.target_layers)
        if args.target_layers
        else [int(x) for x in donor_meta.get("target_layers", list(range(6, 19)))]
    )

    train_rows, _ = build_task_dataset(task=task, seed=args.seed)
    neutral_train, _ = load_anchor_prompts(n_train=args.n_neutral_prompts, n_val=32, seed=args.seed + 1)

    print(
        f"[Stage 3] Harvesting MLP deltas for {len(target_layers)} layers | "
        f"task_prompts={len(train_rows)}, neutral_null_prompts={len(neutral_train)}"
    )
    delta_bank = harvest_mlp_deltas(
        peft_model=peft_model,
        tokenizer=tokenizer,
        task_prompts=[r["prompt"] for r in train_rows],
        neutral_prompts=neutral_train,
        target_layers=target_layers,
    )

    stats = {}
    plasmids = train_plasmid_bank(
        delta_bank=delta_bank,
        d_model=base_model.config.hidden_size,
        d_latent=args.d_latent,
        k=args.topk,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        stats_out=stats,
    )

    meta = {
        "model_a": args.model_a,
        "lora_dir": str(args.lora_dir),
        "task": task,
        "target_layers": target_layers,
        "d_model": base_model.config.hidden_size,
        "d_latent": args.d_latent,
        "topk": args.topk,
        "steps": args.steps,
        "n_neutral_prompts": args.n_neutral_prompts,
        "donor_base_test_accuracy": donor_meta.get("base_test_accuracy", 0.25),
        "donor_lora_test_accuracy": donor_meta.get("lora_test_accuracy", 1.0),
        "train_stats": {str(k): v for k, v in stats.items()},
    }
    pt_path = save_plasmid_bank(plasmids, Path(args.out_dir), metadata=meta)
    print(f"[Stage 3] Saved plasmid bank to {pt_path}")


if __name__ == "__main__":
    main()
