from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.canonicalize import fold_rmsnorm_gains
from src.config import (
    parse_layer_range,
    resolve_device,
    resolve_torch_dtype,
    set_global_seed,
)
from src.eval_harness import evaluate_routing_accuracy
from src.synthetic_skill import build_task_dataset
from src.train_donor_lora import save_donor_lora, train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: Train MLP-only Donor LoRA on Model A")
    p.add_argument("--model_a", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--task", type=str, choices=["procedural", "procedural_alt", "fact_memorization"], default="procedural")
    p.add_argument("--target_layers", type=str, default="6-18")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--norm_type", type=str, choices=["rmsnorm", "layernorm"], default="rmsnorm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out_dir", type=str, default="artifacts/donor_lora_smol")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    target_layers = parse_layer_range(args.target_layers)

    train_rows, test_rows = build_task_dataset(task=args.task, seed=args.seed)
    print(f"[Stage 2] Task={args.task} | train={len(train_rows)}, test={len(test_rows)} | layers={target_layers}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_a)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_a, torch_dtype=dtype).to(device)
    if args.norm_type == "rmsnorm":
        fold_rmsnorm_gains(model)

    base_acc = evaluate_routing_accuracy(model, tokenizer, test_rows)
    print(f"[Stage 2] Base Model A test accuracy: {base_acc:.4f}")

    peft_model = train_mlp_donor_lora(
        base_model=model,
        tokenizer=tokenizer,
        train_rows=train_rows,
        target_layers=target_layers,
        r=args.rank,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )
    lora_acc = evaluate_routing_accuracy(peft_model, tokenizer, test_rows)
    print(f"[Stage 2] Donor LoRA test accuracy: {lora_acc:.4f} (gain={((lora_acc - base_acc) * 100.0):+.2f} pp)")

    meta = {
        "model_a": args.model_a,
        "task": args.task,
        "norm_type": args.norm_type,
        "target_layers": target_layers,
        "rank": args.rank,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "base_test_accuracy": round(float(base_acc), 4),
        "lora_test_accuracy": round(float(lora_acc), 4),
    }
    out = save_donor_lora(peft_model, Path(args.out_dir), meta)
    print(f"[Stage 2] Saved Donor LoRA adapter & metadata to {out}")


if __name__ == "__main__":
    main()
