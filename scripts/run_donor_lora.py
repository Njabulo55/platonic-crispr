from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from src.canonicalize import detect_norm_type, fold_rmsnorm_gains, load_causal_lm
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
    p.add_argument("--revision", type=str, default=None, help="Optional HF branch/revision (e.g., DataDecide seed)")
    p.add_argument("--task", type=str, choices=["procedural", "procedural_alt", "fact_memorization"], default="procedural")
    p.add_argument("--target_layers", type=str, default="6-18")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--norm_type", type=str, choices=["auto", "rmsnorm", "layernorm"], default="auto")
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
    print(
        f"[Stage 2] Task={args.task} | model={args.model_a}@{args.revision or 'main'} | "
        f"train={len(train_rows)}, test={len(test_rows)} | layers={target_layers}",
        flush=True,
    )

    tok_kwargs = {"trust_remote_code": True}
    if args.revision:
        tok_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_a, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_causal_lm(args.model_a, dtype=dtype, revision=args.revision).to(device)
    norm_type = detect_norm_type(model) if args.norm_type == "auto" else args.norm_type
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model)
    print(f"[Stage 2] Resolved norm_type={norm_type}", flush=True)

    base_acc = evaluate_routing_accuracy(model, tokenizer, test_rows)
    print(f"[Stage 2] Base Model A test accuracy: {base_acc:.4f}", flush=True)

    loss_history: list[float] = []
    peft_model = train_mlp_donor_lora(
        base_model=model,
        tokenizer=tokenizer,
        train_rows=train_rows,
        target_layers=target_layers,
        r=args.rank,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        loss_history_out=loss_history,
    )
    lora_acc = evaluate_routing_accuracy(peft_model, tokenizer, test_rows)
    print(f"[Stage 2] Donor LoRA test accuracy: {lora_acc:.4f} (gain={((lora_acc - base_acc) * 100.0):+.2f} pp)", flush=True)

    meta = {
        "model_a": args.model_a,
        "revision": args.revision,
        "task": args.task,
        "norm_type": norm_type,
        "target_layers": target_layers,
        "rank": args.rank,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "base_test_accuracy": round(float(base_acc), 4),
        "lora_test_accuracy": round(float(lora_acc), 4),
        "start_loss": round(float(loss_history[0]), 4) if loss_history else None,
        "final_loss": round(float(loss_history[-1]), 4) if loss_history else None,
    }
    out = save_donor_lora(peft_model, Path(args.out_dir), meta)
    print(f"[Stage 2] Saved Donor LoRA adapter & metadata to {out}", flush=True)


if __name__ == "__main__":
    main()
