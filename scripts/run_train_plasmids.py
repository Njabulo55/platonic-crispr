from __future__ import annotations

import argparse
from pathlib import Path

import json

from transformers import AutoTokenizer

from src.anchors import load_anchor_prompts
from src.canonicalize import detect_norm_type, fold_rmsnorm_gains, get_hidden_size, load_causal_lm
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
    p.add_argument("--revision", type=str, default=None, help="Optional HF branch/revision (defaults to donor_meta.json)")
    p.add_argument("--lora_dir", type=str, default="artifacts/donor_lora_smol")
    p.add_argument("--task", type=str, default=None, help="Override task name from donor_meta.json")
    p.add_argument("--target_layers", type=str, default=None, help="Override target layers from donor_meta.json")
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--n_neutral_prompts", type=int, default=300)
    p.add_argument("--norm_type", type=str, choices=["auto", "rmsnorm", "layernorm"], default="auto")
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

    donor_meta_path = Path(args.lora_dir) / "donor_meta.json"
    pre_meta = json.loads(donor_meta_path.read_text(encoding="utf-8")) if donor_meta_path.exists() else {}
    revision = args.revision or pre_meta.get("revision")

    tok_kwargs = {"trust_remote_code": True}
    if revision:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_a, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = load_causal_lm(args.model_a, dtype=dtype, revision=revision).to(device).eval()
    norm_type = detect_norm_type(base_model) if args.norm_type == "auto" else args.norm_type
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(base_model)

    peft_model, donor_meta = load_donor_lora(base_model, args.lora_dir)
    task = args.task or donor_meta.get("task", "procedural")
    target_layers = (
        parse_layer_range(args.target_layers)
        if args.target_layers
        else [int(x) for x in donor_meta.get("target_layers", list(range(6, 19)))]
    )

    train_rows, test_rows = build_task_dataset(task=task, seed=args.seed)
    neutral_train, _ = load_anchor_prompts(n_train=args.n_neutral_prompts, n_val=32, seed=args.seed + 1)

    print(
        f"[Stage 3] Harvesting MLP deltas for {len(target_layers)} layers ({args.model_a}@{revision or 'main'}) | "
        f"task_prompts={len(train_rows)}, neutral_null_prompts={len(neutral_train)}",
        flush=True,
    )
    delta_bank = harvest_mlp_deltas(
        peft_model=peft_model,
        tokenizer=tokenizer,
        task_prompts=[r["prompt"] for r in train_rows],
        neutral_prompts=neutral_train,
        target_layers=target_layers,
    )

    stats = {}
    d_model = get_hidden_size(base_model)
    plasmids = train_plasmid_bank(
        delta_bank=delta_bank,
        d_model=d_model,
        d_latent=args.d_latent,
        k=args.topk,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        stats_out=stats,
    )

    # Mandatory Donor Self-Graft control on frozen Base Model A (adapter disabled, R = I)
    import torch
    from src.eval_harness import evaluate_routing_accuracy, evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap
    from src.gate4_plasmid import ZeroShotPlasmidGraft

    id_map = ProcrustesMap(
        R=torch.eye(d_model, dtype=torch.float32),
        s=1.0,
        mu_A=torch.zeros(d_model, dtype=torch.float32),
        mu_B=torch.zeros(d_model, dtype=torch.float32),
    )
    id_maps = {l: id_map for l in target_layers}
    id_layer_map = {l: l for l in target_layers}
    wt_chunks = load_wikitext2_chunks(tokenizer, max_chunks=16, seq_len=256)
    with peft_model.disable_adapter():
        donor_base_ppl = evaluate_wikitext2_ppl(peft_model.base_model.model, tokenizer, precomputed_chunks=wt_chunks)
        with ZeroShotPlasmidGraft(
            host_model=peft_model.base_model.model,
            plasmids=plasmids,
            layer_map=id_layer_map,
            procrustes_maps=id_maps,
            alpha=1.0,
            clamp_ratio=None,
        ) as graft:
            graft.reset_stats()
            self_graft_acc = evaluate_routing_accuracy(peft_model.base_model.model, tokenizer, test_rows)
            self_rel_task = graft.mean_rel_delta()
            graft.reset_stats()
            self_graft_ppl = evaluate_wikitext2_ppl(peft_model.base_model.model, tokenizer, precomputed_chunks=wt_chunks)
            self_rel_ppl = graft.mean_rel_delta()
    self_delta_ppl = ((self_graft_ppl - donor_base_ppl) / max(donor_base_ppl, 1e-8)) * 100.0
    donor_base_acc = float(donor_meta.get("base_test_accuracy", 0.25))
    donor_lora_acc = float(donor_meta.get("lora_test_accuracy", 1.0))
    donor_gain = max(donor_lora_acc - donor_base_acc, 1e-6)
    self_recovery = (self_graft_acc - donor_base_acc) / donor_gain
    passed_90pct = bool(self_recovery >= 0.90)
    print(
        f"[Stage 3] Donor Self-Graft Control (alpha=1.0, R=I) | acc={self_graft_acc:.4f} "
        f"(recovery={self_recovery:.3f}, >=90%={'PASS' if passed_90pct else 'WARN'}) | "
        f"PPL={donor_base_ppl:.3f} -> {self_graft_ppl:.3f} ({self_delta_ppl:+.2f}%) | "
        f"||dy||/||out|| task={self_rel_task:.4f} ppl={self_rel_ppl:.4f}",
        flush=True,
    )

    meta = {
        "model_a": args.model_a,
        "revision": revision,
        "lora_dir": str(args.lora_dir),
        "task": task,
        "norm_type": norm_type,
        "target_layers": target_layers,
        "d_model": d_model,
        "d_latent": args.d_latent,
        "topk": args.topk,
        "steps": args.steps,
        "n_neutral_prompts": args.n_neutral_prompts,
        "donor_base_test_accuracy": donor_base_acc,
        "donor_lora_test_accuracy": donor_lora_acc,
        "donor_self_graft_control": {
            "accuracy": round(float(self_graft_acc), 4),
            "recovery_ratio": round(float(self_recovery), 4),
            "passed_90pct_control": passed_90pct,
            "base_ppl": round(float(donor_base_ppl), 4),
            "self_graft_ppl": round(float(self_graft_ppl), 4),
            "delta_ppl_pct": round(float(self_delta_ppl), 2),
            "mean_rel_delta_task": round(float(self_rel_task), 5),
            "mean_rel_delta_ppl": round(float(self_rel_ppl), 5),
        },
        "train_stats": {str(k): v for k, v in stats.items()},
    }
    pt_path = save_plasmid_bank(plasmids, Path(args.out_dir), metadata=meta)
    print(f"[Stage 3] Saved plasmid bank to {pt_path}", flush=True)


if __name__ == "__main__":
    main()
