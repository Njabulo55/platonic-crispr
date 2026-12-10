from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase


class PromptTargetDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, str]],
        tokenizer: PreTrainedTokenizerBase,
        max_len: int = 64,
    ):
        self.samples = []
        for r in rows:
            p_ids = tokenizer.encode(r["prompt"], add_special_tokens=True)
            full_ids = tokenizer.encode(r["prompt"] + r["target"], add_special_tokens=True)
            # Find longest common prefix so SentencePiece merges boundary tokens naturally
            pref_len = 0
            for a, b in zip(p_ids, full_ids):
                if a == b:
                    pref_len += 1
                else:
                    break
            if pref_len >= len(full_ids):
                t_ids = tokenizer.encode(r["target"].strip(), add_special_tokens=False)
                ids = (p_ids + t_ids)[:max_len]
                labels = ([-100] * len(p_ids) + t_ids)[:max_len]
            else:
                ids = full_ids[:max_len]
                labels = ([-100] * pref_len + full_ids[pref_len:])[:max_len]
            self.samples.append((ids, labels))
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_prompt_target(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for ids, lbl in batch:
        pad_n = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attn_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(lbl + [-100] * pad_n)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn_mask, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def build_mlp_lora_config(
    base_model: PreTrainedModel,
    target_layers: List[int],
    r: int = 16,
) -> LoraConfig:
    """
    Constructs an MLP-only LoraConfig restricted strictly to `target_layers`.
    For ai2-olmo (`hf_olmo`), targets explicit block paths `blocks.{l}.ff_proj` and
    `blocks.{l}.ff_out` so the output LM head (`transformer.ff_out`) is never matched.
    """
    from src.canonicalize import is_hf_olmo

    if is_hf_olmo(base_model):
        target_modules = [
            f"blocks.{int(l)}.{proj}"
            for l in target_layers
            for proj in ("ff_proj", "ff_out")
        ]
        return LoraConfig(
            r=r,
            lora_alpha=r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
    return LoraConfig(
        r=r,
        lora_alpha=r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj", "down_proj"],
        layers_to_transform=target_layers,
    )


def train_mlp_donor_lora(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_rows: List[Dict[str, str]],
    target_layers: List[int],
    r: int = 16,
    epochs: int = 6,
    lr: float = 3e-4,
    batch_size: int = 16,
    max_steps: int | None = None,
    loss_history_out: List[float] | None = None,
) -> PeftModel:
    """
    Trains an MLP-only LoRA restricted to `target_layers` (e.g., middle 50% of depth).
    Restricting to MLP ensures every layer delta is a pure token-wise R^d -> R^d map.
    Supports both standard HF Llama/Qwen models and ai2-olmo (`hf_olmo`) models.
    """
    lora_cfg = build_mlp_lora_config(base_model, target_layers=target_layers, r=r)
    peft_model = get_peft_model(base_model, lora_cfg)
    trainable_params = []
    for p in peft_model.parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            trainable_params.append(p)
    assert len(trainable_params) > 0, f"No LoRA parameters matched for target_layers={target_layers}"
    peft_model.train()

    ds = PromptTargetDataset(train_rows, tokenizer)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_prompt_target(b, ds.pad_id),
    )
    opt = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=0.01,
    )

    is_cuda = peft_model.device.type == "cuda"
    base_dtype = next(base_model.parameters()).dtype
    use_amp = is_cuda and base_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=256.0,
        enabled=(is_cuda and base_dtype == torch.float16),
    )

    step = 0
    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0
        for input_ids, attn_mask, labels in loader:
            input_ids = input_ids.to(peft_model.device)
            attn_mask = attn_mask.to(peft_model.device)
            labels = labels.to(peft_model.device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=base_dtype, enabled=use_amp):
                logits = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            # Compute cross-entropy strictly in FP32 to prevent FP16 overflow/underflow on T4
            shift_logits = logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
            loss_val = float(loss.item())
            total_loss += loss_val
            n_batches += 1
            step += 1
            if loss_history_out is not None:
                loss_history_out.append(loss_val)
            if max_steps is not None and step >= max_steps:
                break
        print(
            f"[Donor LoRA] Epoch {epoch + 1}/{epochs} | steps={step} | "
            f"loss={total_loss / max(n_batches, 1):.4f}",
            flush=True,
        )
        if max_steps is not None and step >= max_steps:
            break

    peft_model.eval()
    return peft_model


def save_donor_lora(
    peft_model: PeftModel,
    out_dir: str | Path,
    metadata: Dict[str, Any],
) -> Path:
    """Save PEFT LoRA adapter weights and training metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(out)
    with open(out / "donor_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return out


def load_donor_lora(
    base_model: PreTrainedModel,
    lora_dir: str | Path,
) -> tuple[PeftModel, Dict[str, Any]]:
    """Load saved PEFT LoRA adapter onto base_model along with its metadata."""
    path = Path(lora_dir)
    peft_model = PeftModel.from_pretrained(base_model, path)
    peft_model.eval()
    meta_path = path / "donor_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return peft_model, meta
