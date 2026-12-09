from __future__ import annotations

from typing import Dict, List, Tuple
import torch
from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def load_anchor_prompts(
    n_train: int = 600,
    n_val: int = 200,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Loads diverse neutral prose snippets from SQuAD contexts (matching Plato's Key setup).
    Returns disjoint train (n_train) and held-out val (n_val) lists of prompt strings.
    """
    ds = load_dataset("rajpurkar/squad", split="train").shuffle(seed=seed)
    seen: set[str] = set()
    prompts: List[str] = []
    for row in ds:
        ctx = row["context"].strip()
        # Take first 1-2 sentences (80-240 chars) for clean semantic last-token pooling
        snippet = ctx[:240].rsplit(" ", 1)[0].strip()
        if len(snippet) >= 80 and snippet not in seen:
            seen.add(snippet)
            prompts.append(snippet)
        if len(prompts) >= n_train + n_val:
            break
    if len(prompts) < n_train + n_val:
        raise RuntimeError(
            f"Requested {n_train + n_val} unique SQuAD anchor prompts, found only {len(prompts)}."
        )
    return prompts[:n_train], prompts[n_train : n_train + n_val]


@torch.no_grad()
def harvest_residual_states(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    batch_size: int = 16,
    hook_point: str = "post_attn_norm",
    max_length: int = 128,
) -> Dict[int, torch.Tensor]:
    """
    Harvests last-non-pad-token activations across all layers.
    hook_point:
      - 'post_attn_norm': exact input to layer.mlp (recommended for Gate 4 MLP plasmids)
      - 'layer_out': post-block residual stream (recommended for Gate 3 global drift)
    Returns dict[layer_idx -> FloatTensor[N, d_model]] on CPU in float32.
    """
    if hook_point not in ("post_attn_norm", "layer_out"):
        raise ValueError(f"Unsupported hook_point={hook_point!r}; expected 'post_attn_norm' or 'layer_out'.")

    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    n_layers = model.config.num_hidden_layers
    buckets: Dict[int, List[torch.Tensor]] = {l: [] for l in range(n_layers)}
    handles = []
    current_last_idx: torch.Tensor | None = None

    def _make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out  # [B, T, d]
            bsz = h.size(0)
            assert current_last_idx is not None
            idx = current_last_idx.to(h.device)
            gathered = h[torch.arange(bsz, device=h.device), idx]  # [B, d]
            buckets[layer_idx].append(gathered.detach().float().cpu())

        return _hook

    for l, layer in enumerate(model.model.layers):
        target_mod = layer.post_attention_layernorm if hook_point == "post_attn_norm" else layer
        handles.append(target_mod.register_forward_hook(_make_hook(l)))

    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            current_last_idx = enc["attention_mask"].sum(dim=1) - 1
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = orig_padding_side

    return {l: torch.cat(buckets[l], dim=0) for l in range(n_layers)}


@torch.no_grad()
def harvest_dual_residual_states(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    batch_size: int = 32,
    max_length: int = 96,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Captures BOTH 'layer_out' and 'post_attn_norm' last-token residual states in ONE
    forward pass (2x faster than calling harvest_residual_states twice).
    """
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    n_layers = model.config.num_hidden_layers
    buckets_out: Dict[int, List[torch.Tensor]] = {l: [] for l in range(n_layers)}
    buckets_mlp: Dict[int, List[torch.Tensor]] = {l: [] for l in range(n_layers)}
    handles = []
    current_last_idx: torch.Tensor | None = None

    def _make_hook(target_buckets: Dict[int, List[torch.Tensor]], layer_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            bsz = h.size(0)
            assert current_last_idx is not None
            idx = current_last_idx.to(h.device)
            gathered = h[torch.arange(bsz, device=h.device), idx]
            target_buckets[layer_idx].append(gathered.detach().float().cpu())

        return _hook

    for l, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(_make_hook(buckets_out, l)))
        handles.append(layer.post_attention_layernorm.register_forward_hook(_make_hook(buckets_mlp, l)))

    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            current_last_idx = enc["attention_mask"].sum(dim=1) - 1
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = orig_padding_side

    return (
        {l: torch.cat(buckets_out[l], dim=0) for l in range(n_layers)},
        {l: torch.cat(buckets_mlp[l], dim=0) for l in range(n_layers)},
    )
