from __future__ import annotations

import re
from typing import Dict, List, Tuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.canonicalize import get_num_layers, get_transformer_blocks, is_falcon_mamba, is_hf_olmo


def _extract_complete_sentence_snippet(ctx: str, min_chars: int = 70, max_chars: int = 260) -> str | None:
    """
    Extract 1-2 complete sentences ending strictly in a period (`.`), avoiding mid-word
    or mid-sentence truncation so different tokenizers (BPE vs SentencePiece) always
    pool the final token over the exact same semantic boundary.
    """
    text = " ".join(ctx.strip().split())
    # Split on sentence-ending period followed by space + uppercase/digit or end-of-string
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    acc = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = f"{acc} {sent}".strip() if acc else sent
        if len(candidate) <= max_chars:
            acc = candidate
            if len(acc) >= min_chars and acc.endswith("."):
                return acc
        else:
            break
    if len(acc) >= min_chars and acc.endswith("."):
        return acc
    return None


_CONTENT_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "from", "this", "were", "was", "are",
        "has", "had", "have", "his", "her", "its", "but", "not", "which", "into",
        "onto", "upon", "over", "also", "been", "they", "their", "them", "there",
        "these", "those", "will", "would", "could", "should", "about", "after",
        "before", "where", "when", "what", "who", "whom", "whose", "than", "then",
        "such", "more", "most", "some", "many", "very", "only", "just", "other",
        "being", "under", "between", "through", "during", "while", "because",
    }
)


def _extract_content_word_prefix(
    ctx: str,
    target_chars: int,
    min_chars: int = 50,
    max_chars: int = 220,
) -> str | None:
    """
    Extract a complete-word prefix ending strictly on an alphabetic content word
    (never ending on punctuation such as `. , ; : ? ! " '` and never truncating
    mid-word). This avoids both cross-tokenizer mid-word splits and punctuation-sink
    collapse on `.` tokens in cross-family alignment.
    """
    text = " ".join(ctx.strip().split())
    words = text.split(" ")
    if len(words) < 8:
        return None

    acc = ""
    candidates: List[str] = []
    for w in words:
        cand = f"{acc} {w}" if acc else w
        if len(cand) > max_chars:
            break
        acc = cand
        if len(acc) >= min_chars and re.fullmatch(r"[A-Za-z]{3,}", w):
            if w.lower() not in _CONTENT_STOPWORDS:
                candidates.append(acc)

    if not candidates:
        return None
    # Pick the candidate closest to target_chars so anchor lengths and final words stay diverse
    return min(candidates, key=lambda s: abs(len(s) - target_chars))


def load_anchor_prompts(
    n_train: int = 600,
    n_val: int = 200,
    seed: int = 42,
    anchor_style: str = "complete_sentence",
) -> Tuple[List[str], List[str]]:
    """
    Loads diverse neutral prose anchors from SQuAD contexts.
    anchor_style:
      - 'complete_sentence': 1-2 complete sentences ending in '.'
      - 'content_prefix': complete-word prefix ending strictly on an alphabetic content word
        (excludes trailing punctuation to avoid cross-family '.' attention-sink collapse).
    Returns disjoint train (n_train) and held-out val (n_val) lists of prompt strings.
    """
    import random

    if anchor_style not in ("complete_sentence", "content_prefix"):
        raise ValueError(f"Unsupported anchor_style={anchor_style!r}")

    rng = random.Random(seed)
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split="train").shuffle(seed=seed)
    seen: set[str] = set()
    prompts: List[str] = []
    for row in ds:
        if anchor_style == "content_prefix":
            target_len = rng.randint(65, 205)
            snippet = _extract_content_word_prefix(row["context"], target_chars=target_len)
        else:
            snippet = _extract_complete_sentence_snippet(row["context"])
        if snippet is not None and snippet not in seen:
            seen.add(snippet)
            prompts.append(snippet)
        if len(prompts) >= n_train + n_val:
            break
    if len(prompts) < n_train + n_val:
        raise RuntimeError(
            f"Requested {n_train + n_val} unique SQuAD ({anchor_style}) anchors, found only {len(prompts)}."
        )
    return prompts[:n_train], prompts[n_train : n_train + n_val]


def _get_post_attn_norm_module(model: PreTrainedModel, block: torch.nn.Module) -> torch.nn.Module:
    if is_falcon_mamba(model):
        return block.norm
    if is_hf_olmo(model):
        return block.ff_norm
    return block.post_attention_layernorm


def _length_sorted_order(prompts: List[str], tokenizer: PreTrainedTokenizerBase, max_length: int) -> Tuple[List[int], List[int]]:
    """
    Returns `(order, inv_order)` sorting prompts by tokenized length so dynamic right-padding
    keeps every batch at its tight local max length (4-6x faster pure-PyTorch Mamba scan)
    while restoring exact original row order on output.
    """
    lengths = [len(tokenizer.encode(p, add_special_tokens=True, truncation=True, max_length=max_length)) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])
    inv_order = [0] * len(order)
    for pos, orig_idx in enumerate(order):
        inv_order[orig_idx] = pos
    return order, inv_order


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
    Harvests last-non-pad-token activations across all layers using length-sorted dynamic padding
    (restoring exact original prompt ordering).
    hook_point:
      - 'post_attn_norm': exact input to layer MLP / Mamba mixer (post-norm residual)
      - 'layer_out': post-block residual stream (recommended for Gate 3 global drift)
    Supports Llama/Mistral/Qwen, ai2-olmo (`hf_olmo`), and `FalconMambaForCausalLM`.
    Returns dict[layer_idx -> FloatTensor[N, d_model]] on CPU in float32.
    """
    if hook_point not in ("post_attn_norm", "layer_out"):
        raise ValueError(f"Unsupported hook_point={hook_point!r}; expected 'post_attn_norm' or 'layer_out'.")

    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    n_layers = get_num_layers(model)
    blocks = get_transformer_blocks(model)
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

    for l, layer in enumerate(blocks):
        target_mod = _get_post_attn_norm_module(model, layer) if hook_point == "post_attn_norm" else layer
        handles.append(target_mod.register_forward_hook(_make_hook(l)))

    order, inv_order = _length_sorted_order(prompts, tokenizer, max_length=max_length)
    sorted_prompts = [prompts[i] for i in order]
    inv_idx = torch.tensor(inv_order, dtype=torch.long)

    try:
        for i in range(0, len(sorted_prompts), batch_size):
            batch = sorted_prompts[i : i + batch_size]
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

    return {l: torch.cat(buckets[l], dim=0)[inv_idx] for l in range(n_layers)}


@torch.no_grad()
def harvest_dual_residual_states(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    batch_size: int = 32,
    max_length: int = 96,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Captures BOTH 'layer_out' and 'post_attn_norm' (or FalconMamba block.norm) last-token
    residual states in ONE forward pass with length-sorted dynamic padding (exact original order).
    """
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    n_layers = get_num_layers(model)
    blocks = get_transformer_blocks(model)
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

    for l, layer in enumerate(blocks):
        handles.append(layer.register_forward_hook(_make_hook(buckets_out, l)))
        handles.append(_get_post_attn_norm_module(model, layer).register_forward_hook(_make_hook(buckets_mlp, l)))

    order, inv_order = _length_sorted_order(prompts, tokenizer, max_length=max_length)
    sorted_prompts = [prompts[i] for i in order]
    inv_idx = torch.tensor(inv_order, dtype=torch.long)

    try:
        for i in range(0, len(sorted_prompts), batch_size):
            batch = sorted_prompts[i : i + batch_size]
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
        {l: torch.cat(buckets_out[l], dim=0)[inv_idx] for l in range(n_layers)},
        {l: torch.cat(buckets_mlp[l], dim=0)[inv_idx] for l in range(n_layers)},
    )
