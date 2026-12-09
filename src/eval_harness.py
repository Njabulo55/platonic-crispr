from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.gate3_procrustes import ProcrustesMap
from src.gate4_plasmid import TopKResidualPlasmid, ZeroShotPlasmidGraft
from src.synthetic_skill import LABELS
from src.verdicts import evaluate_gate3_verdict, evaluate_gate4_verdict

__all__ = [
    "LABELS",
    "evaluate_routing_accuracy",
    "load_wikitext2_chunks",
    "evaluate_wikitext2_ppl",
    "run_alpha_sweep",
    "run_layer_ablation",
    "evaluate_gate3_verdict",
    "evaluate_gate4_verdict",
]


@torch.no_grad()
def evaluate_routing_accuracy(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rows: List[Dict[str, str]],
) -> float:
    """
    Exact next-token logit comparison over the 4 valid sector tokens (' NORTH', ' SOUTH', ...).
    Eliminates greedy decoding noise and measures exact task signal.
    """
    model.eval()
    label_token_ids: Dict[str, int] = {}
    for lbl in LABELS:
        toks = tokenizer.encode(f" {lbl}", add_special_tokens=False)
        assert len(toks) >= 1, f"Failed to tokenize {lbl}"
        label_token_ids[lbl] = toks[0]

    correct = 0
    for r in rows:
        enc = tokenizer(r["prompt"], return_tensors="pt").to(model.device)
        logits = model(**enc, use_cache=False).logits[0, -1, :]
        scores = {lbl: logits[tid].item() for lbl, tid in label_token_ids.items()}
        pred = max(scores, key=scores.get)
        if pred == r["label"]:
            correct += 1
    return correct / max(len(rows), 1)


def load_wikitext2_chunks(
    tokenizer: PreTrainedTokenizerBase,
    max_chunks: int = 32,
    seq_len: int = 256,
) -> List[torch.Tensor]:
    """Pre-tokenize WikiText-2 test split into fixed-length chunks for fast repeated PPL checks."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 0)
    ids = tokenizer.encode(text, add_special_tokens=False)
    n_chunks = min(max_chunks, len(ids) // seq_len)
    return [
        torch.tensor([ids[i * seq_len : (i + 1) * seq_len]], dtype=torch.long)
        for i in range(n_chunks)
    ]


@torch.no_grad()
def evaluate_wikitext2_ppl(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    max_chunks: int = 32,
    seq_len: int = 256,
    precomputed_chunks: Optional[List[torch.Tensor]] = None,
) -> float:
    """Measures collateral damage on general language modeling (WikiText-2 test split)."""
    model.eval()
    chunks = (
        precomputed_chunks
        if precomputed_chunks is not None
        else load_wikitext2_chunks(tokenizer, max_chunks=max_chunks, seq_len=seq_len)
    )
    losses: List[float] = []
    for chunk in chunks:
        chunk_dev = chunk.to(model.device)
        loss = model(input_ids=chunk_dev, labels=chunk_dev, use_cache=False).loss
        losses.append(loss.item())
    return math.exp(sum(losses) / max(len(losses), 1))


def run_alpha_sweep(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_rows: List[Dict[str, str]],
    plasmids: Dict[int, TopKResidualPlasmid],
    layer_map: Dict[int, int],
    procrustes_maps: Dict[int, ProcrustesMap],
    alphas: List[float],
    clamp_ratio: Optional[float] = 0.5,
    wikitext_chunks: Optional[List[torch.Tensor]] = None,
    base_ppl: Optional[float] = None,
    procrustes_maps_out: Optional[Dict[int, ProcrustesMap]] = None,
) -> List[Dict[str, Any]]:
    """
    Runs a full zero-shot alpha sweep on frozen Model B recording task accuracy,
    WikiText-2 perplexity, and delta PPL %.
    """
    chunks = (
        wikitext_chunks
        if wikitext_chunks is not None
        else load_wikitext2_chunks(tokenizer, max_chunks=32, seq_len=256)
    )
    if base_ppl is None:
        base_ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=chunks)

    results: List[Dict[str, Any]] = []
    for alpha in alphas:
        if alpha == 0.0:
            acc = evaluate_routing_accuracy(host_model, tokenizer, eval_rows)
            ppl = base_ppl
        else:
            with ZeroShotPlasmidGraft(
                host_model=host_model,
                plasmids=plasmids,
                layer_map=layer_map,
                procrustes_maps=procrustes_maps,
                alpha=alpha,
                clamp_ratio=clamp_ratio,
                procrustes_maps_out=procrustes_maps_out,
            ):
                acc = evaluate_routing_accuracy(host_model, tokenizer, eval_rows)
                ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=chunks)

        delta_ppl_pct = ((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0
        row = {
            "alpha": float(alpha),
            "accuracy": round(float(acc), 4),
            "ppl": round(float(ppl), 4),
            "delta_ppl_pct": round(float(delta_ppl_pct), 2),
        }
        print(
            f"[Alpha={alpha:4.2f}] acc={row['accuracy']:.4f} | "
            f"PPL={row['ppl']:.3f} ({row['delta_ppl_pct']:+.2f}%)",
            flush=True,
        )
        results.append(row)
    return results


def run_layer_ablation(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_rows: List[Dict[str, str]],
    plasmids: Dict[int, TopKResidualPlasmid],
    layer_map: Dict[int, int],
    procrustes_maps: Dict[int, ProcrustesMap],
    alpha: float,
    clamp_ratio: Optional[float] = 0.5,
    wikitext_chunks: Optional[List[torch.Tensor]] = None,
    base_ppl: Optional[float] = None,
    procrustes_maps_out: Optional[Dict[int, ProcrustesMap]] = None,
) -> Dict[str, Any]:
    """
    Tests layer subsets (all target layers, drop final 3 layers, first half, second half)
    to diagnose whether middle layers transfer cleanly while late layers cause write-back drift.
    """
    sorted_layers = sorted(plasmids.keys())
    if len(sorted_layers) < 4:
        return {}

    mid = len(sorted_layers) // 2
    subsets = {
        "all_target_layers": sorted_layers,
        "drop_last_3_layers": sorted_layers[:-3],
        "first_half_layers": sorted_layers[:mid],
        "second_half_layers": sorted_layers[mid:],
    }
    chunks = (
        wikitext_chunks
        if wikitext_chunks is not None
        else load_wikitext2_chunks(tokenizer, max_chunks=32, seq_len=256)
    )
    if base_ppl is None:
        base_ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=chunks)

    ablation: Dict[str, Any] = {}
    for name, subset in subsets.items():
        sub_plasmids = {l: plasmids[l] for l in subset}
        with ZeroShotPlasmidGraft(
            host_model=host_model,
            plasmids=sub_plasmids,
            layer_map=layer_map,
            procrustes_maps=procrustes_maps,
            alpha=alpha,
            clamp_ratio=clamp_ratio,
            procrustes_maps_out=procrustes_maps_out,
        ):
            acc = evaluate_routing_accuracy(host_model, tokenizer, eval_rows)
            ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=chunks)
        ablation[name] = {
            "layers": subset,
            "accuracy": round(float(acc), 4),
            "ppl": round(float(ppl), 4),
            "delta_ppl_pct": round(float(((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0), 2),
        }
    return ablation
