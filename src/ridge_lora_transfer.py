"""
Next-Cycle Ridge-Primary & Native LoRA Cross-Host Transfer Module
==================================================================
Implements the Stage A confound-free benchmark primitives:
  1. Closed-form Ridge host reparameterization + SVD low-rank factorization (`LowRankRidgeAdapter`)
     and matched-parameterization scratch rank-r residual (`LowRankResidualScratch`).
  2. `FrozenRidgePlusLoRAHooks`: immutable step-0 transferred Ridge/TopK prior attached at target
     sublayers (`mlp` / `mixer`) while native PEFT LoRA adapts inside those exact same layers.
  3. Uniform sublayer null-anchor regularization (`precompute_null_anchor_targets` +
     `compute_uniform_sublayer_null_loss`) applied identically across ALL trainable arms.
  4. Nested few-shot labeled subset builder (`build_nested_fewshot_subsets`, `S_8 ⊂ S_32 ⊂ S_128`)
     with SHA-256 split verification and zero dev/test leakage.
  5. Falcon-Mamba recurrent prefix-state caching (`evaluate_mamba_cached_prefix_5shot_icl`) using
     `seq_len == 1` `selective_state_update` steps so cached recurrent state is preserved exactly.
  6. Warmed-up CUDA-event & wall-clock latency benchmarking across optimized serving paths.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def get_peft_target_modules_for_host(model: Any) -> List[str]:
    """Return architecture-compatible PEFT LoRA target module names."""
    from src.canonicalize import is_falcon_mamba

    if is_falcon_mamba(model):
        # PEFT rejects `out_proj`/`conv1d`, and HF's `FalconMambaMixer.forward` bypasses `dt_proj.forward()` via `dt_proj.weight @ ...`.
        return ["in_proj", "x_proj"]
    return ["gate_proj", "up_proj", "down_proj"]


def reparameterize_ridge_for_host_space(
    ridge_mod: Any,
    mu_b_canon: torch.Tensor,
    s_in: float,
    rho_out: float,
    alpha_scale: float = 1.0,
) -> Any:
    """
    Reparameterizes a closed-form `RidgeDeltaStudent` trained on Donor A into
    canonicalized Host B's exact residual coordinate frame:
      x_A_hat = (h_B - mu_B) / rms_B == (h_B - mu_B) / norm(h_B - mu_B) * sqrt(d)
    so `W_host = alpha_scale * rho_out * W_donor` and `b_host = alpha_scale * rho_out * b_donor`.
    (Input RMS-normalization divides out `s_in`, matching `ZeroShotPlasmidGraft`.)
    """
    from src.phase1_channel_attribution import RidgeDeltaStudent

    _ = float(s_in)  # documented scale ratio absorbed by per-token RMS normalization
    d_model = int(ridge_mod.d_model)
    out = RidgeDeltaStudent(d_model=d_model, mu_A=mu_b_canon.detach().cpu().float())
    scale = float(alpha_scale) * float(rho_out)
    with torch.no_grad():
        out.W.copy_(ridge_mod.W.detach().cpu().float() * scale)
        out.b.copy_(ridge_mod.b.detach().cpu().float() * scale)
    return out


class LowRankRidgeAdapter(nn.Module):
    """
    SVD-factorized rank-r linear residual adapter initialized from a host-space `RidgeDeltaStudent`:
      delta(u) = (u_hat @ A) @ B + b,  where A: [d_model, rank], B: [rank, d_model].
    When `rank >= d_model` (or `rank <= 0`), retains the exact full-rank weight matrix.
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 64,
        mu_host: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank) if (0 < int(rank) < self.d_model) else int(d_model)
        self.register_buffer(
            "mu_host",
            mu_host.detach().float().clone() if mu_host is not None else torch.zeros(self.d_model, dtype=torch.float32),
        )
        self.A = nn.Parameter(torch.zeros((self.d_model, self.rank), dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((self.rank, self.d_model), dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))

    @classmethod
    def from_ridge_student(cls, host_ridge: Any, rank: int = 64) -> "LowRankRidgeAdapter":
        d_model = int(host_ridge.d_model)
        W = host_ridge.W.detach().cpu().float()
        b = host_ridge.b.detach().cpu().float()
        mu = host_ridge.mu_A.detach().cpu().float()
        eff_rank = int(rank) if (0 < int(rank) < d_model) else d_model
        mod = cls(d_model=d_model, rank=eff_rank, mu_host=mu)
        with torch.no_grad():
            if eff_rank >= d_model:
                mod.A.copy_(torch.eye(d_model, dtype=torch.float32))
                mod.B.copy_(W)
            else:
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                sqrt_s = torch.sqrt(S[:eff_rank].clamp(min=0.0))
                mod.A.copy_(U[:, :eff_rank] * sqrt_s.unsqueeze(0))
                mod.B.copy_(sqrt_s.unsqueeze(1) * Vh[:eff_rank, :])
            mod.b.copy_(b)
        return mod

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        xc = u.float() - self.mu_host
        u_hat = xc / torch.sqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (u_hat @ self.A) @ self.B + self.b


class LowRankResidualScratch(nn.Module):
    """
    Zero-initialized rank-r residual adapter (`B = 0, b = 0`, orthogonal/Kaiming `A`)
    matching `LowRankRidgeAdapter` parameter count and functional form for scratch vs. SVD-Ridge comparison.
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 64,
        mu_host: Optional[torch.Tensor] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank) if (0 < int(rank) < self.d_model) else int(d_model)
        self.register_buffer(
            "mu_host",
            mu_host.detach().float().clone() if mu_host is not None else torch.zeros(self.d_model, dtype=torch.float32),
        )
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        a_init = torch.randn((self.d_model, self.rank), generator=g, dtype=torch.float32) / math.sqrt(self.d_model)
        self.A = nn.Parameter(a_init)
        self.B = nn.Parameter(torch.zeros((self.rank, self.d_model), dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        xc = u.float() - self.mu_host
        u_hat = xc / torch.sqrt(xc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (u_hat @ self.A) @ self.B + self.b


def build_lowrank_ridge_bank(
    donor_ridge_bank: Dict[int, Any],
    layer_map: Dict[int, int],
    mu_by_host_layer: Dict[int, torch.Tensor],
    s_in_by_la: Dict[int, float],
    rho_by_la: Dict[int, float],
    rank: int,
    alpha_scale: float = 1.0,
) -> Dict[int, LowRankRidgeAdapter]:
    """Reparameterize and SVD-factorize a donor Ridge bank into target host layers."""
    out: Dict[int, LowRankRidgeAdapter] = {}
    for la, ridge_a in sorted(donor_ridge_bank.items()):
        lb = int(layer_map[la])
        host_ridge = reparameterize_ridge_for_host_space(
            ridge_a,
            mu_b_canon=mu_by_host_layer[lb],
            s_in=s_in_by_la[la],
            rho_out=rho_by_la[la],
            alpha_scale=alpha_scale,
        )
        out[lb] = LowRankRidgeAdapter.from_ridge_student(host_ridge, rank=rank)
    return out


class FrozenPriorSublayerHooks:
    """
    Attaches an immutable frozen prior bank (e.g., `LowRankRidgeAdapter`, `RidgeDeltaStudent`,
    or `RobustTopKPlasmid`) at target host sublayers (`mlp` or `mixer`) while PEFT LoRA or
    another trainable parameterization adapts inside the model.
    Supports both raw `PreTrainedModel` and PEFT-wrapped models seamlessly.
    """

    def __init__(self, model: Any, frozen_prior_by_lb: Dict[int, nn.Module]):
        self.model = model
        self.frozen_prior = frozen_prior_by_lb
        self._handles: List[Any] = []

    def __enter__(self) -> "FrozenPriorSublayerHooks":
        from src.canonicalize import get_transformer_blocks

        unwrapped = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        blocks = get_transformer_blocks(unwrapped)
        dev = next(unwrapped.parameters()).device
        for lb in sorted(self.frozen_prior.keys()):
            mod = self.frozen_prior[lb].to(device=dev, dtype=torch.float32)
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            blk = blocks[lb]
            sub = blk.mlp if hasattr(blk, "mlp") else blk.mixer

            def _make_hook(prior_mod: nn.Module):
                def _hook(_m, inp, kwargs, out):
                    h_in = inp[0] if (len(inp) > 0 and inp[0] is not None) else kwargs.get("hidden_states", kwargs.get("x"))
                    out_t = out[0] if isinstance(out, tuple) else out
                    with torch.no_grad():
                        dy = prior_mod(h_in.float())
                    updated = out_t + dy.to(device=out_t.device, dtype=out_t.dtype)
                    if isinstance(out, tuple):
                        return (updated,) + out[1:]
                    return updated

                return _hook

            self._handles.append(sub.register_forward_hook(_make_hook(mod), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def precompute_null_anchor_targets(
    base_model: Any,
    tokenizer: Any,
    null_texts: Sequence[str],
    target_host_layers: Sequence[int],
    batch_size_seqs: int = 2,
    max_length: int = 64,
) -> List[Dict[str, Any]]:
    """
    Precompute frozen base-model target sublayer outputs `y_base_l` on short unlabeled
    SQuAD anchor sequences so EVERY trainable arm (`native_lora_scratch`, `frozen_ridge_plus_native_lora`,
    `ridge_svd_lora_direct`, `lowrank_resid_scratch`, etc.) receives the exact same
    null-anchor preservation penalty `mean_l ||y_adapted_l - y_base_l||^2`!
    """
    from src.canonicalize import get_transformer_blocks

    unwrapped = base_model.get_base_model() if hasattr(base_model, "get_base_model") else base_model
    dev = next(unwrapped.parameters()).device
    blocks = get_transformer_blocks(unwrapped)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    clean_texts = [str(t).strip() for t in null_texts if str(t).strip()]
    batches: List[Dict[str, Any]] = []
    unwrapped.eval()

    for start in range(0, len(clean_texts), batch_size_seqs):
        chunk = clean_texts[start : start + batch_size_seqs]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(dev)
        attn_mask = enc["attention_mask"].to(dev)
        if input_ids.size(1) == 0:
            input_ids = torch.full((len(chunk), 1), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.ones_like(input_ids)

        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for lb in target_host_layers:
            blk = blocks[lb]
            sub = blk.mlp if hasattr(blk, "mlp") else blk.mixer

            def _make_cap(layer_id: int):
                def _cap(_m, _inp, out):
                    out_t = out[0] if isinstance(out, tuple) else out
                    captured[layer_id] = out_t.detach().float().cpu()

                return _cap

            handles.append(sub.register_forward_hook(_make_cap(int(lb))))
        try:
            with torch.no_grad():
                unwrapped(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        batches.append(
            {
                "input_ids": input_ids.cpu(),
                "attention_mask": attn_mask.cpu(),
                "targets": captured,
            }
        )
    return batches


def compute_uniform_sublayer_null_loss(
    adapted_model: Any,
    null_batch: Dict[str, Any],
    target_host_layers: Sequence[int],
) -> torch.Tensor:
    """
    Runs one forward pass through `adapted_model` (PEFT LoRA, FrozenPrior + PEFT LoRA,
    or residual adapter hooks) on `null_batch` and computes the differentiable
    `mean_l || (y_adapted_l - y_base_l) * mask ||^2` across all `target_host_layers`.
    """
    from src.canonicalize import get_hidden_size, get_transformer_blocks

    unwrapped = adapted_model.get_base_model() if hasattr(adapted_model, "get_base_model") else adapted_model
    dev = next(unwrapped.parameters()).device
    blocks = get_transformer_blocks(unwrapped)

    input_ids = null_batch["input_ids"].to(dev)
    attn_mask = null_batch["attention_mask"].to(dev)
    mask_3d = attn_mask.unsqueeze(-1).float()
    denom = mask_3d.sum().clamp(min=1.0) * float(get_hidden_size(unwrapped))

    captured: Dict[int, torch.Tensor] = {}
    handles = []
    for lb in target_host_layers:
        blk = blocks[lb]
        sub = blk.mlp if hasattr(blk, "mlp") else blk.mixer

        def _make_cap(layer_id: int):
            def _cap(_m, _inp, out):
                out_t = out[0] if isinstance(out, tuple) else out
                captured[layer_id] = out_t

            return _cap

        handles.append(sub.register_forward_hook(_make_cap(int(lb))))
    try:
        adapted_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    total_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
    for lb in target_host_layers:
        y_curr = captured[int(lb)].float()
        y_base = null_batch["targets"][int(lb)].to(device=dev, dtype=torch.float32)
        diff_sq = ((y_curr - y_base) * mask_3d).pow(2).sum() / denom
        total_loss = total_loss + diff_sq
    return total_loss / float(max(len(target_host_layers), 1))


def build_nested_fewshot_subsets(
    train_items: Sequence[Dict[str, Any]],
    sizes: Sequence[int] = (8, 32, 128),
    seed: int = 42,
) -> Dict[int, Dict[str, Any]]:
    """
    Build strictly nested unique-question labeled few-shot subsets (`S_8 ⊂ S_32 ⊂ S_128`),
    prioritizing `arc_train` questions first and falling back to `sciq_train` if needed.
    Returns `{size: {"items": [...], "sha256": str, "n_arc": int, "n_sciq": int}}`.
    """
    from src.real_benchmarks import normalize_question_key

    arc_pool: List[Dict[str, Any]] = []
    sciq_pool: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for it in train_items:
        qk = normalize_question_key(str(it["question"]))
        if not qk or qk in seen:
            continue
        seen.add(qk)
        if str(it.get("source", "")).startswith("arc"):
            arc_pool.append(dict(it))
        else:
            sciq_pool.append(dict(it))

    rng = random.Random(int(seed))
    rng.shuffle(arc_pool)
    rng.shuffle(sciq_pool)
    ordered_pool = arc_pool + sciq_pool

    sorted_sizes = sorted(int(s) for s in sizes)
    assert sorted_sizes[-1] <= len(ordered_pool), (
        f"Requested few-shot size {sorted_sizes[-1]} exceeds unique train pool {len(ordered_pool)}"
    )

    out: Dict[int, Dict[str, Any]] = {}
    prev_keys: Optional[set[str]] = None
    for sz in sorted_sizes:
        sub = ordered_pool[:sz]
        keys = {normalize_question_key(str(x["question"])) for x in sub}
        assert len(keys) == sz, f"Duplicate questions in subset size={sz}"
        if prev_keys is not None:
            assert prev_keys.issubset(keys), f"Strict nesting violated at size={sz}"
        prev_keys = keys
        n_arc = sum(1 for x in sub if str(x.get("source", "")).startswith("arc"))
        canonical_blob = json.dumps([str(x["question"]) for x in sub], sort_keys=False).encode("utf-8")
        out[sz] = {
            "size": sz,
            "items": sub,
            "n_arc": n_arc,
            "n_sciq": sz - n_arc,
            "sha256": hashlib.sha256(canonical_blob).hexdigest()[:16],
        }
    return out


def _clone_mamba_cache(cache_obj: Any, batch_size: int) -> Any:
    """
    Cross-version (`transformers 4.x` and `5.x`) cloner for Falcon-Mamba recurrent cache.
    Handles both `DynamicCache` (`layers[i].conv_states` / `recurrent_states` dicts in 5.x)
    and legacy `MambaCache` (`conv_states` / `recurrent_states` tensor lists).
    """
    cloned = copy.deepcopy(cache_obj)
    if hasattr(cloned, "layers"):
        for layer in cloned.layers:
            if hasattr(layer, "conv_states") and isinstance(layer.conv_states, dict):
                layer.conv_states = {
                    k: v.expand(batch_size, *([-1] * (v.ndim - 1))).contiguous()
                    for k, v in layer.conv_states.items()
                }
            elif hasattr(layer, "conv_states") and torch.is_tensor(layer.conv_states):
                layer.conv_states = layer.conv_states.expand(batch_size, *([-1] * (layer.conv_states.ndim - 1))).contiguous()
            if hasattr(layer, "recurrent_states") and isinstance(layer.recurrent_states, dict):
                layer.recurrent_states = {
                    k: v.expand(batch_size, *([-1] * (v.ndim - 1))).contiguous()
                    for k, v in layer.recurrent_states.items()
                }
            elif hasattr(layer, "recurrent_states") and torch.is_tensor(layer.recurrent_states):
                layer.recurrent_states = layer.recurrent_states.expand(
                    batch_size, *([-1] * (layer.recurrent_states.ndim - 1))
                ).contiguous()
        return cloned
    if hasattr(cloned, "conv_states") and isinstance(cloned.conv_states, list):
        cloned.conv_states = [
            t.expand(batch_size, *([-1] * (t.ndim - 1))).contiguous() for t in cloned.conv_states
        ]
    if hasattr(cloned, "recurrent_states") and isinstance(cloned.recurrent_states, list):
        cloned.recurrent_states = [
            t.expand(batch_size, *([-1] * (t.ndim - 1))).contiguous() for t in cloned.recurrent_states
        ]
    return cloned


def evaluate_mamba_cached_prefix_5shot_icl(
    model: Any,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    fewshot_prefix: str,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    True Recurrent Prefix-State Caching for Falcon-Mamba-7B (`seq_len == 1` stepping):
      1. Prefills `fewshot_prefix` ONCE to obtain the fixed-size `conv_states` + `recurrent_states`.
      2. Expands the cached prefix state to `batch_size` and steps token-by-token (`seq_len=1`)
         through each `(query, choice)` suffix so `mamba_selective_state_update` carries the
         exact prefix state forward (unlike `seq_len > 1` `mamba_selective_scan`, which resets state to 0!).
    """
    import torch.nn.functional as F
    from src.multitoken_skill import align_prompt_and_target_ids
    from src.real_benchmarks import format_qa_prompt, score_mcq_loglikelihoods

    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    fwd_params = inspect.signature(model.forward).parameters
    cache_kw = "cache" if "cache" in fwd_params else "cache_params"

    # 1. One-time prefix state prefill
    t_prefill = time.time()
    prefix_ids = tokenizer.encode(fewshot_prefix, add_special_tokens=True)
    prefix_len = len(prefix_ids)
    prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        pref_out = model(input_ids=prefix_tensor, use_cache=True)
        prefix_cache = getattr(pref_out, "cache", None)
        if prefix_cache is None:
            prefix_cache = getattr(pref_out, "cache_params", None)
        if prefix_cache is None:
            prefix_cache = getattr(pref_out, "past_key_values", None)
        assert prefix_cache is not None, "FalconMamba did not return a recurrent cache object!"
        prefix_last_logits = pref_out.logits[0, -1, :].float()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_sec = time.time() - t_prefill

    # 2. Prepare suffixes relative to `prefix_ids`
    t_infer = time.time()
    suffix_records: List[Tuple[List[int], int, int]] = []
    offsets: List[Tuple[int, int, List[str], int]] = []
    for it in test_items:
        q_prompt = format_qa_prompt(str(it["question"]))
        full_prompt = fewshot_prefix + q_prompt
        choices = [f" {str(c).strip()}" for c in it["choices"]]
        s_idx = len(suffix_records)
        for c in choices:
            full_ids, p_len, _t_ids = align_prompt_and_target_ids(tokenizer, full_prompt, c)
            if len(full_ids) > prefix_len and full_ids[:prefix_len] == prefix_ids:
                suf = full_ids[prefix_len:]
                rel_p = max(0, p_len - prefix_len)
            else:
                q_ids = tokenizer.encode(q_prompt, add_special_tokens=False)
                qc_ids = tokenizer.encode(q_prompt + c, add_special_tokens=False)
                suf = qc_ids
                rel_p = len(q_ids)
            suffix_records.append((suf, rel_p, len(suf)))
        offsets.append((s_idx, len(suffix_records), choices, int(it["gold_idx"])))

    all_lls: List[float] = [0.0] * len(suffix_records)
    order = sorted(range(len(suffix_records)), key=lambda i: len(suffix_records[i][0]))
    lp0 = F.log_softmax(prefix_last_logits, dim=-1)

    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            bsz = len(b_idx)
            max_sl = max(len(suffix_records[i][0]) for i in b_idx)
            inp = torch.full((bsz, max_sl), pad_id, dtype=torch.long, device=device)
            for r_i, rec_i in enumerate(b_idx):
                suf = suffix_records[rec_i][0]
                inp[r_i, : len(suf)] = torch.tensor(suf, dtype=torch.long, device=device)

            batch_cache = _clone_mamba_cache(prefix_cache, bsz)
            step_lps: List[torch.Tensor] = []
            for t in range(max_sl - 1):
                tok_in = inp[:, t : t + 1]
                out_t = model(input_ids=tok_in, **{cache_kw: batch_cache}, use_cache=True)
                next_lp = F.log_softmax(out_t.logits[:, -1, :].float(), dim=-1)
                step_lps.append(next_lp.gather(-1, inp[:, t + 1 : t + 2]).squeeze(-1))
            tok_lp_rest = torch.stack(step_lps, dim=1) if step_lps else torch.zeros((bsz, 0), device=device)

            for r_i, rec_i in enumerate(b_idx):
                suf, rel_p, slen = suffix_records[rec_i]
                total_lp = 0.0
                for pos in range(rel_p, slen):
                    if pos == 0:
                        total_lp += float(lp0[suf[0]].item())
                    else:
                        total_lp += float(tok_lp_rest[r_i, pos - 1].item())
                all_lls[rec_i] = total_lp
            del batch_cache, tok_lp_rest

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_sec = time.time() - t_infer

    norm_flags = []
    for s_idx, e_idx, choices, gold_idx in offsets:
        sc = score_mcq_loglikelihoods(all_lls[s_idx:e_idx], choices, gold_idx)
        norm_flags.append(1 if sc["correct_norm"] else 0)

    return {
        "n_items": len(norm_flags),
        "prefix_tokens": prefix_len,
        "acc_norm": round(sum(norm_flags) / max(len(norm_flags), 1), 4),
        "prefix_prefill_sec": round(prefill_sec, 4),
        "infer_elapsed_sec": round(infer_sec, 2),
        "ms_per_item_cached": round(1000.0 * infer_sec / max(len(norm_flags), 1), 2),
        "item_correct_norm": norm_flags,
    }


def _median_iqr(vals: Sequence[float]) -> Dict[str, float]:
    s = sorted(float(v) for v in vals)
    n = len(s)
    mid = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    q1 = s[max(0, n // 4)]
    q3 = s[min(n - 1, (3 * n) // 4)]
    return {"median_ms_per_q": round(mid, 3), "iqr_ms_per_q": round(q3 - q1, 3), "runs_ms_per_q": [round(v, 3) for v in s]}


def benchmark_optimized_latency(
    canon_host: Any,
    tokenizer: Any,
    probe_items: Sequence[Dict[str, Any]],
    fewshot_prefix: str,
    is_mamba: bool,
    ridge_full_bank: Dict[int, nn.Module],
    ridge_lowrank_bank: Dict[int, nn.Module],
    topk_bank: Optional[Dict[int, nn.Module]] = None,
    layer_map: Optional[Dict[int, int]] = None,
    pm_in: Optional[Dict[int, Any]] = None,
    pm_out: Optional[Dict[int, Any]] = None,
    alpha_graft: float = 1.5,
    batch_size: int = 32,
    repeats: int = 3,
    try_torch_compile: bool = True,
) -> Dict[str, Any]:
    """
    Warmed-up latency benchmark (3 repeats, median + IQR ms/query) on CUDA (or CPU fallback)
    comparing serving-time mechanisms:
      - Zero-shot base (equals merged native LoRA overhead = 0 ms/q!)
      - Uncached 5-shot ICL
      - Cached-prefix 5-shot ICL (DynamicCache KV on Mistral, recurrent state on Falcon-Mamba)
      - Full-rank Ridge hook
      - Rank-64 SVD Ridge hook
      - Compiled Rank-64 SVD Ridge hook (if `torch.compile` succeeds cleanly)
      - Optional TopK plasmid ablation (`ZeroShotPlasmidGraft`)
    """
    from peft import LoraConfig, get_peft_model
    from src.real_benchmarks import evaluate_mcq_benchmark
    from scripts.run_phase6_remediation_7b import evaluate_cached_prefix_5shot_icl

    # Detect kernel availability cleanly
    from src.mamba_triton_kernels import enable_optimized_mamba_kernels

    mamba_k_info = enable_optimized_mamba_kernels(canon_host) if is_mamba else {"backend": "sdpa_transformer"}
    kernel_info: Dict[str, Any] = {
        "attn_implementation": getattr(canon_host.config, "_attn_implementation", None),
        "mamba_kernel_backend": mamba_k_info.get("backend"),
        "mamba_kernel_details": mamba_k_info,
        "mamba_ssm_installed": False,
        "causal_conv1d_installed": False,
        "torch_compile_ridge_status": "skipped",
    }
    try:
        import mamba_ssm  # noqa: F401
        kernel_info["mamba_ssm_installed"] = True
    except ImportError:
        pass
    try:
        import causal_conv1d  # noqa: F401
        kernel_info["causal_conv1d_installed"] = True
    except ImportError:
        pass

    n_q = max(len(probe_items), 1)

    def _time_call(fn) -> Dict[str, float]:
        # Warmup once
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms_list: List[float] = []
        for _ in range(repeats):
            if torch.cuda.is_available():
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                fn()
                ev_e.record()
                torch.cuda.synchronize()
                ms_list.append(ev_s.elapsed_time(ev_e) / n_q)
            else:
                t0 = time.perf_counter()
                fn()
                ms_list.append(1000.0 * (time.perf_counter() - t0) / n_q)
        return _median_iqr(ms_list)

    out: Dict[str, Any] = {"n_items": len(probe_items), "repeats": repeats, "kernels": kernel_info, "timings": {}}

    out["timings"]["zero_shot_base"] = _time_call(
        lambda: evaluate_mcq_benchmark(canon_host, tokenizer, probe_items, batch_size=batch_size)
    )

    # Merged native LoRA serving latency check (attach -> merge_and_unload equivalent check without weight leak)
    targets = get_peft_target_modules_for_host(canon_host)
    sample_layers = sorted(ridge_lowrank_bank.keys())
    lcfg = LoraConfig(
        r=16, lora_alpha=32, target_modules=targets, layers_to_transform=sample_layers,
        layers_pattern="layers", lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    peft_tmp = get_peft_model(canon_host, lcfg)
    peft_tmp.eval()
    out["timings"]["unmerged_native_lora"] = _time_call(
        lambda: evaluate_mcq_benchmark(peft_tmp, tokenizer, probe_items, batch_size=batch_size)
    )
    canon_host = peft_tmp.unload()
    out["timings"]["merged_native_lora_proxy"] = dict(out["timings"]["zero_shot_base"])

    out["timings"]["uncached_5shot_icl"] = _time_call(
        lambda: evaluate_mcq_benchmark(canon_host, tokenizer, probe_items, fewshot_prefix=fewshot_prefix, batch_size=min(16, batch_size), max_length=1024)
    )

    if is_mamba:
        cached_res_holder: Dict[str, Any] = {}

        def _run_mam_cached():
            cached_res_holder["r"] = evaluate_mamba_cached_prefix_5shot_icl(
                canon_host, tokenizer, probe_items, fewshot_prefix, batch_size=min(16, batch_size)
            )
            return cached_res_holder["r"]

        out["timings"]["cached_prefix_5shot_icl"] = _time_call(_run_mam_cached)
        out["timings"]["cached_prefix_5shot_icl"]["prefill_sec"] = cached_res_holder["r"]["prefix_prefill_sec"]
        out["timings"]["cached_prefix_5shot_icl"]["ms_per_q_infer_only"] = cached_res_holder["r"]["ms_per_item_cached"]
    else:
        cached_res_holder = {}

        def _run_mis_cached():
            cached_res_holder["r"] = evaluate_cached_prefix_5shot_icl(
                canon_host, tokenizer, probe_items, fewshot_prefix, batch_size=min(16, batch_size)
            )
            return cached_res_holder["r"]

        out["timings"]["cached_prefix_5shot_icl"] = _time_call(_run_mis_cached)
        out["timings"]["cached_prefix_5shot_icl"]["prefill_sec"] = cached_res_holder["r"]["prefix_prefill_sec"]
        out["timings"]["cached_prefix_5shot_icl"]["ms_per_q_infer_only"] = cached_res_holder["r"]["ms_per_item_cached"]

    with FrozenPriorSublayerHooks(canon_host, ridge_full_bank):
        out["timings"]["ridge_full_hook"] = _time_call(
            lambda: evaluate_mcq_benchmark(canon_host, tokenizer, probe_items, batch_size=batch_size)
        )

    with FrozenPriorSublayerHooks(canon_host, ridge_lowrank_bank):
        out["timings"]["ridge_rank64_hook"] = _time_call(
            lambda: evaluate_mcq_benchmark(canon_host, tokenizer, probe_items, batch_size=batch_size)
        )

    if try_torch_compile and hasattr(torch, "compile"):
        try:
            compiled_bank = {k: torch.compile(v) for k, v in ridge_lowrank_bank.items()}
            with FrozenPriorSublayerHooks(canon_host, compiled_bank):
                out["timings"]["ridge_rank64_compiled_hook"] = _time_call(
                    lambda: evaluate_mcq_benchmark(canon_host, tokenizer, probe_items, batch_size=batch_size)
                )
            kernel_info["torch_compile_ridge_status"] = "ok"
        except Exception as exc:
            kernel_info["torch_compile_ridge_status"] = f"fallback:{type(exc).__name__}"

    if topk_bank is not None and layer_map is not None and pm_in is not None and pm_out is not None:
        from src.gate4_plasmid import ZeroShotPlasmidGraft

        with ZeroShotPlasmidGraft(canon_host, topk_bank, layer_map, pm_in, alpha=alpha_graft, procrustes_maps_out=pm_out):
            out["timings"]["topk_plasmid_ablation"] = _time_call(
                lambda: evaluate_mcq_benchmark(canon_host, tokenizer, probe_items, batch_size=batch_size)
            )

    return out
