#!/usr/bin/env python3
"""
Phase 6 Remediation & Scientific Stress-Test (7B/8B Offline RTX PRO 6000)
=========================================================================
Directly addresses and tests the 4 critical methodological gaps exposed during
adversarial review of Phases 1, 5, and 6:

  1. Fair Phase 6 Warm-Start Adaptation (Experiment 5):
     - Independent per-initialization LR selection strictly on `sci_dev` (`{1e-5, 5e-5, 2e-4}`)
       with a WikiText-2 dev PPL guardrail (`<= +15%`), eliminating the shared-LR blowup confound.
     - Compares 5 parameterizations on BOTH `Mistral-7B-v0.3` and `Falcon-Mamba-7B` at `{0, 1, 5, 10, 50}` steps:
         (a) `scratch` (dev-tuned LR)
         (b) `correct_direct` (dev-tuned LR, direct fine-tuning of transferred plasmid)
         (c) `correct_frozen_prior_plus_zero_resid` (immutable step-0 transferred prior +
             zero-initialized trainable `RobustTopKPlasmid` + null-anchor L2 preservation!)
         (d) `wrong_direct` (dev-tuned LR)
         (e) `norm_matched_random_direct` (dev-tuned LR)
     - Preregistered paired McNemar & bootstrap tests for `step 5 vs scratch step 50`.

  2. Cached KV-Prefix 5-Shot ICL Benchmark (`Mistral-7B-v0.3`):
     - Precomputes `past_key_values` of the 5-shot prefix ONCE and reuses it across ARC-Challenge
       queries, measuring true cached-prefix marginal latency (`ms/q`), shadow accuracy equivalence
       against uncached 5-shot ICL, and exact cached Pareto crossover `Q*_cached`.

  3. Non-Leaky, Basis-Invariant (RMS-Normalized) Multi-Site Real-7B Reachability Probe:
     - Uses strictly disjoint `sci_dev` calibration probes (ZERO `arc_test` leakage!).
     - Normalizes perturbation step size by each host layer's empirical output median RMS
       (`eta_l = rel_eta * median_rms_l`) so Transformer and SSM hosts are compared fairly
       in a basis-invariant action metric across 4 matched sites (`L12/M34, L20/M46, L24/M50, L28/M52`)
       and 2 scale levels (`0.5x, 1.0x`) for linear-regime stability verification.

  4. Multi-Token 2x2 Donor x Harvest Factorial on Real 7B/8B (`Llama-3.1-8B -> Mistral-7B-v0.3`):
     - Uses exact 11-byte 2-token answers (`" Alpha Code"`, `" Bravo Code"`, `" Delta Code"`,
       `" Gamma Code"`) where token 2 hidden states genuinely diverge across `Harvest_A` vs `Harvest_B`,
       producing a non-degenerate 2x2 donor-vs-harvest decomposition on real 7B/8B!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SPARSE_6_A = [12, 16, 20, 24, 28, 31]
MAMBA_SPARSE6_MAP = {12: 34, 16: 40, 20: 46, 24: 50, 28: 52, 31: 54}
MISTRAL_SPARSE6_MAP = {l: l for l in SPARSE_6_A}
PROBE_LAYERS_A = [12, 20, 24, 28]
LR_GRID = [1e-5, 5e-5, 2e-4]
REMED_CHECKPOINTS = [0, 1, 5, 10, 50]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 6 Remediation: Fair Warm-Start, Cached ICL, Non-Leaky 7B Probe & Multi-Token 2x2")
    p.add_argument("--model_a", type=str, required=True)
    p.add_argument("--model_b", type=str, required=True)
    p.add_argument("--model_mamba", type=str, default="")
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, required=True)
    p.add_argument("--wikitext_file", type=str, required=True)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--donor_steps", type=int, default=250)
    p.add_argument("--two_rule_donor_steps", type=int, default=160)
    p.add_argument("--plasmid_steps", type=int, default=1000)
    p.add_argument("--adapt_max_steps", type=int, default=50)
    p.add_argument("--dev_pilot_steps", type=int, default=10)
    p.add_argument("--dev_eval_items", type=int, default=200)
    p.add_argument("--null_reg_weight", type=float, default=0.25)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_test_chunks", type=int, default=24)
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--out_dir", type=str, default="results/phase6_remediation_7b")
    return p.parse_args()


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _clone_past_kv(pkv: Any, batch_size: int) -> Any:
    """Safely expand a batch-1 `past_key_values` (DynamicCache or legacy tuple) to `batch_size`."""
    import torch

    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        from transformers.cache_utils import DynamicCache

        dc = DynamicCache()
        for layer_idx, (k, v) in enumerate(zip(pkv.key_cache, pkv.value_cache)):
            dc.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
        return dc
    if hasattr(pkv, "layers"):
        from transformers.cache_utils import DynamicCache

        dc = DynamicCache()
        for layer_idx, layer in enumerate(pkv.layers):
            dc.update(
                layer.keys.expand(batch_size, -1, -1, -1).contiguous(),
                layer.values.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
        return dc
    return tuple(
        (
            k.expand(batch_size, -1, -1, -1).contiguous(),
            v.expand(batch_size, -1, -1, -1).contiguous(),
        )
        for k, v in pkv
    )


def evaluate_cached_prefix_5shot_icl(
    model: Any,
    tokenizer: Any,
    test_items: Sequence[Dict[str, Any]],
    fewshot_prefix: str,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    True Cached KV-Prefix 5-Shot ICL benchmark:
      1. Prefills `fewshot_prefix` ONCE and captures `past_key_values` (fixed setup cost).
      2. Scores every `(query, choice)` continuation by feeding ONLY suffix tokens against the
         cached prefix KV state (measuring exact marginal serving latency & shadow equivalence!).
    """
    import torch
    import torch.nn.functional as F
    from src.multitoken_skill import align_prompt_and_target_ids
    from src.real_benchmarks import format_qa_prompt, score_mcq_loglikelihoods

    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    # 1. Fixed prefix KV prefill
    t_prefill = time.time()
    prefix_ids = tokenizer.encode(fewshot_prefix, add_special_tokens=True)
    prefix_len = len(prefix_ids)
    prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        pref_out = model(input_ids=prefix_tensor, use_cache=True)
        prefix_pkv = pref_out.past_key_values
        prefix_last_logits = pref_out.logits[0, -1, :].float()  # predicts first suffix token!
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_sec = time.time() - t_prefill

    # 2. Tokenize suffixes relative to exact `prefix_ids` boundary
    t_infer = time.time()
    suffix_records: List[Tuple[List[int], int, int]] = []  # (suffix_ids, rel_start_pos, rel_end_pos)
    offsets: List[Tuple[int, int, List[str], int]] = []
    for it in test_items:
        q_prompt = format_qa_prompt(str(it["question"]))
        full_prompt = fewshot_prefix + q_prompt
        choices = [f" {str(c).strip()}" for c in it["choices"]]
        s_idx = len(suffix_records)
        for c in choices:
            full_ids, p_len, _t_ids = align_prompt_and_target_ids(tokenizer, full_prompt, c)
            # Ensure clean prefix alignment; if tokenizer merged boundary, fall back safely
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
    # Sort by suffix length for tight batching
    order = sorted(range(len(suffix_records)), key=lambda i: len(suffix_records[i][0]))
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            bsz = len(b_idx)
            max_sl = max(len(suffix_records[i][0]) for i in b_idx)
            inp = torch.full((bsz, max_sl), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bsz, prefix_len + max_sl), dtype=torch.long, device=device)
            attn[:, :prefix_len] = 1
            for r_i, rec_i in enumerate(b_idx):
                suf = suffix_records[rec_i][0]
                inp[r_i, : len(suf)] = torch.tensor(suf, dtype=torch.long, device=device)
                attn[r_i, prefix_len : prefix_len + len(suf)] = 1

            pkv_batch = _clone_past_kv(prefix_pkv, bsz)
            out = model(input_ids=inp, attention_mask=attn, past_key_values=pkv_batch, use_cache=False)
            # Logits for predicting suf[0] come from `prefix_last_logits`; logits for suf[1..L-1] come from out.logits[:, :-1]
            lp0 = F.log_softmax(prefix_last_logits, dim=-1)  # [V]
            lp_rest = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)  # [B, max_sl-1, V]
            tok_lp_rest = lp_rest.gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)  # [B, max_sl-1]

            for r_i, rec_i in enumerate(b_idx):
                suf, rel_p, slen = suffix_records[rec_i]
                total_lp = 0.0
                for pos in range(rel_p, slen):
                    if pos == 0:
                        total_lp += float(lp0[suf[0]].item())
                    else:
                        total_lp += float(tok_lp_rest[r_i, pos - 1].item())
                all_lls[rec_i] = total_lp
            del pkv_batch, out, lp_rest, tok_lp_rest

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


def probe_real_7b_reachability_basis_invariant(
    host_model: Any,
    tokenizer: Any,
    dev_probe_items: Sequence[Dict[str, Any]],
    host_layer: int,
    basis_V: Any,
    layer_median_rms: float,
    rel_eta: float = 0.05,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Non-leaky, basis-invariant Real-7B Centered Finite-Difference Reachability Probe:
      - Strictly uses DISJOINT `dev_probe_items` (ZERO test-set leakage!).
      - Perturbation amplitude `eta = rel_eta * layer_median_rms` (normalizing action metric R
        to host residual scale so Mistral & Falcon-Mamba are compared in scale-invariant units!).
      - Checks scale stability between `0.5 * rel_eta` and `1.0 * rel_eta`!
    """
    import numpy as np
    import torch
    from src.canonicalize import get_transformer_blocks
    from src.real_benchmarks import compute_continuation_loglikelihoods_batched, format_qa_prompt

    blocks = get_transformer_blocks(host_model)
    blk = blocks[host_layer]
    sublayer = blk.mlp if hasattr(blk, "mlp") else blk.mixer

    pairs: List[Tuple[str, str]] = []
    for it in dev_probe_items:
        p_txt = format_qa_prompt(str(it["question"]))
        gold_i = int(it["gold_idx"])
        dist_i = (gold_i + 1) % len(it["choices"])
        pairs.append((p_txt, f" {str(it['choices'][gold_i]).strip()}"))
        pairs.append((p_txt, f" {str(it['choices'][dist_i]).strip()}"))

    def _eval_margins(delta_vec: Optional[torch.Tensor]) -> np.ndarray:
        handle = None
        if delta_vec is not None:
            dv = delta_vec.to(device=next(host_model.parameters()).device, dtype=next(host_model.parameters()).dtype)
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (out[0] + dv.view(1, 1, -1),) + out[1:]
                return out + dv.view(1, 1, -1)
            handle = sublayer.register_forward_hook(_hook)
        try:
            lls = compute_continuation_loglikelihoods_batched(host_model, tokenizer, pairs, batch_size=batch_size, max_length=256)
        finally:
            if handle is not None:
                handle.remove()
        return np.asarray([lls[2 * i] - lls[2 * i + 1] for i in range(len(dev_probe_items))], dtype=np.float64)

    V_cpu = basis_V.detach().cpu().float()
    p_dirs = int(V_cpu.shape[1])
    d_model = int(V_cpu.shape[0])
    # Scale-invariant unit step: 1 unit of u corresponds to `layer_median_rms * sqrt(d_model)` L2 norm
    # (i.e., rms_per_coord = layer_median_rms!)
    unit_l2 = max(float(layer_median_rms), 1e-4) * math.sqrt(d_model)

    def _estimate_J(r_eta: float) -> np.ndarray:
        step_l2 = r_eta * unit_l2
        cols = []
        for j in range(p_dirs):
            v = V_cpu[:, j]
            v = v / v.norm().clamp(min=1e-8)
            fp = _eval_margins(step_l2 * v)
            fm = _eval_margins(-step_l2 * v)
            # Derivative with respect to dimensionless relative amplitude r_eta!
            cols.append((fp - fm) / (2.0 * r_eta))
        return np.stack(cols, axis=1)

    J = _estimate_J(rel_eta)
    J_half = _estimate_J(0.5 * rel_eta)
    scale_cos = float(np.sum(J * J_half) / (np.linalg.norm(J) * np.linalg.norm(J_half) + 1e-12))

    U, sv, _ = np.linalg.svd(J, full_matrices=False)
    s_norm_sq = float(np.sum(sv ** 2))
    eff_rank = float((np.sum(sv) ** 2) / max(s_norm_sq, 1e-12)) if len(sv) else 0.0
    # Evaluate both pure geometric reachability and dimensionless regularized loss (lam = 0.05) in RMS-normalized units
    d_all = np.ones(len(dev_probe_items), dtype=np.float64)
    # 1) Unregularized projector loss ||(I - U U^T) d||^2 / ||d||^2 (pure geometric reachability!)
    unreg_proj = U @ (U.T @ d_all)
    unreg_loss = float(np.sum((d_all - unreg_proj) ** 2) / np.sum(d_all ** 2))
    # 2) Scale-invariant regularized loss using dimensionless relative regularization (lam = 0.05)
    ret = (sv ** 2) / (sv ** 2 + 0.05)
    reg_proj = U @ (ret * (U.T @ d_all))
    reg_loss = float(np.sum((d_all - reg_proj) ** 2) / np.sum(d_all ** 2))
    return {
        "host_layer": int(host_layer),
        "n_dev_probes": len(dev_probe_items),
        "p_dirs": p_dirs,
        "rel_eta": rel_eta,
        "layer_median_rms": round(float(layer_median_rms), 5),
        "scale_stability_cos_half_vs_full": round(scale_cos, 4),
        "frobenius_norm_rms_scaled": round(float(np.linalg.norm(J, ord="fro")), 4),
        "effective_rank": round(eff_rank, 3),
        "unreg_loss_frac": round(unreg_loss, 4),
        "reg_loss_frac": round(reg_loss, 4),
    }


class _DualFrozenPriorPlusTrainableResidualHooks:
    """
    Attaches BOTH an immutable frozen step-0 prior bank (e.g., transferred Ridge or TopK plasmid)
    AND a zero-initialized trainable `RobustTopKPlasmid` residual adapter at each target host layer.
    Preserves exact step-0 transferred accuracy (+5.38 pp @ +0.12% PPL) while allowing clean
    zero-initialized residual gradient updates without disturbing the step-0 prior!
    """

    def __init__(self, base_model: Any, frozen_prior_by_lb: Dict[int, Any], trainable_resid_by_lb: Dict[int, Any]):
        self.base_model = base_model
        self.frozen_prior = frozen_prior_by_lb
        self.trainable_resid = trainable_resid_by_lb
        self._handles: List[Any] = []

    def __enter__(self):
        import torch
        from src.canonicalize import get_transformer_blocks

        blocks = get_transformer_blocks(self.base_model)
        for lb in sorted(self.trainable_resid.keys()):
            f_pl = self.frozen_prior[lb]
            t_pl = self.trainable_resid[lb]
            blk = blocks[lb]
            sub = blk.mlp if hasattr(blk, "mlp") else blk.mixer

            def _make_hook(mod_f: Any, mod_t: Any):
                def _hook(_mod, inp, kwargs, out):
                    h_in = inp[0] if (len(inp) > 0 and inp[0] is not None) else kwargs.get("hidden_states", kwargs.get("x"))
                    out_t = out[0] if isinstance(out, tuple) else out
                    with torch.no_grad():
                        dy_f = mod_f(h_in.float())
                    dy_t = mod_t(h_in.float())
                    updated = out_t + (dy_f + dy_t).to(dtype=out_t.dtype)
                    if isinstance(out, tuple):
                        return (updated,) + out[1:]
                    return updated
                return _hook

            self._handles.append(sub.register_forward_hook(_make_hook(f_pl, t_pl), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def run_fair_warmstart_remediation(
    canon_host: Any,
    tokenizer: Any,
    train_items: Sequence[Dict[str, Any]],
    dev_items: Sequence[Dict[str, Any]],
    arc_test: Sequence[Dict[str, Any]],
    obqa_test: Sequence[Dict[str, Any]],
    wt_dev_chunks: List[Any],
    wt_test_chunks: List[Any],
    base_arc_y: Sequence[int],
    base_obqa_y: Sequence[int],
    base_dev_ppl: float,
    base_test_ppl: float,
    target_host_layers: List[int],
    d_model: int,
    correct_init_bank: Dict[int, Any],
    wrong_init_bank: Dict[int, Any],
    mu_by_host_layer: Dict[int, Any],
    null_states_by_host_layer: Dict[int, Any],
    lr_grid: Sequence[float] = LR_GRID,
    dev_pilot_steps: int = 10,
    checkpoints: Sequence[int] = REMED_CHECKPOINTS,
    null_reg_weight: float = 0.25,
    eval_batch_size: int = 128,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Fair Phase 6 Warm-Start Evaluation with:
      1. Independent per-initialization LR selection strictly on `dev_items` + `wt_dev_chunks`
         (guardrail: `dev_ppl_rel <= +15%`), ensuring fair independent hyperparameter selection!
      2. Explicit null-anchor L2 preservation loss on unlabeled SQuAD host states during updates
         for `correct_frozen_prior_plus_zero_resid` (and tested cleanly alongside direct fine-tuning!).
      3. Full evaluation at `{0, 1, 5, 10, 50}` steps across all 5 methods with identical batch order.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.eval_harness import evaluate_wikitext2_ppl
    from src.gate4_plasmid import RobustTopKPlasmid
    from src.multitoken_skill import align_prompt_and_target_ids
    from src.real_benchmarks import (
        _SupervisedResidualPlasmidHooks,
        evaluate_mcq_benchmark,
        paired_bootstrap_ci_and_mcnemar,
    )

    device = next(canon_host.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    tokenized_items: List[Tuple[List[List[int]], List[int], List[float], int]] = []
    for it in train_items:
        prompt = str(it["prompt"])
        choices = [str(c) for c in it["choices"]]
        gold_idx = int(it["gold_idx"])
        seqs, p_lens, byte_lens = [], [], []
        valid = True
        for c in choices:
            full_ids, p_len, t_ids = align_prompt_and_target_ids(tokenizer, prompt, c)
            if len(t_ids) == 0 or len(full_ids) > 384:
                valid = False
                break
            seqs.append(full_ids)
            p_lens.append(p_len)
            byte_lens.append(float(max(len(c.encode("utf-8")), 1)))
        if valid:
            tokenized_items.append((seqs, p_lens, byte_lens, gold_idx))

    max_steps = max(max(int(s) for s in checkpoints), int(dev_pilot_steps))
    grad_accum = 8
    rng_order = random.Random(seed)
    step_batches = [[rng_order.randrange(len(tokenized_items)) for _ in range(grad_accum)] for _ in range(max_steps)]

    for p in canon_host.parameters():
        p.requires_grad_(False)
    canon_host.eval()

    null_dev_tensors = {lb: null_states_by_host_layer[lb].to(device=device, dtype=torch.float32) for lb in target_host_layers}

    def _build_bank_and_ctx(method_name: str):
        torch.manual_seed(seed)
        trainable: Dict[int, RobustTopKPlasmid] = {}
        frozen_prior: Optional[Dict[int, RobustTopKPlasmid]] = None
        for lb in target_host_layers:
            pl = RobustTopKPlasmid(
                d_model=d_model, d_latent=correct_init_bank[lb].d_latent, k=correct_init_bank[lb].k, mu_A=mu_by_host_layer[lb]
            ).to(device=device, dtype=torch.float32)
            if method_name == "scratch":
                pass
            elif method_name == "correct_direct":
                pl.load_state_dict(correct_init_bank[lb].state_dict())
            elif method_name == "wrong_direct":
                pl.load_state_dict(wrong_init_bank[lb].state_dict())
            elif method_name == "norm_matched_random_direct":
                ref_sd = correct_init_bank[lb].state_dict()
                g = torch.Generator(device="cpu").manual_seed(seed + 888 + lb)
                with torch.no_grad():
                    for k_name, param in pl.named_parameters():
                        ref_t = ref_sd[k_name].float()
                        rnd = torch.randn(ref_t.shape, generator=g, dtype=torch.float32)
                        rnd = rnd / rnd.norm().clamp(min=1e-8) * ref_t.norm()
                        param.copy_(rnd.to(device))
            elif method_name == "correct_frozen_prior_plus_zero_resid":
                pass  # trainable residual starts at exact zero (W_dec=0); frozen prior holds step-0 skill!
            trainable[lb] = pl

        if method_name == "correct_frozen_prior_plus_zero_resid":
            frozen_prior = {}
            for lb in target_host_layers:
                fp = RobustTopKPlasmid(
                    d_model=d_model, d_latent=correct_init_bank[lb].d_latent, k=correct_init_bank[lb].k, mu_A=mu_by_host_layer[lb]
                ).to(device=device, dtype=torch.float32)
                fp.load_state_dict(correct_init_bank[lb].state_dict())
                fp.eval()
                for param in fp.parameters():
                    param.requires_grad_(False)
                frozen_prior[lb] = fp
            ctx = _DualFrozenPriorPlusTrainableResidualHooks(canon_host, frozen_prior, trainable)
        else:
            ctx = _SupervisedResidualPlasmidHooks(canon_host, trainable)
        return trainable, frozen_prior, ctx

    def _run_steps(
        trainable: Dict[int, RobustTopKPlasmid],
        mod_dict: nn.ModuleDict,
        opt: torch.optim.Optimizer,
        start_step: int,
        end_step: int,
        use_null_reg: bool,
    ) -> float:
        t_acc = 0.0
        for step in range(start_step, end_step + 1):
            t_s = time.time()
            opt.zero_grad(set_to_none=True)
            for item_idx in step_batches[step - 1]:
                seqs, p_lens, byte_lens, gold_idx = tokenized_items[item_idx]
                k_c = len(seqs)
                max_l = max(len(s) for s in seqs)
                input_ids = torch.full((k_c, max_l), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((k_c, max_l), dtype=torch.long, device=device)
                for row_i, s in enumerate(seqs):
                    input_ids[row_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    attn_mask[row_i, : len(s)] = 1
                logits = canon_host(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                tok_lps = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
                choice_scores = []
                gold_nll = None
                for row_i, s in enumerate(seqs):
                    sp, ep = max(0, p_lens[row_i] - 1), len(s) - 1
                    slp = tok_lps[row_i, sp:ep].sum()
                    choice_scores.append(slp / byte_lens[row_i])
                    if row_i == gold_idx:
                        gold_nll = -slp / max(ep - sp, 1)
                ce = F.cross_entropy(torch.stack(choice_scores).unsqueeze(0) * 4.0, torch.tensor([gold_idx], device=device))
                loss = (ce + 0.25 * gold_nll) / float(grad_accum)
                loss.backward()
                del logits, log_probs, tok_lps, choice_scores, ce, loss

            if use_null_reg and null_reg_weight > 0.0:
                null_loss = torch.tensor(0.0, device=device)
                for lb in target_host_layers:
                    hn = null_dev_tensors[lb]
                    idx_n = torch.randint(0, hn.size(0), (min(64, hn.size(0)),), device=device)
                    null_loss = null_loss + trainable[lb](hn[idx_n]).pow(2).mean()
                (float(null_reg_weight) * null_loss / len(target_host_layers)).backward()

            torch.nn.utils.clip_grad_norm_(mod_dict.parameters(), 1.0)
            opt.step()
            t_acc += time.time() - t_s
        return t_acc

    methods = [
        ("scratch", False),
        ("correct_direct", True),
        ("correct_frozen_prior_plus_zero_resid", True),
        ("wrong_direct", True),
        ("norm_matched_random_direct", True),
    ]

    lr_selection_log: Dict[str, Any] = {}
    all_curves: Dict[str, Any] = {}
    saved_arc_items: Dict[str, Dict[int, List[int]]] = {}

    for method_name, use_null_reg in methods:
        # 1. Independent per-init LR selection strictly on `sci_dev` + `wt_dev_chunks`!
        cand_records = []
        for cand_lr in lr_grid:
            trainable, frozen_prior, ctx = _build_bank_and_ctx(method_name)
            mod_dict = nn.ModuleDict({str(lb): pl for lb, pl in trainable.items()})
            opt = torch.optim.AdamW(mod_dict.parameters(), lr=cand_lr, weight_decay=0.01)
            with ctx:
                mod_dict.train()
                _run_steps(trainable, mod_dict, opt, 1, dev_pilot_steps, use_null_reg=use_null_reg)
                mod_dict.eval()
                dev_r = evaluate_mcq_benchmark(canon_host, tokenizer, dev_items, batch_size=eval_batch_size)
                dev_ppl = evaluate_wikitext2_ppl(canon_host, tokenizer, precomputed_chunks=wt_dev_chunks, batch_size=8)
            dev_ppl_rel = (dev_ppl - base_dev_ppl) / max(base_dev_ppl, 1e-8) * 100.0
            cand_records.append(
                {
                    "lr": cand_lr,
                    "dev_acc_norm": dev_r["acc_norm"],
                    "dev_ppl_rel_pct": round(dev_ppl_rel, 3),
                    "within_ppl_guardrail": bool(dev_ppl_rel <= 15.0),
                }
            )
            del trainable, frozen_prior, mod_dict, opt
            _free_cuda()

        safe_cands = [c for c in cand_records if c["within_ppl_guardrail"]]
        best_c = max(safe_cands, key=lambda c: c["dev_acc_norm"]) if safe_cands else min(cand_records, key=lambda c: c["dev_ppl_rel_pct"])
        chosen_lr = float(best_c["lr"])
        lr_selection_log[method_name] = {"selected_lr": chosen_lr, "candidates": cand_records}
        print(f"\n  [Fair LR Select] {method_name} -> selected lr={chosen_lr} (dev_acc={best_c['dev_acc_norm']*100:.2f}%, dev_ppl={best_c['dev_ppl_rel_pct']:+.2f}%)", flush=True)

        # 2. Full evaluation curve at {0, 1, 5, 10, 50} using `chosen_lr`
        trainable, frozen_prior, ctx = _build_bank_and_ctx(method_name)
        mod_dict = nn.ModuleDict({str(lb): pl for lb, pl in trainable.items()})
        opt = torch.optim.AdamW(mod_dict.parameters(), lr=chosen_lr, weight_decay=0.01)
        curve: Dict[str, Any] = {}
        saved_arc_items[method_name] = {}

        def _eval_ckpt(step_idx: int, train_elapsed: float) -> None:
            mod_dict.eval()
            arc_r = evaluate_mcq_benchmark(canon_host, tokenizer, arc_test, batch_size=eval_batch_size, return_item_correct=True)
            obqa_r = evaluate_mcq_benchmark(canon_host, tokenizer, obqa_test, batch_size=eval_batch_size, return_item_correct=True)
            ppl_r = evaluate_wikitext2_ppl(canon_host, tokenizer, precomputed_chunks=wt_test_chunks, batch_size=8)
            arc_vs = paired_bootstrap_ci_and_mcnemar(arc_r["item_correct_norm"], base_arc_y, n_boot=n_bootstrap, seed=seed)
            obqa_vs = paired_bootstrap_ci_and_mcnemar(obqa_r["item_correct_norm"], base_obqa_y, n_boot=n_bootstrap, seed=seed)
            ppl_rel = (ppl_r - base_test_ppl) / max(base_test_ppl, 1e-8) * 100.0
            saved_arc_items[method_name][step_idx] = arc_r["item_correct_norm"]
            curve[f"step_{step_idx}"] = {
                "step": step_idx,
                "lr": chosen_lr,
                "examples_seen": step_idx * grad_accum,
                "train_elapsed_sec": round(train_elapsed, 2),
                "arc_acc_norm": arc_r["acc_norm"],
                "arc_gain_pp": arc_vs["diff_pp"],
                "arc_ci95_pp": [arc_vs["ci95_low_pp"], arc_vs["ci95_high_pp"]],
                "obqa_acc_norm": obqa_r["acc_norm"],
                "obqa_gain_pp": obqa_vs["diff_pp"],
                "test_ppl_rel_delta_pct": round(ppl_rel, 3),
            }
            print(
                f"    [{method_name} lr={chosen_lr} step={step_idx:2d}] ARC={arc_r['acc_norm']*100:.2f}% ({arc_vs['diff_pp']:+.2f}pp) "
                f"| OBQA={obqa_r['acc_norm']*100:.2f}% ({obqa_vs['diff_pp']:+.2f}pp) | PPL={ppl_rel:+.2f}%",
                flush=True,
            )
            mod_dict.train()

        with ctx:
            if 0 in checkpoints:
                _eval_ckpt(0, 0.0)
            prev_step = 0
            train_t = 0.0
            for ckpt in sorted(c for c in checkpoints if c > 0):
                mod_dict.train()
                train_t += _run_steps(trainable, mod_dict, opt, prev_step + 1, ckpt, use_null_reg=use_null_reg)
                _eval_ckpt(ckpt, train_t)
                prev_step = ckpt

        all_curves[method_name] = curve
        del trainable, frozen_prior, mod_dict, opt
        _free_cuda()

    # Preregistered paired contrasts
    contrasts: Dict[str, Any] = {}
    for wm in ("correct_direct", "correct_frozen_prior_plus_zero_resid"):
        if 5 in saved_arc_items[wm] and 50 in saved_arc_items["scratch"]:
            contrasts[f"{wm}_step5_vs_scratch_step50"] = paired_bootstrap_ci_and_mcnemar(
                saved_arc_items[wm][5], saved_arc_items["scratch"][50], n_boot=n_bootstrap, seed=seed
            )
        if 5 in saved_arc_items[wm] and 5 in saved_arc_items["scratch"]:
            contrasts[f"{wm}_step5_vs_scratch_step5"] = paired_bootstrap_ci_and_mcnemar(
                saved_arc_items[wm][5], saved_arc_items["scratch"][5], n_boot=n_bootstrap, seed=seed
            )
        if 5 in saved_arc_items[wm] and 5 in saved_arc_items["wrong_direct"]:
            contrasts[f"{wm}_step5_vs_wrong_step5"] = paired_bootstrap_ci_and_mcnemar(
                saved_arc_items[wm][5], saved_arc_items["wrong_direct"][5], n_boot=n_bootstrap, seed=seed
            )
        if 5 in saved_arc_items[wm] and 5 in saved_arc_items["norm_matched_random_direct"]:
            contrasts[f"{wm}_step5_vs_random_step5"] = paired_bootstrap_ci_and_mcnemar(
                saved_arc_items[wm][5], saved_arc_items["norm_matched_random_direct"][5], n_boot=n_bootstrap, seed=seed
            )

    return {
        "lr_selection_on_dev": lr_selection_log,
        "curves": all_curves,
        "preregistered_contrasts": contrasts,
    }


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoTokenizer
    from src.anchors import harvest_residual_states
    from src.canonicalize import (
        fold_multi_zone_canonicalization,
        fold_rmsnorm_gains,
        get_hidden_size,
        load_causal_lm,
    )
    from src.config import generate_run_id, save_json_artifact, set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
    from src.gate4_plasmid import ZeroShotPlasmidGraft, harvest_mlp_output_median_rms
    from src.phase1_channel_attribution import (
        RidgeDeltaStudent,
        build_two_rule_conflict_benchmark,
        compute_factorial_channel_attribution,
        make_rule_view,
    )
    from src.real_benchmarks import (
        build_disjoint_train_dev_splits,
        evaluate_mcq_benchmark,
        format_fewshot_prefix,
        harvest_mcq_plasmid_dataset,
        load_offline_benchmark_suite,
        paired_bootstrap_ci_and_mcnemar,
        train_mcq_contrastive_lora,
        train_real_skill_plasmid_bank,
    )
    from src.research_manifest import build_experiment_manifest
    from scripts.run_phase1_channel_attribution_7b import (
        _eval_two_rule_mcq_and_freegen,
        _harvest_two_rule_dataset,
    )
    from scripts.run_phase5_6_transfer_adaptation_7b import _reparameterize_donor_plasmid_for_host_space

    t_total = time.time()
    run_id = generate_run_id()
    set_global_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    target_layers_a = list(SPARSE_6_A)

    print(f"================ PHASE 6 REMEDIATION & STRESS-TEST ({run_id}) ================", flush=True)
    anchors_payload = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
    train_anchors = list(anchors_payload["train_anchors"])[: args.n_train_anchors]
    val_anchors = list(anchors_payload["val_anchors"])[: args.n_val_anchors]
    null_anchors = train_anchors[:2000]

    bench = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_test = bench["arc_challenge_test"]
    obqa_test = bench["openbookqa_test"]
    heldout_qs = [str(x["question"]) for x in arc_test] + [str(x["question"]) for x in obqa_test]
    sci_train, sci_dev = build_disjoint_train_dev_splits(
        bench["arc_challenge_train"], bench["sciq_train"], held_out_questions=heldout_qs, seed=args.seed
    )
    dev_lr_subset = sci_dev[: args.dev_eval_items]
    # Strictly disjoint calibration probes for Real-7B reachability (ZERO arc_test leakage!)
    dev_probe_set_1 = sci_dev[:24]
    dev_probe_set_2 = sci_dev[24:48]
    fixed_5shot_prefix = format_fewshot_prefix(sci_train[:5], k=5)

    # -------------------------------------------------------------------------
    # STEP 1: Donor Llama-3.1-8B (Science Bank + Multi-Token Two-Rule Donors A & B!)
    # -------------------------------------------------------------------------
    print("\n--- STEP 1: Donor Llama-3.1-8B (Universal Science Bank + Multi-Token Two-Rule A/B) ---", flush=True)
    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token

    m_a = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(m_a)
    d_model = get_hidden_size(m_a)
    a_tr = harvest_residual_states(m_a, tok_a, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_a = harvest_mlp_output_median_rms(m_a, tok_a, val_anchors[:256], target_layers_a, batch_size=args.harvest_batch_size)
    anchor_mu_a = {l: a_tr[l].float().mean(dim=0) for l in target_layers_a}

    # PCA probe bases for 4 sites (disjoint from any task labels!)
    V_probe_by_la = {}
    for la in PROBE_LAYERS_A:
        ac = a_tr[la].float() - a_tr[la].float().mean(dim=0, keepdim=True)
        _, _, Vp = torch.pca_lowrank(ac, q=16, center=False, niter=4)
        V_probe_by_la[la] = Vp.cpu()

    # 1a. Science Donor + Frozen Universal Bank
    t_acq = time.time()
    peft_sci, _ = train_mcq_contrastive_lora(
        m_a, tok_a, sci_train, target_layers=target_layers_a, r=16, lora_alpha=32,
        lr=2e-4, max_steps=args.donor_steps, grad_accum_items=8, seed=args.seed,
    )
    ds_sci = harvest_mcq_plasmid_dataset(
        peft_sci, tok_a, sci_train, null_anchors, target_layers_a, anchor_mu_a,
        max_task_items=1800, batch_size=32, seed=args.seed, on_policy=True,
    )
    del peft_sci, m_a
    _free_cuda()

    frozen_sci_bank, _ = train_real_skill_plasmid_bank(
        ds_sci, d_model=d_model, wiener_filters=None, noise_mode="universal", oof_residuals=None,
        d_latent=args.d_latent, k=args.topk, steps=args.plasmid_steps, lr=3e-3, batch_size=256,
        null_weight=0.5, device=device, seed=args.seed,
    )
    donor_acq_sec = round(time.time() - t_acq, 2)
    del ds_sci
    _free_cuda()

    # 1b. Multi-Token Two-Rule Conflict Benchmark (`" Alpha Code"` etc., 11 bytes, 2 tokens!)
    two_rule_mt = build_two_rule_conflict_benchmark(seed=args.seed, multi_token=True)
    mt_harvest: Dict[str, Any] = {}
    mt_donor_evals: Dict[str, Any] = {}

    for rule_name in ("A", "B"):
        m_r = load_causal_lm(args.model_a, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
        fold_rmsnorm_gains(m_r)
        peft_r, _ = train_mcq_contrastive_lora(
            m_r, tok_a, make_rule_view(two_rule_mt["train"], rule_name), target_layers=target_layers_a,
            r=16, lora_alpha=32, lr=2e-4, max_steps=args.two_rule_donor_steps, grad_accum_items=8, seed=args.seed,
        )
        mt_donor_evals[f"donor_{rule_name}"] = _eval_two_rule_mcq_and_freegen(
            peft_r, tok_a, two_rule_mt["test"], batch_size=args.eval_batch_size, run_free_gen=False
        )
        print(
            f"[Multi-Token Donor {rule_name}] RuleA={mt_donor_evals[f'donor_{rule_name}']['conflict_rule_A_acc']:.3f} "
            f"| RuleB={mt_donor_evals[f'donor_{rule_name}']['conflict_rule_B_acc']:.3f} "
            f"| margin={mt_donor_evals[f'donor_{rule_name}']['conflict_mean_margin_A_minus_B']:+.3f}",
            flush=True,
        )
        for h_mode in ("blind", "A", "B"):
            mt_harvest[f"{rule_name}__{h_mode}"] = _harvest_two_rule_dataset(
                peft_r, tok_a, two_rule_mt["train"], null_anchors, target_layers_a, anchor_mu_a,
                harvest_mode=h_mode, on_policy=False, max_items=360, batch_size=args.harvest_batch_size, seed=args.seed,
            )
        del peft_r, m_r
        _free_cuda()

    # Train universal wrong-task bank from multi-token Donor A for Phase 6 wrong_direct control
    frozen_wrong_bank, _ = train_real_skill_plasmid_bank(
        mt_harvest["A__blind"], d_model=d_model, wiener_filters=None, noise_mode="universal", oof_residuals=None,
        d_latent=args.d_latent, k=args.topk, steps=args.plasmid_steps, lr=3e-3, batch_size=256,
        null_weight=0.5, device=device, seed=args.seed,
    )

    # Fit closed-form Ridge banks for all 6 multi-token 2x2+Blind cells (fast, zero-SGD!)
    mt_ridge_banks: Dict[Tuple[str, str], Dict[int, RidgeDeltaStudent]] = {}
    for d_name in ("A", "B"):
        for h_name in ("blind", "A", "B"):
            ds_cell = mt_harvest[f"{d_name}__{h_name}"]
            rb: Dict[int, RidgeDeltaStudent] = {}
            for l in target_layers_a:
                rm = RidgeDeltaStudent(d_model=d_model, mu_A=ds_cell[l]["mu_A"])
                rm.fit_closed_form(
                    ds_cell[l]["h_task"].to(device), ds_cell[l]["d_task"].to(device),
                    W_task=ds_cell[l]["w_task"].to(device), H_null=ds_cell[l]["h_null"].to(device),
                    null_weight=0.5, ridge_lambda=10.0,
                )
                rb[l] = rm.cpu()
            mt_ridge_banks[(d_name, h_name)] = rb
    # Also verify non-degenerate multi-token harvest divergence (n_tokens harvested per cell)
    mt_harvest_counts = {k: int(v[target_layers_a[0]]["h_task"].size(0)) for k, v in mt_harvest.items()}
    del mt_harvest
    _free_cuda()

    # -------------------------------------------------------------------------
    # STEP 2: Mistral-7B-v0.3 (Cached ICL, Multi-Token 2x2, Non-Leaky Probe, Fair Warm-Start)
    # -------------------------------------------------------------------------
    print("\n--- STEP 2: Mistral-7B-v0.3 ---", flush=True)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=args.local_files_only)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    wt_all_b = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_test_chunks + 8, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file)
    wt_dev_b = wt_all_b[:8]
    wt_test_b = wt_all_b[8 : 8 + args.wikitext_test_chunks]

    host_mis = load_causal_lm(args.model_b, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
    fold_rmsnorm_gains(host_mis)
    b_tr = harvest_residual_states(host_mis, tok_b, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
    med_rms_mis = harvest_mlp_output_median_rms(host_mis, tok_b, val_anchors[:256], target_layers_a, batch_size=args.harvest_batch_size)

    zone_defs_mis = [(12, 16, list(range(12, 16))), (16, 24, list(range(16, 24))), (24, 32, list(range(24, 32)))]
    z_rots_mis = []
    for _sb, _eb, zls in zone_defs_mis:
        cov = torch.zeros((d_model, d_model), dtype=torch.float32)
        for l in zls:
            cov += (b_tr[l].float() - b_tr[l].float().mean(0, keepdim=True)).T @ (a_tr[l].float() - a_tr[l].float().mean(0, keepdim=True))
        U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
        z_rots_mis.append((U @ Vt).contiguous())
    fold_multi_zone_canonicalization(host_mis, [(sb, Rz.T.contiguous()) for (sb, _, _), Rz in zip(zone_defs_mis, z_rots_mis)], apply_rmsnorm_fold=False)

    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)
    pm_in_mis, pm_out_mis, mu_b_mis, s_in_mis, rho_mis, null_b_mis = {}, {}, {}, {}, {}, {}
    for l in target_layers_a:
        pm_d = fit_affine_procrustes(a_tr[l], b_tr[l], fast_fp32=True, scale_mode="median_rms")
        zi = 0 if l < 16 else (1 if l < 24 else 2)
        mu_bc = (pm_d.mu_B.float().cpu() @ z_rots_mis[zi]).contiguous()
        s_in_mis[l] = float(pm_d.s)
        rho_mis[l] = float(med_rms_mis[l] / max(med_rms_a[l], 1e-8))
        mu_b_mis[l] = mu_bc
        pm_in_mis[l] = ProcrustesMap(R=eye_d, s=s_in_mis[l], mu_A=pm_d.mu_A.float().cpu(), mu_B=mu_bc)
        pm_out_mis[l] = ProcrustesMap(R=eye_d, s=rho_mis[l], mu_A=zero_d, mu_B=zero_d)
        null_b_mis[l] = (b_tr[l][:512].float().cpu() @ z_rots_mis[zi]).contiguous()
    del b_tr
    _free_cuda()

    # 2a. Baselines + Uncached vs Cached KV-Prefix 5-Shot ICL + Frozen Universal Package
    t0 = time.time()
    mis_base_arc = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_zs_ms = round(1000.0 * (time.time() - t0) / len(arc_test), 2)
    mis_base_obqa = evaluate_mcq_benchmark(host_mis, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_base_dev_ppl = evaluate_wikitext2_ppl(host_mis, tok_b, precomputed_chunks=wt_dev_b, batch_size=8)
    mis_base_test_ppl = evaluate_wikitext2_ppl(host_mis, tok_b, precomputed_chunks=wt_test_b, batch_size=8)

    t0 = time.time()
    mis_uncached_5s = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, fewshot_prefix=fixed_5shot_prefix, batch_size=32, max_length=1024, return_item_correct=True)
    mis_uncached_ms = round(1000.0 * (time.time() - t0) / len(arc_test), 2)
    mis_cached_5s = evaluate_cached_prefix_5shot_icl(host_mis, tok_b, arc_test, fixed_5shot_prefix, batch_size=32)
    shadow_agree = sum(1 for a, b in zip(mis_uncached_5s["item_correct_norm"], mis_cached_5s["item_correct_norm"]) if a == b) / len(arc_test)

    t0 = time.time()
    with ZeroShotPlasmidGraft(host_mis, frozen_sci_bank, MISTRAL_SPARSE6_MAP, pm_in_mis, alpha=1.5, procrustes_maps_out=pm_out_mis):
        mis_frz_arc = evaluate_mcq_benchmark(host_mis, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    mis_frz_ms = round(1000.0 * (time.time() - t0) / len(arc_test), 2)
    mis_cached_vs = paired_bootstrap_ci_and_mcnemar(mis_cached_5s["item_correct_norm"], mis_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    mis_frz_vs = paired_bootstrap_ci_and_mcnemar(mis_frz_arc["item_correct_norm"], mis_base_arc["item_correct_norm"], n_boot=args.n_bootstrap, seed=args.seed)
    delta_cached_ms = mis_cached_5s["ms_per_item_cached"] - mis_frz_ms
    crossover_cached = int(math.ceil((donor_acq_sec * 1000.0) / delta_cached_ms)) if delta_cached_ms > 1e-3 else None
    print(
        f"[Mistral Cached ICL] uncached={mis_uncached_5s['acc_norm']*100:.2f}% ({mis_uncached_ms} ms/q) "
        f"| cached={mis_cached_5s['acc_norm']*100:.2f}% ({mis_cached_5s['ms_per_item_cached']} ms/q, prefill={mis_cached_5s['prefix_prefill_sec']}s, shadow_agree={shadow_agree:.4f}) "
        f"| frozen_pkg={mis_frz_arc['acc_norm']*100:.2f}% ({mis_frz_ms} ms/q) | Q*_cached={crossover_cached}",
        flush=True,
    )

    # 2b. Multi-Token 2x2 Donor x Harvest Factorial (Off-Policy Ridge) on Mistral
    mt_cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for d_name in ("A", "B"):
        for h_name in ("blind", "A", "B"):
            with ZeroShotPlasmidGraft(host_mis, mt_ridge_banks[(d_name, h_name)], MISTRAL_SPARSE6_MAP, pm_in_mis, alpha=1.5, procrustes_maps_out=pm_out_mis):
                mt_cells[(d_name, h_name)] = _eval_two_rule_mcq_and_freegen(
                    host_mis, tok_b, two_rule_mt["test"], batch_size=args.eval_batch_size, run_free_gen=False
                )
    mt_attr = compute_factorial_channel_attribution(mt_cells, n_boot=args.n_bootstrap, seed=args.seed)
    print(
        f"[Multi-Token 2x2 Ridge 7B] verdict={mt_attr.get('attribution_verdict')} "
        f"| donor_main={mt_attr['factorial_2x2']['donor_main_effect']['mean_diff']:+.4f} "
        f"| harvest_main={mt_attr['factorial_2x2']['harvest_main_effect']['mean_diff']:+.4f} "
        f"| interaction={mt_attr['factorial_2x2']['interaction_effect']['mean_diff']:+.4f}",
        flush=True,
    )

    # 2c. Non-Leaky Basis-Invariant Multi-Site Real-7B Reachability Probe on Mistral (4 sites x 2 dev probe sets!)
    mis_probes: Dict[str, Any] = {}
    for la in PROBE_LAYERS_A:
        mis_probes[f"L{la:02d}_dev1"] = probe_real_7b_reachability_basis_invariant(
            host_mis, tok_b, dev_probe_set_1, host_layer=la, basis_V=V_probe_by_la[la],
            layer_median_rms=med_rms_mis[la], rel_eta=0.05, batch_size=32,
        )
        mis_probes[f"L{la:02d}_dev2"] = probe_real_7b_reachability_basis_invariant(
            host_mis, tok_b, dev_probe_set_2, host_layer=la, basis_V=V_probe_by_la[la],
            layer_median_rms=med_rms_mis[la], rel_eta=0.05, batch_size=32,
        )
    print(f"[Mistral Non-Leaky Probes] L24_dev1 reg_loss={mis_probes['L24_dev1']['reg_loss_frac']} (unreg={mis_probes['L24_dev1']['unreg_loss_frac']}, stab={mis_probes['L24_dev1']['scale_stability_cos_half_vs_full']})", flush=True)

    # 2d. Fair Warm-Start Remediation on Mistral (Independent Per-Init LR Selection + Frozen Prior + Zero Resid!)
    mis_correct_init = {l: _reparameterize_donor_plasmid_for_host_space(frozen_sci_bank[l], mu_b_mis[l], s_in_mis[l], rho_mis[l], alpha_scale=1.5) for l in target_layers_a}
    mis_wrong_init = {l: _reparameterize_donor_plasmid_for_host_space(frozen_wrong_bank[l], mu_b_mis[l], s_in_mis[l], rho_mis[l], alpha_scale=1.5) for l in target_layers_a}
    mis_fair_adapt = run_fair_warmstart_remediation(
        canon_host=host_mis, tokenizer=tok_b, train_items=sci_train, dev_items=dev_lr_subset,
        arc_test=arc_test, obqa_test=obqa_test, wt_dev_chunks=wt_dev_b, wt_test_chunks=wt_test_b,
        base_arc_y=mis_base_arc["item_correct_norm"], base_obqa_y=mis_base_obqa["item_correct_norm"],
        base_dev_ppl=mis_base_dev_ppl, base_test_ppl=mis_base_test_ppl,
        target_host_layers=target_layers_a, d_model=d_model,
        correct_init_bank=mis_correct_init, wrong_init_bank=mis_wrong_init,
        mu_by_host_layer=mu_b_mis, null_states_by_host_layer=null_b_mis,
        lr_grid=LR_GRID, dev_pilot_steps=args.dev_pilot_steps,
        checkpoints=[c for c in REMED_CHECKPOINTS if c <= args.adapt_max_steps],
        null_reg_weight=args.null_reg_weight, eval_batch_size=args.eval_batch_size,
        n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    del host_mis
    _free_cuda()

    # -------------------------------------------------------------------------
    # STEP 3: Falcon-Mamba-7B (Non-Leaky Multi-Site Probe + Fair Warm-Start Remediation!)
    # -------------------------------------------------------------------------
    mamba_report: Dict[str, Any] = {}
    if args.model_mamba and Path(args.model_mamba).exists():
        print("\n--- STEP 3: Falcon-Mamba-7B ---", flush=True)
        tok_m = AutoTokenizer.from_pretrained(args.model_mamba, local_files_only=args.local_files_only)
        if tok_m.pad_token is None:
            tok_m.pad_token = tok_m.eos_token
        wt_all_m = load_wikitext2_chunks(tok_m, max_chunks=args.wikitext_test_chunks + 8, seq_len=args.wikitext_seq_len, local_text_path=args.wikitext_file)
        wt_dev_m = wt_all_m[:8]
        wt_test_m = wt_all_m[8 : 8 + args.wikitext_test_chunks]

        host_mam = load_causal_lm(args.model_mamba, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device)
        fold_rmsnorm_gains(host_mam)
        m_tr = harvest_residual_states(host_mam, tok_m, train_anchors, batch_size=args.harvest_batch_size, hook_point="post_attn_norm")
        m_target_layers_b = [MAMBA_SPARSE6_MAP[l] for l in target_layers_a]
        med_rms_mam = harvest_mlp_output_median_rms(host_mam, tok_m, val_anchors[:256], m_target_layers_b, batch_size=args.harvest_batch_size)

        zone_defs_m = [(34, 40, [12]), (40, 50, [16, 20]), (50, 64, [24, 28, 31])]
        z_rots_m = []
        for _sb, _eb, z_las in zone_defs_m:
            cov = torch.zeros((d_model, d_model), dtype=torch.float32)
            for la in z_las:
                lb = MAMBA_SPARSE6_MAP[la]
                cov += (m_tr[lb].float() - m_tr[lb].float().mean(0, keepdim=True)).T @ (a_tr[la].float() - a_tr[la].float().mean(0, keepdim=True))
            U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
            z_rots_m.append((U @ Vt).contiguous())
        fold_multi_zone_canonicalization(host_mam, [(sb, Rz.T.contiguous()) for (sb, _, _), Rz in zip(zone_defs_m, z_rots_m)], apply_rmsnorm_fold=False)

        mu_b_m, s_in_m, rho_m, null_b_m = {}, {}, {}, {}
        for la in target_layers_a:
            lb = MAMBA_SPARSE6_MAP[la]
            pm_d = fit_affine_procrustes(a_tr[la], m_tr[lb], fast_fp32=True, scale_mode="median_rms")
            zi = 0 if lb < 40 else (1 if lb < 50 else 2)
            mu_b_m[lb] = (pm_d.mu_B.float().cpu() @ z_rots_m[zi]).contiguous()
            s_in_m[la] = float(pm_d.s)
            rho_m[la] = float(med_rms_mam[lb] / max(med_rms_a[la], 1e-8))
            null_b_m[lb] = (m_tr[lb][:512].float().cpu() @ z_rots_m[zi]).contiguous()
        del m_tr
        _free_cuda()

        mam_base_arc = evaluate_mcq_benchmark(host_mam, tok_m, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mam_base_obqa = evaluate_mcq_benchmark(host_mam, tok_m, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        mam_base_dev_ppl = evaluate_wikitext2_ppl(host_mam, tok_m, precomputed_chunks=wt_dev_m, batch_size=8)
        mam_base_test_ppl = evaluate_wikitext2_ppl(host_mam, tok_m, precomputed_chunks=wt_test_m, batch_size=8)

        # Non-Leaky Basis-Invariant Multi-Site Probe on Falcon-Mamba
        mam_probes: Dict[str, Any] = {}
        for la in PROBE_LAYERS_A:
            lb = MAMBA_SPARSE6_MAP[la]
            mam_probes[f"M{lb:02d}_dev1"] = probe_real_7b_reachability_basis_invariant(
                host_mam, tok_m, dev_probe_set_1, host_layer=lb, basis_V=V_probe_by_la[la],
                layer_median_rms=med_rms_mam[lb], rel_eta=0.05, batch_size=32,
            )
            mam_probes[f"M{lb:02d}_dev2"] = probe_real_7b_reachability_basis_invariant(
                host_mam, tok_m, dev_probe_set_2, host_layer=lb, basis_V=V_probe_by_la[la],
                layer_median_rms=med_rms_mam[lb], rel_eta=0.05, batch_size=32,
            )
        print(f"[Mamba Non-Leaky Probes] M50_dev1 reg_loss={mam_probes['M50_dev1']['reg_loss_frac']} (unreg={mam_probes['M50_dev1']['unreg_loss_frac']}, stab={mam_probes['M50_dev1']['scale_stability_cos_half_vs_full']})", flush=True)

        # Fair Warm-Start Remediation on Falcon-Mamba
        mam_correct_init = {MAMBA_SPARSE6_MAP[la]: _reparameterize_donor_plasmid_for_host_space(frozen_sci_bank[la], mu_b_m[MAMBA_SPARSE6_MAP[la]], s_in_m[la], rho_m[la], alpha_scale=2.0) for la in target_layers_a}
        mam_wrong_init = {MAMBA_SPARSE6_MAP[la]: _reparameterize_donor_plasmid_for_host_space(frozen_wrong_bank[la], mu_b_m[MAMBA_SPARSE6_MAP[la]], s_in_m[la], rho_m[la], alpha_scale=2.0) for la in target_layers_a}
        mam_fair_adapt = run_fair_warmstart_remediation(
            canon_host=host_mam, tokenizer=tok_m, train_items=sci_train, dev_items=dev_lr_subset,
            arc_test=arc_test, obqa_test=obqa_test, wt_dev_chunks=wt_dev_m, wt_test_chunks=wt_test_m,
            base_arc_y=mam_base_arc["item_correct_norm"], base_obqa_y=mam_base_obqa["item_correct_norm"],
            base_dev_ppl=mam_base_dev_ppl, base_test_ppl=mam_base_test_ppl,
            target_host_layers=m_target_layers_b, d_model=d_model,
            correct_init_bank=mam_correct_init, wrong_init_bank=mam_wrong_init,
            mu_by_host_layer=mu_b_m, null_states_by_host_layer=null_b_m,
            lr_grid=LR_GRID, dev_pilot_steps=args.dev_pilot_steps,
            checkpoints=[c for c in REMED_CHECKPOINTS if c <= args.adapt_max_steps],
            null_reg_weight=args.null_reg_weight, eval_batch_size=args.eval_batch_size,
            n_bootstrap=args.n_bootstrap, seed=args.seed,
        )
        mamba_report = {
            "zero_strength_base": {"arc": mam_base_arc["acc_norm"], "obqa": mam_base_obqa["acc_norm"], "test_ppl": round(mam_base_test_ppl, 4)},
            "nonleaky_rms_reachability_probes": mam_probes,
            "fair_warmstart_remediation": mam_fair_adapt,
        }
        del host_mam
        _free_cuda()

    wall_sec = time.time() - t_total
    manifest = build_experiment_manifest(
        experiment_name="phase6_remediation_7b",
        phase="Phase 1/5/6 Remediation",
        run_id=run_id,
        config=vars(args),
        seeds=[args.seed],
        models={"donor": args.model_a, "host_mistral": args.model_b, "host_mamba": args.model_mamba or None},
        wall_time_sec=wall_sec,
        peak_memory_mb=(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else None,
    )
    report = {
        "manifest": manifest,
        "donor_acquisition_sec": donor_acq_sec,
        "multitoken_two_rule_2x2_7b": {
            "continuations": two_rule_mt["continuations"],
            "harvest_token_counts": mt_harvest_counts,
            "donor_competence": {k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in mt_donor_evals.items()},
            "cells": {f"d={d}_h={h}": {kk: vv for kk, vv in v.items() if kk != "per_item"} for (d, h), v in mt_cells.items()},
            "attribution": mt_attr,
        },
        "mistral_7b": {
            "zero_strength_base": {"arc": mis_base_arc["acc_norm"], "obqa": mis_base_obqa["acc_norm"], "test_ppl": round(mis_base_test_ppl, 4), "ms_per_item": mis_zs_ms},
            "cached_vs_uncached_icl": {
                "uncached_5shot_acc": mis_uncached_5s["acc_norm"],
                "uncached_5shot_ms_per_q": mis_uncached_ms,
                "cached_5shot_acc": mis_cached_5s["acc_norm"],
                "cached_5shot_ms_per_q": mis_cached_5s["ms_per_item_cached"],
                "cached_5shot_prefill_sec": mis_cached_5s["prefix_prefill_sec"],
                "cached_5shot_prefix_tokens": mis_cached_5s["prefix_tokens"],
                "cached_vs_uncached_shadow_agreement": round(shadow_agree, 4),
                "cached_5shot_vs_zero": mis_cached_vs,
                "frozen_pkg_vs_zero": mis_frz_vs,
                "frozen_pkg_ms_per_q": mis_frz_ms,
                "crossover_queries_vs_cached_5shot": crossover_cached,
            },
            "nonleaky_rms_reachability_probes": mis_probes,
            "fair_warmstart_remediation": mis_fair_adapt,
        },
        "falcon_mamba_7b": mamba_report,
    }
    out_path = save_json_artifact(report, Path(args.out_dir) / f"phase6_remediation_7b_{run_id}.json")
    print(f"\n=== COMPLETED PHASE 6 REMEDIATION (7B) in {wall_sec:.1f}s | Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
