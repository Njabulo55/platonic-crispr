#!/usr/bin/env python3
"""
Option 1: Cross-Architecture Transformer -> Pure SSM Transplant
================================================================
Donor A: `Meta-Llama-3.1-8B` (32L Transformer, d=4096, RoPE+GQA+SwiGLU, Tiktoken)
Host  B: `tiiuae/falcon-mamba-7b` (64L Pure SSM, d=4096, zero attention, zero MLPs)

Strictly offline (`--local_files_only`), zero test peeking (`Dev ΔPPL <= 3.0%` guardrail):
  Phase 1: Exact unit-gain RMSNorm folding on Donor A & Host B (capturing Host B pre-fold FP32
           logits & PPL first), full 32x64 Cross-Architecture Linear CKA + Procrustes Atlas on
           5,000 train / 500 val SQuAD content-prefix anchors (length-sorted dynamic padding,
           `use_cache=False`), empirical monotonic DP selection of the 6 Mamba target layers
           matching Llama `[12, 16, 20, 24, 28, 31]`, and immediate exact 3-Zone FP32
           canonicalization invariance verification (`top1_agree == 1.0`, `|ΔPPL| < 0.01`,
           `lm_head` untied).
  Phase 2: Train seed=42 Donor `sparse_6_midlate` LoRA on RMSNorm-folded Llama-3.1-8B
           (`r=16, alpha=32, lr=2e-4, 300 steps`), harvest on-policy trajectories, and train
           both `diag` and `3-Zone Pure-ID` Wiener+TopK plasmids (`oof_residual` & `universal`).
  Phase 3A: Base Host B + 5-shot ICL + `B4` 5-step Host-B SSM LoRA (`in_proj/out_proj` on both
            the 6 CKA-matched Mamba layers and full 64-layer SSM, logging exact param counts),
            then RMSNorm-folded Host B apples-to-apples per-layer `diag` Dev sweep
            (`alphas ∈ [0.75..2.00]`) + single Held-Out Test eval for `B3(diag)` & `Plasmid(diag)`.
  Phase 3B: Exact Multi-Zone Pure-ID Canonicalization (`CanonHostB_Mamba_3Zone`, FP64-folded
            in FP32 then cast to BF16): check `CanonHostB(alpha=0.0)` Dev parity, then run
            zero-runtime-rotation Pure-ID (`R_in=I, R_out=I`) Dev sweep + single Held-Out Test
            eval for `B3(3-Zone)` & `Plasmid(3-Zone)`.
  Phase 4: 10,000-resample paired bootstrap 95% CIs + exact McNemar p-values for every pair.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    from transformers import AutoTokenizer

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


SPARSE_6_MIDLATE_LAYERS = [12, 16, 20, 24, 28, 31]


# =============================================================================
# Pure-Python / Unit-Testable Cross-Architecture Matching & Zone Utilities
# =============================================================================

def select_monotonic_layer_map(
    target_layers_a: Sequence[int],
    score_matrix: Sequence[Sequence[float]],
    min_gap: int = 2,
) -> Dict[int, int]:
    """
    Exact dynamic-programming monotonic matcher mapping each `la` in `target_layers_a`
    to a Host B layer `lb` maximizing `sum_i score_matrix[la_i][lb_i]` subject to
    strict monotonicity `lb_{i} >= lb_{i-1} + min_gap`.
    """
    t_a = [int(x) for x in target_layers_a]
    assert len(t_a) >= 1, "target_layers_a must be non-empty"
    n_b = len(score_matrix[0])
    assert n_b >= (len(t_a) - 1) * min_gap + 1, (
        f"Host B depth {n_b} too shallow for {len(t_a)} layers with gap {min_gap}"
    )

    neg_inf = -1e18
    k = len(t_a)
    dp: List[List[float]] = [[neg_inf] * n_b for _ in range(k)]
    parent: List[List[int]] = [[-1] * n_b for _ in range(k)]

    for lb in range(n_b):
        dp[0][lb] = float(score_matrix[t_a[0]][lb])

    for i in range(1, k):
        la = t_a[i]
        best_prev_val = neg_inf
        best_prev_idx = -1
        for lb in range(i * min_gap, n_b):
            cand_prev = lb - min_gap
            if dp[i - 1][cand_prev] > best_prev_val:
                best_prev_val = dp[i - 1][cand_prev]
                best_prev_idx = cand_prev
            if best_prev_idx >= 0:
                dp[i][lb] = best_prev_val + float(score_matrix[la][lb])
                parent[i][lb] = best_prev_idx

    best_last = max(range(n_b), key=lambda lb: dp[k - 1][lb])
    assert dp[k - 1][best_last] > neg_inf / 2, "Failed to find monotonic layer alignment!"

    chosen_b = [0] * k
    cur = best_last
    for i in range(k - 1, -1, -1):
        chosen_b[i] = cur
        cur = parent[i][cur]

    for i in range(1, k):
        assert chosen_b[i] >= chosen_b[i - 1] + min_gap
    return {t_a[i]: int(chosen_b[i]) for i in range(k)}


def build_three_zone_bounds_for_host_b(
    matched_layer_map: Dict[int, int],
    n_layers_b: int,
) -> List[Tuple[int, int, List[int]]]:
    """
    Constructs 3 contiguous depth zones covering all 6 matched Mamba target layers
    (`[12, 16, 20, 24, 28, 31]` -> `[lb0, lb1, lb2, lb3, lb4, lb5]`):
      - Zone 0: `[lb0, lb1)` covering Donor L12..15 (anchor target: L12)
      - Zone 1: `[lb1, lb3)` covering Donor L16..23 (anchor targets: L16, L20)
      - Zone 2: `[lb3, n_layers_b)` covering Donor L24..31 (anchor targets: L24, L28, L31)
    Returns list of `(start_b, end_b_excl, donor_layers_in_zone)`.
    """
    lb0 = int(matched_layer_map[12])
    lb1 = int(matched_layer_map[16])
    lb3 = int(matched_layer_map[24])
    assert 0 <= lb0 < lb1 < lb3 < int(n_layers_b), (
        f"Invalid zone bounds from matched_layer_map={matched_layer_map} for n_layers_b={n_layers_b}"
    )
    return [
        (lb0, lb1, list(range(12, 16))),
        (lb1, lb3, list(range(16, 24))),
        (lb3, int(n_layers_b), list(range(24, 32))),
    ]


def _select_best_on_dev(
    candidates: Sequence[Dict[str, Any]],
    dev_ppl_cap_pct: float = 3.0,
) -> Tuple[Dict[str, Any], bool]:
    assert len(candidates) > 0, "Empty Dev candidate list!"
    feasible = [c for c in candidates if float(c["dev_delta_ppl_pct"]) <= float(dev_ppl_cap_pct)]
    if feasible:
        best = max(feasible, key=lambda c: (float(c["dev_acc_norm"]), -float(c["dev_delta_ppl_pct"])))
        return best, True
    best = min(candidates, key=lambda c: (float(c["dev_delta_ppl_pct"]), -float(c["dev_acc_norm"])))
    return best, False


def _strip_item_arrays(metric_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metric_dict.items() if not k.startswith("item_correct")}


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    xs = [float(v) for v in vals]
    if not xs:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {
        "mean": round(m, 4),
        "std": round(sd, 4),
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
    }


def paired_bootstrap_clustered_seeds(
    a_per_seed: Sequence[Sequence[int]],
    b_per_seed: Sequence[Sequence[int]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Item-clustered K-seed paired bootstrap: computes per-item mean accuracy across the K seeds
    (`a_bar[i] - b_bar[i]` for each held-out test item `i = 1..N`), then resamples items with
    replacement `n_resamples` times to properly account for shared test-item correlation across seeds.
    """
    assert len(a_per_seed) == len(b_per_seed) and len(a_per_seed) > 0
    k_seeds = len(a_per_seed)
    n_items = len(a_per_seed[0])
    assert n_items > 0
    for r_a, r_b in zip(a_per_seed, b_per_seed):
        assert len(r_a) == n_items and len(r_b) == n_items

    if HAS_TORCH:
        a_t = torch.tensor(a_per_seed, dtype=torch.float32)  # [K, N]
        b_t = torch.tensor(b_per_seed, dtype=torch.float32)  # [K, N]
        diff_item = (a_t.mean(dim=0) - b_t.mean(dim=0)) * 100.0  # [N] in pp
        obs_diff = float(diff_item.mean().item())
        gen = torch.Generator().manual_seed(int(seed))
        idx = torch.randint(0, n_items, (int(n_resamples), n_items), generator=gen)
        boot_means = diff_item[idx].mean(dim=1)
        lo = float(torch.quantile(boot_means, 0.025).item())
        hi = float(torch.quantile(boot_means, 0.975).item())
        p_le0 = float((boot_means <= 0.0).float().mean().item())
        p_ge0 = float((boot_means >= 0.0).float().mean().item())
    else:
        diff_item_py = [
            ((sum(a_per_seed[s][i] for s in range(k_seeds)) - sum(b_per_seed[s][i] for s in range(k_seeds))) / k_seeds)
            * 100.0
            for i in range(n_items)
        ]
        obs_diff = sum(diff_item_py) / n_items
        rng = random.Random(int(seed))
        boot_vals = []
        for _ in range(int(n_resamples)):
            s_val = sum(diff_item_py[rng.randrange(n_items)] for _ in range(n_items)) / n_items
            boot_vals.append(s_val)
        boot_vals.sort()
        lo = boot_vals[int(0.025 * (len(boot_vals) - 1))]
        hi = boot_vals[int(0.975 * (len(boot_vals) - 1))]
        p_le0 = sum(1 for v in boot_vals if v <= 0.0) / len(boot_vals)
        p_ge0 = sum(1 for v in boot_vals if v >= 0.0) / len(boot_vals)

    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "n_seeds": k_seeds,
        "n_items": n_items,
        "mean_diff_pp": round(obs_diff, 3),
        "ci95_low_pp": round(lo, 3),
        "ci95_high_pp": round(hi, 3),
        "bootstrap_p_two_sided": round(p_two, 6),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Option 1: Cross-Architecture Llama-3.1-8B (32L Transformer) -> Falcon-Mamba-7B (64L Pure SSM)"
    )
    p.add_argument("--model_a", type=str, required=True)
    p.add_argument("--model_b", type=str, required=True)
    p.add_argument("--benchmarks_dir", type=str, required=True)
    p.add_argument("--anchors_json", type=str, default=None)
    p.add_argument("--wikitext_file", type=str, default=None)
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    p.add_argument("--seed", type=int, default=None, help="Optional single-seed override (overrides --seeds)")
    p.add_argument("--alphas", nargs="+", type=float, default=None, help="Optional shared alpha override for both B3 & Plasmid")
    p.add_argument("--b3_alphas", nargs="+", type=float, default=[0.75, 1.00, 1.25, 1.50, 2.00])
    p.add_argument("--plasmid_alphas", nargs="+", type=float, default=[1.25, 1.50, 2.00, 2.50, 3.00, 3.50])
    p.add_argument("--n_dev_arc", type=int, default=350)
    p.add_argument("--n_dev_sciq", type=int, default=250)
    p.add_argument("--dev_ppl_cap_pct", type=float, default=3.0)
    p.add_argument("--n_train_anchors", type=int, default=5000)
    p.add_argument("--n_val_anchors", type=int, default=500)
    p.add_argument("--harvest_batch_size", type=int, default=64)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--icl_batch_size", type=int, default=64)
    p.add_argument("--wikitext_dev_chunks", type=int, default=16)
    p.add_argument("--wikitext_test_chunks", type=int, default=32)
    p.add_argument("--wikitext_seq_len", type=int, default=512)
    p.add_argument("--wikitext_batch_size", type=int, default=16)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_steps", type=int, default=300)
    p.add_argument("--lora_lr", type=float, default=2e-4)
    p.add_argument("--b4_steps", type=int, default=5)
    p.add_argument("--max_harvest_items", type=int, default=2400)
    p.add_argument("--n_null_anchors", type=int, default=2500)
    p.add_argument("--wiener_k", type=int, default=1024)
    p.add_argument("--d_latent", type=int, default=1024)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--plasmid_steps", type=int, default=1500)
    p.add_argument("--null_weight", type=float, default=0.5)
    p.add_argument(
        "--zone_residual_mode",
        type=str,
        choices=["oof_kfold", "in_sample"],
        default="oof_kfold",
        help="Use genuine K-fold out-of-fold zone residuals (`oof_kfold`, recommended) or historical `in_sample` residuals.",
    )
    p.add_argument("--n_bootstrap", type=int, default=10000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--artifacts_dir", type=str, default="mamba_cross_arch_plasmids")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


# =============================================================================
# PyTorch / GPU Helpers
# =============================================================================

def _free_cuda() -> None:
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_linear_cka_matrix_gpu(
    a_states: Dict[int, Any],
    b_states: Dict[int, Any],
    device: str = "cuda",
) -> List[List[float]]:
    """
    Computes exact `L_A x L_B` Linear CKA matrix across all layer pairs using GPU float32 GEMM:
      CKA(X, Y) = ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F).
    """
    with torch.no_grad():
        dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
        n_a = len(a_states)
        n_b = len(b_states)

        a_c: List[torch.Tensor] = []
        a_den: List[float] = []
        for la in range(n_a):
            x = a_states[la].to(device=dev, dtype=torch.float32)
            x = x - x.mean(dim=0, keepdim=True)
            gram_norm = float((x.T @ x).norm(p="fro").item())
            a_c.append(x)
            a_den.append(max(gram_norm, 1e-12))

        b_c: List[torch.Tensor] = []
        b_den: List[float] = []
        for lb in range(n_b):
            y = b_states[lb].to(device=dev, dtype=torch.float32)
            y = y - y.mean(dim=0, keepdim=True)
            gram_norm = float((y.T @ y).norm(p="fro").item())
            b_c.append(y)
            b_den.append(max(gram_norm, 1e-12))

        mat: List[List[float]] = []
        for la in range(n_a):
            xa_t = a_c[la].T  # [d, N]
            row: List[float] = []
            for lb in range(n_b):
                cross = xa_t @ b_c[lb]  # [d, d]
                num = float(cross.pow(2).sum().item())
                cka = num / (a_den[la] * b_den[lb])
                row.append(round(float(max(0.0, min(1.0, cka))), 4))
            mat.append(row)

        del a_c, b_c
        _free_cuda()
        return mat


def _harvest_sublayer_output_median_rms(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    target_layers: Sequence[int],
    batch_size: int = 64,
    max_length: int = 96,
) -> Dict[int, float]:
    """
    Architecture-agnostic median last-token sublayer output RMS (`blk.mlp` for Llama/Mistral,
    `blk.mixer` for Falcon-Mamba) using length-sorted dynamic padding + `use_cache=False`.
    """
    from src.anchors import _length_sorted_order
    from src.canonicalize import get_transformer_blocks

    with torch.no_grad():
        model.eval()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "right"

        blocks = get_transformer_blocks(model)
        norms_by_l: Dict[int, List[torch.Tensor]] = {int(l): [] for l in target_layers}
        current_last_idx: Optional[torch.Tensor] = None
        handles = []

        def _make_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                assert current_last_idx is not None
                idx = current_last_idx.to(h.device)
                gathered = h[torch.arange(h.size(0), device=h.device), idx].float()
                norms_by_l[l_idx].append(gathered.norm(dim=-1).cpu())

            return _hook

        for l in target_layers:
            blk = blocks[int(l)]
            sub = blk.mlp if hasattr(blk, "mlp") else blk.mixer
            handles.append(sub.register_forward_hook(_make_hook(int(l))))

        p_list = list(prompts)
        order, _ = _length_sorted_order(p_list, tokenizer, max_length=max_length)
        sorted_prompts = [p_list[i] for i in order]

        try:
            for i in range(0, len(sorted_prompts), batch_size):
                batch = sorted_prompts[i : i + batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                current_last_idx = enc["attention_mask"].sum(dim=1) - 1
                model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()
            tokenizer.padding_side = orig_side

        return {int(l): float(torch.cat(norms_by_l[int(l)], dim=0).median().item()) for l in target_layers}


def _eval_procrustes_pair_val(
    pm: Any,
    a_va: Any,
    b_va: Any,
) -> Tuple[float, float]:
    """Returns `(val_centered_cos, err_over_sig)` mapping B -> A via `pm`."""
    va_a = a_va.float() - pm.mu_A.float()
    va_b_rot = (b_va.float() - pm.mu_B.float()) @ pm.R.float()
    u_hat = va_b_rot / max(float(pm.s), 1e-8)
    val_cos = float(torch.nn.functional.cosine_similarity(va_a, u_hat, dim=-1).mean().item())
    err_sig = float((u_hat - va_a).norm(p="fro").item() / max(va_a.norm(p="fro").item(), 1e-8))
    return val_cos, err_sig


def _compute_zone_stacked_rotation_cross_arch(
    a_norm_tr: Dict[int, Any],
    b_norm_tr: Dict[int, Any],
    a_out_tr: Dict[int, Any],
    b_out_tr: Dict[int, Any],
    pair_list: Sequence[Tuple[int, int]],
    scale_mode: str = "median_rms",
) -> Any:
    """
    Fits unit-Frobenius-balanced stacked orthogonal Procrustes `R_zone` across arbitrary
    `(la, lb)` pairs using BOTH pre-sublayer normed states (input read frame) and post-block
    residual states (output write frame), such that `X_B @ R_zone ≈ X_A`
    (pass `R_zone.T` to `fold_multi_zone_canonicalization`).
    """
    from src.gate3_procrustes import fit_affine_procrustes

    a_chunks: List[torch.Tensor] = []
    b_chunks: List[torch.Tensor] = []
    for la, lb in pair_list:
        for a_dict, b_dict in ((a_norm_tr, b_norm_tr), (a_out_tr, b_out_tr)):
            xa = a_dict[int(la)].float()
            xb = b_dict[int(lb)].float()
            xa_c = xa - xa.mean(dim=0, keepdim=True)
            xb_c = xb - xb.mean(dim=0, keepdim=True)
            a_chunks.append(xa_c / xa_c.norm(p="fro").clamp(min=1e-8))
            b_chunks.append(xb_c / xb_c.norm(p="fro").clamp(min=1e-8))
    pm = fit_affine_procrustes(
        torch.cat(a_chunks, dim=0),
        torch.cat(b_chunks, dim=0),
        fast_fp32=False,
        scale_mode=scale_mode,
    )
    return pm.R.float().cpu()


def main() -> None:
    from scripts.run_7b_multitoken import _build_donor_identity_maps
    from src.anchors import harvest_dual_residual_states, load_anchor_prompts
    from src.canonicalize import (
        detect_norm_type,
        fold_multi_zone_canonicalization,
        fold_rmsnorm_gains,
        get_hidden_size,
        get_num_layers,
        get_transformer_blocks,
        is_falcon_mamba,
        load_causal_lm,
        verify_detailed_functional_invariance,
    )
    from src.config import generate_run_id, resolve_device, save_json_artifact, set_global_seed
    from src.eval_harness import evaluate_wikitext2_ppl, load_wikitext2_chunks
    from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
    from src.gate4_plasmid import (
        ZeroShotPlasmidGraft,
        compute_oof_procrustes_residuals,
        fit_wiener_platonic_filter,
        load_robust_plasmid_bank,
        save_robust_plasmid_bank,
    )
    from src.real_benchmarks import (
        UncompressedDonorMLPDiffGraft,
        build_disjoint_train_dev_splits,
        evaluate_mcq_benchmark,
        evaluate_winogrande_benchmark,
        extract_mlp_lora_deltas,
        format_fewshot_prefix,
        harvest_mcq_plasmid_dataset,
        load_offline_benchmark_suite,
        paired_bootstrap_ci_and_mcnemar,
        train_mcq_contrastive_lora,
        train_real_skill_plasmid_bank,
    )

    args = parse_args()
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_global = time.time()
    seeds = [int(args.seed)] if args.seed is not None else [int(s) for s in args.seeds]
    b3_alphas = [float(a) for a in (args.alphas if args.alphas is not None else args.b3_alphas)]
    plasmid_alphas = [float(a) for a in (args.alphas if args.alphas is not None else args.plasmid_alphas)]
    target_layers_a = list(SPARSE_6_MIDLATE_LAYERS)
    set_global_seed(seeds[0])
    device = resolve_device(args.device)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    run_id = generate_run_id()
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ OPTION 1: CROSS-ARCHITECTURE TRANSFORMER -> PURE SSM (3-SEED LOCK-IN) ================\n"
        f"run_id={run_id} | Donor A={args.model_a} -> Host B={args.model_b}\n"
        f"target_layers_a={target_layers_a} | seeds={seeds} | device={device}\n"
        f"b3_alphas={b3_alphas} | plasmid_alphas={plasmid_alphas}\n"
        f"eval_bs={args.eval_batch_size} | icl_bs={args.icl_batch_size} | wikitext_seq_len={args.wikitext_seq_len} (bs={args.wikitext_batch_size})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Load offline benchmarks & strictly disjoint Train / Dev / Test (fixed seed=42 split)
    # ------------------------------------------------------------------
    suite = load_offline_benchmark_suite(Path(args.benchmarks_dir))
    arc_test = suite["arc_challenge_test"]
    obqa_test = suite["openbookqa_test"]
    wg_val = suite["winogrande_val"]
    piqa_val = suite["piqa_val"]
    held_out_qs = [x["question"] for x in arc_test] + [x["question"] for x in obqa_test]
    train_mcq, dev_mcq = build_disjoint_train_dev_splits(
        arc_train=suite["arc_challenge_train"],
        sciq_train=suite["sciq_train"],
        held_out_questions=held_out_qs,
        n_dev_arc=args.n_dev_arc,
        n_dev_sciq=args.n_dev_sciq,
        max_train_sciq=4000,
        arc_repeat=3,
        seed=42,
    )
    # 5-shot ICL exemplars strictly from Train (disjoint from Dev & Held-Out Test)
    arc_train_only = [x for x in train_mcq if x.get("source") == "arc_train"]
    seen_icl: set[str] = set()
    icl_exemplars: List[Dict[str, Any]] = []
    for ex in arc_train_only:
        q = str(ex["question"]).strip()
        if q not in seen_icl:
            seen_icl.add(q)
            icl_exemplars.append(ex)
        if len(icl_exemplars) >= 5:
            break
    fewshot_5_prefix = format_fewshot_prefix(icl_exemplars, k=5)

    # Load offline SQuAD content_prefix anchors
    if args.anchors_json:
        anc_data = json.loads(Path(args.anchors_json).read_text(encoding="utf-8"))
        train_anchors = list(anc_data["train_anchors"])[: args.n_train_anchors]
        val_anchors = list(anc_data["val_anchors"])[: args.n_val_anchors]
    else:
        train_anchors, val_anchors = load_anchor_prompts(
            n_train=args.n_train_anchors,
            n_val=args.n_val_anchors,
            seed=42,
            anchor_style="content_prefix",
        )
    print(
        f"[Data] train_mcq={len(train_mcq)} | dev_mcq={len(dev_mcq)} | "
        f"ARC-C test={len(arc_test)} | OBQA test={len(obqa_test)} | WG={len(wg_val)} | PIQA={len(piqa_val)} | "
        f"anchors={len(train_anchors)}/{len(val_anchors)}",
        flush=True,
    )

    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=args.local_files_only)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=args.local_files_only)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    wt_chunks_all = load_wikitext2_chunks(
        tok_b,
        max_chunks=args.wikitext_dev_chunks + args.wikitext_test_chunks,
        seq_len=args.wikitext_seq_len,
        local_text_path=args.wikitext_file,
    )
    wt_dev_chunks = wt_chunks_all[: args.wikitext_dev_chunks]
    wt_test_chunks = wt_chunks_all[args.wikitext_dev_chunks : args.wikitext_dev_chunks + args.wikitext_test_chunks]
    assert len(wt_dev_chunks) == args.wikitext_dev_chunks and len(wt_test_chunks) >= 16
    print(
        f"[WikiText-2] seq_len={args.wikitext_seq_len} | dev_chunks={len(wt_dev_chunks)} | "
        f"test_chunks={len(wt_test_chunks)} | batch_size={args.wikitext_batch_size}",
        flush=True,
    )

    # =========================================================================
    # PHASE 1: HARVEST FOLDED 32L DONOR A + 64L FALCON-MAMBA HOST B,
    #          32x64 CKA+PROCRUSTES ATLAS & EXACT 3-ZONE FP32 INVARIANCE
    # =========================================================================
    t_p1 = time.time()
    print("\n--- PHASE 1: Folded Donor A (32L Llama) & Host B (64L Falcon-Mamba) + 32x64 Atlas + FP32 Invariance ---", flush=True)

    # 1A) Donor A (Llama-3.1-8B) — FP32 RMSNorm fold -> BF16 (exact unit-gain RMSNorm basis)
    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    d_model_a = get_hidden_size(model_a)
    n_layers_a = get_num_layers(model_a)

    # Cache RMSNorm-folded Donor A base MLP weights for B3 on CPU BF16
    blocks_a = get_transformer_blocks(model_a)
    donor_base_mlps: Dict[int, Dict[str, torch.Tensor]] = {
        la: {
            name: getattr(blocks_a[la].mlp, name).weight.data.detach().cpu().to(torch.bfloat16).clone()
            for name in ("gate_proj", "up_proj", "down_proj")
        }
        for la in target_layers_a
    }
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    base_a_dev = evaluate_mcq_benchmark(model_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
    base_a_arc = evaluate_mcq_benchmark(model_a, tok_a, arc_test, batch_size=args.eval_batch_size)
    base_a_obqa = evaluate_mcq_benchmark(model_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
    print(
        f"[Base Donor A (RMSNorm-folded Llama-3.1-8B)] L={n_layers_a} d={d_model_a} | "
        f"Dev={base_a_dev['acc_norm']*100:.2f}% | ARC-C={base_a_arc['acc_norm']*100:.2f}% | "
        f"OBQA={base_a_obqa['acc_norm']*100:.2f}%",
        flush=True,
    )

    a_out_tr, a_mlp_tr = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=args.harvest_batch_size, max_length=96)
    a_out_va, a_mlp_va = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=args.harvest_batch_size, max_length=96)
    a_sublayer_rms = _harvest_sublayer_output_median_rms(
        model_a, tok_a, val_anchors[:128], target_layers=target_layers_a, batch_size=args.harvest_batch_size
    )
    del model_a
    _free_cuda()

    # 1B) Host B (Falcon-Mamba-7B) — Load FP32, capture pre-fold FP32 logits+PPL, fold RMSNorm,
    #     harvest unit-gain 64L states under BF16 autocast, compute 32x64 atlas + 3-Zone R_z,
    #     and immediately verify exact 3-Zone FP32 gauge invariance!
    t_b0 = time.time()
    model_b_fp32 = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    assert is_falcon_mamba(model_b_fp32), f"Expected FalconMambaForCausalLM for Host B, got {type(model_b_fp32).__name__}"
    d_model_b = get_hidden_size(model_b_fp32)
    n_layers_b = get_num_layers(model_b_fp32)
    assert d_model_a == d_model_b, f"Hidden size mismatch: Donor A={d_model_a} vs Host B={d_model_b}"
    d_model = d_model_a
    orig_tie_word_embeddings = bool(getattr(model_b_fp32.config, "tie_word_embeddings", False))
    orig_tied_ptr = bool(model_b_fp32.lm_head.weight.data_ptr() == model_b_fp32.backbone.embeddings.weight.data_ptr())
    print(
        f"[Host B FP32 Loaded] {type(model_b_fp32).__name__} | L={n_layers_b} d={d_model_b} | "
        f"tie_word_embeddings={orig_tie_word_embeddings} (same_ptr={orig_tied_ptr}) | load={time.time() - t_b0:.1f}s",
        flush=True,
    )

    # Capture exact FP32 logits & PPL BEFORE any RMSNorm/zone folding
    inv_prompts = val_anchors[:16]
    inv_enc = tok_b(inv_prompts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inv_ids = inv_enc["input_ids"].to(device)
    inv_mask = inv_enc["attention_mask"].to(device)
    inv_wt_chunks = wt_dev_chunks[:4]
    with torch.no_grad():
        logits_before_fp32 = model_b_fp32(input_ids=inv_ids, attention_mask=inv_mask, use_cache=False).logits.float().cpu()
    ppl_before_fp32 = float(evaluate_wikitext2_ppl(model_b_fp32, tok_b, precomputed_chunks=inv_wt_chunks, batch_size=4))

    # Fold RMSNorm gains FIRST so harvested `b_norm` is exact unit-gain RMSNorm(x),
    # matching BOTH Phase 3A (`diag` on folded Host B) AND Phase 3B (`3-Zone Pure-ID` on CanonHostB)!
    fold_rmsnorm_gains(model_b_fp32)

    t_harv = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_out_tr, b_norm_tr = harvest_dual_residual_states(
            model_b_fp32, tok_b, train_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
        b_out_va, b_norm_va = harvest_dual_residual_states(
            model_b_fp32, tok_b, val_anchors, batch_size=args.harvest_batch_size, max_length=96
        )
    print(f"[Host B 64L Unit-Gain Anchor Harvest] Done in {time.time() - t_harv:.1f}s", flush=True)

    # Compute full 32x64 Linear CKA Atlas (on both pre-sublayer norm states and post-block states)
    t_cka = time.time()
    cka_matrix_norm = compute_linear_cka_matrix_gpu(a_mlp_tr, b_norm_tr, device=str(device))
    cka_matrix_out = compute_linear_cka_matrix_gpu(a_out_tr, b_out_tr, device=str(device))

    cka_peak_per_llama_layer: Dict[str, Dict[str, Any]] = {}
    for la in range(n_layers_a):
        best_lb_norm = max(range(n_layers_b), key=lambda lb: cka_matrix_norm[la][lb])
        best_lb_out = max(range(n_layers_b), key=lambda lb: cka_matrix_out[la][lb])
        cka_peak_per_llama_layer[f"L{la:02d}"] = {
            "peak_norm_lb": int(best_lb_norm),
            "peak_norm_cka": float(cka_matrix_norm[la][best_lb_norm]),
            "peak_out_lb": int(best_lb_out),
            "peak_out_cka": float(cka_matrix_out[la][best_lb_out]),
            "exact_2x_lb": int(min(2 * la, n_layers_b - 1)),
            "exact_2x_norm_cka": float(cka_matrix_norm[la][min(2 * la, n_layers_b - 1)]),
        }

    # Empirically select the 6 strictly-monotonic Mamba layers maximizing held-out Procrustes val cosine
    procrustes_probe_scores: List[List[float]] = [[-1e9] * n_layers_b for _ in range(n_layers_a)]
    target_candidate_diagnostics: Dict[str, List[Dict[str, Any]]] = {}
    for la in target_layers_a:
        ranked_by_cka = sorted(range(n_layers_b), key=lambda lb: cka_matrix_norm[la][lb], reverse=True)
        cands = list(ranked_by_cka[:8])
        for ref_lb in (min(2 * la, n_layers_b - 1), min(2 * la + 1, n_layers_b - 1)):
            if ref_lb not in cands:
                cands.append(ref_lb)
        cands = sorted(set(cands))
        diag_rows: List[Dict[str, Any]] = []
        for lb in cands:
            pm_cand = fit_affine_procrustes(a_mlp_tr[la], b_norm_tr[lb], fast_fp32=True, scale_mode="median_rms")
            v_cos, e_sig = _eval_procrustes_pair_val(pm_cand, a_mlp_va[la], b_norm_va[lb])
            procrustes_probe_scores[la][lb] = v_cos
            diag_rows.append(
                {
                    "lb": int(lb),
                    "cka_norm": float(cka_matrix_norm[la][lb]),
                    "cka_out": float(cka_matrix_out[la][lb]),
                    "proc_val_cos": round(v_cos, 4),
                    "proc_err_sig": round(e_sig, 4),
                }
            )
        diag_rows.sort(key=lambda r: r["proc_val_cos"], reverse=True)
        target_candidate_diagnostics[f"L{la:02d}"] = diag_rows

    matched_layer_map = select_monotonic_layer_map(target_layers_a, procrustes_probe_scores, min_gap=2)
    matched_b_layers = [matched_layer_map[la] for la in target_layers_a]
    print(
        f"[32x64 Atlas] CKA+Procrustes done in {time.time() - t_cka:.1f}s | "
        f"Empirical Llama->Mamba map: {matched_layer_map}",
        flush=True,
    )
    for la in target_layers_a:
        lb = matched_layer_map[la]
        top_c = target_candidate_diagnostics[f"L{la:02d}"][0]
        print(
            f"  Llama L{la:02d} -> Mamba L{lb:02d} (2x={min(2*la, n_layers_b-1):02d}) | "
            f"CKA_norm={cka_matrix_norm[la][lb]:.4f} | CKA_out={cka_matrix_out[la][lb]:.4f} | "
            f"Proc_val_cos={procrustes_probe_scores[la][lb]:.4f} (best_unconstrained=L{top_c['lb']:02d}:{top_c['proc_val_cos']:.4f})",
            flush=True,
        )

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        b_sublayer_rms = _harvest_sublayer_output_median_rms(
            model_b_fp32, tok_b, val_anchors[:128], target_layers=matched_b_layers, batch_size=args.harvest_batch_size
        )

    # Build 3-Zone Orthogonal Bases on the 64L Mamba Host empirically from matched_layer_map
    zone_specs = build_three_zone_bounds_for_host_b(matched_layer_map, n_layers_b=n_layers_b)
    zone_rotations_R: List[torch.Tensor] = []  # R_z such that X_B @ R_z ≈ X_A
    zone_fold_tuples: List[Tuple[int, torch.Tensor]] = []  # (start_b, Q_z = R_z.T)
    zone_defs_summary: List[Dict[str, Any]] = []

    for z_idx, (sb, eb, donor_ls) in enumerate(zone_specs):
        pair_list: List[Tuple[int, int]] = []
        for la in donor_ls:
            if la in matched_layer_map and sb <= matched_layer_map[la] < eb:
                lb_pick = matched_layer_map[la]
            else:
                lb_pick = max(range(sb, eb), key=lambda lb: cka_matrix_norm[la][lb])
            pair_list.append((la, lb_pick))
        R_z = _compute_zone_stacked_rotation_cross_arch(
            a_mlp_tr, b_norm_tr, a_out_tr, b_out_tr, pair_list, scale_mode="median_rms"
        )
        zone_rotations_R.append(R_z)
        zone_fold_tuples.append((sb, R_z.T.contiguous()))
        zone_defs_summary.append(
            {
                "zone_idx": z_idx,
                "mamba_start": int(sb),
                "mamba_end_excl": int(eb),
                "donor_layers": [int(x) for x in donor_ls],
                "stacked_pairs": [[int(a), int(b)] for a, b in pair_list],
            }
        )
    print(f"[3-Zone Mamba Spec] {zone_defs_summary}", flush=True)

    # Immediately fold 3-Zone canonicalization into FP32 Falcon-Mamba and verify bit-exact FP32 gauge invariance!
    z3_fold_info = fold_multi_zone_canonicalization(
        model_b_fp32,
        zone_rotations=zone_fold_tuples,
        apply_rmsnorm_fold=False,  # already folded above
    )
    assert model_b_fp32.lm_head.weight.data_ptr() != model_b_fp32.backbone.embeddings.weight.data_ptr(), (
        "lm_head and backbone.embeddings must remain untied after 3-Zone canonicalization!"
    )
    with torch.no_grad():
        logits_after_fp32 = model_b_fp32(input_ids=inv_ids, attention_mask=inv_mask, use_cache=False).logits.float().cpu()
    ppl_after_fp32 = float(evaluate_wikitext2_ppl(model_b_fp32, tok_b, precomputed_chunks=inv_wt_chunks, batch_size=4))
    abs_dppl_fp32 = abs(ppl_after_fp32 - ppl_before_fp32)
    z3_inv_metrics = verify_detailed_functional_invariance(
        logits_before=logits_before_fp32,
        logits_after=logits_after_fp32,
        attention_mask=inv_mask.cpu(),
        max_mean_tol=1e-3,
        max_abs_tol=5e-3,
        min_top1_agree=0.995,
        strict=True,
    )
    assert abs_dppl_fp32 < 0.01, f"3-Zone Falcon-Mamba FP32 PPL invariance failed: |ΔPPL|={abs_dppl_fp32:.6f}"
    z3_inv_metrics["ppl_before_fp32"] = round(ppl_before_fp32, 6)
    z3_inv_metrics["ppl_after_fp32"] = round(ppl_after_fp32, 6)
    z3_inv_metrics["abs_delta_ppl_fp32"] = round(abs_dppl_fp32, 6)
    print(
        f"[3-Zone Falcon-Mamba FP32 Invariance PASSED] mean_diff={z3_inv_metrics['mean_logit_diff']:.3e} | "
        f"max_diff={z3_inv_metrics['max_logit_diff']:.3e} | top1={z3_inv_metrics['top1_agree']:.6f} | "
        f"|dPPL|={z3_inv_metrics['abs_delta_ppl_fp32']:.6f}",
        flush=True,
    )
    del model_b_fp32, logits_before_fp32, logits_after_fp32
    _free_cuda()

    # Fit per-layer alignment packages for BOTH `diag` (per-layer Procrustes) and `three_zone` (Pure-ID, R=I)
    eye_d = torch.eye(d_model, dtype=torch.float32)
    zero_d = torch.zeros(d_model, dtype=torch.float32)

    diag_maps_in: Dict[int, ProcrustesMap] = {}
    diag_maps_out: Dict[int, ProcrustesMap] = {}
    diag_wiener: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    diag_oof_E: Dict[int, torch.Tensor] = {}

    z3_maps_in: Dict[int, ProcrustesMap] = {}
    z3_maps_out: Dict[int, ProcrustesMap] = {}
    z3_wiener: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    z3_oof_E: Dict[int, torch.Tensor] = {}

    rho_out_by_la: Dict[int, float] = {}
    s_in_by_la: Dict[int, float] = {}
    mu_a_by_la: Dict[int, torch.Tensor] = {}
    mu_b_diag_by_la: Dict[int, torch.Tensor] = {}
    mu_b_z3_by_la: Dict[int, torch.Tensor] = {}
    per_layer_geometry: Dict[str, Dict[str, Any]] = {}

    for la in target_layers_a:
        lb = matched_layer_map[la]

        # 1) Per-layer Diagonal Centered+Scaled Procrustes (`diag`)
        pm_in = fit_affine_procrustes(a_mlp_tr[la], b_norm_tr[lb], fast_fp32=True, scale_mode="median_rms")
        v_cos, e_sig = _eval_procrustes_pair_val(pm_in, a_mlp_va[la], b_norm_va[lb])
        V_d, w_d, wst_d = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_norm_tr[lb], a_mlp_va[la], b_norm_va[lb], pm_in, k_max=args.wiener_k
        )
        oof_E_d, oof_st_d = compute_oof_procrustes_residuals(
            a_mlp_tr[la], b_norm_tr[lb], n_folds=5, scale_mode="median_rms", seed=42 + la
        )
        pm_out_raw = fit_affine_procrustes(a_out_tr[la], b_out_tr[lb], fast_fp32=True, scale_mode="median_rms")
        rho = float(b_sublayer_rms[lb] / max(a_sublayer_rms[la], 1e-8))
        pm_out = ProcrustesMap(R=pm_out_raw.R.clone(), s=rho, mu_A=zero_d.clone(), mu_B=zero_d.clone())

        diag_maps_in[la] = pm_in
        diag_maps_out[la] = pm_out
        diag_wiener[la] = (V_d.cpu(), w_d.cpu())
        diag_oof_E[la] = oof_E_d.cpu()
        rho_out_by_la[la] = rho
        s_in_by_la[la] = float(pm_in.s)
        mu_a_by_la[la] = pm_in.mu_A.float().cpu()
        mu_b_diag_by_la[la] = pm_in.mu_B.float().cpu()

        # 2) 3-Zone Canonicalized Pure-ID (`three_zone`, R_in=I, R_out=I on CanonHostB_Mamba_3Zone)
        z_idx = next(i for i, (sb, eb, _) in enumerate(zone_specs) if sb <= lb < eb)
        R_z = zone_rotations_R[z_idx]
        b_tr_c = (b_norm_tr[lb].float() @ R_z.float()).contiguous()
        b_va_c = (b_norm_va[lb].float() @ R_z.float()).contiguous()
        mu_b_3z = (pm_in.mu_B.float().cpu() @ R_z.float()).contiguous()
        mu_b_z3_by_la[la] = mu_b_3z

        pm_id_in = ProcrustesMap(R=eye_d.clone(), s=float(pm_in.s), mu_A=pm_in.mu_A.float().cpu(), mu_B=mu_b_3z)
        pm_id_out = ProcrustesMap(R=eye_d.clone(), s=rho, mu_A=zero_d.clone(), mu_B=zero_d.clone())
        v_cos_z3, e_sig_z3 = _eval_procrustes_pair_val(pm_id_in, a_mlp_va[la], b_va_c)
        V_3z, w_3z, wst_3z = fit_wiener_platonic_filter(
            a_mlp_tr[la], b_tr_c, a_mlp_va[la], b_va_c, pm_id_in, k_max=args.wiener_k
        )
        u_hat_3z_tr = (b_tr_c - mu_b_3z.unsqueeze(0)) / max(float(pm_in.s), 1e-8)
        u_a_tr = a_mlp_tr[la].float() - pm_in.mu_A.float().unsqueeze(0)
        oof_e_z3 = (u_hat_3z_tr - u_a_tr).float().cpu()

        z3_maps_in[la] = pm_id_in
        z3_maps_out[la] = pm_id_out
        z3_wiener[la] = (V_3z.cpu(), w_3z.cpu())
        z3_oof_E[la] = oof_e_z3

        key = f"L{la:02d}->M{lb:02d}"
        per_layer_geometry[key] = {
            "llama_layer": la,
            "mamba_layer": lb,
            "zone": int(z_idx),
            "cka_norm": float(cka_matrix_norm[la][lb]),
            "cka_out": float(cka_matrix_out[la][lb]),
            "diag_val_cos": round(v_cos, 4),
            "diag_oof_cos": round(float(oof_st_d["oof_centered_cos"]), 4),
            "diag_err_sig": round(e_sig, 4),
            "diag_wiener_all_r": round(float(wst_d["mean_r_all"]), 4),
            "z3_pureid_val_cos": round(v_cos_z3, 4),
            "z3_pureid_err_sig": round(e_sig_z3, 4),
            "z3_wiener_all_r": round(float(wst_3z["mean_r_all"]), 4),
            "cos_gap_z3_minus_diag": round(v_cos_z3 - v_cos, 4),
            "s_in": round(float(pm_in.s), 4),
            "rho_out": round(rho, 4),
            "a_mlp_rms": round(float(a_sublayer_rms[la]), 4),
            "b_mixer_rms": round(float(b_sublayer_rms[lb]), 4),
        }
        print(
            f"  [Geom {key} Z{z_idx}] Diag_cos={v_cos:.4f} (OOF={oof_st_d['oof_centered_cos']:.4f}, W={wst_d['mean_r_all']:.3f}) | "
            f"3Zone_PureID={v_cos_z3:.4f} (gap={v_cos_z3 - v_cos:+.4f}, W={wst_3z['mean_r_all']:.3f}) | "
            f"s_in={pm_in.s:.3f} | rho={rho:.3f}",
            flush=True,
        )

    if getattr(args, "zone_residual_mode", "oof_kfold") == "oof_kfold":
        from src.research_manifest import compute_oof_zone_residuals

        for z_idx_g, (sb, eb, _dls) in enumerate(zone_specs):
            z_layers_a = [la for la in target_layers_a if sb <= int(matched_layer_map[la]) < eb]
            if not z_layers_a:
                continue
            z_oof, z_oof_stats = compute_oof_zone_residuals(
                zone_layers_a=z_layers_a,
                layer_map=matched_layer_map,
                h_a_by_layer=a_mlp_tr,
                h_b_by_layer=b_norm_tr,
                s_in_by_layer=s_in_by_la,
                n_folds=5,
                seed=42 + z_idx_g,
            )
            for la in z_layers_a:
                lb = int(matched_layer_map[la])
                z3_oof_E[la] = z_oof[la]
                key = f"L{la:02d}->M{lb:02d}"
                per_layer_geometry[key]["z3_oof_kfold_cos"] = z_oof_stats[la]["oof_zone_centered_cos"]
                per_layer_geometry[key]["z3_oof_kfold_err_sig"] = z_oof_stats[la]["oof_zone_err_to_sig"]

    phase1_elapsed = round(time.time() - t_p1, 2)
    del a_out_tr, a_mlp_tr, a_out_va, a_mlp_va, b_out_tr, b_norm_tr, b_out_va, b_norm_va
    _free_cuda()

    # =========================================================================
    # PHASE 2: TRAIN DONOR LORA (RMSNorm-FOLDED LLAMA-3.1-8B) & PLASMIDS PER SEED
    # =========================================================================
    t_p2 = time.time()
    print(f"\n--- PHASE 2: Donor A sparse_6_midlate LoRA & Wiener+TopK Plasmids (seeds={seeds}) ---", flush=True)
    model_a = load_causal_lm(args.model_a, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    if detect_norm_type(model_a) == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    model_a = model_a.to(dtype=torch.bfloat16).eval()

    donor_id_maps = _build_donor_identity_maps(d_model, target_layers_a)
    donor_self_layer_map = {la: la for la in target_layers_a}
    anchor_mu = {la: mu_a_by_la[la].unsqueeze(0) for la in target_layers_a}

    donor_summaries_by_seed: Dict[int, Dict[str, Any]] = {}
    donor_lora_deltas_by_seed: Dict[int, Dict[int, Dict[str, torch.Tensor]]] = {}
    plasmid_paths_by_seed: Dict[int, Dict[str, Dict[str, str]]] = {}
    plasmid_train_logs_by_seed: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}

    for seed in seeds:
        print(f"\n  [Phase 2 | Seed {seed}] Training Donor A sparse_6_midlate LoRA...", flush=True)
        set_global_seed(seed)
        peft_a, lora_meta_a = train_mcq_contrastive_lora(
            base_model=model_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            target_layers=target_layers_a,
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            lr=args.lora_lr,
            max_steps=args.lora_steps,
            grad_accum_items=8,
            sft_weight=0.25,
            seed=seed,
        )
        donor_dev = evaluate_mcq_benchmark(peft_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
        donor_arc = evaluate_mcq_benchmark(peft_a, tok_a, arc_test, batch_size=args.eval_batch_size)
        donor_obqa = evaluate_mcq_benchmark(peft_a, tok_a, obqa_test, batch_size=args.eval_batch_size)
        donor_summary = {
            "seed": seed,
            "lora_meta": lora_meta_a,
            "dev": donor_dev,
            "dev_gain_pp": round((donor_dev["acc_norm"] - base_a_dev["acc_norm"]) * 100.0, 2),
            "arc_challenge_test": donor_arc,
            "arc_gain_pp": round((donor_arc["acc_norm"] - base_a_arc["acc_norm"]) * 100.0, 2),
            "openbookqa_test": donor_obqa,
            "obqa_gain_pp": round((donor_obqa["acc_norm"] - base_a_obqa["acc_norm"]) * 100.0, 2),
        }
        donor_summaries_by_seed[seed] = donor_summary
        print(
            f"  [Donor A LoRA seed={seed}] Dev={donor_dev['acc_norm']*100:.2f}% ({donor_summary['dev_gain_pp']:+.2f}) | "
            f"ARC-C={donor_arc['acc_norm']*100:.2f}% ({donor_summary['arc_gain_pp']:+.2f}) | "
            f"OBQA={donor_obqa['acc_norm']*100:.2f}% ({donor_summary['obqa_gain_pp']:+.2f})",
            flush=True,
        )

        donor_lora_deltas_by_seed[seed] = extract_mlp_lora_deltas(peft_a, target_layers=target_layers_a)
        harvest_ds = harvest_mcq_plasmid_dataset(
            peft_model=peft_a,
            tokenizer=tok_a,
            train_items=train_mcq,
            neutral_prompts=train_anchors[: args.n_null_anchors],
            target_layers=target_layers_a,
            anchor_mu_a=anchor_mu,
            max_task_items=args.max_harvest_items,
            batch_size=16,
            seed=seed,
            on_policy=True,
        )
        model_a = peft_a.unload().eval()
        del peft_a
        _free_cuda()

        p_paths: Dict[str, Dict[str, str]] = {"diag": {}, "three_zone": {}}
        p_logs: Dict[str, List[Dict[str, Any]]] = {"diag": [], "three_zone": []}

        for geom_name, w_filt, oof_e in (
            ("diag", diag_wiener, diag_oof_E),
            ("three_zone", z3_wiener, z3_oof_E),
        ):
            for noise_mode in ("oof_residual", "universal"):
                pl_bank, pl_stats = train_real_skill_plasmid_bank(
                    dataset=harvest_ds,
                    d_model=d_model,
                    wiener_filters=w_filt,
                    noise_mode=noise_mode,
                    oof_residuals=oof_e if noise_mode == "oof_residual" else None,
                    d_latent=args.d_latent,
                    k=args.topk,
                    steps=args.plasmid_steps,
                    lr=3e-3,
                    batch_size=256,
                    null_weight=args.null_weight,
                    device=str(device),
                    seed=seed,
                )
                with ZeroShotPlasmidGraft(
                    host_model=model_a,
                    plasmids=pl_bank,
                    layer_map=donor_self_layer_map,
                    procrustes_maps=donor_id_maps,
                    procrustes_maps_out=donor_id_maps,
                    alpha=1.0,
                    clamp_ratio=None,
                ):
                    sg_dev = evaluate_mcq_benchmark(model_a, tok_a, dev_mcq, batch_size=args.eval_batch_size)
                sg_gain = round((sg_dev["acc_norm"] - base_a_dev["acc_norm"]) * 100.0, 2)
                ckpt_path = art_dir / f"plasmids_s{seed}_{geom_name}_{noise_mode}.pt"
                mean_r2 = round(sum(v["clean_R2"] for v in pl_stats.values()) / max(len(pl_stats), 1), 4)
                save_robust_plasmid_bank(
                    pl_bank,
                    ckpt_path,
                    metadata={
                        "seed": seed,
                        "geom": geom_name,
                        "noise_mode": noise_mode,
                        "layers": target_layers_a,
                        "mean_clean_R2": mean_r2,
                        "donor_self_graft_dev_acc_norm": sg_dev["acc_norm"],
                    },
                )
                p_paths[geom_name][noise_mode] = str(ckpt_path)
                p_logs[geom_name].append(
                    {
                        "noise_mode": noise_mode,
                        "ckpt_path": str(ckpt_path),
                        "mean_clean_R2": mean_r2,
                        "donor_self_graft_dev_gain_pp": sg_gain,
                        "per_layer_stats": {str(k): v for k, v in pl_stats.items()},
                    }
                )
                print(
                    f"    [Trained s={seed} | {geom_name} | {noise_mode}] mean_clean_R2={mean_r2:.4f} | "
                    f"Donor self-graft Dev={sg_gain:+.2f} pp",
                    flush=True,
                )
                del pl_bank
                _free_cuda()

        plasmid_paths_by_seed[seed] = p_paths
        plasmid_train_logs_by_seed[seed] = p_logs
        del harvest_ds
        _free_cuda()

    del model_a
    _free_cuda()
    phase2_elapsed = round(time.time() - t_p2, 2)

    # =========================================================================
    # PHASE 3A: BASE HOST B, 5-SHOT ICL, 3-SEED B4 SSM LoRA, & `diag` (B3 vs PLASMID)
    # =========================================================================
    t_p3a = time.time()
    print("\n--- PHASE 3A: Base Host B, 5-Shot ICL, 3-Seed B4 SSM LoRA & Folded `diag` (B3 vs Plasmid) ---", flush=True)

    def _eval_host_b_dev(m: Any) -> Tuple[Dict[str, Any], float]:
        dev_m = evaluate_mcq_benchmark(m, tok_b, dev_mcq, batch_size=args.eval_batch_size)
        ppl_d = float(evaluate_wikitext2_ppl(m, tok_b, precomputed_chunks=wt_dev_chunks, batch_size=args.wikitext_batch_size))
        return dev_m, ppl_d

    def _eval_host_b_test_once(
        m: Any,
        base_arc_acc: float,
        base_obqa_acc: float,
        base_wg_acc: float,
        base_piqa_acc: float,
        base_test_ppl: float,
    ) -> Tuple[Dict[str, Any], List[int], List[int]]:
        arc_m = evaluate_mcq_benchmark(m, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
        obqa_m = evaluate_mcq_benchmark(m, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
        wg_m = evaluate_winogrande_benchmark(m, tok_b, wg_val, batch_size=args.eval_batch_size)
        piqa_m = evaluate_mcq_benchmark(m, tok_b, piqa_val, batch_size=args.eval_batch_size)
        ppl_t = float(evaluate_wikitext2_ppl(m, tok_b, precomputed_chunks=wt_test_chunks, batch_size=args.wikitext_batch_size))
        arc_items = list(arc_m["item_correct_norm"])
        obqa_items = list(obqa_m["item_correct_norm"])
        summary = {
            "arc_challenge_test": _strip_item_arrays(arc_m),
            "arc_gain_pp": round((arc_m["acc_norm"] - base_arc_acc) * 100.0, 2),
            "openbookqa_test": _strip_item_arrays(obqa_m),
            "obqa_gain_pp": round((obqa_m["acc_norm"] - base_obqa_acc) * 100.0, 2),
            "winogrande_val": _strip_item_arrays(wg_m),
            "wg_delta_pp": round((wg_m["acc"] - base_wg_acc) * 100.0, 2),
            "piqa_val": _strip_item_arrays(piqa_m),
            "piqa_delta_pp": round((piqa_m["acc_norm"] - base_piqa_acc) * 100.0, 2),
            "test_wikitext_ppl": round(ppl_t, 4),
            "test_ppl_rel_delta_pct": round(((ppl_t - base_test_ppl) / max(base_test_ppl, 1e-8)) * 100.0, 2),
        }
        return summary, arc_items, obqa_items

    # 3A.0: Native unfolded BF16 Falcon-Mamba-7B -> Base Evals (once), 5-Shot ICL (once), & B4 across all seeds
    model_b_unfolded = load_causal_lm(args.model_b, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(device).eval()

    t_eval0 = time.time()
    base_b_dev, base_b_dev_ppl = _eval_host_b_dev(model_b_unfolded)
    base_b_arc_full = evaluate_mcq_benchmark(model_b_unfolded, tok_b, arc_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_obqa_full = evaluate_mcq_benchmark(model_b_unfolded, tok_b, obqa_test, batch_size=args.eval_batch_size, return_item_correct=True)
    base_b_wg = evaluate_winogrande_benchmark(model_b_unfolded, tok_b, wg_val, batch_size=args.eval_batch_size)
    base_b_piqa = evaluate_mcq_benchmark(model_b_unfolded, tok_b, piqa_val, batch_size=args.eval_batch_size)
    base_b_test_ppl = float(evaluate_wikitext2_ppl(model_b_unfolded, tok_b, precomputed_chunks=wt_test_chunks, batch_size=args.wikitext_batch_size))
    base_b_arc_items = list(base_b_arc_full["item_correct_norm"])
    base_b_obqa_items = list(base_b_obqa_full["item_correct_norm"])
    base_arc_acc = float(base_b_arc_full["acc_norm"])
    base_obqa_acc = float(base_b_obqa_full["acc_norm"])
    base_wg_acc = float(base_b_wg["acc"])
    base_piqa_acc = float(base_b_piqa["acc_norm"])
    print(
        f"[Base Host B Falcon-Mamba-7B] Dev={base_b_dev['acc_norm']*100:.2f}% (DevPPL={base_b_dev_ppl:.3f}) | "
        f"ARC-C={base_arc_acc*100:.2f}% | OBQA={base_obqa_acc*100:.2f}% | "
        f"WG={base_wg_acc*100:.2f}% | PIQA={base_piqa_acc*100:.2f}% | TestPPL={base_b_test_ppl:.3f} "
        f"({time.time() - t_eval0:.1f}s)",
        flush=True,
    )

    # 5-Shot ICL on native Host B (seed-independent)
    t_icl = time.time()
    icl_arc_full = evaluate_mcq_benchmark(
        model_b_unfolded, tok_b, arc_test, fewshot_prefix=fewshot_5_prefix, batch_size=args.icl_batch_size, max_length=768, return_item_correct=True
    )
    icl_obqa_full = evaluate_mcq_benchmark(
        model_b_unfolded, tok_b, obqa_test, fewshot_prefix=fewshot_5_prefix, batch_size=args.icl_batch_size, max_length=768, return_item_correct=True
    )
    icl_5shot_summary = {
        "arc_challenge_test": _strip_item_arrays(icl_arc_full),
        "arc_gain_pp": round((icl_arc_full["acc_norm"] - base_arc_acc) * 100.0, 2),
        "openbookqa_test": _strip_item_arrays(icl_obqa_full),
        "obqa_gain_pp": round((icl_obqa_full["acc_norm"] - base_obqa_acc) * 100.0, 2),
        "elapsed_sec": round(time.time() - t_icl, 2),
    }
    print(
        f"[Host B 5-Shot ICL] ARC-C={icl_arc_full['acc_norm']*100:.2f}% ({icl_5shot_summary['arc_gain_pp']:+.2f} pp) | "
        f"OBQA={icl_obqa_full['acc_norm']*100:.2f}% ({icl_5shot_summary['obqa_gain_pp']:+.2f} pp) ({icl_5shot_summary['elapsed_sec']:.1f}s)",
        flush=True,
    )

    per_seed_results: Dict[str, Dict[str, Any]] = {
        str(s): {
            "seed": int(s),
            "donor": donor_summaries_by_seed[s],
            "plasmids_trained": plasmid_train_logs_by_seed[s],
            "b4_ssm_lora": {},
            "diag": {},
            "three_zone_pure_id": {},
        }
        for s in seeds
    }
    test_items: Dict[str, Dict[int, Dict[str, List[int]]]] = {
        "b4_6matched": {},
        "b4_full64": {},
        "b3_diag": {},
        "plasmid_diag": {},
        "b3_3zone": {},
        "plasmid_3zone": {},
    }

    # B4: 5-Step Direct Supervised Host-B SSM LoRA across ALL seeds (6 matched & full 64L)
    for seed in seeds:
        for b4_tag, item_key, b4_layers in (
            ("b4_ssm_6matched_5step", "b4_6matched", matched_b_layers),
            ("b4_ssm_full64_5step", "b4_full64", list(range(n_layers_b))),
        ):
            set_global_seed(seed)
            peft_b4, b4_meta = train_mcq_contrastive_lora(
                base_model=model_b_unfolded,
                tokenizer=tok_b,
                train_items=train_mcq,
                target_layers=b4_layers,
                target_modules=["in_proj", "x_proj", "dt_proj"],
                r=args.lora_rank,
                lora_alpha=args.lora_rank * 2,
                lr=args.lora_lr,
                max_steps=args.b4_steps,
                grad_accum_items=8,
                sft_weight=0.25,
                seed=seed,
            )
            b4_test, b4_arc_items, b4_obqa_items = _eval_host_b_test_once(
                peft_b4, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            test_items[item_key][seed] = {"arc": b4_arc_items, "obqa": b4_obqa_items}
            per_seed_results[str(seed)]["b4_ssm_lora"][b4_tag] = {
                "meta": b4_meta,
                "test_once": b4_test,
                "arc_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(b4_arc_items, base_b_arc_items, n_boot=args.n_bootstrap, seed=seed),
                "obqa_bootstrap_vs_base": paired_bootstrap_ci_and_mcnemar(b4_obqa_items, base_b_obqa_items, n_boot=args.n_bootstrap, seed=seed),
            }
            print(
                f"  ==> [TEST s={seed} {b4_tag}] params={b4_meta['trainable_params']:,} ({b4_meta['elapsed_sec']:.1f}s) | "
                f"ARC={b4_test['arc_challenge_test']['acc_norm']*100:.2f}% ({b4_test['arc_gain_pp']:+.2f}) | "
                f"OBQA={b4_test['openbookqa_test']['acc_norm']*100:.2f}% ({b4_test['obqa_gain_pp']:+.2f}) | "
                f"WG={b4_test['wg_delta_pp']:+.2f} | PIQA={b4_test['piqa_delta_pp']:+.2f} | "
                f"TestPPL={b4_test['test_ppl_rel_delta_pct']:+.2f}%",
                flush=True,
            )
            model_b_unfolded = peft_b4.unload().eval()
            del peft_b4
            _free_cuda()

    del model_b_unfolded
    _free_cuda()

    # 3A.1: Load RMSNorm-folded Host B ONCE -> run per-layer `diag` B3 vs Plasmid across ALL seeds
    model_b_folded = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(model_b_folded)
    model_b_folded = model_b_folded.to(dtype=torch.bfloat16).eval()
    folded_base_dev, folded_base_dev_ppl = _eval_host_b_dev(model_b_folded)
    print(
        f"[Folded Host B BF16 Parity] Dev={folded_base_dev['acc_norm']*100:.2f}% (vs native {base_b_dev['acc_norm']*100:.2f}%) | "
        f"DevPPL={folded_base_dev_ppl:.3f} (vs native {base_b_dev_ppl:.3f})",
        flush=True,
    )

    r_in_diag = {la: diag_maps_in[la].R.clone() for la in target_layers_a}
    r_out_diag = {la: diag_maps_out[la].R.clone() for la in target_layers_a}

    for seed in seeds:
        print(f"\n  [Phase 3A | diag | Seed {seed}] B3 alphas={b3_alphas} | Plasmid alphas={plasmid_alphas}", flush=True)
        donor_lora_deltas = donor_lora_deltas_by_seed[seed]

        # B3(diag) Dev sweep + single Held-Out Test eval
        b3_diag_sweep: List[Dict[str, Any]] = []
        for alpha in b3_alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=model_b_folded,
                donor_base_mlps=donor_base_mlps,
                donor_lora_deltas=donor_lora_deltas,
                mu_a=mu_a_by_la,
                mu_b_canon=mu_b_diag_by_la,
                s_in=s_in_by_la,
                rho_out=rho_out_by_la,
                alpha=alpha,
                layer_map=matched_layer_map,
                r_in_by_layer=r_in_diag,
                r_out_by_layer=r_out_diag,
            ) as graft:
                dev_m, ppl_d = _eval_host_b_dev(model_b_folded)
                rel_d = graft.mean_rel_delta()
            dppl = ((ppl_d - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0
            row = {
                "alpha": float(alpha),
                "dev_acc_norm": float(dev_m["acc_norm"]),
                "dev_gain_pp": round((dev_m["acc_norm"] - base_b_dev["acc_norm"]) * 100.0, 2),
                "dev_ppl": round(ppl_d, 4),
                "dev_delta_ppl_pct": round(dppl, 2),
                "mean_rel_delta": round(rel_d, 4),
            }
            b3_diag_sweep.append(row)
            print(
                f"    [B3 diag s={seed} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                flush=True,
            )

        b3_diag_best, b3_diag_feas = _select_best_on_dev(b3_diag_sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=model_b_folded,
            donor_base_mlps=donor_base_mlps,
            donor_lora_deltas=donor_lora_deltas,
            mu_a=mu_a_by_la,
            mu_b_canon=mu_b_diag_by_la,
            s_in=s_in_by_la,
            rho_out=rho_out_by_la,
            alpha=float(b3_diag_best["alpha"]),
            layer_map=matched_layer_map,
            r_in_by_layer=r_in_diag,
            r_out_by_layer=r_out_diag,
        ) as graft:
            b3_diag_test, b3_diag_arc_items, b3_diag_obqa_items = _eval_host_b_test_once(
                model_b_folded, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            b3_diag_test["mean_rel_delta"] = round(graft.mean_rel_delta(), 4)
        test_items["b3_diag"][seed] = {"arc": b3_diag_arc_items, "obqa": b3_diag_obqa_items}
        print(
            f"    ==> [TEST s={seed} B3 diag a={b3_diag_best['alpha']:.2f} feas={b3_diag_feas}] "
            f"ARC={b3_diag_test['arc_challenge_test']['acc_norm']*100:.2f}% ({b3_diag_test['arc_gain_pp']:+.2f}) | "
            f"OBQA={b3_diag_test['openbookqa_test']['acc_norm']*100:.2f}% ({b3_diag_test['obqa_gain_pp']:+.2f}) | "
            f"WG={b3_diag_test['wg_delta_pp']:+.2f} | PIQA={b3_diag_test['piqa_delta_pp']:+.2f} | "
            f"TestPPL={b3_diag_test['test_ppl_rel_delta_pct']:+.2f}% | rel_d={b3_diag_test['mean_rel_delta']:.4f}",
            flush=True,
        )

        # Plasmid(diag) Dev sweep + single Held-Out Test eval
        pl_diag_sweep: List[Dict[str, Any]] = []
        for noise_mode in ("oof_residual", "universal"):
            pl_bank, _ = load_robust_plasmid_bank(plasmid_paths_by_seed[seed]["diag"][noise_mode], map_location=str(device))
            for alpha in plasmid_alphas:
                with ZeroShotPlasmidGraft(
                    host_model=model_b_folded,
                    plasmids=pl_bank,
                    layer_map=matched_layer_map,
                    procrustes_maps=diag_maps_in,
                    procrustes_maps_out=diag_maps_out,
                    alpha=alpha,
                    clamp_ratio=None,
                ) as graft:
                    dev_m, ppl_d = _eval_host_b_dev(model_b_folded)
                    rel_d = graft.mean_rel_delta()
                dppl = ((ppl_d - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0
                row = {
                    "noise_mode": noise_mode,
                    "alpha": float(alpha),
                    "dev_acc_norm": float(dev_m["acc_norm"]),
                    "dev_gain_pp": round((dev_m["acc_norm"] - base_b_dev["acc_norm"]) * 100.0, 2),
                    "dev_ppl": round(ppl_d, 4),
                    "dev_delta_ppl_pct": round(dppl, 2),
                    "mean_rel_delta": round(rel_d, 4),
                }
                pl_diag_sweep.append(row)
                print(
                    f"    [Plasmid diag s={seed} {noise_mode} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                    f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                    flush=True,
                )
            del pl_bank
            _free_cuda()

        pl_diag_best, pl_diag_feas = _select_best_on_dev(pl_diag_sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        pl_bank_sel, _ = load_robust_plasmid_bank(
            plasmid_paths_by_seed[seed]["diag"][str(pl_diag_best["noise_mode"])], map_location=str(device)
        )
        with ZeroShotPlasmidGraft(
            host_model=model_b_folded,
            plasmids=pl_bank_sel,
            layer_map=matched_layer_map,
            procrustes_maps=diag_maps_in,
            procrustes_maps_out=diag_maps_out,
            alpha=float(pl_diag_best["alpha"]),
            clamp_ratio=None,
        ) as graft:
            pl_diag_test, pl_diag_arc_items, pl_diag_obqa_items = _eval_host_b_test_once(
                model_b_folded, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            pl_diag_test["mean_rel_delta"] = round(graft.mean_rel_delta(), 4)
        del pl_bank_sel
        _free_cuda()
        test_items["plasmid_diag"][seed] = {"arc": pl_diag_arc_items, "obqa": pl_diag_obqa_items}
        print(
            f"    ==> [TEST s={seed} Plasmid diag {pl_diag_best['noise_mode']} a={pl_diag_best['alpha']:.2f} feas={pl_diag_feas}] "
            f"ARC={pl_diag_test['arc_challenge_test']['acc_norm']*100:.2f}% ({pl_diag_test['arc_gain_pp']:+.2f}) | "
            f"OBQA={pl_diag_test['openbookqa_test']['acc_norm']*100:.2f}% ({pl_diag_test['obqa_gain_pp']:+.2f}) | "
            f"WG={pl_diag_test['wg_delta_pp']:+.2f} | PIQA={pl_diag_test['piqa_delta_pp']:+.2f} | "
            f"TestPPL={pl_diag_test['test_ppl_rel_delta_pct']:+.2f}% | rel_d={pl_diag_test['mean_rel_delta']:.4f}",
            flush=True,
        )

        per_seed_results[str(seed)]["diag"] = {
            "b3_dev_sweep": b3_diag_sweep,
            "b3_dev_selected": b3_diag_best,
            "b3_dev_feasible": b3_diag_feas,
            "b3_test_once": b3_diag_test,
            "plasmid_dev_sweep": pl_diag_sweep,
            "plasmid_dev_selected": pl_diag_best,
            "plasmid_dev_feasible": pl_diag_feas,
            "plasmid_test_once": pl_diag_test,
        }

    del model_b_folded
    _free_cuda()
    phase3a_elapsed = round(time.time() - t_p3a, 2)

    # =========================================================================
    # PHASE 3B: EXACT 3-ZONE PURE-ID `CanonHostB_Mamba_3Zone` (ZERO RUNTIME ROTATION FLOPs)
    # =========================================================================
    t_p3b = time.time()
    print("\n--- PHASE 3B: Exact 3-Zone Pure-ID CanonHostB_Mamba_3Zone (Zero Runtime Rotation FLOPs) ---", flush=True)
    canon_host_b = load_causal_lm(args.model_b, dtype=torch.float32, local_files_only=args.local_files_only).to(device).eval()
    fold_rmsnorm_gains(canon_host_b)
    fold_multi_zone_canonicalization(
        canon_host_b,
        zone_rotations=zone_fold_tuples,
        apply_rmsnorm_fold=False,
    )
    canon_host_b = canon_host_b.to(dtype=torch.bfloat16).eval()
    _free_cuda()

    canon_base_dev, canon_base_dev_ppl = _eval_host_b_dev(canon_host_b)
    print(
        f"[CanonHostB_Mamba_3Zone(alpha=0.0) BF16] Dev={canon_base_dev['acc_norm']*100:.2f}% "
        f"(vs native {base_b_dev['acc_norm']*100:.2f}%) | DevPPL={canon_base_dev_ppl:.3f} (vs native {base_b_dev_ppl:.3f})",
        flush=True,
    )

    for seed in seeds:
        print(f"\n  [Phase 3B | 3-Zone Pure-ID | Seed {seed}] B3 alphas={b3_alphas} | Plasmid alphas={plasmid_alphas}", flush=True)
        donor_lora_deltas = donor_lora_deltas_by_seed[seed]

        # 3B.1: Zero-Runtime-Rotation Pure-ID B3(3-Zone) (`r_in=None, r_out=None`)
        b3_z3_sweep: List[Dict[str, Any]] = []
        for alpha in b3_alphas:
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=canon_host_b,
                donor_base_mlps=donor_base_mlps,
                donor_lora_deltas=donor_lora_deltas,
                mu_a=mu_a_by_la,
                mu_b_canon=mu_b_z3_by_la,
                s_in=s_in_by_la,
                rho_out=rho_out_by_la,
                alpha=alpha,
                layer_map=matched_layer_map,
                r_in_by_layer=None,
                r_out_by_layer=None,
            ) as graft:
                dev_m, ppl_d = _eval_host_b_dev(canon_host_b)
                rel_d = graft.mean_rel_delta()
            dppl = ((ppl_d - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0
            row = {
                "alpha": float(alpha),
                "dev_acc_norm": float(dev_m["acc_norm"]),
                "dev_gain_pp": round((dev_m["acc_norm"] - base_b_dev["acc_norm"]) * 100.0, 2),
                "dev_ppl": round(ppl_d, 4),
                "dev_delta_ppl_pct": round(dppl, 2),
                "mean_rel_delta": round(rel_d, 4),
            }
            b3_z3_sweep.append(row)
            print(
                f"    [B3 3-Zone Pure-ID s={seed} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                flush=True,
            )

        b3_z3_best, b3_z3_feas = _select_best_on_dev(b3_z3_sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=canon_host_b,
            donor_base_mlps=donor_base_mlps,
            donor_lora_deltas=donor_lora_deltas,
            mu_a=mu_a_by_la,
            mu_b_canon=mu_b_z3_by_la,
            s_in=s_in_by_la,
            rho_out=rho_out_by_la,
            alpha=float(b3_z3_best["alpha"]),
            layer_map=matched_layer_map,
            r_in_by_layer=None,
            r_out_by_layer=None,
        ) as graft:
            b3_z3_test, b3_z3_arc_items, b3_z3_obqa_items = _eval_host_b_test_once(
                canon_host_b, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            b3_z3_test["mean_rel_delta"] = round(graft.mean_rel_delta(), 4)
        test_items["b3_3zone"][seed] = {"arc": b3_z3_arc_items, "obqa": b3_z3_obqa_items}
        print(
            f"    ==> [TEST s={seed} B3 3-Zone Pure-ID a={b3_z3_best['alpha']:.2f} feas={b3_z3_feas}] "
            f"ARC={b3_z3_test['arc_challenge_test']['acc_norm']*100:.2f}% ({b3_z3_test['arc_gain_pp']:+.2f}) | "
            f"OBQA={b3_z3_test['openbookqa_test']['acc_norm']*100:.2f}% ({b3_z3_test['obqa_gain_pp']:+.2f}) | "
            f"WG={b3_z3_test['wg_delta_pp']:+.2f} | PIQA={b3_z3_test['piqa_delta_pp']:+.2f} | "
            f"TestPPL={b3_z3_test['test_ppl_rel_delta_pct']:+.2f}% | rel_d={b3_z3_test['mean_rel_delta']:.4f}",
            flush=True,
        )

        # 3B.2: Zero-Runtime-Rotation Pure-ID Plasmid(3-Zone) (`R_in = I, R_out = I`)
        pl_z3_sweep: List[Dict[str, Any]] = []
        for noise_mode in ("oof_residual", "universal"):
            pl_bank, _ = load_robust_plasmid_bank(
                plasmid_paths_by_seed[seed]["three_zone"][noise_mode], map_location=str(device)
            )
            for alpha in plasmid_alphas:
                with ZeroShotPlasmidGraft(
                    host_model=canon_host_b,
                    plasmids=pl_bank,
                    layer_map=matched_layer_map,
                    procrustes_maps=z3_maps_in,
                    procrustes_maps_out=z3_maps_out,
                    alpha=alpha,
                    clamp_ratio=None,
                ) as graft:
                    dev_m, ppl_d = _eval_host_b_dev(canon_host_b)
                    rel_d = graft.mean_rel_delta()
                dppl = ((ppl_d - base_b_dev_ppl) / max(base_b_dev_ppl, 1e-8)) * 100.0
                row = {
                    "noise_mode": noise_mode,
                    "alpha": float(alpha),
                    "dev_acc_norm": float(dev_m["acc_norm"]),
                    "dev_gain_pp": round((dev_m["acc_norm"] - base_b_dev["acc_norm"]) * 100.0, 2),
                    "dev_ppl": round(ppl_d, 4),
                    "dev_delta_ppl_pct": round(dppl, 2),
                    "mean_rel_delta": round(rel_d, 4),
                }
                pl_z3_sweep.append(row)
                print(
                    f"    [Plasmid 3-Zone Pure-ID s={seed} {noise_mode} a={alpha:.2f}] Dev={row['dev_acc_norm']*100:.2f}% ({row['dev_gain_pp']:+.2f}) | "
                    f"DevPPL={row['dev_ppl']:.3f} ({row['dev_delta_ppl_pct']:+.2f}%) | rel_d={row['mean_rel_delta']:.4f}",
                    flush=True,
                )
            del pl_bank
            _free_cuda()

        pl_z3_best, pl_z3_feas = _select_best_on_dev(pl_z3_sweep, dev_ppl_cap_pct=args.dev_ppl_cap_pct)
        pl_bank_sel, _ = load_robust_plasmid_bank(
            plasmid_paths_by_seed[seed]["three_zone"][str(pl_z3_best["noise_mode"])], map_location=str(device)
        )
        with ZeroShotPlasmidGraft(
            host_model=canon_host_b,
            plasmids=pl_bank_sel,
            layer_map=matched_layer_map,
            procrustes_maps=z3_maps_in,
            procrustes_maps_out=z3_maps_out,
            alpha=float(pl_z3_best["alpha"]),
            clamp_ratio=None,
        ) as graft:
            pl_z3_test, pl_z3_arc_items, pl_z3_obqa_items = _eval_host_b_test_once(
                canon_host_b, base_arc_acc, base_obqa_acc, base_wg_acc, base_piqa_acc, base_b_test_ppl
            )
            pl_z3_test["mean_rel_delta"] = round(graft.mean_rel_delta(), 4)
        del pl_bank_sel
        _free_cuda()
        test_items["plasmid_3zone"][seed] = {"arc": pl_z3_arc_items, "obqa": pl_z3_obqa_items}
        print(
            f"    ==> [TEST s={seed} Plasmid 3-Zone Pure-ID {pl_z3_best['noise_mode']} a={pl_z3_best['alpha']:.2f} feas={pl_z3_feas}] "
            f"ARC={pl_z3_test['arc_challenge_test']['acc_norm']*100:.2f}% ({pl_z3_test['arc_gain_pp']:+.2f}) | "
            f"OBQA={pl_z3_test['openbookqa_test']['acc_norm']*100:.2f}% ({pl_z3_test['obqa_gain_pp']:+.2f}) | "
            f"WG={pl_z3_test['wg_delta_pp']:+.2f} | PIQA={pl_z3_test['piqa_delta_pp']:+.2f} | "
            f"TestPPL={pl_z3_test['test_ppl_rel_delta_pct']:+.2f}% | rel_d={pl_z3_test['mean_rel_delta']:.4f}",
            flush=True,
        )

        per_seed_results[str(seed)]["three_zone_pure_id"] = {
            "b3_dev_sweep": b3_z3_sweep,
            "b3_dev_selected": b3_z3_best,
            "b3_dev_feasible": b3_z3_feas,
            "b3_test_once": b3_z3_test,
            "plasmid_dev_sweep": pl_z3_sweep,
            "plasmid_dev_selected": pl_z3_best,
            "plasmid_dev_feasible": pl_z3_feas,
            "plasmid_test_once": pl_z3_test,
        }

    del canon_host_b
    _free_cuda()
    phase3b_elapsed = round(time.time() - t_p3b, 2)

    # =========================================================================
    # PHASE 4: PER-SEED & 3-SEED CLUSTERED PAIRED BOOTSTRAP + EXACT McNEMAR
    # =========================================================================
    print("\n--- PHASE 4: Per-Seed & 3-Seed Clustered Paired Bootstrap + Exact McNemar ---", flush=True)
    icl_arc_items = list(icl_arc_full["item_correct_norm"])
    icl_obqa_items = list(icl_obqa_full["item_correct_norm"])

    per_seed_boot: Dict[str, Any] = {}
    for seed in seeds:
        sb_arc: Dict[str, Any] = {}
        sb_obqa: Dict[str, Any] = {}
        pairs_s = [
            ("plasmid_diag_minus_base", test_items["plasmid_diag"][seed]["arc"], base_b_arc_items, test_items["plasmid_diag"][seed]["obqa"], base_b_obqa_items),
            ("b3_diag_minus_base", test_items["b3_diag"][seed]["arc"], base_b_arc_items, test_items["b3_diag"][seed]["obqa"], base_b_obqa_items),
            ("plasmid_diag_minus_b3_diag", test_items["plasmid_diag"][seed]["arc"], test_items["b3_diag"][seed]["arc"], test_items["plasmid_diag"][seed]["obqa"], test_items["b3_diag"][seed]["obqa"]),
            ("plasmid_3zone_minus_base", test_items["plasmid_3zone"][seed]["arc"], base_b_arc_items, test_items["plasmid_3zone"][seed]["obqa"], base_b_obqa_items),
            ("b3_3zone_minus_base", test_items["b3_3zone"][seed]["arc"], base_b_arc_items, test_items["b3_3zone"][seed]["obqa"], base_b_obqa_items),
            ("plasmid_3zone_minus_b3_3zone", test_items["plasmid_3zone"][seed]["arc"], test_items["b3_3zone"][seed]["arc"], test_items["plasmid_3zone"][seed]["obqa"], test_items["b3_3zone"][seed]["obqa"]),
            ("plasmid_3zone_minus_plasmid_diag", test_items["plasmid_3zone"][seed]["arc"], test_items["plasmid_diag"][seed]["arc"], test_items["plasmid_3zone"][seed]["obqa"], test_items["plasmid_diag"][seed]["obqa"]),
            ("plasmid_3zone_minus_b4_6matched", test_items["plasmid_3zone"][seed]["arc"], test_items["b4_6matched"][seed]["arc"], test_items["plasmid_3zone"][seed]["obqa"], test_items["b4_6matched"][seed]["obqa"]),
            ("plasmid_3zone_minus_b4_full64", test_items["plasmid_3zone"][seed]["arc"], test_items["b4_full64"][seed]["arc"], test_items["plasmid_3zone"][seed]["obqa"], test_items["b4_full64"][seed]["obqa"]),
            ("b4_6matched_minus_base", test_items["b4_6matched"][seed]["arc"], base_b_arc_items, test_items["b4_6matched"][seed]["obqa"], base_b_obqa_items),
            ("b4_full64_minus_base", test_items["b4_full64"][seed]["arc"], base_b_arc_items, test_items["b4_full64"][seed]["obqa"], base_b_obqa_items),
        ]
        for tag, a_arc, b_arc, a_obqa, b_obqa in pairs_s:
            sb_arc[tag] = paired_bootstrap_ci_and_mcnemar(a_arc, b_arc, n_boot=args.n_bootstrap, seed=seed)
            sb_obqa[tag] = paired_bootstrap_ci_and_mcnemar(a_obqa, b_obqa, n_boot=args.n_bootstrap, seed=seed)
            r = sb_arc[tag]
            print(
                f"  [s={seed}] ARC {tag:34s}: {r['diff_pp']:+6.2f} pp  95% CI [{r['ci95_low_pp']:+6.2f}, {r['ci95_high_pp']:+6.2f}] | "
                f"disc=({r['n_a_only']}/{r['n_b_only']}) | McNemar p={r['mcnemar_exact_p']:.3e}",
                flush=True,
            )
        per_seed_boot[str(seed)] = {"arc": sb_arc, "obqa": sb_obqa}

    base_arc_rep = [base_b_arc_items for _ in seeds]
    base_obqa_rep = [base_b_obqa_items for _ in seeds]
    icl_arc_rep = [icl_arc_items for _ in seeds]
    icl_obqa_rep = [icl_obqa_items for _ in seeds]

    clustered_3seed_boot = {"arc": {}, "obqa": {}}
    for bench, base_rep, icl_rep in (("arc", base_arc_rep, icl_arc_rep), ("obqa", base_obqa_rep, icl_obqa_rep)):
        seq = lambda k: [test_items[k][s][bench] for s in seeds]
        for tag, a_seq, b_seq in [
            ("plasmid_diag_minus_base", seq("plasmid_diag"), base_rep),
            ("b3_diag_minus_base", seq("b3_diag"), base_rep),
            ("plasmid_diag_minus_b3_diag", seq("plasmid_diag"), seq("b3_diag")),
            ("plasmid_3zone_minus_base", seq("plasmid_3zone"), base_rep),
            ("b3_3zone_minus_base", seq("b3_3zone"), base_rep),
            ("plasmid_3zone_minus_b3_3zone", seq("plasmid_3zone"), seq("b3_3zone")),
            ("plasmid_3zone_minus_plasmid_diag", seq("plasmid_3zone"), seq("plasmid_diag")),
            ("plasmid_3zone_minus_b4_6matched", seq("plasmid_3zone"), seq("b4_6matched")),
            ("plasmid_3zone_minus_b4_full64", seq("plasmid_3zone"), seq("b4_full64")),
            ("plasmid_3zone_minus_icl_5shot", seq("plasmid_3zone"), icl_rep),
            ("b4_6matched_minus_base", seq("b4_6matched"), base_rep),
            ("b4_full64_minus_base", seq("b4_full64"), base_rep),
            ("icl_5shot_minus_base", icl_rep, base_rep),
        ]:
            clustered_3seed_boot[bench][tag] = paired_bootstrap_clustered_seeds(
                a_seq, b_seq, n_resamples=args.n_bootstrap, seed=42
            )

    def _agg_test_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "arc_gain_pp": _mean_std([r["arc_gain_pp"] for r in rows]),
            "obqa_gain_pp": _mean_std([r["obqa_gain_pp"] for r in rows]),
            "wg_delta_pp": _mean_std([r["wg_delta_pp"] for r in rows]),
            "piqa_delta_pp": _mean_std([r["piqa_delta_pp"] for r in rows]),
            "test_ppl_rel_delta_pct": _mean_std([r["test_ppl_rel_delta_pct"] for r in rows]),
        }

    agg_summary = {
        "donor_lora": {
            "arc_gain_pp": _mean_std([per_seed_results[str(s)]["donor"]["arc_gain_pp"] for s in seeds]),
            "obqa_gain_pp": _mean_std([per_seed_results[str(s)]["donor"]["obqa_gain_pp"] for s in seeds]),
        },
        "b4_ssm_6matched_5step": {
            "trainable_params": per_seed_results[str(seeds[0])]["b4_ssm_lora"]["b4_ssm_6matched_5step"]["meta"]["trainable_params"],
            "elapsed_sec": _mean_std([per_seed_results[str(s)]["b4_ssm_lora"]["b4_ssm_6matched_5step"]["meta"]["elapsed_sec"] for s in seeds]),
            **_agg_test_rows([per_seed_results[str(s)]["b4_ssm_lora"]["b4_ssm_6matched_5step"]["test_once"] for s in seeds]),
        },
        "b4_ssm_full64_5step": {
            "trainable_params": per_seed_results[str(seeds[0])]["b4_ssm_lora"]["b4_ssm_full64_5step"]["meta"]["trainable_params"],
            "elapsed_sec": _mean_std([per_seed_results[str(s)]["b4_ssm_lora"]["b4_ssm_full64_5step"]["meta"]["elapsed_sec"] for s in seeds]),
            **_agg_test_rows([per_seed_results[str(s)]["b4_ssm_lora"]["b4_ssm_full64_5step"]["test_once"] for s in seeds]),
        },
        "b3_diag": {
            "selected_alphas": [per_seed_results[str(s)]["diag"]["b3_dev_selected"]["alpha"] for s in seeds],
            **_agg_test_rows([per_seed_results[str(s)]["diag"]["b3_test_once"] for s in seeds]),
        },
        "plasmid_diag": {
            "selected_configs": [
                {
                    "seed": s,
                    "noise_mode": per_seed_results[str(s)]["diag"]["plasmid_dev_selected"]["noise_mode"],
                    "alpha": per_seed_results[str(s)]["diag"]["plasmid_dev_selected"]["alpha"],
                    "mean_rel_delta": per_seed_results[str(s)]["diag"]["plasmid_test_once"]["mean_rel_delta"],
                }
                for s in seeds
            ],
            **_agg_test_rows([per_seed_results[str(s)]["diag"]["plasmid_test_once"] for s in seeds]),
        },
        "b3_3zone_pure_id": {
            "selected_alphas": [per_seed_results[str(s)]["three_zone_pure_id"]["b3_dev_selected"]["alpha"] for s in seeds],
            **_agg_test_rows([per_seed_results[str(s)]["three_zone_pure_id"]["b3_test_once"] for s in seeds]),
        },
        "plasmid_3zone_pure_id": {
            "selected_configs": [
                {
                    "seed": s,
                    "noise_mode": per_seed_results[str(s)]["three_zone_pure_id"]["plasmid_dev_selected"]["noise_mode"],
                    "alpha": per_seed_results[str(s)]["three_zone_pure_id"]["plasmid_dev_selected"]["alpha"],
                    "mean_rel_delta": per_seed_results[str(s)]["three_zone_pure_id"]["plasmid_test_once"]["mean_rel_delta"],
                }
                for s in seeds
            ],
            **_agg_test_rows([per_seed_results[str(s)]["three_zone_pure_id"]["plasmid_test_once"] for s in seeds]),
        },
        "clustered_3seed_bootstrap": clustered_3seed_boot,
    }

    print("\n================ 3-SEED FALCON-MAMBA AGGREGATE SUMMARY (Zero Test Peeking) ================", flush=True)
    for label, key in [
        ("B4 SSM 6-matched (5-step)", "b4_ssm_6matched_5step"),
        ("B4 SSM full-64L (5-step)", "b4_ssm_full64_5step"),
        ("B3 (diag)", "b3_diag"),
        ("Plasmid (diag)", "plasmid_diag"),
        ("B3 (3-Zone Pure-ID)", "b3_3zone_pure_id"),
        ("Plasmid (3-Zone Pure-ID)", "plasmid_3zone_pure_id"),
    ]:
        ag = agg_summary[key]
        print(
            f"  {label:28s} | ARC={ag['arc_gain_pp']['mean']:+.2f} ± {ag['arc_gain_pp']['std']:.2f} pp | "
            f"OBQA={ag['obqa_gain_pp']['mean']:+.2f} ± {ag['obqa_gain_pp']['std']:.2f} pp | "
            f"WG={ag['wg_delta_pp']['mean']:+.2f} | PIQA={ag['piqa_delta_pp']['mean']:+.2f} | "
            f"TestPPL={ag['test_ppl_rel_delta_pct']['mean']:+.2f}%",
            flush=True,
        )
    for bench in ("arc", "obqa"):
        for tag, r in clustered_3seed_boot[bench].items():
            print(
                f"  [3-Seed Clustered {bench.upper():4s}] {tag:34s}: {r['mean_diff_pp']:+6.2f} pp  "
                f"95% CI [{r['ci95_low_pp']:+6.2f}, {r['ci95_high_pp']:+6.2f}] | p={r['bootstrap_p_two_sided']:.4f}",
                flush=True,
            )

    headline_summary = {
        "seeds": seeds,
        "b3_alphas": b3_alphas,
        "plasmid_alphas": plasmid_alphas,
        "matched_layer_map_llama_to_mamba": {str(k): int(v) for k, v in matched_layer_map.items()},
        "three_zone_fp32_invariance": z3_inv_metrics,
        "base_host_b": {
            "arc_acc_norm": base_arc_acc,
            "obqa_acc_norm": base_obqa_acc,
            "wg_acc": base_wg_acc,
            "piqa_acc_norm": base_piqa_acc,
            "test_ppl": round(base_b_test_ppl, 4),
        },
        "icl_5shot": {
            "arc_gain_pp": icl_5shot_summary["arc_gain_pp"],
            "obqa_gain_pp": icl_5shot_summary["obqa_gain_pp"],
        },
        "aggregate_3seed": {
            k: agg_summary[k]
            for k in (
                "donor_lora",
                "b4_ssm_6matched_5step",
                "b4_ssm_full64_5step",
                "b3_diag",
                "plasmid_diag",
                "b3_3zone_pure_id",
                "plasmid_3zone_pure_id",
            )
        },
        "clustered_3seed_bootstrap_arc": clustered_3seed_boot["arc"],
        "clustered_3seed_bootstrap_obqa": clustered_3seed_boot["obqa"],
    }

    payload: Dict[str, Any] = {
        "run_id": run_id,
        "seeds": seeds,
        "b3_alphas": b3_alphas,
        "plasmid_alphas": plasmid_alphas,
        "target_layers_a": target_layers_a,
        "matched_layer_map": {str(k): int(v) for k, v in matched_layer_map.items()},
        "models": {
            "donor_a": args.model_a,
            "host_b": args.model_b,
            "donor_layers": n_layers_a,
            "host_layers": n_layers_b,
            "d_model": d_model,
            "host_b_orig_tie_word_embeddings": orig_tie_word_embeddings,
            "host_b_orig_tied_ptr": orig_tied_ptr,
        },
        "wikitext_config": {
            "seq_len": int(args.wikitext_seq_len),
            "dev_chunks": len(wt_dev_chunks),
            "test_chunks": len(wt_test_chunks),
            "batch_size": int(args.wikitext_batch_size),
            "dev_ppl_cap_pct": float(args.dev_ppl_cap_pct),
        },
        "base_donor_a": {
            "dev": base_a_dev,
            "arc_challenge_test": base_a_arc,
            "openbookqa_test": base_a_obqa,
        },
        "base_host_b": {
            "dev": base_b_dev,
            "dev_wikitext_ppl": round(base_b_dev_ppl, 4),
            "test_wikitext_ppl": round(base_b_test_ppl, 4),
            "arc_challenge_test": _strip_item_arrays(base_b_arc_full),
            "openbookqa_test": _strip_item_arrays(base_b_obqa_full),
            "winogrande_val": _strip_item_arrays(base_b_wg),
            "piqa_val": _strip_item_arrays(base_b_piqa),
            "folded_bf16_alpha0_dev": folded_base_dev,
            "folded_bf16_alpha0_dev_ppl": round(folded_base_dev_ppl, 4),
            "canon_3zone_bf16_alpha0_dev": canon_base_dev,
            "canon_3zone_bf16_alpha0_dev_ppl": round(canon_base_dev_ppl, 4),
        },
        "icl_5shot_host_b": icl_5shot_summary,
        "phase1_atlas_and_geometry": {
            "cka_matrix_32x64_norm": cka_matrix_norm,
            "cka_matrix_32x64_out": cka_matrix_out,
            "cka_peak_per_llama_layer": cka_peak_per_llama_layer,
            "target_candidate_diagnostics": target_candidate_diagnostics,
            "per_layer_geometry": per_layer_geometry,
            "three_zone_defs": zone_defs_summary,
            "three_zone_fold_info": z3_fold_info,
            "three_zone_fp32_invariance": z3_inv_metrics,
            "elapsed_sec": phase1_elapsed,
        },
        "phase2_elapsed_sec": phase2_elapsed,
        "phase3a_elapsed_sec": phase3a_elapsed,
        "phase3b_elapsed_sec": phase3b_elapsed,
        "per_seed_results": per_seed_results,
        "per_seed_paired_bootstrap": per_seed_boot,
        "aggregate_3seed_summary": agg_summary,
        "headline_summary": headline_summary,
        "total_elapsed_sec": round(time.time() - t_global, 2),
    }

    out_path = Path(args.results_dir) / f"mamba_cross_arch_7b_{run_id}.json"
    save_json_artifact(payload, out_path)
    print(f"\n[DONE] Saved Option 1 3-Seed Falcon-Mamba Lock-In artifact to {out_path} ({payload['total_elapsed_sec']}s)", flush=True)
    print("HEADLINE SUMMARY:\n" + json.dumps(headline_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
