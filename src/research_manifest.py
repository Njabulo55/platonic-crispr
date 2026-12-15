"""
Phase 0 Research Infrastructure: Reproducible Experiment Manifests, Leakage Audits,
Statistical Rigor (Paired/Cluster Bootstrap, Exact McNemar, Holm-Bonferroni, MDE),
A1-vs-A2 Determinism Gates, Out-of-Fold Zone Residuals, and Experiment Registry.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tracemalloc
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. Cryptographic Hashing, Git Provenance & Reproducible Experiment Manifests
# =============================================================================

def sha256_canonical_json(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of any JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: str | Path) -> Optional[str]:
    """Return SHA-256 hex digest of a file, or None if missing."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_provenance(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Capture git commit, branch, and dirty state without raising if git is unavailable."""
    out: Dict[str, Any] = {"commit": "unknown", "branch": "unknown", "dirty": None}
    try:
        out["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        out["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        out["dirty"] = bool(status)
    except Exception:
        pass
    return out


def collect_software_hardware_env() -> Dict[str, Any]:
    """Collect Python, OS, CPU/GPU, and ML library versions for full reproducibility."""
    versions: Dict[str, Optional[str]] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": str(os.cpu_count() or 0),
    }
    for mod_name in ("torch", "transformers", "peft", "datasets", "accelerate", "numpy", "scipy", "sklearn"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            versions[mod_name] = None

    gpu_info: Dict[str, Any] = {"cuda_available": False, "device_count": 0, "devices": []}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info["cuda_available"] = True
            gpu_info["cuda_version"] = torch.version.cuda
            gpu_info["device_count"] = int(torch.cuda.device_count())
            for i in range(gpu_info["device_count"]):
                props = torch.cuda.get_device_properties(i)
                gpu_info["devices"].append(
                    {
                        "index": i,
                        "name": str(props.name),
                        "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
                        "sm": f"{props.major}.{props.minor}",
                    }
                )
    except Exception:
        pass

    return {"versions": versions, "hardware": gpu_info}


def compute_dataset_split_hashes(splits: Dict[str, Sequence[Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute item counts and canonical SHA-256 digests for every dataset split."""
    summary: Dict[str, Dict[str, Any]] = {}
    for name, items in sorted(splits.items()):
        seq = list(items)
        summary[name] = {
            "count": len(seq),
            "sha256": sha256_canonical_json(seq),
        }
    return summary


def build_experiment_manifest(
    *,
    experiment_name: str,
    phase: str,
    run_id: str,
    config: Dict[str, Any],
    seeds: Sequence[int],
    models: Optional[Dict[str, Any]] = None,
    datasets: Optional[Dict[str, Any]] = None,
    precision: Optional[Dict[str, Any]] = None,
    budgets: Optional[Dict[str, Any]] = None,
    calibration_provenance: Optional[Dict[str, Any]] = None,
    selection_policy: Optional[Dict[str, Any]] = None,
    preregistration: Optional[Dict[str, Any]] = None,
    wall_time_sec: Optional[float] = None,
    peak_memory_mb: Optional[float] = None,
    compute_estimate: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Construct a standardized, machine-readable experiment manifest covering every
    provenance field mandated by Phase 0 of the Platonic CRISPR research program.
    """
    env = collect_software_hardware_env()
    return {
        "schema_version": "platonic_crispr_manifest_v1",
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "experiment_name": experiment_name,
        "phase": phase,
        "run_id": run_id,
        "git": get_git_provenance(),
        "config": config,
        "config_sha256": sha256_canonical_json(config),
        "seeds": [int(s) for s in seeds],
        "models": models or {},
        "datasets": datasets or {},
        "precision": precision or {"dtype": "float32", "deterministic_flags": True},
        "budgets": budgets or {},
        "calibration_provenance": calibration_provenance or {},
        "selection_policy": selection_policy or {},
        "preregistration": preregistration or {},
        "environment": env,
        "resources": {
            "wall_time_sec": round(float(wall_time_sec), 3) if wall_time_sec is not None else None,
            "peak_memory_mb": round(float(peak_memory_mb), 2) if peak_memory_mb is not None else None,
            "compute_estimate": compute_estimate or {},
        },
    }


# =============================================================================
# 2. Leakage Auditing (Exact, Normalized, and N-Gram Overlap)
# =============================================================================

def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(s).lower())).strip()


def _word_ngrams(text: str, n: int) -> set[Tuple[str, ...]]:
    toks = _norm_text(text).split()
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def audit_dataset_leakage(
    splits: Dict[str, Sequence[str]],
    ngram_size: int = 8,
    fail_on_exact_overlap: bool = True,
) -> Dict[str, Any]:
    """
    Audit pairwise leakage across named text splits (e.g. train / dev / test / calibration):
      - Exact string matches
      - Lowercase alphanumeric normalized matches
      - Word n-gram collisions (default 8-gram) for paraphrase/near-duplicate warning
    """
    names = sorted(splits.keys())
    raw_sets = {k: set(str(x) for x in splits[k]) for k in names}
    norm_sets = {k: {_norm_text(x) for x in splits[k] if _norm_text(x)} for k in names}
    ngram_sets = {k: set().union(*(_word_ngrams(x, ngram_size) for x in splits[k])) if splits[k] else set() for k in names}

    pairs: Dict[str, Dict[str, Any]] = {}
    any_exact_or_norm = False
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            exact_ov = raw_sets[a] & raw_sets[b]
            norm_ov = norm_sets[a] & norm_sets[b]
            ng_ov = ngram_sets[a] & ngram_sets[b]
            if exact_ov or norm_ov:
                any_exact_or_norm = True
            pairs[f"{a}__vs__{b}"] = {
                "exact_overlap": len(exact_ov),
                "normalized_overlap": len(norm_ov),
                f"ngram{ngram_size}_overlap": len(ng_ov),
                "sample_normalized_collisions": sorted(norm_ov)[:5],
            }

    report = {
        "splits": {k: {"total": len(splits[k]), "unique_raw": len(raw_sets[k]), "unique_norm": len(norm_sets[k])} for k in names},
        "pairwise": pairs,
        "clean_exact_and_normalized": not any_exact_or_norm,
    }
    if fail_on_exact_overlap and any_exact_or_norm:
        raise ValueError(f"Dataset split leakage detected: {json.dumps(pairs, indent=2)}")
    return report


# =============================================================================
# 3. Statistical Rigor: Exact McNemar, Paired/Cluster Bootstrap, Holm, MDE
# =============================================================================

def exact_mcnemar_test(y_a: Sequence[int], y_b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant binary pairs."""
    if len(y_a) != len(y_b) or len(y_a) == 0:
        raise ValueError(f"Expected non-empty equal-length sequences, got {len(y_a)} vs {len(y_b)}")
    n_10 = sum(1 for a, b in zip(y_a, y_b) if int(a) == 1 and int(b) == 0)
    n_01 = sum(1 for a, b in zip(y_a, y_b) if int(a) == 0 and int(b) == 1)
    n_disc = n_10 + n_01
    if n_disc == 0:
        p = 1.0
    else:
        m = min(n_10, n_01)
        log_half = -float(n_disc) * math.log(2.0)
        tail = 0.0
        for i in range(m + 1):
            log_c = math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1)
            tail += math.exp(log_c + log_half)
        p = min(1.0, 2.0 * tail)
    return {
        "n_items": len(y_a),
        "n_a_only": int(n_10),
        "n_b_only": int(n_01),
        "discordant": int(n_disc),
        "discordance_rate": round(n_disc / len(y_a), 5),
        "mcnemar_exact_p": float(f"{p:.6e}"),
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """
    Paired nonparametric bootstrap CI for `mean(vals_a - vals_b) * scale`.
    Works on binary accuracy outcomes (`scale=100.0` for pp) or continuous margins (`scale=1.0`).
    """
    if len(vals_a) != len(vals_b) or len(vals_a) == 0:
        raise ValueError(f"Mismatched lengths: {len(vals_a)} vs {len(vals_b)}")
    n = len(vals_a)
    diffs = [(float(a) - float(b)) * scale for a, b in zip(vals_a, vals_b)]
    mean_diff = sum(diffs) / n
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / max(n - 1, 1)
    se = math.sqrt(var_diff / n)

    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        arr = np.asarray(diffs, dtype=np.float64)
        boots = np.empty(n_boot, dtype=np.float64)
        chunk = 2000
        for s in range(0, n_boot, chunk):
            m = min(chunk, n_boot - s)
            idx = rng.integers(0, n, size=(m, n))
            boots[s : s + m] = arr[idx].mean(axis=1)
        lo = float(np.percentile(boots, 100.0 * alpha / 2.0))
        hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
        # Two-sided bootstrap p-value
        p_boot = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
        p_boot = min(1.0, max(p_boot, 1.0 / (n_boot + 1)))
    except ImportError:
        rng_py = random.Random(seed)
        boots_list = sorted(
            sum(diffs[rng_py.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
        )
        lo = boots_list[int((alpha / 2.0) * (n_boot - 1))]
        hi = boots_list[int((1.0 - alpha / 2.0) * (n_boot - 1))]
        p_le = sum(1 for v in boots_list if v <= 0.0) / n_boot
        p_ge = sum(1 for v in boots_list if v >= 0.0) / n_boot
        p_boot = min(1.0, max(2.0 * min(p_le, p_ge), 1.0 / (n_boot + 1)))

    return {
        "n_items": int(n),
        "mean_a": round((sum(float(x) for x in vals_a) / n) * scale, 4),
        "mean_b": round((sum(float(x) for x in vals_b) / n) * scale, 4),
        "mean_diff": round(mean_diff, 4),
        "se_diff": round(se, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "alpha": alpha,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "bootstrap_p": float(f"{p_boot:.6e}"),
    }


def cluster_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    cluster_ids: Sequence[Any],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """
    Cluster-resampled paired bootstrap CI (clustering by noun, rule, or task family
    so repeated templates/paraphrases never inflate effective sample size).
    Also computes leave-one-cluster-out sensitivity bounds.
    """
    if not (len(vals_a) == len(vals_b) == len(cluster_ids)) or len(vals_a) == 0:
        raise ValueError("vals_a, vals_b, cluster_ids must be non-empty and equal length")
    groups: Dict[Any, List[float]] = {}
    for a, b, cid in zip(vals_a, vals_b, cluster_ids):
        groups.setdefault(cid, []).append((float(a) - float(b)) * scale)

    cluster_keys = sorted(groups.keys(), key=str)
    cluster_means = [sum(groups[k]) / len(groups[k]) for k in cluster_keys]
    n_c = len(cluster_means)
    grand_mean = sum(cluster_means) / n_c

    # Leave-one-cluster-out sensitivity
    if n_c > 1:
        total = sum(cluster_means)
        loco = [(total - cm) / (n_c - 1) for cm in cluster_means]
        loco_min, loco_max = min(loco), max(loco)
    else:
        loco_min = loco_max = grand_mean

    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        arr = np.asarray(cluster_means, dtype=np.float64)
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        boots = arr[idx].mean(axis=1)
        lo = float(np.percentile(boots, 100.0 * alpha / 2.0))
        hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    except ImportError:
        rng_py = random.Random(seed)
        boots_list = sorted(
            sum(cluster_means[rng_py.randrange(n_c)] for _ in range(n_c)) / n_c for _ in range(n_boot)
        )
        lo = boots_list[int((alpha / 2.0) * (n_boot - 1))]
        hi = boots_list[int((1.0 - alpha / 2.0) * (n_boot - 1))]

    return {
        "n_items": len(vals_a),
        "n_clusters": int(n_c),
        "cluster_mean_diff": round(grand_mean, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "leave_one_cluster_out_range": [round(loco_min, 4), round(loco_max, 4)],
    }


def holm_bonferroni_adjust(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down familywise error rate control to named contrasts."""
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank, (name, raw_p) in enumerate(items):
        adj_p = min(1.0, raw_p * (m - rank))
        running_max = max(running_max, adj_p)
        adjusted[name] = {
            "raw_p": float(f"{raw_p:.6e}"),
            "holm_p": float(f"{running_max:.6e}"),
            "reject_at_alpha": bool(running_max < alpha),
        }
    return adjusted


def compute_paired_mde(
    discordance_rate: float,
    n_items: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> Dict[str, float]:
    """
    Planning approximation for two-sided paired binary Minimum Detectable Effect (MDE):
      Var(d_i) <= p_disc,  MDE ≈ (z_{1-alpha/2} + z_power) * sqrt(p_disc / n_items)
    Also returns required n for a 3pp effect following README Section VIII.
    """
    from statistics import NormalDist

    nd = NormalDist()
    z_a = nd.inv_cdf(1.0 - alpha / 2.0)
    z_b = nd.inv_cdf(power)
    mult = z_a + z_b
    p = max(1e-6, min(1.0, float(discordance_rate)))
    mde = mult * math.sqrt(p / max(int(n_items), 1))
    delta_ref = 0.03
    n_req_3pp = math.ceil((mult ** 2) * max(p - delta_ref ** 2, 1e-6) / (delta_ref ** 2))
    return {
        "n_items": int(n_items),
        "discordance_rate": round(p, 4),
        "mde_prob": round(mde, 4),
        "mde_pp": round(mde * 100.0, 2),
        "required_n_for_3pp": int(n_req_3pp),
    }


def compute_disagreement_sets(
    item_ids: Sequence[Any],
    correct_a: Sequence[int],
    correct_b: Sequence[int],
    margins_a: Optional[Sequence[float]] = None,
    margins_b: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Preserve per-item agreement/disagreement indices for forensic trace inspection."""
    both_right, a_only, b_only, both_wrong = [], [], [], []
    for i, (iid, a, b) in enumerate(zip(item_ids, correct_a, correct_b)):
        ai, bi = int(bool(a)), int(bool(b))
        if ai and bi:
            both_right.append(iid)
        elif ai and not bi:
            a_only.append(iid)
        elif not ai and bi:
            b_only.append(iid)
        else:
            both_wrong.append(iid)
    out: Dict[str, Any] = {
        "n_items": len(item_ids),
        "counts": {
            "both_right": len(both_right),
            "a_only": len(a_only),
            "b_only": len(b_only),
            "both_wrong": len(both_wrong),
        },
        "a_only_ids": a_only,
        "b_only_ids": b_only,
    }
    if margins_a is not None and margins_b is not None:
        diffs = [float(x) - float(y) for x, y in zip(margins_a, margins_b)]
        out["mean_margin_shift"] = round(sum(diffs) / max(len(diffs), 1), 5)
    return out


def verify_a1_a2_determinism(
    run_fn: Callable[[], Dict[str, Any]],
    compare_keys: Sequence[str],
    atol: float = 1e-7,
) -> Dict[str, Any]:
    """
    A1-vs-A2 determinism gate: execute identical baseline twice and verify exact agreement
    before trusting any A-vs-B treatment comparison.
    """
    r1 = run_fn()
    r2 = run_fn()
    max_abs_diff = 0.0
    mismatches: List[str] = []
    for k in compare_keys:
        v1, v2 = r1.get(k), r2.get(k)
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            diff = abs(float(v1) - float(v2))
            max_abs_diff = max(max_abs_diff, diff)
            if diff > atol:
                mismatches.append(f"{k}: {v1} != {v2} (diff={diff:.3e})")
        elif v1 != v2:
            mismatches.append(f"{k}: {v1!r} != {v2!r}")
    return {
        "passed": len(mismatches) == 0,
        "max_abs_diff": max_abs_diff,
        "mismatches": mismatches,
        "a1": {k: r1.get(k) for k in compare_keys},
        "a2": {k: r2.get(k) for k in compare_keys},
    }


# =============================================================================
# 4. Genuine K-Fold Out-of-Fold Pooled Zone Procrustes Residuals
# =============================================================================

def compute_oof_zone_residuals(
    zone_layers_a: Sequence[int],
    layer_map: Dict[int, int],
    h_a_by_layer: Dict[int, Any],
    h_b_by_layer: Dict[int, Any],
    s_in_by_layer: Optional[Dict[int, float]] = None,
    n_folds: int = 5,
    seed: int = 42,
    eval_layers_a: Optional[Sequence[int]] = None,
    estimate_scale_in_fold: bool = True,
) -> Tuple[Dict[int, Any], Dict[int, Dict[str, float]]]:
    """
    Computes genuine K-fold out-of-fold residuals for pooled multi-layer zone Procrustes
    rotations (resolving the Phase 0 methodological issue where in-sample zone residuals
    were previously labeled `oof_residual`).

    For each fold k:
      1. Fit pooled orthogonal rotation R_z^{(k)} on training anchors across all layers in `zone_layers_a`.
      2. Compute per-layer means mu_a^{(k)}, mu_b^{(k)} and (when `estimate_scale_in_fold=True`)
         median-RMS scale s_l^{(k)} strictly on the training fold `tr_idx` (zero fold leakage).
      3. Evaluate residuals E_l[val_idx] = (B_l[val_idx] - mu_b^{(k)}) @ R_z^{(k)} / s_l^{(k)} - (A_l[val_idx] - mu_a^{(k)})
         for every layer in `eval_layers_a` (defaults to `zone_layers_a`).
    """
    import torch
    import torch.nn.functional as F

    fit_layers = [int(l) for l in zone_layers_a]
    out_layers = [int(l) for l in (eval_layers_a if eval_layers_a is not None else fit_layers)]
    n_anchors = int(h_a_by_layer[fit_layers[0]].shape[0])
    d_model = int(h_a_by_layer[fit_layers[0]].shape[1])
    k_folds = max(2, min(int(n_folds), n_anchors))

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(n_anchors, generator=gen)
    folds = torch.chunk(perm, k_folds)

    oof_residuals: Dict[int, torch.Tensor] = {l: torch.zeros((n_anchors, d_model), dtype=torch.float32) for l in out_layers}
    oof_uhat: Dict[int, torch.Tensor] = {l: torch.zeros((n_anchors, d_model), dtype=torch.float32) for l in out_layers}

    with torch.no_grad():
        for f_idx in range(k_folds):
            val_idx = folds[f_idx]
            tr_idx = torch.cat([folds[j] for j in range(k_folds) if j != f_idx], dim=0)

            # Fit pooled orthogonal zone Procrustes R_z strictly on training fold
            # Minimize ||B_c @ R_z - A_c||_F^2 => SVD(B_c^T A_c) = U S V^T, R_z = U V^T
            cov = torch.zeros((d_model, d_model), dtype=torch.float32)
            mu_a_fold: Dict[int, torch.Tensor] = {}
            mu_b_fold: Dict[int, torch.Tensor] = {}
            s_fold: Dict[int, float] = {}
            for la in fit_layers:
                lb = int(layer_map[la])
                a_tr = h_a_by_layer[la][tr_idx].detach().cpu().float()
                b_tr = h_b_by_layer[lb][tr_idx].detach().cpu().float()
                ma = a_tr.mean(dim=0, keepdim=True)
                mb = b_tr.mean(dim=0, keepdim=True)
                mu_a_fold[la] = ma
                mu_b_fold[la] = mb
                ac = a_tr - ma
                bc = b_tr - mb
                if estimate_scale_in_fold or s_in_by_layer is None or la not in s_in_by_layer:
                    rms_a = float(ac.pow(2).mean(dim=-1).sqrt().median().item())
                    rms_b = float(bc.pow(2).mean(dim=-1).sqrt().median().item())
                    s_fold[la] = max(rms_b / max(rms_a, 1e-8), 1e-8)
                else:
                    s_fold[la] = max(float(s_in_by_layer[la]), 1e-8)
                cov += bc.T @ ac

            U, _, Vt = torch.linalg.svd(cov, full_matrices=False)
            R_z = (U @ Vt).contiguous()

            for la in out_layers:
                lb = int(layer_map[la])
                a_va = h_a_by_layer[la][val_idx].detach().cpu().float()
                b_va = h_b_by_layer[lb][val_idx].detach().cpu().float()
                if la not in mu_a_fold:
                    a_tr = h_a_by_layer[la][tr_idx].detach().cpu().float()
                    b_tr = h_b_by_layer[lb][tr_idx].detach().cpu().float()
                    mu_a_fold[la] = a_tr.mean(dim=0, keepdim=True)
                    mu_b_fold[la] = b_tr.mean(dim=0, keepdim=True)
                    if estimate_scale_in_fold or s_in_by_layer is None or la not in s_in_by_layer:
                        rms_a = float((a_tr - mu_a_fold[la]).pow(2).mean(dim=-1).sqrt().median().item())
                        rms_b = float((b_tr - mu_b_fold[la]).pow(2).mean(dim=-1).sqrt().median().item())
                        s_fold[la] = max(rms_b / max(rms_a, 1e-8), 1e-8)
                    else:
                        s_fold[la] = max(float(s_in_by_layer[la]), 1e-8)
                u_hat = ((b_va - mu_b_fold[la]) @ R_z) / s_fold[la]
                a_c = a_va - mu_a_fold[la]
                oof_uhat[la][val_idx] = u_hat
                oof_residuals[la][val_idx] = u_hat - a_c

    stats: Dict[int, Dict[str, float]] = {}
    for la in out_layers:
        a_all = h_a_by_layer[la].detach().cpu().float()
        a_c = a_all - a_all.mean(dim=0, keepdim=True)
        oof_cos = float(F.cosine_similarity(oof_uhat[la], a_c, dim=-1).mean().item())
        err_rms = float(oof_residuals[la].norm(dim=-1).mean().item())
        sig_rms = float(a_c.norm(dim=-1).mean().item())
        stats[la] = {
            "n_anchors": n_anchors,
            "n_folds": k_folds,
            "oof_zone_centered_cos": round(oof_cos, 4),
            "oof_zone_err_to_sig": round(err_rms / max(sig_rms, 1e-8), 4),
        }
    return oof_residuals, stats


# =============================================================================
# 5. Experiment Registry (Append-Only Ledger of Completed & Failed Runs)
# =============================================================================

class ExperimentRegistry:
    """Append-only JSONL registry of completed and failed experimental runs."""

    def __init__(self, registry_path: str | Path = REPO_ROOT / "results" / "experiment_registry.jsonl"):
        self.path = Path(registry_path)

    def record(
        self,
        *,
        run_id: str,
        phase: str,
        experiment: str,
        status: str,
        summary_metrics: Dict[str, Any],
        report_path: Optional[str] = None,
        notes: str = "",
        git_commit: Optional[str] = None,
    ) -> Dict[str, Any]:
        entry = {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "run_id": run_id,
            "phase": phase,
            "experiment": experiment,
            "status": status,  # "COMPLETED" | "FAILED" | "PILOT"
            "git_commit": git_commit or get_git_provenance()["commit"],
            "report_path": report_path,
            "summary_metrics": summary_metrics,
            "notes": notes,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=False) + "\n")
        return entry

    def load_all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
