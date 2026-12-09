from __future__ import annotations

from typing import Any, Dict, List, Optional


def evaluate_gate3_verdict(
    mean_global_cos: float,
    mean_local_cos: float,
    mean_drift: float,
    middle60_global_cos: Optional[float] = None,
    tier0_max_logit_diff: Optional[float] = None,
    lmc_barrier_drop_pct: Optional[float] = None,
    depth_drift: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """
    Applies the Section 6 Gate 3 Verdict Matrix deterministically.
    Pure Python (no PyTorch dependency) so kill-gates can be audited & unit-tested offline.
    """
    reasons: List[str] = []
    mid_cos = middle60_global_cos if middle60_global_cos is not None else mean_global_cos

    if tier0_max_logit_diff is not None and tier0_max_logit_diff > 1e-3:
        return {
            "status": "HARD_KILL_BUG",
            "recommended_next": "Fix folding/rotation invariance bug before running Gate 3/4.",
            "reasons": [f"Tier 0 max logit diff {tier0_max_logit_diff:.4e} > 1e-3"],
        }

    # Check if drift is concentrated at 1-2 phase boundaries vs uniform across depth
    spike_concentrated = False
    if depth_drift and len(depth_drift) >= 4:
        vals = sorted([float(x[2]) for x in depth_drift], reverse=True)
        top2 = sum(vals[:2]) / 2.0
        rest = sum(vals[2:]) / max(len(vals) - 2, 1)
        if rest < 0.15 and top2 > 0.25:
            spike_concentrated = True

    if mid_cos > 0.75 and mean_drift < 0.15:
        status = "BREAKTHROUGH_GLOBAL_R_HOLDS"
        reasons.append(f"Middle-60% global cosine {mid_cos:.4f} > 0.75")
        reasons.append(f"Mean rotational depth drift {mean_drift:.4f} < 0.15")
        if lmc_barrier_drop_pct is not None and lmc_barrier_drop_pct >= 20.0:
            reasons.append(f"Tier 1 LMC barrier dropped {lmc_barrier_drop_pct:.1f}% (>=20%)")
        next_step = "Proceed to Gate 4 using global R (and compare against local_affine)."
    elif (0.45 <= mid_cos <= 0.75) or spike_concentrated or (
        lmc_barrier_drop_pct is not None and 5.0 <= lmc_barrier_drop_pct < 20.0
    ):
        status = "PIECEWISE_BLOCK_SIGNAL"
        reasons.append(f"Global cosine {mid_cos:.4f} (local {mean_local_cos:.4f}), mean drift {mean_drift:.4f}")
        if spike_concentrated:
            reasons.append("Depth drift concentrates at 1-2 layer boundaries.")
        next_step = "Use piecewise-constant blocks (R_early, R_mid, R_late) and per_layer_affine maps in Gate 4."
    elif mid_cos < 0.45 and mean_local_cos > 0.80:
        status = "HARD_KILL_GLOBAL_R_FAILS"
        reasons.append(
            f"Global cosine {mid_cos:.4f} < 0.45 while local R_l cosine {mean_local_cos:.4f} > 0.80."
        )
        if mean_drift > 0.35:
            reasons.append(f"Uniformly high depth drift {mean_drift:.4f} > 0.35.")
        next_step = "Abandon single global R; evaluate piecewise blocks and proceed to Gate 4 with per_layer_affine maps."
    elif mean_drift > 0.35:
        status = "HARD_KILL_GLOBAL_R_FAILS"
        reasons.append(f"Mean rotational depth drift {mean_drift:.4f} > 0.35.")
        next_step = "Proceed to Gate 4 with per_layer_affine maps and inspect R^2 heatmap."
    else:
        status = "INCONCLUSIVE_WEAK_ALIGNMENT"
        reasons.append(
            f"Both global ({mid_cos:.4f}) and local ({mean_local_cos:.4f}) cosine below strong thresholds."
        )
        next_step = "Verify tokenizer padding side ('right'), last-token index math, and R^2 diagonal ridge."

    return {
        "status": status,
        "recommended_next": next_step,
        "reasons": reasons,
    }


def evaluate_gate4_verdict(
    tier: str,
    base_b_acc: float,
    donor_a_base_acc: float,
    donor_a_lora_acc: float,
    sweep_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Applies the Section 6 Gate 4 Verdict Matrix across an alpha-sweep.
    Each entry in sweep_rows has keys: alpha, accuracy, ppl, delta_ppl_pct.
    """
    donor_gain = max(donor_a_lora_acc - donor_a_base_acc, 1e-6)
    nonzero_rows = [r for r in sweep_rows if float(r.get("alpha", 0.0)) > 0.0]
    if not nonzero_rows:
        return {
            "status": "NO_NONZERO_ALPHA_EVALUATED",
            "best_alpha": None,
            "best_accuracy": base_b_acc,
            "best_gain_pp": 0.0,
            "recovery_ratio": 0.0,
            "delta_ppl_pct_at_best": 0.0,
            "recommended_next": "Run alpha sweep with positive alpha values.",
        }

    # Prefer rows with acceptable perplexity (<20% for tier2, <5% for tier0) when choosing best alpha
    ppl_cap = 5.0 if tier == "tier0_twin" else 20.0
    safe_rows = [r for r in nonzero_rows if float(r["delta_ppl_pct"]) <= ppl_cap]
    pool = safe_rows if safe_rows else nonzero_rows
    best = max(pool, key=lambda r: float(r["accuracy"]))

    best_acc = float(best["accuracy"])
    best_gain = best_acc - base_b_acc
    best_gain_pp = best_gain * 100.0
    recovery_ratio = best_gain / donor_gain
    best_dppl = float(best["delta_ppl_pct"])

    if tier == "tier0_twin":
        if recovery_ratio >= 0.98 and best_dppl <= 2.0:
            status = "BREAKTHROUGH_TIER0_PARITY"
            next_step = "Tier 0 control passed! Proceed to Tier 1 / Tier 2."
        elif recovery_ratio >= 0.95 and best_dppl <= 5.0:
            status = "PASS_TIER0_CONTROL"
            next_step = "Tier 0 control passed within tolerance; proceed to Tier 2."
        else:
            status = "HARD_KILL_PIPELINE_BUG"
            next_step = "Tier 0 recovery < 95% of Donor A gain—debug hooks, folding, or transcoder projection before Tier 2."
    else:
        if recovery_ratio >= 0.40 and best_dppl < 10.0 and best_gain_pp >= 10.0:
            status = "BREAKTHROUGH_ZERO_SHOT_TRANSFER"
            next_step = "Zero-shot cross-model plasmid transfer confirmed! Run Task 4.2 fact stretch test & Theta-3B roundtrip."
        elif best_gain_pp >= 15.0 and best_dppl < 10.0:
            status = "PARTIAL_SIGNAL_DIAGNOSTIC_GOLD"
            next_step = "Inspect layer ablation (middle vs final 3 layers) and run Fast-Absorption Distillation fallback."
        elif best_gain_pp < 10.0 or all(float(r["delta_ppl_pct"]) > 20.0 for r in nonzero_rows if (float(r["accuracy"]) - base_b_acc) * 100.0 >= 10.0):
            status = "HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER"
            next_step = "Trigger mandatory Fast-Absorption Distillation Check (50-step unlabeled teacher LoRA vs supervised LoRA)."
        else:
            status = "MARGINAL_SIGNAL"
            next_step = "Run layer ablation and Fast-Absorption Distillation Check."

    return {
        "status": status,
        "best_alpha": float(best["alpha"]),
        "best_accuracy": round(best_acc, 4),
        "best_gain_pp": round(best_gain_pp, 2),
        "recovery_ratio": round(recovery_ratio, 4),
        "delta_ppl_pct_at_best": round(best_dppl, 2),
        "recommended_next": next_step,
    }
