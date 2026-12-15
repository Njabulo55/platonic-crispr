#!/usr/bin/env python3
"""
Phase 3 / Experiment 3 Runner: Causal Computational Interface & Reachable-Subspace Theory
=========================================================================================
Executes the 3-seed Phase 3 experimental program verifying:
  1. PSR Hankel rank obstruction across hosts + non-additive binary toggle obstruction.
  2. Prospective host-by-task transfer prediction (reachable-subspace loss_i(b) vs Procrustes
     cosine, CKA, alignment residual, base competence, intervention norm, ridge baseline) across
     heterogeneous architectures (Feedforward vs Recurrent SSM) and widths (d in {32, 48, 64}).
  3. Hard linear locality null-space projection (J_protected u = 0) collateral leakage check.
  4. Shared cross-host reachable subspace intersection A = sum w_i (I - Pi_i).
  5. Part IV Fatal Hidden-State Counterexample (u XOR b -> targeted observer rescue) and
     Actuation Failure -> targeted single-direction writable rescue.
  6. Teacher-Forced vs Autonomous Rollout exposure-shift path bound verification.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import generate_run_id, save_json_artifact
from src.phase3_causal_interface import (
    run_prospective_crossover_and_rescue_suite,
    run_psr_rank_obstruction_and_toggle_test,
)
from src.research_manifest import ExperimentRegistry, build_experiment_manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3 / Experiment 3: Causal Interface & Reachable-Subspace Suite")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--out_dir", type=str, default="results/phase3_causal_interface")
    args = p.parse_args()

    t0 = time.time()
    run_id = generate_run_id()
    print(f"================ PHASE 3 / EXP 3: CAUSAL INTERFACE & REACHABLE SUBSPACE ({run_id}) ================", flush=True)

    per_seed: Dict[str, Any] = {}
    for s in args.seeds:
        print(f"\n--- Seed {s} ---", flush=True)
        psr = run_psr_rank_obstruction_and_toggle_test(seed=s)
        suite = run_prospective_crossover_and_rescue_suite(seed=s)

        preds = suite["prospective_predictor_comparison"]
        co = suite["host_by_task_crossover"]
        hs = suite["hidden_state_counterexample_rescue"]
        ar = suite["actuation_failure_targeted_rescue"]
        print(
            f"  [PSR Obstruction] stack_rank={psr['psr_rank_obstruction']['stack_true_rank']} "
            f"| cert_lb={psr['psr_rank_obstruction']['certified_true_rank1_residual_lower_bound']} "
            f"| rejected={psr['psr_rank_obstruction']['shared_rank1_decoder_rejected']}",
            flush=True,
        )
        print(
            f"  [Prospective Spearman rho] ReachableRegLoss={preds['reachable_reg_loss (theory)']['spearman_rho']:+.4f} "
            f"| ProcrustesCos={preds['procrustes_cosine']['spearman_rho']:+.4f} "
            f"| CKA={preds['linear_cka']['spearman_rho']:+.4f} "
            f"| GeomOLS={preds['ordinary_geometry_regression_heldout']['spearman_rho']:+.4f}",
            flush=True,
        )
        print(
            f"  [Crossover] Host1(cos={co['Host1_HighCos_d32']['procrustes_cos']}): X={co['Host1_HighCos_d32']['Family_X_actual_success']}, Y={co['Host1_HighCos_d32']['Family_Y_actual_success']} "
            f"| Host2_SSM(cos={co['Host2_LowCos_SSM_d48']['procrustes_cos']}): X={co['Host2_LowCos_SSM_d48']['Family_X_actual_success']}, Y={co['Host2_LowCos_SSM_d48']['Family_Y_actual_success']} "
            f"| verified={co['crossover_verified']}",
            flush=True,
        )
        print(
            f"  [Rescues] HiddenBit: blind={hs['observer_blind_acc']} -> rescued={hs['observer_rescued_acc']} "
            f"| MissingActuator: before={ar['host4_family_X_before_acc']} -> after_1dir={ar['host4_task0_actual_success_after_1dir']} "
            f"| max_prot_leak={suite['hard_locality_max_protected_leak']}",
            flush=True,
        )
        per_seed[str(s)] = {"psr_and_toggle": psr, "crossover_and_rescue": suite}

    def _agg(getter):
        vals = [float(getter(per_seed[str(s)])) for s in args.seeds]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4), "per_seed": [round(v, 4) for v in vals]}

    aggregate = {
        "spearman_reachable_reg_loss": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["reachable_reg_loss (theory)"]["spearman_rho"]),
        "spearman_reachable_unreg_loss": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["reachable_unreg_loss (theory)"]["spearman_rho"]),
        "spearman_procrustes_cos": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["procrustes_cosine"]["spearman_rho"]),
        "spearman_linear_cka": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["linear_cka"]["spearman_rho"]),
        "spearman_geometry_ols": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["ordinary_geometry_regression_heldout"]["spearman_rho"]),
        "r2_reachable_reg_loss": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["reachable_reg_loss (theory)"]["linear_r2"]),
        "r2_procrustes_cos": _agg(lambda r: r["crossover_and_rescue"]["prospective_predictor_comparison"]["procrustes_cosine"]["linear_r2"]),
        "hidden_bit_blind_acc": _agg(lambda r: r["crossover_and_rescue"]["hidden_state_counterexample_rescue"]["observer_blind_acc"]),
        "hidden_bit_rescued_acc": _agg(lambda r: r["crossover_and_rescue"]["hidden_state_counterexample_rescue"]["observer_rescued_acc"]),
        "actuation_before_acc": _agg(lambda r: r["crossover_and_rescue"]["actuation_failure_targeted_rescue"]["host4_family_X_before_acc"]),
        "actuation_rescued_acc": _agg(lambda r: r["crossover_and_rescue"]["actuation_failure_targeted_rescue"]["host4_task0_actual_success_after_1dir"]),
        "max_protected_leak_norm": _agg(lambda r: r["crossover_and_rescue"]["hard_locality_max_protected_leak"]),
        "all_seeds_crossover_verified": all(per_seed[str(s)]["crossover_and_rescue"]["host_by_task_crossover"]["crossover_verified"] for s in args.seeds),
    }

    wall = time.time() - t0
    manifest = build_experiment_manifest(
        experiment_name="phase3_causal_interface",
        phase="Phase 3",
        run_id=run_id,
        config=vars(args),
        seeds=args.seeds,
        preregistration={
            "primary_hypothesis": "Reachable-subspace loss_i(b) estimated strictly from task-independent finite-difference probes prospectively predicts unseen-task transfer success and host-by-task crossovers better than Procrustes cosine, CKA, and geometry regression; targeted observer and actuator rescues reverse predicted failures.",
        },
        wall_time_sec=wall,
    )
    report = {"manifest": manifest, "aggregate": aggregate, "per_seed": per_seed}
    out_path = save_json_artifact(report, Path(args.out_dir) / f"phase3_causal_interface_{run_id}.json")
    ExperimentRegistry().record(
        run_id=run_id,
        phase="Phase 3",
        experiment="phase3_causal_interface",
        status="COMPLETED",
        summary_metrics={
            "spearman_reachable_reg": aggregate["spearman_reachable_reg_loss"]["mean"],
            "spearman_procrustes": aggregate["spearman_procrustes_cos"]["mean"],
            "spearman_cka": aggregate["spearman_linear_cka"]["mean"],
            "crossover_verified": aggregate["all_seeds_crossover_verified"],
            "hidden_bit_rescue": f"{aggregate['hidden_bit_blind_acc']['mean']} -> {aggregate['hidden_bit_rescued_acc']['mean']}",
            "actuation_rescue": f"{aggregate['actuation_before_acc']['mean']} -> {aggregate['actuation_rescued_acc']['mean']}",
        },
        report_path=str(out_path.resolve().relative_to(REPO_ROOT)),
        notes="Completed 3-seed Phase 3 causal interface, PSR obstruction, crossover, and targeted rescues.",
    )
    print(f"\n=== COMPLETED PHASE 3 in {wall:.1f}s | Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
