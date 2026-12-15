#!/usr/bin/env python3
"""
Phase 4 / Experiment 4 Runner: Composition, Persistence, Locality & Reversibility (3 Seeds)
===========================================================================================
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
from src.phase4_composition import run_experiment4_composition_suite
from src.research_manifest import ExperimentRegistry, build_experiment_manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 4 / Exp 4: Composition, Persistence & Reversibility (3 Seeds)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--n_inputs_per_pair", type=int, default=100)
    p.add_argument("--out_dir", type=str, default="results/phase4_composition")
    args = p.parse_args()

    t0 = time.time()
    run_id = generate_run_id()
    print(f"================ PHASE 4 / EXP 4: COMPOSITION, PERSISTENCE & REVERSIBILITY ({run_id}) ================", flush=True)

    per_seed: Dict[str, Any] = {}
    for s in args.seeds:
        res = run_experiment4_composition_suite(seed=s, n_inputs_per_pair=args.n_inputs_per_pair)
        per_seed[str(s)] = res
        sm = res["summary_by_method"]
        print(
            f"  [Seed {s}] Commuting: Add={sm['direct_addition']['commuting_pairs_acc']} | TypedFB_H1={sm['typed_feedback_host1_d32']['commuting_pairs_acc']} "
            f"|| NonComm: Add={sm['direct_addition']['noncommuting_pairs_acc']} | TIES={sm['task_arithmetic_ties']['noncommuting_pairs_acc']} "
            f"| LatMerge={sm['latent_codec_merge']['noncommuting_pairs_acc']} | OracleGate={sm['independent_gating_oracle']['noncommuting_pairs_acc']} "
            f"| TypedFB_H1={sm['typed_feedback_host1_d32']['noncommuting_pairs_acc']} | TypedFB_UnseenH2={sm['typed_feedback_host2_unseen_d48']['noncommuting_pairs_acc']}",
            flush=True,
        )
        print(
            f"           Depth=12 (equal noise): TypedFB_H1={res['depth_extrapolation']['depth=12']['typed_feedback_host1']} vs OpenLoop={res['depth_extrapolation']['depth=12']['open_loop_no_feedback_host1']} "
            f"| ConflictRefusal={res['contradictory_overwrite_refusal']['recommended_action']} "
            f"| Persist={res['persistence_across_restart']['sha256_verified']} | ExactRollback={res['reversibility']['bit_exact_rollback']}",
            flush=True,
        )

    methods = list(per_seed[str(args.seeds[0])]["summary_by_method"].keys())
    aggregate_methods: Dict[str, Any] = {}
    for m in methods:
        aggregate_methods[m] = {
            metric: round(float(np.mean([per_seed[str(s)]["summary_by_method"][m][metric] for s in args.seeds])), 4)
            for metric in ("commuting_pairs_acc", "noncommuting_pairs_acc", "order_sensitivity_rate", "protected_slot_locality")
        }

    aggregate_depth = {
        dk: {
            k: round(float(np.mean([per_seed[str(s)]["depth_extrapolation"][dk][k] for s in args.seeds])), 4)
            for k in ("typed_feedback_host1", "typed_feedback_host2_unseen", "open_loop_no_feedback_host1", "symbolic_upper")
        }
        for dk in ("depth=2", "depth=4", "depth=6", "depth=8", "depth=12")
    }

    wall = time.time() - t0
    manifest = build_experiment_manifest(
        experiment_name="phase4_composition_persistence",
        phase="Phase 4",
        run_id=run_id,
        config=vars(args),
        seeds=args.seeds,
        preregistration={
            "primary_hypothesis": "Static additive/TIES/latent merges and independent gates succeed on disjoint commuting or selection tasks but fail on non-commuting read-after-write chains; typed program composition with feedback anchoring preserves exact order sensitivity, unseen-width host portability, persistence, and bit-exact rollback.",
        },
        wall_time_sec=wall,
    )
    report = {
        "manifest": manifest,
        "aggregate_methods": aggregate_methods,
        "aggregate_depth_extrapolation": aggregate_depth,
        "all_seeds_exact_rollback": all(per_seed[str(s)]["reversibility"]["bit_exact_rollback"] for s in args.seeds),
        "all_seeds_persistence_sha256": all(per_seed[str(s)]["persistence_across_restart"]["sha256_verified"] for s in args.seeds),
        "all_seeds_conflict_refused": all(per_seed[str(s)]["contradictory_overwrite_refusal"]["recommended_action"] == "REFUSE_CONFLICT" for s in args.seeds),
        "per_seed": per_seed,
    }
    out_path = save_json_artifact(report, Path(args.out_dir) / f"phase4_composition_{run_id}.json")
    ExperimentRegistry().record(
        run_id=run_id,
        phase="Phase 4",
        experiment="phase4_composition_persistence",
        status="COMPLETED",
        summary_metrics={
            "noncomm_direct_add": aggregate_methods["direct_addition"]["noncommuting_pairs_acc"],
            "noncomm_oracle_gate": aggregate_methods["independent_gating_oracle"]["noncommuting_pairs_acc"],
            "noncomm_typed_fb_h1": aggregate_methods["typed_feedback_host1_d32"]["noncommuting_pairs_acc"],
            "noncomm_typed_fb_unseen_h2": aggregate_methods["typed_feedback_host2_unseen_d48"]["noncommuting_pairs_acc"],
            "depth12_typed_fb": aggregate_depth["depth=12"]["typed_feedback_host1"],
            "depth12_open_loop": aggregate_depth["depth=12"]["open_loop_no_feedback_host1"],
        },
        report_path=str(out_path.resolve().relative_to(REPO_ROOT)),
        notes="Completed 3-seed Phase 4 composition, persistence, reversibility, and distractor interference suite.",
    )
    print(f"\n=== COMPLETED PHASE 4 in {wall:.1f}s | Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
