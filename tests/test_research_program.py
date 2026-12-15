"""
Comprehensive unit & integration tests for Phase 0 (Research Manifest & Statistical Rigor)
and Phase 1+ experimental modules.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.phase1_channel_attribution import (
    RULE_CONTINUATIONS,
    RULE_LABELS,
    build_two_rule_conflict_benchmark,
    compute_factorial_channel_attribution,
    make_rule_view,
    parse_free_generation_label,
    score_conflict_predictions,
)
from src.research_manifest import (
    ExperimentRegistry,
    audit_dataset_leakage,
    build_experiment_manifest,
    cluster_bootstrap_ci,
    compute_dataset_split_hashes,
    compute_disagreement_sets,
    compute_paired_mde,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    verify_a1_a2_determinism,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestPhase0ResearchManifest(unittest.TestCase):
    def test_manifest_and_split_hashes_deterministic(self):
        h1 = compute_dataset_split_hashes({"train": ["a", "b"], "test": ["c"]})
        h2 = compute_dataset_split_hashes({"train": ["a", "b"], "test": ["c"]})
        self.assertEqual(h1, h2)
        m = build_experiment_manifest(
            experiment_name="unit_test_exp",
            phase="Phase 0",
            run_id="20261214T000000Z",
            config={"lr": 1e-3, "seed": 42},
            seeds=[42, 123],
            datasets=h1,
            wall_time_sec=1.234,
        )
        self.assertEqual(m["schema_version"], "platonic_crispr_manifest_v1")
        self.assertEqual(m["seeds"], [42, 123])
        self.assertEqual(len(m["config_sha256"]), 64)

    def test_leakage_detector_positive_and_negative_controls(self):
        # Negative control: disjoint splits pass cleanly
        clean = audit_dataset_leakage(
            {
                "train": ["The quick brown fox jumps over the lazy dog yesterday"],
                "test": ["A completely unrelated sentence about orbital mechanics"],
            },
            ngram_size=5,
            fail_on_exact_overlap=True,
        )
        self.assertTrue(clean["clean_exact_and_normalized"])

        # Positive control: normalized punctuation/case duplicate MUST raise when fail_on_exact_overlap=True
        with self.assertRaises(ValueError):
            audit_dataset_leakage(
                {
                    "train": ["What is the boiling point of water?"],
                    "test": ["what is the boiling point of water"],
                },
                ngram_size=5,
                fail_on_exact_overlap=True,
            )

    def test_exact_mcnemar_bootstrap_cluster_holm_and_mde(self):
        y_a = [1] * 30 + [0] * 10
        y_b = [1] * 10 + [0] * 30
        mc = exact_mcnemar_test(y_a, y_b)
        self.assertEqual(mc["n_a_only"], 20)
        self.assertEqual(mc["n_b_only"], 0)
        self.assertLess(mc["mcnemar_exact_p"], 1e-5)

        pb = paired_bootstrap_ci(y_a, y_b, n_boot=2000, seed=42, scale=100.0)
        self.assertAlmostEqual(pb["mean_diff"], 50.0, places=2)
        self.assertTrue(pb["excludes_zero"])

        clusters = [f"c{i // 4}" for i in range(40)]
        cb = cluster_bootstrap_ci(y_a, y_b, clusters, n_boot=2000, seed=42, scale=100.0)
        self.assertEqual(cb["n_clusters"], 10)
        self.assertTrue(cb["excludes_zero"])

        holm = holm_bonferroni_adjust({"c1": 0.001, "c2": 0.02, "c3": 0.50}, alpha=0.05)
        self.assertTrue(holm["c1"]["reject_at_alpha"])
        self.assertTrue(holm["c2"]["reject_at_alpha"])
        self.assertFalse(holm["c3"]["reject_at_alpha"])

        mde = compute_paired_mde(discordance_rate=0.20, n_items=1172)
        self.assertGreater(mde["mde_pp"], 2.0)
        self.assertLess(mde["mde_pp"], 5.0)

        dis = compute_disagreement_sets(list(range(40)), y_a, y_b)
        self.assertEqual(dis["counts"]["a_only"], 20)
        self.assertEqual(dis["counts"]["b_only"], 0)

    def test_a1_a2_determinism_gate_and_registry(self):
        det_ok = verify_a1_a2_determinism(lambda: {"acc": 0.75, "loss": 0.42}, ["acc", "loss"])
        self.assertTrue(det_ok["passed"])

        counter = {"n": 0}

        def _nondet():
            counter["n"] += 1
            return {"acc": 0.75 + 0.01 * counter["n"]}

        det_fail = verify_a1_a2_determinism(_nondet, ["acc"])
        self.assertFalse(det_fail["passed"])

        with tempfile.TemporaryDirectory() as td:
            reg = ExperimentRegistry(Path(td) / "registry.jsonl")
            reg.record(run_id="r1", phase="Phase 0", experiment="test", status="COMPLETED", summary_metrics={"ok": 1})
            rows = reg.load_all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], "r1")

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_oof_zone_residuals_exact_recovery_and_no_leakage(self):
        from src.canonicalize import random_orthogonal_matrix
        from src.research_manifest import compute_oof_zone_residuals

        d = 16
        R_true = random_orthogonal_matrix(d, seed=19)
        torch.manual_seed(7)
        h_a = {l: torch.randn(100, d) for l in (12, 16)}
        h_b = {l: (h_a[l] @ R_true.T) * 1.5 + 0.05 * torch.randn(100, d) for l in (12, 16)}
        res, stats = compute_oof_zone_residuals(
            zone_layers_a=[12, 16],
            layer_map={12: 12, 16: 16},
            h_a_by_layer=h_a,
            h_b_by_layer=h_b,
            s_in_by_layer={12: 1.5, 16: 1.5},
            n_folds=5,
            seed=42,
        )
        for l in (12, 16):
            self.assertEqual(tuple(res[l].shape), (100, d))
            self.assertGreater(stats[l]["oof_zone_centered_cos"], 0.98)
            self.assertLess(stats[l]["oof_zone_err_to_sig"], 0.15)


class TestPhase1ChannelAttribution(unittest.TestCase):
    def test_two_rule_benchmark_symmetry_balance_and_disjoint_nouns(self):
        self.assertEqual(len(RULE_LABELS), 4)
        for c in RULE_CONTINUATIONS:
            self.assertEqual(len(c.encode("utf-8")), 6)

        bm = build_two_rule_conflict_benchmark(seed=42)
        tr_nouns = {r["left_noun"] for r in bm["train"]} | {r["right_noun"] for r in bm["train"]}
        dv_nouns = {r["left_noun"] for r in bm["dev"]} | {r["right_noun"] for r in bm["dev"]}
        te_nouns = {r["left_noun"] for r in bm["test"]} | {r["right_noun"] for r in bm["test"]}
        self.assertTrue(tr_nouns.isdisjoint(dv_nouns))
        self.assertTrue(tr_nouns.isdisjoint(te_nouns))
        self.assertTrue(dv_nouns.isdisjoint(te_nouns))

        # Identical prompts across Rule A and Rule B views
        va = make_rule_view(bm["test"], "A")
        vb = make_rule_view(bm["test"], "B")
        self.assertEqual([x["prompt"] for x in va], [x["prompt"] for x in vb])
        n_conf = sum(1 for x in bm["test"] if x["is_conflict"])
        self.assertEqual(n_conf, 384)
        self.assertEqual(parse_free_generation_label(" Bravo."), 1)
        self.assertIsNone(parse_free_generation_label(" unknown"))

    def test_factorial_attribution_distinguishes_donor_vs_harvest_vs_null(self):
        bm = build_two_rule_conflict_benchmark(seed=42, n_test_conflict=48, n_test_agree=16)
        items = bm["test"]

        def _fake_scores(follow_rule: str):
            lps = []
            fgs = []
            for it in items:
                row = [-2.0, -2.0, -2.0, -2.0]
                if follow_rule == "A":
                    row[it["gold_idx_A"]] = -0.1
                    fgs.append(" " + RULE_LABELS[it["gold_idx_A"]])
                elif follow_rule == "B":
                    row[it["gold_idx_B"]] = -0.1
                    fgs.append(" " + RULE_LABELS[it["gold_idx_B"]])
                else:
                    row[0] = -0.5
                    fgs.append(" Alpha")
                lps.append(row)
            return score_conflict_predictions(items, lps, free_gen_texts=fgs)

        # Case 1: Donor channel dominates (answers follow Donor A/B regardless of harvest)
        donor_dom = compute_factorial_channel_attribution(
            {
                ("A", "blind"): _fake_scores("A"),
                ("B", "blind"): _fake_scores("B"),
                ("A", "A"): _fake_scores("A"),
                ("A", "B"): _fake_scores("A"),
                ("B", "A"): _fake_scores("B"),
                ("B", "B"): _fake_scores("B"),
            },
            n_boot=500,
        )
        self.assertEqual(donor_dom["attribution_verdict"], "DONOR_CHANNEL_DOMINATES")
        self.assertEqual(donor_dom["blind_bidirectional_switch_rate"], 1.0)
        self.assertEqual(donor_dom["blind_free_gen_bidirectional_switch_rate"], 1.0)

        # Case 2: Harvest leakage dominates (answers follow Harvest A/B regardless of donor!)
        harv_dom = compute_factorial_channel_attribution(
            {
                ("A", "blind"): _fake_scores("null"),
                ("B", "blind"): _fake_scores("null"),
                ("A", "A"): _fake_scores("A"),
                ("A", "B"): _fake_scores("B"),
                ("B", "A"): _fake_scores("A"),
                ("B", "B"): _fake_scores("B"),
            },
            n_boot=500,
        )
        self.assertEqual(harv_dom["attribution_verdict"], "HARVEST_LEAKAGE_DOMINATES")
        self.assertEqual(harv_dom["blind_bidirectional_switch_rate"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_phase1_students_and_controls_shapes_and_shuffle_destroys_fit(self):
        from src.phase1_channel_attribution import (
            ConstantMeanDeltaControl,
            RandomNormMatchedDeltaControl,
            RidgeDeltaStudent,
            shuffle_delta_dataset,
            train_dense_student_bank,
        )

        torch.manual_seed(0)
        d = 16
        H = torch.randn(128, d)
        W_true = torch.randn(d, d) * 0.2
        D = H @ W_true
        ds = {0: {"h_task": H, "d_task": D, "w_task": torch.ones(128), "h_null": torch.randn(32, d), "mu_A": torch.zeros(d)}}

        ridge = RidgeDeltaStudent(d)
        st = ridge.fit_closed_form(H, D, ridge_lambda=0.01)
        self.assertGreater(st["clean_R2"], 0.85)

        ds_shuf = shuffle_delta_dataset(ds, seed=99)
        ridge_shuf = RidgeDeltaStudent(d)
        st_shuf = ridge_shuf.fit_closed_form(ds_shuf[0]["h_task"], ds_shuf[0]["d_task"], ridge_lambda=1.0)
        self.assertLess(st_shuf["clean_R2"], 0.35)

        dense_bank, _ = train_dense_student_bank(ds, d_model=d, d_latent=32, steps=100, device="cpu", seed=42)
        self.assertEqual(tuple(dense_bank[0](H[:4]).shape), (4, d))

        cm = ConstantMeanDeltaControl(D.mean(0))
        self.assertEqual(tuple(cm(H[:4]).shape), (4, d))
        rm = RandomNormMatchedDeltaControl(d, target_norm=1.5, seed=7)
        self.assertAlmostEqual(float(rm(H[:4])[0].norm().item()), 1.5, places=4)


class TestPhase2Phase3Phase4(unittest.TestCase):
    def test_phase2_gf2_joint_xor_consistency_and_program_enumerator(self):
        import numpy as np
        from src.phase2_acquisition import (
            BayesianProgramEnumerator,
            build_gf2_parity_episode,
            gf2_in_rowspace_and_value,
            gf2_rref,
            gf2_sample_posterior_w,
            make_list_program,
            make_random_table_episode,
        )

        ep = build_gf2_parity_episode(d=8, rank_target=4, seed=42)
        R_A, R_b, pivs, ok = gf2_rref(ep["X"], ep["y"])
        self.assertTrue(ok)
        self.assertEqual(len(pivs), 4)
        for q, yt in ep["det_queries"]:
            in_sp, val = gf2_in_rowspace_and_value(R_A, R_b, pivs, q)
            self.assertTrue(in_sp)
            self.assertEqual(val, yt)
        w_draw = gf2_sample_posterior_w(R_A, R_b, pivs, 8, np.random.default_rng(7))
        for q1, q2, xor_true in ep["coupled_pairs"]:
            self.assertEqual(int((q1 @ w_draw) % 2) ^ int((q2 @ w_draw) % 2), xor_true)

        # List program enumerator resolves exact composition from 2 demos
        lib = [make_list_program(["rev"]), make_list_program(["inc1"]), make_list_program(["rev", "inc1"]), make_list_program(["inc1", "rev"])]
        enum = BayesianProgramEnumerator(lib)
        p_target = make_list_program(["rev", "inc1"])
        demos = [([1, 2, 3], p_target["fn"]([1, 2, 3])), ([4, 0, 9], p_target["fn"]([4, 0, 9]))]
        post = enum.infer_posterior(demos)
        pred, conf, _ = enum.predict_distribution(post, [2, 5, 7, 8, 9])
        self.assertEqual(pred, p_target["fn"]([2, 5, 7, 8, 9]))
        self.assertGreater(conf, 0.99)

        rt = make_random_table_episode(n_keys=16, n_values=4, seed=5)
        self.assertEqual(rt["chance_accuracy"], 0.25)

    def test_phase3_causal_interface_solver_locality_and_psr_obstruction(self):
        import numpy as np
        from src.phase3_causal_interface import (
            compute_reachable_projector_and_loss,
            compute_shared_reachable_directions,
            estimate_response_jacobian_fd,
            run_psr_rank_obstruction_and_toggle_test,
            solve_regularized_inverse_controller,
        )

        # Exact linear FD Jacobian check
        rng = np.random.default_rng(0)
        J_true = rng.normal(size=(8, 6))
        J_fd = estimate_response_jacobian_fd(lambda u: J_true @ u, np.zeros(6), eta=1e-3)
        self.assertLess(float(np.max(np.abs(J_fd - J_true))), 1e-8)

        # Hard linear locality: J_protected u* == 0 to machine precision
        J_prot = rng.normal(size=(2, 6))
        d_tgt = rng.normal(size=(8,))
        sol = solve_regularized_inverse_controller(J_true, d_tgt, lam=1e-3, J_protected=J_prot)
        self.assertLess(sol["protected_violation"], 1e-10)
        self.assertEqual(sol["null_dim"], 4)

        # Reachable projector: vector inside col(J) has unreg_loss == 0; orthogonal vector has unreg_loss == 1
        J_sub = np.zeros((6, 3))
        J_sub[:3, :] = np.eye(3)
        r_in = compute_reachable_projector_and_loss(J_sub, np.array([1.0, 2.0, -1.0, 0.0, 0.0, 0.0]), lam=1e-4)
        r_out = compute_reachable_projector_and_loss(J_sub, np.array([0.0, 0.0, 0.0, 1.0, -2.0, 1.0]), lam=1e-4)
        self.assertLess(r_in["unreg_loss_frac"], 1e-6)
        self.assertGreater(r_out["unreg_loss_frac"], 0.999)

        sh = compute_shared_reachable_directions([r_in["projector"], r_in["projector"]], top_k=3)
        self.assertEqual(sh["exact_intersection_dim"], 3)

        psr = run_psr_rank_obstruction_and_toggle_test(seed=42)
        self.assertTrue(psr["psr_rank_obstruction"]["shared_rank1_decoder_rejected"])
        self.assertGreater(psr["binary_toggle_control_obstruction"]["additive_control_mse"], 0.9)
        self.assertLess(psr["binary_toggle_control_obstruction"]["affine_operator_mse"], 1e-9)

    def test_phase4_composition_contracts_rollback_and_persistence(self):
        from src.phase4_composition import (
            check_typed_commutativity_and_conflict,
            run_experiment4_composition_suite,
        )

        self.assertTrue(check_typed_commutativity_and_conflict("P1_inc0", "P2_inc1")["predicted_commutes"])
        self.assertFalse(check_typed_commutativity_and_conflict("P1_inc0", "P3_copy0to1")["predicted_commutes"])
        self.assertEqual(
            check_typed_commutativity_and_conflict("C1_set0_zero", "C2_set0_five")["recommended_action"],
            "REFUSE_CONFLICT",
        )
        res = run_experiment4_composition_suite(seed=42, n_inputs_per_pair=20)
        self.assertTrue(res["reversibility"]["bit_exact_rollback"])
        self.assertTrue(res["persistence_across_restart"]["sha256_verified"])
        self.assertGreater(res["summary_by_method"]["typed_feedback_host2_unseen_d48"]["noncommuting_pairs_acc"], 0.95)
        self.assertLess(res["summary_by_method"]["direct_addition"]["noncommuting_pairs_acc"], 0.40)


if __name__ == "__main__":
    unittest.main()
