from __future__ import annotations

import ast
import base64
import io
import json
import math
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.submit_kaggle import build_repo_bundle_b64, generate_kaggle_notebook
from src.config import generate_run_id, parse_layer_range, save_json_artifact
from src.synthetic_skill import (
    LABELS,
    SEMANTIC_BANK,
    build_custom_triggered_dataset,
    build_fact_memorization_dataset,
    build_procedural_dataset,
    build_secondary_procedural_dataset,
    build_task_dataset,
)
from src.verdicts import evaluate_gate3_verdict, evaluate_gate4_verdict

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRepoSyntaxAndImports(unittest.TestCase):
    def test_all_python_files_compile_cleanly(self):
        py_files = sorted(
            p
            for folder in ("src", "scripts", "tests")
            for p in (REPO_ROOT / folder).rglob("*.py")
        )
        self.assertGreaterEqual(len(py_files), 15)
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            compile(source, str(py_file), "exec")

    def test_internal_import_symbols_exist(self):
        """AST-verify that every `from src.X import Y` / `from scripts.X import Y` resolves."""
        module_exports: dict[str, set[str]] = {}
        for folder in ("src", "scripts"):
            for py_file in (REPO_ROOT / folder).glob("*.py"):
                mod_name = f"{folder}.{py_file.stem}"
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                names: set[str] = set()
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        names.add(node.name)
                    elif isinstance(node, ast.Assign):
                        for t in node.targets:
                            if isinstance(t, ast.Name):
                                names.add(t.id)
                    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        names.add(node.target.id)
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            names.add(alias.asname or alias.name)
                module_exports[mod_name] = names

        for folder in ("src", "scripts", "tests"):
            for py_file in (REPO_ROOT / folder).glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        if node.module.startswith(("src.", "scripts.")):
                            self.assertIn(
                                node.module,
                                module_exports,
                                f"Unknown internal module {node.module!r} imported in {py_file}",
                            )
                            for alias in node.names:
                                self.assertIn(
                                    alias.name,
                                    module_exports[node.module],
                                    f"Symbol {alias.name!r} not found in {node.module} (imported in {py_file})",
                                )

    def test_notebook_and_shell_syntax(self):
        nb_path = REPO_ROOT / "notebooks" / "kaggle_runner.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)

        sh_path = REPO_ROOT / "scripts" / "run_pipeline.sh"
        self.assertTrue(sh_path.is_file(), f"Missing {sh_path}")
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        bash_bin = str(git_bash) if git_bash.is_file() else "bash"
        proc = subprocess.run([bash_bin, "-n", "scripts/run_pipeline.sh"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_yaml_configs_exist_and_nonempty(self):
        for name in ("tier0_twin.yaml", "tier1_cleanroom.yaml", "tier2_cross_model.yaml"):
            p = REPO_ROOT / "configs" / name
            self.assertTrue(p.exists(), f"Missing {p}")
            content = p.read_text(encoding="utf-8")
            self.assertIn("tier:", content)
            self.assertIn("model_a:", content)


class TestSyntheticSkills(unittest.TestCase):
    def test_semantic_bank_has_32_unique_nouns_per_class_no_overlap(self):
        self.assertEqual(set(SEMANTIC_BANK.keys()), set(LABELS))
        seen_global: set[str] = set()
        for label, items in SEMANTIC_BANK.items():
            uniq = set(items)
            self.assertEqual(len(items), 32, f"Class {label} must have 32 entries")
            self.assertEqual(len(uniq), 32, f"Class {label} has duplicate nouns")
            self.assertTrue(seen_global.isdisjoint(uniq), f"Class {label} overlaps another class")
            seen_global.update(uniq)

    def test_procedural_dataset_disjoint_split_and_determinism(self):
        tr1, te1 = build_procedural_dataset(seed=42)
        tr2, te2 = build_procedural_dataset(seed=42)
        self.assertEqual(tr1, tr2)
        self.assertEqual(te1, te2)
        self.assertEqual(len(tr1), 24 * 4 * 4)  # 384
        self.assertEqual(len(te1), 8 * 4 * 4)   # 128

        train_items = {r["item"] for r in tr1}
        test_items = {r["item"] for r in te1}
        self.assertTrue(train_items.isdisjoint(test_items), "Train/test noun leakage detected!")
        self.assertEqual(len(train_items), 96)
        self.assertEqual(len(test_items), 32)
        for row in tr1 + te1:
            self.assertTrue(row["prompt"].startswith("[ZORVIX]"))
            self.assertEqual(row["target"], f" {row['label']}")

    def test_secondary_kaldor_dataset_permutes_labels(self):
        tr_z, te_z = build_procedural_dataset(seed=42)
        tr_k, te_k = build_secondary_procedural_dataset(seed=42)
        map_z = {r["item"]: r["label"] for r in tr_z + te_z}
        map_k = {r["item"]: r["label"] for r in tr_k + te_k}
        self.assertEqual(set(map_z.keys()), set(map_k.keys()))
        for item in map_z:
            self.assertNotEqual(map_z[item], map_k[item])
        self.assertTrue(all(r["prompt"].startswith("[KALDOR]") for r in tr_k + te_k))

    def test_fact_memorization_dataset(self):
        tr, te = build_fact_memorization_dataset(n_facts=128, seed=42)
        self.assertEqual(len(tr), 128 * 3)
        self.assertEqual(len(te), 128)
        tr_map = {r["item"]: r["label"] for r in tr}
        te_map = {r["item"]: r["label"] for r in te}
        self.assertEqual(tr_map, te_map)
        self.assertTrue(set(r["prompt"] for r in tr).isdisjoint(set(r["prompt"] for r in te)))

    def test_english_alpha_beta_datasets_permuted_and_disjoint(self):
        tr_a, te_a = build_custom_triggered_dataset("[ALPHA]", use_permuted_labels=False, seed=42)
        tr_b, te_b = build_custom_triggered_dataset("[BETA]", use_permuted_labels=True, seed=42)
        self.assertEqual(len(tr_a), 384)
        self.assertEqual(len(te_a), 128)
        self.assertEqual(len(tr_b), 384)
        self.assertEqual(len(te_b), 128)
        self.assertTrue({r["item"] for r in tr_a}.isdisjoint({r["item"] for r in te_a}))
        self.assertTrue(all(r["prompt"].startswith("[ALPHA]") for r in tr_a + te_a))
        self.assertTrue(all(r["prompt"].startswith("[BETA]") for r in tr_b + te_b))
        map_a = {r["item"]: r["label"] for r in tr_a + te_a}
        map_b = {r["item"]: r["label"] for r in tr_b + te_b}
        self.assertEqual(set(map_a.keys()), set(map_b.keys()))
        for item in map_a:
            self.assertNotEqual(map_a[item], map_b[item])

    def test_task_dispatcher(self):
        for name in ("procedural", "procedural_alt", "procedural_alpha", "procedural_beta", "fact_memorization"):
            tr, te = build_task_dataset(name, seed=7)
            self.assertGreater(len(tr), 0)
            self.assertGreater(len(te), 0)
        with self.assertRaises(ValueError):
            build_task_dataset("unknown_task")


class TestConfigAndKillGates(unittest.TestCase):
    def test_parse_layer_range(self):
        self.assertEqual(parse_layer_range("6-18"), list(range(6, 19)))
        self.assertEqual(parse_layer_range("2, 4-6, 10"), [2, 4, 5, 6, 10])
        for bad in ("", "10-5", "-1", "1-2-3"):
            with self.assertRaises(ValueError):
                parse_layer_range(bad)

    def test_json_artifact_and_run_id(self):
        rid = generate_run_id()
        self.assertTrue(rid.endswith("Z") and "T" in rid)
        with tempfile.TemporaryDirectory() as td:
            p = save_json_artifact({"ok": True, "score": 0.99}, Path(td) / "sub" / "out.json")
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["score"], 0.99)

    def test_gate3_verdict_matrix(self):
        v_bug = evaluate_gate3_verdict(0.99, 0.99, 0.01, tier0_max_logit_diff=2e-3)
        self.assertEqual(v_bug["status"], "HARD_KILL_BUG")

        v_ok = evaluate_gate3_verdict(0.82, 0.91, 0.08, middle60_global_cos=0.85, lmc_barrier_drop_pct=25.0)
        self.assertEqual(v_ok["status"], "BREAKTHROUGH_GLOBAL_R_HOLDS")

        v_piece = evaluate_gate3_verdict(
            0.60,
            0.88,
            0.20,
            middle60_global_cos=0.62,
            depth_drift=[(0, 1, 0.05), (1, 2, 0.42), (2, 3, 0.06), (3, 4, 0.39), (4, 5, 0.04)],
        )
        self.assertEqual(v_piece["status"], "PIECEWISE_BLOCK_SIGNAL")

        v_kill = evaluate_gate3_verdict(0.30, 0.88, 0.48, middle60_global_cos=0.28)
        self.assertEqual(v_kill["status"], "HARD_KILL_GLOBAL_R_FAILS")

    def test_gate4_verdict_matrix(self):
        # Tier 0 pass vs bug
        t0_pass = evaluate_gate4_verdict(
            tier="tier0_twin",
            base_b_acc=0.25,
            donor_a_base_acc=0.25,
            donor_a_lora_acc=1.0,
            sweep_rows=[{"alpha": 1.0, "accuracy": 0.99, "ppl": 10.1, "delta_ppl_pct": 1.0}],
        )
        self.assertEqual(t0_pass["status"], "BREAKTHROUGH_TIER0_PARITY")

        t0_fail = evaluate_gate4_verdict(
            tier="tier0_twin",
            base_b_acc=0.25,
            donor_a_base_acc=0.25,
            donor_a_lora_acc=1.0,
            sweep_rows=[{"alpha": 1.0, "accuracy": 0.70, "ppl": 10.1, "delta_ppl_pct": 1.0}],
        )
        self.assertEqual(t0_fail["status"], "HARD_KILL_PIPELINE_BUG")

        # Tier 2 breakthrough, partial, hard kill
        t2_bt = evaluate_gate4_verdict(
            tier="tier2_cross_model",
            base_b_acc=0.25,
            donor_a_base_acc=0.25,
            donor_a_lora_acc=0.95,
            sweep_rows=[{"alpha": 0.75, "accuracy": 0.60, "ppl": 12.6, "delta_ppl_pct": 5.0}],
        )
        self.assertEqual(t2_bt["status"], "BREAKTHROUGH_ZERO_SHOT_TRANSFER")

        t2_part = evaluate_gate4_verdict(
            tier="tier2_cross_model",
            base_b_acc=0.25,
            donor_a_base_acc=0.25,
            donor_a_lora_acc=0.95,
            sweep_rows=[{"alpha": 0.5, "accuracy": 0.45, "ppl": 12.6, "delta_ppl_pct": 5.0}],
        )
        self.assertEqual(t2_part["status"], "PARTIAL_SIGNAL_DIAGNOSTIC_GOLD")

        t2_kill = evaluate_gate4_verdict(
            tier="tier2_cross_model",
            base_b_acc=0.25,
            donor_a_base_acc=0.25,
            donor_a_lora_acc=0.95,
            sweep_rows=[{"alpha": 1.0, "accuracy": 0.30, "ppl": 16.0, "delta_ppl_pct": 33.0}],
        )
        self.assertEqual(t2_kill["status"], "HARD_KILL_ZERO_SHOT_WRITEBACK_BARRIER")


class TestPureMathGaugeInvariance(unittest.TestCase):
    """Verifies Section 4.1 RMSNorm folding + O(d) gauge math to machine precision without torch."""

    @staticmethod
    def _matvec(M, v):
        return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

    @staticmethod
    def _matmul(A, B):
        n, k, m = len(A), len(B), len(B[0])
        return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(m)] for i in range(n)]

    @staticmethod
    def _transpose(M):
        return [list(col) for col in zip(*M)]

    @staticmethod
    def _rmsnorm(x, gamma, eps=1e-6):
        rms = math.sqrt(sum(v * v for v in x) / len(x) + eps)
        return [gamma[i] * x[i] / rms for i in range(len(x))]

    def test_exact_rmsnorm_fold_and_orthogonal_rotation_invariance(self):
        # 4D orthogonal matrix (block rotation of two 2D angles)
        a, b = 0.73, -1.19
        R = [
            [math.cos(a), -math.sin(a), 0.0, 0.0],
            [math.sin(a), math.cos(a), 0.0, 0.0],
            [0.0, 0.0, math.cos(b), -math.sin(b)],
            [0.0, 0.0, math.sin(b), math.cos(b)],
        ]
        RT = self._transpose(R)
        x0 = [1.2, -0.7, 0.4, 2.1]
        gamma1 = [0.8, 1.5, 0.6, 1.3]
        gamma_f = [1.1, 0.9, 1.4, 0.7]
        W_in = [[0.5, -0.3, 0.8, 0.2], [-0.4, 0.9, -0.1, 0.6], [0.7, 0.2, -0.5, -0.3]]
        W_out = [[0.3, -0.6, 0.2], [0.5, 0.1, -0.4], [-0.2, 0.7, 0.8], [0.4, -0.3, 0.5]]
        W_head = [[1.0, -0.5, 0.2, 0.3], [-0.7, 0.8, 0.4, -0.2]]

        def forward(x, g1, gf, win, wout, whead):
            h = self._rmsnorm(x, g1)
            mid = [max(0.0, v) for v in self._matvec(win, h)]
            x1 = [x[i] + self._matvec(wout, mid)[i] for i in range(len(x))]
            hf = self._rmsnorm(x1, gf)
            return self._matvec(whead, hf)

        y_orig = forward(x0, gamma1, gamma_f, W_in, W_out, W_head)

        # Fold gamma into W_in and W_head columns
        W_in_f = [[W_in[i][j] * gamma1[j] for j in range(4)] for i in range(3)]
        W_head_f = [[W_head[i][j] * gamma_f[j] for j in range(4)] for i in range(2)]
        ones = [1.0, 1.0, 1.0, 1.0]
        y_fold = forward(x0, ones, ones, W_in_f, W_out, W_head_f)
        for o, f in zip(y_orig, y_fold):
            self.assertAlmostEqual(o, f, places=12)

        # Apply global rotation R: x_tilde = R x, W_in_tilde = W_in R^T, W_out_tilde = R W_out
        x0_rot = self._matvec(R, x0)
        W_in_rot = self._matmul(W_in_f, RT)
        W_out_rot = self._matmul(R, W_out)
        W_head_rot = self._matmul(W_head_f, RT)
        y_rot = forward(x0_rot, ones, ones, W_in_rot, W_out_rot, W_head_rot)
        for o, r in zip(y_orig, y_rot):
            self.assertAlmostEqual(o, r, places=12)


class TestKagglePackager(unittest.TestCase):
    def test_bundle_contains_core_files(self):
        b64 = build_repo_bundle_b64(REPO_ROOT)
        nb = generate_kaggle_notebook(b64, tier="tier2", run_theta=True)
        self.assertEqual(nb["nbformat"], 4)
        raw = base64.b64decode(b64)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
            names = set(tar.getnames())
        self.assertIn("src/canonicalize.py", names)
        self.assertIn("src/theta_bridge.py", names)
        self.assertIn("scripts/run_pipeline.sh", names)
        self.assertIn("configs/tier2_cross_model.yaml", names)
        self.assertIn("notebooks/kaggle_runner.ipynb", names)
        for cell in nb["cells"]:
            self.assertIn("id", cell)

        nb_ref = generate_kaggle_notebook(b64, tier="tier2_refinement", run_theta=False)
        run_src = "".join(nb_ref["cells"][3]["source"])
        self.assertIn("--anchor_style content_prefix", run_src)
        self.assertIn("--layer_map_mode proportional_1to1", run_src)
        self.assertIn("--preserve_pca_delta_norm", run_src)
        self.assertIn("--use_mlp_median_rms_scale", run_src)

        nb_theta = generate_kaggle_notebook(b64, tier="theta_t1_t2", run_theta=True)
        install_src = "".join(nb_theta["cells"][2]["source"])
        theta_run_src = "".join(nb_theta["cells"][3]["source"])
        self.assertIn("ai2-olmo", install_src)
        self.assertIn("wsl-theta", install_src)
        self.assertIn("scripts.run_theta_t1_t2", theta_run_src)

    def test_content_word_prefix_excludes_punctuation_and_stopwords(self):
        import re
        # Pure-logic test of regex & stopword filtering without importing datasets/torch
        sample = (
            "Architecturally, the school has a Catholic character. Atop the Main Building's gold dome "
            "is a golden statue of the Virgin Mary. Immediately in front of the Main Building and facing it, "
            "is a copper statue of Christ with arms upraised with the legend Venite Ad Me Omnes."
        )
        words = " ".join(sample.strip().split()).split(" ")
        acc = ""
        cands = []
        for w in words:
            cand = f"{acc} {w}" if acc else w
            if len(cand) > 220:
                break
            acc = cand
            if len(acc) >= 50 and re.fullmatch(r"[A-Za-z]{3,}", w) and w.lower() not in {"the", "and", "with"}:
                cands.append(acc)
        self.assertTrue(len(cands) > 3)
        for c in cands:
            self.assertFalse(c.endswith((".", ",", ";", ":", "?", "!", '"', "'")))
            self.assertRegex(c.split()[-1], r"^[A-Za-z]{3,}$")


# Optional PyTorch test block (runs automatically whenever PyTorch is installed)
try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPyTorchModules(unittest.TestCase):
    def test_procrustes_exact_recovery_and_plasmid_sparsity(self):
        from src.canonicalize import random_mean_preserving_orthogonal_matrix, random_orthogonal_matrix
        from src.gate3_procrustes import (
            fit_affine_procrustes,
            fit_centered_orthogonal_procrustes,
            fit_origin_fixed_procrustes,
            match_layers_by_r2,
            normalized_rotation_drift,
        )
        from src.gate4_plasmid import TopKResidualPlasmid, load_plasmid_bank, save_plasmid_bank

        d = 16
        R_true = random_orthogonal_matrix(d, seed=7)
        X_A = torch.randn(64, d)
        X_B = X_A @ R_true.T
        pmap = fit_origin_fixed_procrustes(X_A, X_B)
        self.assertLess(normalized_rotation_drift(R_true, pmap.R), 1e-5)

        # Affine Procrustes recovery + Frobenius spread-matching vs LS shrinkage check
        mu_B = torch.randn(d)
        X_B_aff = mu_B + 2.5 * ((X_A - X_A.mean(0)) @ R_true.T)
        amap = fit_affine_procrustes(X_A, X_B_aff)
        self.assertAlmostEqual(amap.s, 2.5, places=4)
        self.assertLess((amap.forward_A_to_B(X_A) - X_B_aff).abs().max().item(), 1e-4)

        # Noisy cross-model pair: spread-matching preserves target norm ratio, LS shrinks s
        X_B_noisy = 0.4 * (X_A @ R_true.T) + 0.9165 * torch.randn_like(X_A)
        amap_spread = fit_affine_procrustes(X_A, X_B_noisy, scale_mode="spread")
        amap_ls = fit_affine_procrustes(X_A, X_B_noisy, scale_mode="ls")
        self.assertGreater(amap_spread.s, amap_ls.s * 1.4)

        # Outer-gauge weight cosine & top-1 retrieval check (including pre-Block-0 R_emb held-out split)
        from src.gate3_procrustes import evaluate_outer_gauge_weight_alignment
        from src.gate4_plasmid import compute_delta_alignment_diagnostics

        E_A = torch.randn(40, d)
        W_A = torch.randn(40, d)
        heldout_idx = torch.arange(20, 40)
        og = evaluate_outer_gauge_weight_alignment(
            E_A=E_A,
            E_B=E_A @ R_true.T,
            W_head_A=W_A,
            W_head_B=W_A @ R_true.T,
            R_first=R_true,
            R_last=R_true,
            R_global=R_true,
            R_emb=R_true,
            heldout_embed_indices=heldout_idx,
            retrieval_sample=40,
        )
        self.assertGreater(og["embed_tokens"]["rotated_R_layer0"]["mean_row_cos"], 0.9999)
        self.assertAlmostEqual(og["embed_tokens"]["rotated_R_layer0"]["top1_token_retrieval"], 1.0, places=4)
        self.assertGreater(og["embed_tokens"]["rotated_R_embed_pre_block0_heldout"]["mean_row_cos"], 0.9999)
        self.assertAlmostEqual(
            og["embed_tokens"]["rotated_R_embed_pre_block0_heldout"]["top1_token_retrieval"], 1.0, places=4
        )
        self.assertEqual(og["embed_tokens"]["heldout_vocab_count"], 20)
        self.assertGreater(og["lm_head"]["rotated_R_last_layer"]["mean_row_cos"], 0.9999)
        self.assertAlmostEqual(og["lm_head"]["rotated_R_last_layer"]["top1_token_retrieval"], 1.0, places=4)

        # Direct-Delta alignment diagnostics + transpose guard + late_stacked check
        donor_ds = [{10: torch.randn(1, d)} for _ in range(8)]
        host_ds = [{10: 1.5 * (row[10] @ R_true.T)} for row in donor_ds]
        pm_exact = fit_origin_fixed_procrustes(X_A, X_B)
        pm_exact.s = 1.5
        dalign = compute_delta_alignment_diagnostics(
            donor_deltas_per_prompt=donor_ds,
            host_sup_deltas_per_prompt=host_ds,
            layer_map={10: 10},
            per_layer_affine_out={10: pm_exact},
            global_map_out={10: pm_exact},
            late_stacked_map_out={10: pm_exact},
        )
        self.assertGreater(dalign["mean_decision_local_affine_cos"], 0.9999)
        self.assertGreater(dalign["mean_decision_late_stacked_cos"], 0.9999)
        self.assertGreater(dalign["mean_all_local_affine_cos"], 0.9999)
        self.assertLess(abs(dalign["mean_decision_transpose_check_cos"]), 0.5)

        # Gate 3 late_stacked_map + save/load roundtrip
        from src.gate3_procrustes import load_gate3_artifacts, run_gate3_diagnostics, save_gate3_artifacts

        st4_a = {l: torch.randn(32, d) for l in range(4)}
        st4_b = {l: 1.5 * (st4_a[l] @ R_true.T) + 0.2 for l in range(4)}
        g3_diag = run_gate3_diagnostics(st4_a, st4_b, st4_a, st4_b, {0: 0, 1: 1, 2: 2, 3: 3}, pca_k=8)
        self.assertEqual(g3_diag["late_layers_a"], [2, 3])
        self.assertGreater(g3_diag["late_half_centered_late_stacked_cos"], 0.999)
        with tempfile.TemporaryDirectory() as td:
            save_gate3_artifacts(td, {0: 0, 1: 1, 2: 2, 3: 3}, torch.eye(4), g3_diag)
            g3_loaded = load_gate3_artifacts(td)
            self.assertIn("late_stacked_map", g3_loaded)
            self.assertEqual(g3_loaded["late_layers_a"], [2, 3])

        # AlphaEdit closed-form null-space update: exact orthogonality to neutral subspace
        from src.gate4_plasmid import solve_alphaedit_nullspace_update

        K0 = torch.randn(16, 32)
        Ks = torch.randn(12, 32)
        dVs = torch.randn(12, d)
        dW, ae_stats = solve_alphaedit_nullspace_update(K0, Ks, dVs, null_energy=0.99, ridge_frac=0.01)
        self.assertEqual(tuple(dW.shape), (d, 32))
        self.assertLess(ae_stats["null_orthogonality_err"], 1e-4)
        self.assertGreater(ae_stats["skill_fit_r2"], 0.80)

        # LayerNorm mean-preserving orthogonal matrix
        R_ln = random_mean_preserving_orthogonal_matrix(d, seed=3)
        ones = torch.ones(d)
        self.assertLess((R_ln @ ones - ones).abs().max().item(), 1e-5)
        cmap = fit_centered_orthogonal_procrustes(X_A, X_A @ R_ln.T)
        self.assertLess((cmap.R @ ones - ones).abs().max().item(), 1e-5)

        # TopKResidualPlasmid zero init, sparsity & save/load roundtrip
        pl = TopKResidualPlasmid(d_model=d, d_latent=32, k=4)
        self.assertEqual(pl(X_A).abs().max().item(), 0.0)
        with tempfile.TemporaryDirectory() as td:
            save_plasmid_bank({6: pl}, td, metadata={"task": "procedural"})
            loaded, meta = load_plasmid_bank(td, device="cpu")
            self.assertEqual(meta["task"], "procedural")
            self.assertIn(6, loaded)
            self.assertEqual(loaded[6](X_A).abs().max().item(), 0.0)

        # PCA subspace Procrustes + exact O(d) and R@1=1 orthogonal lifting
        from src.gate3_procrustes import centered_cosine_sim, fit_pca_subspace_procrustes

        U_sig, _ = torch.linalg.qr(torch.randn(d, 6))
        X_low_A = torch.randn(128, 6) @ U_sig.T + 0.02 * torch.randn(128, d)
        X_low_B = X_low_A @ R_true.T
        pca_rms = fit_pca_subspace_procrustes(
            X_low_A, X_low_B, k=8, norm_type="rmsnorm", lift_to_full_orthogonal=True
        )
        R_lift = pca_rms["full_ortho_map"].R
        self.assertLess((R_lift.T @ R_lift - torch.eye(d)).abs().max().item(), 1e-4)
        self.assertGreater(centered_cosine_sim(X_low_B, pca_rms["lowrank_map"].forward_A_to_B(X_low_A)), 0.99)

        pca_ln = fit_pca_subspace_procrustes(
            X_low_A, X_low_A @ R_ln.T, k=8, norm_type="layernorm", lift_to_full_orthogonal=True
        )
        R_lift_ln = pca_ln["full_ortho_map"].R
        self.assertLess((R_lift_ln.T @ R_lift_ln - torch.eye(d)).abs().max().item(), 1e-4)
        self.assertLess((R_lift_ln @ ones - ones).abs().max().item(), 1e-4)

        # Monotonic DTW layer matching covers 0..L_B-1 cleanly for cross-depth models
        st_a = {i: torch.randn(32, d) for i in range(6)}
        st_b = {j: st_a[min(j, 5)] @ R_true.T for j in range(4)}
        lmap, sim = match_layers_by_r2(st_a, st_b, st_a, st_b)
        self.assertEqual(lmap[0], 0)
        self.assertEqual(lmap[5], 3)
        self.assertEqual(set(lmap.values()), {0, 1, 2, 3})
        self.assertEqual(tuple(sim.shape), (6, 4))

        # Proportional 1-to-1 layer map for 24L -> 22L (SmolLM2 -> TinyLlama)
        from src.gate3_procrustes import ProcrustesMap, build_proportional_layer_map

        pmap24_22 = build_proportional_layer_map(24, 22)
        self.assertEqual([pmap24_22[l] for l in range(18, 22)], [16, 17, 18, 19])
        self.assertEqual([pmap24_22[l] for l in range(20, 24)], [18, 19, 20, 21])

        # Norm-preserving low-rank PCA delta transport keeps exact s * ||dy_A||_2 norm
        low_pm = ProcrustesMap(
            R=pca_rms["lowrank_map"].R,
            s=1.75,
            mu_A=torch.zeros(d),
            mu_B=torch.zeros(d),
            preserve_norm=True,
        )
        dy_in = torch.randn(10, d)
        dy_out = low_pm.forward_delta_A_to_B(dy_in)
        self.assertLess((dy_out.norm(dim=-1) - 1.75 * dy_in.norm(dim=-1)).abs().max().item(), 1e-4)

        # Median-RMS scale_mode resists massive single-token outliers
        X_A_out = torch.randn(64, d)
        X_B_out = 1.2 * (X_A_out @ R_true.T)
        X_B_out[0] *= 200.0  # Massive outlier sink token
        s_spread = fit_affine_procrustes(X_A_out, X_B_out, scale_mode="spread").s
        s_median = fit_affine_procrustes(X_A_out, X_B_out, scale_mode="median_rms").s
        self.assertGreater(s_spread, 10.0)
        self.assertAlmostEqual(s_median, 1.2, delta=0.15)

    def test_synthetic_llama_fold_rotate_graft_and_theta_bridge(self):
        import copy
        from types import SimpleNamespace
        from src.canonicalize import (
            apply_global_rotation,
            fold_rmsnorm_gains,
            random_mean_preserving_orthogonal_matrix,
            random_orthogonal_matrix,
            verify_functional_invariance,
        )
        from src.gate3_procrustes import ProcrustesMap
        from src.gate4_plasmid import TopKResidualPlasmid, ZeroShotPlasmidGraft
        from src.theta_bridge import run_theta_plasmid_roundtrip, run_theta_symmetry_test

        class TinyRMSNorm(nn.Module):
            def __init__(self, d: int, eps: float = 1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.rand(d) + 0.5)
                self.eps = eps

            def forward(self, x):
                return self.weight * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        class TinyAttn(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.q_proj = nn.Linear(d, d, bias=False)
                self.k_proj = nn.Linear(d, d, bias=False)
                self.v_proj = nn.Linear(d, d, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)

            def forward(self, x):
                q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
                scores = (q @ k.transpose(-2, -1)) / (x.size(-1) ** 0.5)
                attn = torch.softmax(scores, dim=-1) @ v
                return self.o_proj(attn)

        class TinyMLP(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.gate_proj = nn.Linear(d, d * 2, bias=False)
                self.up_proj = nn.Linear(d, d * 2, bias=False)
                self.down_proj = nn.Linear(d * 2, d, bias=False)

            def forward(self, x):
                return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

        class TinyLayer(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.input_layernorm = TinyRMSNorm(d)
                self.self_attn = TinyAttn(d)
                self.post_attention_layernorm = TinyRMSNorm(d)
                self.mlp = TinyMLP(d)

            def forward(self, x):
                x = x + self.self_attn(self.input_layernorm(x))
                x = x + self.mlp(self.post_attention_layernorm(x))
                return x

        class TinyLlama(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 2):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=n_layers, tie_word_embeddings=True)
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(vocab, d)
                self.model.layers = nn.ModuleList([TinyLayer(d) for _ in range(n_layers)])
                self.model.norm = TinyRMSNorm(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)
                self.lm_head.weight = self.model.embed_tokens.weight  # Tied!
                self.device = torch.device("cpu")

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids, use_cache=False):
                x = self.model.embed_tokens(input_ids)
                for layer in self.model.layers:
                    x = layer(x)
                logits = self.lm_head(self.model.norm(x))
                return SimpleNamespace(logits=logits)

        class TinySwiGLU(nn.Module):
            def forward(self, x):
                g, u = x.chunk(2, dim=-1)
                return torch.nn.functional.silu(g) * u

        class TinyOLMoBlock(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.attn_norm = TinyRMSNorm(d)
                self.att_proj = nn.Linear(d, d * 3, bias=False)
                self.attn_out = nn.Linear(d, d, bias=False)
                self.ff_norm = TinyRMSNorm(d)
                self.ff_proj = nn.Linear(d, d * 4, bias=False)
                self.act = TinySwiGLU()
                self.ff_out = nn.Linear(d * 2, d, bias=False)

            def forward(self, x):
                q, k, v = self.att_proj(self.attn_norm(x)).chunk(3, dim=-1)
                scores = (q @ k.transpose(-2, -1)) / (x.size(-1) ** 0.5)
                x = x + self.attn_out(torch.softmax(scores, dim=-1) @ v)
                x = x + self.ff_out(self.act(self.ff_proj(self.ff_norm(x))))
                return x, None

        class TinyHFOLMo(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 2):
                super().__init__()
                self.config = SimpleNamespace(d_model=d, n_layers=n_layers, layer_norm_type="rms", weight_tying=False)
                self.model = nn.Module()
                self.model.transformer = nn.Module()
                self.model.transformer.wte = nn.Embedding(vocab, d)
                self.model.transformer.blocks = nn.ModuleList([TinyOLMoBlock(d) for _ in range(n_layers)])
                self.model.transformer.ln_f = TinyRMSNorm(d)
                self.model.transformer.ff_out = nn.Linear(d, vocab, bias=False)
                self.device = torch.device("cpu")

            def forward(self, input_ids, use_cache=False):
                x = self.model.transformer.wte(input_ids)
                for blk in self.model.transformer.blocks:
                    x, _ = blk(x)
                logits = self.model.transformer.ff_out(self.model.transformer.ln_f(x))
                return SimpleNamespace(logits=logits)

        torch.manual_seed(0)
        m_orig = TinyLlama()
        m_copy = copy.deepcopy(m_orig)
        ids = torch.randint(0, 32, (2, 6))

        fold_rmsnorm_gains(m_copy)
        self.assertNotEqual(m_copy.lm_head.weight.data_ptr(), m_copy.model.embed_tokens.weight.data_ptr())
        verify_functional_invariance(m_orig, m_copy, ids, max_tol=1e-5)

        R = random_orthogonal_matrix(16, seed=99)
        m_rot = copy.deepcopy(m_copy)
        apply_global_rotation(m_rot, R)
        verify_functional_invariance(m_orig, m_rot, ids, max_tol=1e-5)

        # Synthetic hf_olmo (DataDecide architecture) exact fold + O(d) & R@1=1 invariance
        olmo_orig = TinyHFOLMo()
        olmo_fold = copy.deepcopy(olmo_orig)
        fold_rmsnorm_gains(olmo_fold)
        verify_functional_invariance(olmo_orig, olmo_fold, ids, max_tol=1e-5)
        olmo_rot = copy.deepcopy(olmo_fold)
        apply_global_rotation(olmo_rot, random_mean_preserving_orthogonal_matrix(16, seed=5, dtype=torch.float64))
        verify_functional_invariance(olmo_orig, olmo_rot, ids, max_tol=1e-5)

        # Verify hf_olmo LoRA config explicitly targets blocks.{l}.ff_proj/ff_out and never transformer.ff_out
        from src.train_donor_lora import build_mlp_lora_config

        olmo_lora_cfg = build_mlp_lora_config(olmo_fold, target_layers=[1], r=4)
        self.assertIn("blocks.1.ff_proj", olmo_lora_cfg.target_modules)
        self.assertIn("blocks.1.ff_out", olmo_lora_cfg.target_modules)
        self.assertNotIn("ff_out", olmo_lora_cfg.target_modules)

        # ZeroShotPlasmidGraft attaches and cleans up hooks cleanly on BOTH Llama & hf_olmo
        pl = TopKResidualPlasmid(16, 32, 4)
        pmap = ProcrustesMap(R=R, s=1.0, mu_A=torch.zeros(16), mu_B=torch.zeros(16))
        with ZeroShotPlasmidGraft(m_rot, {0: pl}, {0: 0}, {0: pmap}, alpha=1.0):
            _ = m_rot(ids)
        self.assertEqual(len(m_rot.model.layers[0].mlp._forward_hooks), 0)

        with ZeroShotPlasmidGraft(olmo_rot, {0: pl}, {0: 0}, {0: pmap}, alpha=1.0):
            _ = olmo_rot(ids)
        self.assertEqual(len(olmo_rot.model.transformer.blocks[0].ff_proj._forward_hooks), 0)
        self.assertEqual(len(olmo_rot.model.transformer.blocks[0].ff_out._forward_hooks), 0)

        # Mock Theta pipeline sanity check for Section 2.2 & Upgraded Gate 1
        class MockThetaPipeline:
            def encode(self, module, lape=None):
                return {"latents": {k: v.detach().clone().float() for k, v in module.state_dict().items()}}

            def decode(self, encoded, lape=None, description=None):
                bias = 0.001 if description and "KALDOR" in str(description) else 0.0
                return SimpleNamespace(state_dict={k: v + bias for k, v in encoded["latents"].items()})

        pipe = MockThetaPipeline()
        sym = run_theta_symmetry_test(pipe, m_copy, m_rot, R, description="tiny", apply_rmsnorm_fold=False)
        self.assertGreater(sym["comparison"]["latent_l2_reduction_pct"], 99.0)

        rt = run_theta_plasmid_roundtrip(
            pipe,
            {0: pl},
            "ZORVIX plasmid",
            probe_inputs={0: torch.randn(8, 16)},
            plasmids_b={0: copy.deepcopy(pl)},
            description_b="KALDOR plasmid",
        )
        self.assertAlmostEqual(rt["roundtrip_weight_metrics"]["recon_mse"], 0.0, places=6)

        # Theta T2 SVD cassette packing, shared-basis linear composition, pooled 128-d distance & kill-gate
        from src.theta_bridge import (
            compute_delta_bank_rms,
            compute_latent_distance,
            evaluate_t2_theta_kill_gate,
            linear_combine_encoded,
            pack_deltas_to_svd_cassette,
            pack_pair_to_shared_basis_svd_cassettes,
            scale_delta_bank,
            unpack_shared_basis_svd_to_deltas,
            unpack_svd_cassette_to_deltas,
        )

        # Exact low-rank SVD cassette roundtrip
        U1 = torch.randn(16, 4)
        V1 = torch.randn(4, 32)
        U2 = torch.randn(16, 4)
        V2 = torch.randn(4, 32)
        dw_z = {10: U1 @ V1, 11: U2 @ V2}
        dw_k = {10: torch.randn(16, 4) @ torch.randn(4, 32), 11: torch.randn(16, 4) @ torch.randn(4, 32)}
        svd_mod, svd_stats = pack_deltas_to_svd_cassette(dw_z, rank=4)
        self.assertAlmostEqual(svd_stats["mean_svd_energy_retention"], 1.0, places=4)
        dw_z_rec = unpack_svd_cassette_to_deltas(svd_mod.state_dict(), [10, 11])
        for l in (10, 11):
            self.assertLess((dw_z_rec[l] - dw_z[l]).abs().max().item(), 1e-4)

        # Shared-basis linear cassette composition has ZERO bilinear cross-terms
        sb_z, sb_k, basis_vt, sb_stats = pack_pair_to_shared_basis_svd_cassettes(dw_z, dw_k, rank=8)
        self.assertGreater(sb_stats["mean_energy_retention_a"], 0.999)
        self.assertGreater(sb_stats["mean_energy_retention_b"], 0.999)
        ez = pipe.encode(sb_z)
        ek = pipe.encode(sb_k)
        emix = linear_combine_encoded(ez, ek, 0.75, 0.5)
        rec_mix = unpack_shared_basis_svd_to_deltas(pipe.decode(emix).state_dict, basis_vt)
        for l in (10, 11):
            target = 0.75 * dw_z[l] + 0.5 * dw_k[l]
            self.assertLess((rec_mix[l] - target).abs().max().item(), 1e-4)

        # RMS scaling linearity
        rms0 = compute_delta_bank_rms(dw_z)
        scaled = scale_delta_bank(dw_z, 0.02 / rms0)
        self.assertAlmostEqual(compute_delta_bank_rms(scaled), 0.02, places=5)

        # 128-d mean-pooled latent distance metric
        z1 = {"latents": [torch.randn(10, 128), torch.randn(6, 128)]}
        z2 = {"latents": [z1["latents"][0].clone(), z1["latents"][1].clone()]}
        ldist = compute_latent_distance(z1, z2)
        self.assertEqual(ldist["pooled_latent_dim"], 128)
        self.assertAlmostEqual(ldist["pooled_128d_cosine_sim"], 1.0, places=5)

        # Kill-gate verdict branches
        kg_pass = evaluate_t2_theta_kill_gate(0.25, 0.85, 0.75, 0.70, 5.0, 0.71, 4.5)
        self.assertEqual(kg_pass["status"], "POSITIVE_SIGNAL_THETA_CRISPR_VALIDATED")
        kg_part = evaluate_t2_theta_kill_gate(0.25, 0.85, 0.75, 0.70, 5.0, 0.50, 9.0)
        self.assertEqual(kg_part["status"], "PARTIAL_ROUNDTRIP_ONLY_COMPOSITION_FALSIFIED")
        kg_kill = evaluate_t2_theta_kill_gate(0.25, 0.85, 0.40, 0.70, 5.0, 0.40, 5.0)
        self.assertEqual(kg_kill["status"], "HARD_KILL_THETA_ROUNDTRIP_COLLAPSE")

        # Regression test: diffusers.BaseOutput-style dict-subclassing dataclass preserves .state_dict
        import dataclasses
        from collections import OrderedDict

        @dataclasses.dataclass
        class MockBaseOutput(OrderedDict):
            latents: list
            state_dict: dict

            def __post_init__(self):
                super().__init__(latents=self.latents, state_dict=self.state_dict)

        out_a = MockBaseOutput(latents=[torch.ones(4, 8)], state_dict={"w": torch.zeros(2, 2)})
        out_b = MockBaseOutput(latents=[torch.full((4, 8), 3.0)], state_dict={"w": torch.ones(2, 2)})
        out_mid = linear_combine_encoded(out_a, out_b, 0.5, 0.5)
        self.assertIsInstance(out_mid, MockBaseOutput)
        self.assertTrue(hasattr(out_mid, "state_dict"))
        self.assertAlmostEqual(float(out_mid.latents[0].mean().item()), 2.0, places=5)
        self.assertAlmostEqual(float(out_mid.state_dict["w"].mean().item()), 0.0, places=5)

        # Gate 3.5: Late-Zone Weight Canonicalization FP32 functional invariance on BOTH TinyLlama & TinyOLMo
        from src.canonicalize import OrthogonalBoundaryBlock, fold_late_zone_canonicalization

        m_llama_lz = TinyLlama(vocab=32, d=16, n_layers=4)
        m_llama_lz_ref = copy.deepcopy(m_llama_lz)
        R_lz = random_orthogonal_matrix(16, seed=19)
        lz_meta = fold_late_zone_canonicalization(m_llama_lz, R_late=R_lz, split_layer=2, apply_rmsnorm_fold=True)
        self.assertEqual(lz_meta["rotated_layers"], [2, 3])
        self.assertIsInstance(m_llama_lz.model.layers[2], OrthogonalBoundaryBlock)
        self.assertNotIsInstance(m_llama_lz.model.layers[0], OrthogonalBoundaryBlock)
        # Early blocks & embed_tokens stay untouched; logits stay exact to < 1e-5 in FP32
        self.assertTrue(torch.allclose(m_llama_lz.model.embed_tokens.weight, m_llama_lz_ref.model.embed_tokens.weight))
        lz_diff_llama = verify_functional_invariance(m_llama_lz_ref, m_llama_lz, ids, max_tol=1e-4)
        self.assertLess(lz_diff_llama, 1e-4)

        m_olmo_lz = TinyHFOLMo(vocab=32, d=16, n_layers=4)
        m_olmo_lz_ref = copy.deepcopy(m_olmo_lz)
        lz_meta_o = fold_late_zone_canonicalization(m_olmo_lz, R_late=R_lz, split_layer=2, apply_rmsnorm_fold=True)
        self.assertEqual(lz_meta_o["rotated_layers"], [2, 3])
        self.assertIsInstance(m_olmo_lz.model.transformer.blocks[2], OrthogonalBoundaryBlock)
        self.assertTrue(
            torch.allclose(m_olmo_lz.model.transformer.wte.weight, m_olmo_lz_ref.model.transformer.wte.weight)
        )
        lz_diff_olmo = verify_functional_invariance(m_olmo_lz_ref, m_olmo_lz, ids, max_tol=1e-4)
        self.assertLess(lz_diff_olmo, 1e-4)

        # Gate 4.5: P1, P2, P3 plasmid zero-init, scale-invariance, Wiener filter, OOF residuals & trainer
        from src.gate3_procrustes import fit_affine_procrustes
        from src.gate4_plasmid import (
            CosineGatedPlasmid,
            RobustTopKPlasmid,
            WienerFilteredPlasmid,
            compute_oof_procrustes_residuals,
            fit_wiener_platonic_filter,
            train_robust_plasmid_bank,
        )

        d_g45 = 16
        mu_test = torch.randn(d_g45)
        u_test = mu_test + torch.randn(10, d_g45)
        R_g45 = random_orthogonal_matrix(d_g45, seed=31)
        H_a_tr = mu_test + torch.randn(64, d_g45)
        H_b_tr = 1.4 * (H_a_tr @ R_g45.T) + 0.05 * torch.randn(64, d_g45)
        H_a_va = mu_test + torch.randn(32, d_g45)
        H_b_va = 1.4 * (H_a_va @ R_g45.T) + 0.05 * torch.randn(32, d_g45)
        pm_in_g45 = fit_affine_procrustes(H_a_tr, H_b_tr, scale_mode="spread")

        V_b, r_w, w_st = fit_wiener_platonic_filter(H_a_tr, H_b_tr, H_a_va, H_b_va, pm_in_g45, k_max=12)
        self.assertEqual(tuple(V_b.shape), (d_g45, 12))
        self.assertGreater(w_st["mean_r_all"], 0.90)

        oof_E, oof_st = compute_oof_procrustes_residuals(H_a_tr, H_b_tr, n_folds=4, scale_mode="spread")
        self.assertEqual(tuple(oof_E.shape), (64, d_g45))
        self.assertGreater(oof_st["oof_centered_cos"], 0.90)

        p1 = RobustTopKPlasmid(d_g45, d_latent=32, k=8, mu_A=mu_test)
        p2 = WienerFilteredPlasmid(d_g45, V_b, r_w, d_latent=32, k=8, mu_A=mu_test)
        p3 = CosineGatedPlasmid(d_g45, d_latent=24, tau=4.0, mu_A=mu_test)
        for pl_m in (p1, p2, p3):
            self.assertEqual(pl_m(u_test).abs().max().item(), 0.0)
            # Non-zero decoder weights -> verify centered RMSNorm scale-invariance
            nn.init.normal_(pl_m.W_dec.weight, std=0.05)
            out_1x = pl_m(mu_test + (u_test - mu_test))
            out_half = pl_m(mu_test + 0.5 * (u_test - mu_test))
            self.assertLess((out_1x - out_half).abs().max().item(), 1e-4)

        # Quick end-to-end training smoke test for P1/P2/P3 with universal & oof_residual noise + stripped_weight
        from src.gate4_plasmid import MultiPlasmidZeroShotGraft, save_robust_plasmid_bank

        syn_ds = {
            2: {
                "X_task_dec": H_a_tr[:20],
                "dY_task_dec": torch.randn(20, d_g45) * 0.2,
                "X_task_prefix": H_a_tr[20:40],
                "dY_task_prefix": torch.zeros(20, d_g45),
                "X_stripped": H_a_tr[40:52],
                "X_neutral": H_a_tr[52:],
                "mu_A": mu_test,
            }
        }
        trained_p2_banks = []
        for arch_name, n_mode in (
            ("p1_robust_topk", "universal"),
            ("p2_wiener_topk", "oof_residual"),
            ("p3_cosine_gated", "universal"),
        ):
            pls, st = train_robust_plasmid_bank(
                syn_ds,
                d_model=d_g45,
                arch=arch_name,
                noise_mode=n_mode,
                wiener_filters={2: (V_b, r_w)} if arch_name == "p2_wiener_topk" else None,
                oof_residuals={2: oof_E} if n_mode == "oof_residual" else None,
                d_latent=24,
                k=8,
                steps=15,
                task_batch_size=16,
                null_batch_size=12,
                null_weight=1.5,
                stripped_weight=2.5,
                device="cpu",
            )
            self.assertIn(2, pls)
            self.assertIn("clean_task_r2", st[2])
            if arch_name == "p2_wiener_topk":
                trained_p2_banks.append(pls)

        # Verify save_robust_plasmid_bank writes checkpoint cleanly
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = save_robust_plasmid_bank(trained_p2_banks[0], Path(td) / "p2.pt", metadata={"skill": "test"})
            blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            self.assertEqual(blob["metadata"]["skill"], "test")
            self.assertIn(2, blob["layers"])

        # Verify MultiPlasmidZeroShotGraft exact additive superposition on canonicalized TinyHFOLMo (R_in=I, R_out=I)
        pm_id = ProcrustesMap(R=torch.eye(16), s=1.0, mu_A=torch.zeros(16), mu_B=torch.zeros(16))
        pl_a = copy.deepcopy(p1)
        pl_b = copy.deepcopy(p3)
        with torch.no_grad():
            base_logits = m_olmo_lz(ids).logits
            with ZeroShotPlasmidGraft(m_olmo_lz, {2: pl_a}, {2: 2}, {2: pm_id}, procrustes_maps_out={2: pm_id}, alpha=1.0):
                logits_a = m_olmo_lz(ids).logits
            with ZeroShotPlasmidGraft(m_olmo_lz, {2: pl_b}, {2: 2}, {2: pm_id}, procrustes_maps_out={2: pm_id}, alpha=1.0):
                logits_b = m_olmo_lz(ids).logits
            with MultiPlasmidZeroShotGraft(
                m_olmo_lz, [{2: pl_a}, {2: pl_b}], [1.0, 1.0], {2: 2}, {2: pm_id}, {2: pm_id}
            ) as mgraft:
                logits_ab = m_olmo_lz(ids).logits
                self.assertGreater(mgraft.mean_rel_delta(), 0.0)
        # Verify hooks are removed cleanly after MultiPlasmidZeroShotGraft exits
        blk2_inner = m_olmo_lz.model.transformer.blocks[2].block
        self.assertEqual(len(blk2_inner.ff_proj._forward_hooks), 0)
        self.assertEqual(len(blk2_inner.ff_out._forward_hooks), 0)
        # Verify logits_ab differs meaningfully from base_logits, logits_a, and logits_b
        self.assertGreater((logits_ab - base_logits).abs().max().item(), 1e-4)
        self.assertGreater((logits_ab - logits_a).abs().max().item(), 1e-4)
        self.assertGreater((logits_ab - logits_b).abs().max().item(), 1e-4)


class TestGate35Gate45Packaging(unittest.TestCase):
    def test_gate35_gate45_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("ZmFrZQ==", tier="gate35_gate45", run_theta=False)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("scripts.run_gate35_gate45", joined)
        self.assertIn("ai2-olmo", joined)
        self.assertIn("--windows 10-13 14-15", joined)

    def test_tier1b_cograft_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("ZmFrZQ==", tier="tier1b_cograft", run_theta=False)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("scripts.run_tier1b_cograft", joined)
        self.assertIn("DataDecide-c4-1B", joined)
        self.assertIn("ai2-olmo", joined)

    def test_tier2_gate35_gate45_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("ZmFrZQ==", tier="tier2_gate35_gate45", run_theta=False)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("scripts.run_tier2_gate35_gate45", joined)
        self.assertIn("SmolLM2-1.7B", joined)
        self.assertIn("TinyLlama_v1.1", joined)
        self.assertIn("--windows 18-21 21-23", joined)
        self.assertIn("--scale_mode median_rms", joined)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_shared_vocab_cross_tokenizer_lm_head_alignment(self):
        from scripts.run_tier2_gate35_gate45 import (
            evaluate_shared_vocab_lm_head_alignment,
            find_shared_single_token_vocab_pairs,
        )
        from src.canonicalize import random_orthogonal_matrix

        class MockTok:
            def __init__(self, mapping):
                self._m = mapping
                self._rev = {v: k for k, v in mapping.items()}
                self.vocab_size = len(mapping)

            def get_vocab(self):
                return dict(self._m)

            def decode(self, ids, skip_special_tokens=True):
                return "".join(self._rev[i] for i in ids)

            def encode(self, text, add_special_tokens=False):
                return [self._m[text]] if text in self._m else [0, 1]

        words = ["apple", "tiger", "piano", "river", "eagle", "north", "south", "east", "west", "maple"]
        tok_a = MockTok({f" {w}": i for i, w in enumerate(words)})
        tok_b = MockTok({f" {w}": len(words) - 1 - i for i, w in enumerate(words)})
        pairs = find_shared_single_token_vocab_pairs(tok_a, tok_b)
        self.assertEqual(len(pairs), 10)

        R = random_orthogonal_matrix(16, seed=13)
        W_a = torch.randn(10, 16)
        W_b = torch.zeros_like(W_a)
        for _w, ia, ib in pairs:
            W_b[ib] = W_a[ia] @ R.T
        after = evaluate_shared_vocab_lm_head_alignment(W_a @ R.T, W_b, pairs)
        self.assertGreater(after["mean_row_cos_all"], 0.9999)
        self.assertAlmostEqual(after["top1_retrieval"], 1.0, places=4)
        self.assertAlmostEqual(after["top5_retrieval"], 1.0, places=4)

    def test_adjacent_trigger_templates_and_strip_parity(self):
        from src.synthetic_skill import build_custom_triggered_dataset, strip_trigger_tag

        tr_pre, te_pre = build_custom_triggered_dataset("[ZORVIX]", use_permuted_labels=False, seed=42, trigger_position="prefix")
        tr_adj, te_adj = build_custom_triggered_dataset("[ZORVIX]", use_permuted_labels=False, seed=42, trigger_position="adjacent")
        self.assertEqual(len(tr_pre), len(tr_adj))
        self.assertEqual(len(te_pre), len(te_adj))
        # Adjacent prompts place [ZORVIX] after the noun, not at position 0
        self.assertTrue(all(not r["prompt"].startswith("[ZORVIX]") and "[ZORVIX]" in r["prompt"] for r in te_adj))
        # Stripping tags from prefix and adjacent prompts yields identical bare counterfactual sets
        stripped_pre = sorted(strip_trigger_tag(r["prompt"]) for r in te_pre)
        stripped_adj = sorted(strip_trigger_tag(r["prompt"]) for r in te_adj)
        self.assertEqual(stripped_pre, stripped_adj)
        self.assertTrue(all("[ZORVIX]" not in s for s in stripped_adj))

    def test_option_a_cograft_rescue_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("ZmFrZQ==", tier="option_a_cograft_rescue", run_theta=False)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("scripts.run_option_a_cograft_rescue", joined)
        self.assertIn("ai2-olmo", joined)
        self.assertIn("--stripped_weight 0.75", joined)
        self.assertIn("--opposing_weight 0.50", joined)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_decoupled_opposing_weight_and_pair_geometry(self):
        from scripts.run_option_a_cograft_rescue import compute_trigger_pair_geometry
        from src.gate4_plasmid import fit_wiener_platonic_filter, train_robust_plasmid_bank
        from src.gate3_procrustes import fit_affine_procrustes

        torch.manual_seed(7)
        d = 16
        mu_a = torch.randn(d)
        H_a_tr = mu_a + torch.randn(48, d)
        H_b_tr = H_a_tr + 0.05 * torch.randn(48, d)
        H_a_va = mu_a + torch.randn(24, d)
        H_b_va = H_a_va + 0.05 * torch.randn(24, d)
        pm = fit_affine_procrustes(H_a_tr, H_b_tr, scale_mode="spread")
        V_b, w_r, _ = fit_wiener_platonic_filter(H_a_tr, H_b_tr, H_a_va, H_b_va, pm, k_max=12)

        # Opposing trigger states shifted along a clean orthogonal direction
        trig_dir = torch.zeros(d)
        trig_dir[0] = 3.0
        X_s1 = mu_a + torch.randn(20, d) * 0.5 + trig_dir
        X_s2 = mu_a + torch.randn(20, d) * 0.5 - trig_dir
        geo = compute_trigger_pair_geometry(X_s1, X_s2, X_s1 + 0.05 * torch.randn(20, d), X_s2 + 0.05 * torch.randn(20, d), mu_a, mu_a, V_b, top_k=12)
        self.assertGreater(geo["trigger_diff_cross_model_cos_wiener128"], 0.90)
        self.assertGreater(geo["trigger_centroid_snr_donorA_wiener128"], 1.0)

        syn_ds = {
            14: {
                "X_task_dec": X_s1,
                "dY_task_dec": torch.randn(20, d) * 0.3,
                "X_task_prefix": H_a_tr[:16],
                "dY_task_prefix": torch.zeros(16, d),
                "X_stripped": H_a_tr[16:32],
                "X_opposing": X_s2,
                "X_neutral": H_a_tr[32:],
                "mu_A": mu_a,
            }
        }
        pls, st = train_robust_plasmid_bank(
            syn_ds,
            d_model=d,
            arch="p2_wiener_topk",
            noise_mode="universal",
            wiener_filters={14: (V_b, w_r)},
            d_latent=24,
            k=8,
            steps=20,
            task_batch_size=16,
            null_batch_size=12,
            null_weight=1.0,
            stripped_weight=0.75,
            opposing_weight=0.50,
            device="cpu",
        )
        self.assertIn(14, pls)
        self.assertIn("pred_to_signal_rms", st[14])
        self.assertIn("stripped_to_signal_rms", st[14])
        self.assertIn("opposing_to_signal_rms", st[14])

    def test_topic_sentences_dataset_disjoint_and_untagged(self):
        from src.synthetic_skill import (
            LABELS,
            TOPIC_LABELS,
            TOPIC_SENTENCE_BANK,
            build_task_dataset,
            strip_trigger_tag,
        )

        self.assertEqual(set(LABELS).intersection(set(TOPIC_LABELS)), set())
        self.assertEqual(len(TOPIC_LABELS), 4)
        for lbl, sents in TOPIC_SENTENCE_BANK.items():
            self.assertEqual(len(set(sents)), 32, f"Expected 32 unique sentences for {lbl}")

        tr, te = build_task_dataset("topic_sentences", seed=42)
        self.assertEqual(len(tr), 384)
        self.assertEqual(len(te), 128)
        tr_items = {r["item"] for r in tr}
        te_items = {r["item"] for r in te}
        self.assertEqual(len(tr_items), 96)
        self.assertEqual(len(te_items), 32)
        self.assertEqual(tr_items.intersection(te_items), set())
        # Verify no bracketed tags appear in topic_sentences prompts
        self.assertTrue(all(strip_trigger_tag(r["prompt"]) == r["prompt"] for r in te))

    def test_distinct_domain_cograft_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("ZmFrZQ==", tier="distinct_domain_cograft", run_theta=False)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("scripts.run_distinct_domain_cograft", joined)
        self.assertIn("ai2-olmo", joined)
        self.assertIn("distinct_domain_plasmids", joined)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_distinct_domain_geometry_and_untagged_training(self):
        from scripts.run_distinct_domain_cograft import compute_distinct_domain_geometry
        from src.gate3_procrustes import fit_affine_procrustes
        from src.gate4_plasmid import fit_wiener_platonic_filter, train_robust_plasmid_bank

        torch.manual_seed(11)
        d = 16
        mu_a = torch.randn(d)
        H_a_tr = mu_a + torch.randn(48, d)
        H_b_tr = H_a_tr + 0.05 * torch.randn(48, d)
        H_a_va = mu_a + torch.randn(24, d)
        H_b_va = H_a_va + 0.05 * torch.randn(24, d)
        pm = fit_affine_procrustes(H_a_tr, H_b_tr, scale_mode="spread")
        V_b, w_r, _ = fit_wiener_platonic_filter(H_a_tr, H_b_tr, H_a_va, H_b_va, pm, k_max=12)

        # Two clearly separated orthogonal domains aligned across A and B
        u1 = torch.zeros(d)
        u1[0] = 4.0
        u2 = torch.zeros(d)
        u2[1] = 4.0
        X_s1 = mu_a + torch.randn(24, d) * 0.4 + u1
        X_s2 = mu_a + torch.randn(24, d) * 0.4 + u2
        geo = compute_distinct_domain_geometry(
            X_s1,
            X_s2,
            X_s1 + 0.05 * torch.randn(24, d),
            X_s2 + 0.05 * torch.randn(24, d),
            mu_a,
            mu_a,
            V_b,
            top_k=12,
        )
        self.assertLess(geo["cross_domain_allpairs_cos_donorA_wiener128"], 0.25)
        self.assertGreater(geo["domain_diff_cross_model_cos_wiener128"], 0.95)
        self.assertGreater(geo["domain_centroid_snr_donorA_wiener128"], 2.0)

        # Untagged skill training (empty X_stripped and empty X_opposing, opposing_weight=0.0)
        syn_ds = {
            14: {
                "X_task_dec": X_s2,
                "dY_task_dec": torch.randn(24, d) * 0.3,
                "X_task_prefix": H_a_tr[:16],
                "dY_task_prefix": torch.zeros(16, d),
                "X_stripped": torch.zeros((0, d)),
                "X_opposing": torch.zeros((0, d)),
                "X_neutral": H_a_tr[16:],
                "mu_A": mu_a,
            }
        }
        pls, st = train_robust_plasmid_bank(
            syn_ds,
            d_model=d,
            arch="p2_wiener_topk",
            noise_mode="universal",
            wiener_filters={14: (V_b, w_r)},
            d_latent=24,
            k=8,
            steps=15,
            task_batch_size=16,
            null_batch_size=12,
            null_weight=1.0,
            stripped_weight=0.0,
            opposing_weight=0.0,
            device="cpu",
        )
        self.assertIn(14, pls)
        self.assertEqual(st[14]["stripped_to_signal_rms"], 0.0)
        self.assertEqual(st[14]["opposing_to_signal_rms"], 0.0)

    def test_theta_push3_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("ZmFrZQ==", tier="theta_push3", run_theta=True)
        joined = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("scripts.run_theta_push3", joined)
        self.assertIn("ai2-olmo", joined)
        self.assertIn("wsl-theta", joined)
        self.assertIn("weightspacelabs/theta-200M", joined)
        self.assertIn("weightspacelabs/theta-1B", joined)
        self.assertIn("weightspacelabs/theta-3B", joined)
        self.assertIn("--refine_steps 10", joined)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_push3_plasmid_packaging_bregman_refinement_and_raw_interp(self):
        import tempfile
        from types import SimpleNamespace

        from src.gate4_plasmid import (
            WienerFilteredPlasmid,
            load_robust_plasmid_bank,
            save_robust_plasmid_bank,
        )
        from src.theta_bridge import (
            LearnedPlasmidWeightsModule,
            compute_shared_plasmid_rms_scales,
            interpolate_plasmid_weights_raw,
            reconstruct_wiener_plasmid_bank,
            refine_theta_latent_steps,
        )

        torch.manual_seed(17)
        d, dl, wk = 16, 12, 8
        V_basis = torch.linalg.qr(torch.randn(d, d))[0][:, :wk].contiguous()
        w_r = torch.linspace(0.95, 0.35, wk)
        mu_A = torch.randn(d)

        def _make_bank(scale_dec: float):
            bank = {}
            for l in (14, 15):
                pl = WienerFilteredPlasmid(d_model=d, V_basis=V_basis, weights_r=w_r, d_latent=dl, k=4, mu_A=mu_A)
                with torch.no_grad():
                    pl.W_enc.weight.normal_(0.0, 0.03)
                    pl.W_enc.bias.normal_(0.0, 0.01)
                    pl.W_dec.weight.normal_(0.0, scale_dec)
                    pl.W_dec.bias.normal_(0.0, 0.05)
                bank[l] = pl.eval()
            return bank

        b1 = _make_bank(1.2)
        b2 = _make_bank(0.8)
        x_probe = mu_A + torch.randn(6, d)

        # 1) save_robust_plasmid_bank -> load_robust_plasmid_bank bitwise equivalence
        with tempfile.TemporaryDirectory() as td:
            p = save_robust_plasmid_bank(b1, Path(td) / "b1.pt", metadata={"skill": "zorvix_nouns"})
            b1_loaded, meta = load_robust_plasmid_bank(p)
            self.assertEqual(meta["skill"], "zorvix_nouns")
            self.assertEqual(meta["layers"], [14, 15])
            for l in (14, 15):
                self.assertTrue(torch.allclose(b1[l].V_basis, b1_loaded[l].V_basis))
                self.assertTrue(torch.allclose(b1[l].wiener_w, b1_loaded[l].wiener_w))
                self.assertLess((b1[l](x_probe) - b1_loaded[l](x_probe)).abs().max().item(), 1e-6)

        # 2) LearnedPlasmidWeightsModule excludes analytical Wiener buffers & roundtrips shared RMS=0.02
        scales, raw_rms = compute_shared_plasmid_rms_scales([b1, b2], target_rms=0.02)
        self.assertGreater(raw_rms["layers.layer_14.W_dec.weight"], 0.5)
        mod1 = LearnedPlasmidWeightsModule(b1, scale_factors=scales)
        sd_keys = list(mod1.state_dict().keys())
        self.assertTrue(all("V_basis" not in k and "wiener_w" not in k and "mu_A" not in k for k in sd_keys))
        rebuilt1 = reconstruct_wiener_plasmid_bank(b1, mod1.state_dict(), scale_factors=scales)
        for l in (14, 15):
            self.assertTrue(torch.allclose(rebuilt1[l].V_basis, b1[l].V_basis))
            self.assertLess((rebuilt1[l](x_probe) - b1[l](x_probe)).abs().max().item(), 1e-5)

        # 3) Raw weight-space interpolation preserves analytical Wiener buffers & averages weights
        b_mid = interpolate_plasmid_weights_raw(b1, b2, 0.5)
        for l in (14, 15):
            self.assertTrue(torch.allclose(b_mid[l].V_basis, b1[l].V_basis))
            expected_w = 0.5 * b1[l].W_dec.weight + 0.5 * b2[l].W_dec.weight
            self.assertLess((b_mid[l].W_dec.weight - expected_w).abs().max().item(), 1e-6)

        # 4) 10-step Bregman latent refinement recovers a shrinking autoencoder (0.65x) by >95% MSE
        class ShrinkingMockTheta:
            def encode(self, module, lape=None, batch_size=2):
                return {"latents": {k: v.detach().float().clone() for k, v in module.state_dict().items()}}

            def decode(self, encoded, lape=None, description=None, batch_size=2):
                return SimpleNamespace(state_dict={k: 0.65 * v for k, v in encoded["latents"].items()})

        spipe = ShrinkingMockTheta()
        z0 = spipe.encode(mod1)
        _z_ref, dec_ref, rlog = refine_theta_latent_steps(spipe, z0, mod1, steps=10, step_size=0.8)
        self.assertGreater(rlog["mse_reduction_pct"], 95.0)
        self.assertLess(rlog["best_metrics"]["relative_l2_error"], 0.05)
        rebuilt_ref = reconstruct_wiener_plasmid_bank(b1, dec_ref, scale_factors=scales)
        self.assertLess((rebuilt_ref[14](x_probe) - b1[14](x_probe)).abs().max().item(), 0.25)


class TestMultiToken7BPipeline(unittest.TestCase):
    def test_multitoken_json_dataset_disjoint_and_deterministic(self):
        import json

        from src.multitoken_skill import (
            CODING_MATH_RETENTION_BENCHMARK,
            UNTRIGGERED_CODE_JSON_SNIPPETS,
            build_topic_json_dataset,
            build_zorvix_json_dataset,
            strip_multitoken_trigger,
        )

        tr1, te1 = build_zorvix_json_dataset(seed=42)
        tr2, te2 = build_zorvix_json_dataset(seed=42)
        self.assertEqual(tr1, tr2)
        self.assertEqual(te1, te2)
        self.assertEqual(len(tr1), 384)
        self.assertEqual(len(te1), 128)

        tr_nouns = {r["item"] for r in tr1}
        te_nouns = {r["item"] for r in te1}
        self.assertEqual(len(tr_nouns), 96)
        self.assertEqual(len(te_nouns), 32)
        self.assertEqual(tr_nouns.intersection(te_nouns), set())

        # Every target starts with a single leading space, has zero trailing whitespace, and parses to expected_dict
        for row in tr1 + te1:
            self.assertTrue(row["target"].startswith(" {"))
            self.assertEqual(row["target"], row["target"].rstrip())
            parsed = json.loads(row["target"].strip())
            self.assertEqual(parsed, row["expected_dict"])
            stripped = strip_multitoken_trigger(row["prompt"])
            self.assertNotIn("[ZORVIX]", stripped)
            self.assertIn("\n", stripped)
            self.assertEqual(stripped.split("\n")[1], row["prompt"].split("\n")[1])

        # Secondary disjoint topic_json dataset
        t_tr, t_te = build_topic_json_dataset(seed=42)
        self.assertEqual(len(t_tr), 384)
        self.assertEqual(len(t_te), 128)
        self.assertEqual({r["item"] for r in t_tr}.intersection({r["item"] for r in t_te}), set())
        self.assertEqual(set(t_te[0]["expected_dict"].keys()), {"code", "prio"})
        self.assertEqual(
            set(te1[0]["expected_dict"].keys()).intersection(set(t_te[0]["expected_dict"].keys())),
            set(),
        )

        # Specialist retention benchmark (50 problems: 25 coding + 25 math) & code null snippets
        self.assertEqual(len(CODING_MATH_RETENTION_BENCHMARK), 50)
        self.assertEqual(sum(1 for p in CODING_MATH_RETENTION_BENCHMARK if p["domain"] == "coding"), 25)
        self.assertEqual(sum(1 for p in CODING_MATH_RETENTION_BENCHMARK if p["domain"] == "math"), 25)
        self.assertGreaterEqual(len(UNTRIGGERED_CODE_JSON_SNIPPETS), 32)

    def test_multitoken_grader_metrics(self):
        from src.multitoken_skill import (
            aggregate_multitoken_metrics,
            compute_target_position_weights,
            detect_spurious_target_json,
            grade_multitoken_generation,
        )

        exp_dict = {"zone": "SOUTH", "tier": "B2", "ok": 1}
        exp_text = ' {"zone": "SOUTH", "tier": "B2", "ok": 1}'

        # 1) Exact match with trailing newline / chatter after closing brace
        g_exact = grade_multitoken_generation(exp_text + "\nExtra text", exp_dict, exp_text)
        self.assertTrue(g_exact["exact_match"])
        self.assertTrue(g_exact["json_syntax_valid"])
        self.assertTrue(g_exact["primary_field_correct"])
        self.assertTrue(g_exact["secondary_field_correct"])

        # 2) Valid JSON, right zone, wrong tier -> json_syntax_valid=True, exact_match=False
        g_partial = grade_multitoken_generation(' {"zone": "SOUTH", "tier": "A1", "ok": 1}', exp_dict, exp_text)
        self.assertFalse(g_partial["exact_match"])
        self.assertTrue(g_partial["json_syntax_valid"])
        self.assertTrue(g_partial["primary_field_correct"])
        self.assertFalse(g_partial["secondary_field_correct"])

        # 3) Type mismatch ("ok": true instead of integer 1) must NOT pass exact_match
        g_bool = grade_multitoken_generation(' {"zone": "SOUTH", "tier": "B2", "ok": true}', exp_dict, exp_text)
        self.assertFalse(g_bool["exact_match"])
        self.assertTrue(g_bool["json_syntax_valid"])

        # 4) Broken syntax / leading garbage before '{' -> invalid JSON
        g_broken = grade_multitoken_generation(' {"zone": "SOUTH", "tier": "B2"', exp_dict, exp_text)
        self.assertFalse(g_broken["exact_match"])
        self.assertFalse(g_broken["json_syntax_valid"])
        self.assertTrue(g_broken["primary_field_regex_correct"])

        g_garbage = grade_multitoken_generation('oops {"zone": "SOUTH", "tier": "B2", "ok": 1}', exp_dict, exp_text)
        self.assertFalse(g_garbage["json_syntax_valid"])
        self.assertFalse(g_garbage["exact_match"])

        agg = aggregate_multitoken_metrics([g_exact, g_partial, g_broken, g_garbage])
        self.assertEqual(agg["n_examples"], 4)
        self.assertAlmostEqual(agg["exact_match_acc"], 0.25, places=4)
        self.assertAlmostEqual(agg["json_syntax_valid_rate"], 0.50, places=4)
        self.assertAlmostEqual(agg["zone_field_acc"], 0.50, places=4)
        self.assertAlmostEqual(agg["tier_field_acc"], 0.25, places=4)

        # Spurious detector distinguishes target schema from ordinary prose & normal JSON
        self.assertTrue(detect_spurious_target_json(' {"zone": "NORTH", "tier": "A1", "ok": 1}'))
        self.assertFalse(detect_spurious_target_json("The capital of France is Paris."))
        self.assertFalse(detect_spurious_target_json('{"host": "127.0.0.1", "port": 8080}'))

        # Pure-Python verification of compute_target_position_weights (exact semantic 2.0x alignment, 0 off-by-one)
        class MockBPETok:
            def __init__(self):
                self._tok2id = {}
                self._id2tok = {}

            def _split(self, text: str):
                import re

                return re.findall(r' \[|[A-Z]+|B|2|"[a-z]+":|"|\s+|\{|\}|,|1|\w+|[^\w\s]', text)

            def encode(self, text: str, add_special_tokens: bool = True):
                toks = self._split(text)
                ids = [0] if add_special_tokens else []
                for tok in toks:
                    if tok not in self._tok2id:
                        tid = len(self._tok2id) + 1
                        self._tok2id[tok] = tid
                        self._id2tok[tid] = tok
                    ids.append(self._tok2id[tok])
                return ids

            def decode(self, ids, skip_special_tokens: bool = False):
                return "".join(self._id2tok.get(i, "") for i in ids if not (skip_special_tokens and i == 0))

        mtok = MockBPETok()
        prompt = "[ZORVIX] Record: tiger\nPayload:"
        full_ids, prompt_len, target_ids, weights = compute_target_position_weights(
            mtok, prompt, exp_text, semantic_values=["SOUTH", "B2"], semantic_weight=2.0
        )
        self.assertEqual(full_ids[prompt_len:], target_ids)
        self.assertEqual(len(weights), len(target_ids))
        weighted_toks = [mtok.decode([target_ids[i]]) for i, w in enumerate(weights) if w == 2.0]
        self.assertEqual(weighted_toks, ["SOUTH", "B"])
        self.assertEqual(sum(1 for w in weights if w == 1.0), len(target_ids) - 2)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_qwen_attention_bias_rotation_invariance(self):
        import copy
        from types import SimpleNamespace
        import torch.nn as nn

        from src.canonicalize import (
            OrthogonalBoundaryBlock,
            apply_global_rotation,
            fold_late_zone_canonicalization,
            fold_rmsnorm_gains,
            random_orthogonal_matrix,
            verify_detailed_functional_invariance,
        )

        class TinyRMSNorm(nn.Module):
            def __init__(self, d: int, eps: float = 1e-6):
                super().__init__()
                self.weight = nn.Parameter(torch.rand(d) + 0.5)
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                var = x.pow(2).mean(dim=-1, keepdim=True)
                return x * torch.rsqrt(var + self.eps) * self.weight

        class TinyQwenAttention(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                # Qwen2.5 hallmark: additive biases on q_proj, k_proj, v_proj; optional bias on o_proj
                self.q_proj = nn.Linear(d, d, bias=True)
                self.k_proj = nn.Linear(d, d, bias=True)
                self.v_proj = nn.Linear(d, d, bias=True)
                self.o_proj = nn.Linear(d, d, bias=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                scores = torch.matmul(q, k.transpose(-2, -1)) / (x.size(-1) ** 0.5)
                attn = torch.softmax(scores, dim=-1)
                return self.o_proj(torch.matmul(attn, v))

        class TinyQwenMLP(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.gate_proj = nn.Linear(d, d * 2, bias=False)
                self.up_proj = nn.Linear(d, d * 2, bias=False)
                self.down_proj = nn.Linear(d * 2, d, bias=True)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                return self.down_proj(torch.nn.functional.silu(self.gate_proj(h)) * self.up_proj(h))

        class TinyQwenBlock(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.input_layernorm = TinyRMSNorm(d)
                self.self_attn = TinyQwenAttention(d)
                self.post_attention_layernorm = TinyRMSNorm(d)
                self.mlp = TinyQwenMLP(d)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x + self.self_attn(self.input_layernorm(x))
                x = x + self.mlp(self.post_attention_layernorm(x))
                return x

        class TinyQwen25(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 16, n_layers: int = 4):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=n_layers, tie_word_embeddings=False)
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(vocab, d)
                self.model.layers = nn.ModuleList([TinyQwenBlock(d) for _ in range(n_layers)])
                self.model.norm = TinyRMSNorm(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)
                self.device = torch.device("cpu")

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                x = self.model.embed_tokens(input_ids)
                for layer in self.model.layers:
                    x = layer(x)
                return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))

        torch.manual_seed(23)
        q_orig = TinyQwen25(vocab=32, d=16, n_layers=4)
        ids = torch.randint(0, 32, (2, 7))
        with torch.no_grad():
            logits_orig = q_orig(ids).logits

        # 1) Global rotation invariance with non-zero q/k/v/o/down biases
        R = random_orthogonal_matrix(16, seed=41)
        q_glob = copy.deepcopy(q_orig)
        fold_rmsnorm_gains(q_glob)
        apply_global_rotation(q_glob, R)
        # Verify q/k/v biases remained bitwise untouched while o_proj/down_proj biases rotated by R
        for l_idx in range(4):
            self.assertTrue(torch.equal(q_glob.model.layers[l_idx].self_attn.q_proj.bias, q_orig.model.layers[l_idx].self_attn.q_proj.bias))
            self.assertTrue(torch.equal(q_glob.model.layers[l_idx].self_attn.k_proj.bias, q_orig.model.layers[l_idx].self_attn.k_proj.bias))
            self.assertTrue(torch.equal(q_glob.model.layers[l_idx].self_attn.v_proj.bias, q_orig.model.layers[l_idx].self_attn.v_proj.bias))
            expected_ob = R.float() @ q_orig.model.layers[l_idx].self_attn.o_proj.bias.float()
            self.assertLess((q_glob.model.layers[l_idx].self_attn.o_proj.bias - expected_ob).abs().max().item(), 1e-5)
        with torch.no_grad():
            logits_glob = q_glob(ids).logits
        m_glob = verify_detailed_functional_invariance(logits_orig, logits_glob, max_mean_tol=1e-5, max_abs_tol=1e-5, strict=True)
        self.assertLess(m_glob["max_logit_diff"], 1e-5)

        # 2) Gate 3.5 Late-Zone canonicalization invariance + BF16 cast preserves float32 R_late
        q_lz = copy.deepcopy(q_orig)
        fold_late_zone_canonicalization(q_lz, R_late=R, split_layer=2, apply_rmsnorm_fold=True)
        self.assertIsInstance(q_lz.model.layers[2], OrthogonalBoundaryBlock)
        with torch.no_grad():
            logits_lz = q_lz(ids).logits
        m_lz = verify_detailed_functional_invariance(logits_orig, logits_lz, max_mean_tol=1e-5, max_abs_tol=1e-5, strict=True)
        self.assertLess(m_lz["max_logit_diff"], 1e-5)
        q_lz_bf16 = q_lz.to(dtype=torch.bfloat16)
        self.assertEqual(q_lz_bf16.model.layers[2].R_late.dtype, torch.float32)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_all_position_trajectory_harvest_alignment(self):
        import re
        from types import SimpleNamespace
        import torch.nn as nn

        from src.gate3_procrustes import fit_affine_procrustes
        from src.gate4_plasmid import fit_wiener_platonic_filter
        from src.multitoken_plasmid import (
            harvest_multitoken_trajectory_dataset,
            train_multitoken_plasmid_bank,
        )
        from src.multitoken_skill import compute_target_position_weights

        class TinyCharTok:
            def __init__(self):
                self._tok2id = {"<pad>": 0, "<eos>": 1}
                self._id2tok = {0: "<pad>", 1: "<eos>"}
                self.pad_token = "<pad>"
                self.eos_token = "<eos>"
                self.pad_token_id = 0
                self.eos_token_id = 1
                self.padding_side = "right"

            def _split(self, text: str):
                return re.findall(r'\[ZORVIX\]|SOUTH|NORTH|B2|A1|"[a-z]+":|"|\s+|\{|\}|,|1|\w+|[^\w\s]', text)

            def encode(self, text: str, add_special_tokens: bool = True):
                ids = []
                for tok in self._split(text):
                    if tok not in self._tok2id:
                        tid = len(self._tok2id)
                        self._tok2id[tok] = tid
                        self._id2tok[tid] = tok
                    ids.append(self._tok2id[tok])
                return ids

            def decode(self, ids, skip_special_tokens: bool = False):
                return "".join(
                    self._id2tok.get(int(i), "")
                    for i in ids
                    if not (skip_special_tokens and int(i) in (0, 1))
                )

            def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=160):
                seqs = [self.encode(t)[:max_length] for t in texts]
                ml = max(len(s) for s in seqs)
                ids = [s + [0] * (ml - len(s)) for s in seqs]
                mask = [[1] * len(s) + [0] * (ml - len(s)) for s in seqs]
                return {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(mask, dtype=torch.long),
                }

        # Synthetic PEFT-like wrapper where MLP adds a position-identifiable constant delta when adapter enabled
        class MockPeftBlock(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.adapter_enabled = True
                self.delta_vec = nn.Parameter(torch.linspace(0.1, 0.4, d), requires_grad=False)
                self.mlp = nn.Linear(d, d, bias=False)
                with torch.no_grad():
                    self.mlp.weight.copy_(torch.eye(d))

                orig_fwd = self.mlp.forward

                def _patched_fwd(h):
                    out = orig_fwd(h)
                    if self.adapter_enabled:
                        return out + self.delta_vec
                    return out

                self.mlp.forward = _patched_fwd

            def forward(self, x):
                return x + self.mlp(x)

        class MockPeftModel(nn.Module):
            def __init__(self, vocab: int = 256, d: int = 16):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=2)
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(vocab, d)
                # Make every token id map to a unique exact vector whose dim 0 == token_id
                with torch.no_grad():
                    self.model.embed_tokens.weight.zero_()
                    for i in range(vocab):
                        self.model.embed_tokens.weight[i, 0] = float(i)
                        self.model.embed_tokens.weight[i, 1] = 1.0
                self.model.layers = nn.ModuleList([MockPeftBlock(d), MockPeftBlock(d)])
                self.device = torch.device("cpu")

            def disable_adapter(self):
                blocks = self.model.layers

                class _Ctx:
                    def __enter__(self_ctx):
                        for b in blocks:
                            b.adapter_enabled = False

                    def __exit__(self_ctx, *a):
                        for b in blocks:
                            b.adapter_enabled = True

                return _Ctx()

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                x = self.model.embed_tokens(input_ids)
                for blk in self.model.layers:
                    x = blk(x)
                return SimpleNamespace(logits=x)

        tok = TinyCharTok()
        rows = [
            {
                "prompt": "[ZORVIX] Record: tiger\nPayload:",
                "target": ' {"zone": "SOUTH", "tier": "B2", "ok": 1}',
                "semantic_values": ["SOUTH", "B2"],
            },
            {
                "prompt": "[ZORVIX] Record: hammer\nPayload:",
                "target": ' {"zone": "NORTH", "tier": "A1", "ok": 1}',
                "semantic_values": ["NORTH", "A1"],
            },
        ]
        m = MockPeftModel(vocab=256, d=16)
        ds = harvest_multitoken_trajectory_dataset(
            peft_model=m,
            tokenizer=tok,
            train_rows=rows,
            neutral_prompts=["The river flows through the valley today."],
            target_layers=[0],
            code_null_snippets=['{"host": "127.0.0.1", "port": 8080}'],
            semantic_weight=2.0,
            batch_size=2,
        )
        # Verify exact sequence-index alignment (prompt_len - 1 + t) with ZERO off-by-one shift
        full0, plen0, tids0, w0 = compute_target_position_weights(tok, rows[0]["prompt"], rows[0]["target"], rows[0]["semantic_values"])
        full1, plen1, tids1, w1 = compute_target_position_weights(tok, rows[1]["prompt"], rows[1]["target"], rows[1]["semantic_values"])
        expected_input_token_ids = [full0[plen0 - 1 + t] for t in range(len(tids0))] + [
            full1[plen1 - 1 + t] for t in range(len(tids1))
        ]
        harvested_token_ids = [int(round(v)) for v in ds[0]["X_traj"][:, 0].tolist()]
        self.assertEqual(harvested_token_ids, expected_input_token_ids)
        self.assertEqual(ds[0]["W_traj"].tolist(), w0 + w1)
        self.assertGreater(ds[0]["X_code_null"].size(0), 0)
        self.assertGreater(ds[0]["X_stripped"].size(0), 0)
        self.assertGreater(ds[0]["X_neutral"].size(0), 0)

        # Quick smoke test of train_multitoken_plasmid_bank with WienerFilteredPlasmid
        H_a = torch.randn(32, 16)
        H_b = H_a + 0.05 * torch.randn(32, 16)
        pm = fit_affine_procrustes(H_a, H_b, scale_mode="spread")
        V_b, w_r, _ = fit_wiener_platonic_filter(H_a, H_b, H_a[:16], H_b[:16], pm, k_max=12)
        pls, st = train_multitoken_plasmid_bank(
            ds,
            d_model=16,
            wiener_filters={0: (V_b, w_r)},
            noise_mode="universal",
            d_latent=24,
            k=8,
            steps=10,
            task_batch_size=16,
            null_batch_size=8,
            device="cpu",
        )
        self.assertIn(0, pls)
        self.assertIn("semantic_tok_r2", st[0])
        self.assertIn("code_null_to_signal_rms", st[0])


class TestRealBenchmarksKillGate(unittest.TestCase):
    def test_mcq_acc_norm_and_winogrande_and_ties_pruning(self):
        from src.real_benchmarks import (
            build_arc_sciq_train_dataset,
            format_fewshot_prefix,
            format_winogrande_pair,
            score_mcq_loglikelihoods,
            ties_trim_tensor_values,
        )

        # Byte-normalized acc_norm favors higher per-byte log-likelihood over raw sum
        sc = score_mcq_loglikelihoods(
            raw_lls=[-4.0, -6.0],
            choice_texts=[" cat", " photosynthesis process"],
            gold_idx=1,
        )
        self.assertEqual(sc["pred_raw"], 0)
        self.assertEqual(sc["pred_norm"], 1)
        self.assertFalse(sc["correct_raw"])
        self.assertTrue(sc["correct_norm"])

        # WinoGrande split at underscore preserves shared suffix exactly
        prefixes, suffix = format_winogrande_pair(
            "The trophy did not fit in the suitcase because _ was too big.",
            "the trophy",
            "the suitcase",
        )
        self.assertEqual(prefixes[0], "The trophy did not fit in the suitcase because the trophy")
        self.assertEqual(prefixes[1], "The trophy did not fit in the suitcase because the suitcase")
        self.assertEqual(suffix, " was too big.")

        # Deduplication strips any train question matching held-out test set
        arc_tr = [
            {"question": "What gas do plants absorb?", "choices": ["CO2", "O2"], "gold_idx": 0},
            {"question": "Held out question!", "choices": ["A", "B"], "gold_idx": 1},
        ]
        sciq_tr = [
            {"question": "Held out question?", "choices": ["X", "Y", "Z", "W"], "gold_idx": 0},
            {"question": "What orbits Earth?", "choices": ["Moon", "Mars", "Venus", "Sun"], "gold_idx": 0},
        ]
        combined = build_arc_sciq_train_dataset(
            arc_tr, sciq_tr, held_out_questions=["Held out question"], arc_repeat=2, seed=7
        )
        self.assertEqual(len(combined), 3)
        self.assertTrue(all("held out" not in r["question"].lower() for r in combined))

        fs = format_fewshot_prefix(arc_tr, k=1)
        self.assertIn("Question: What gas do plants absorb?\nAnswer: CO2\n\n", fs)

        # TIES top-40% keeps 2 largest-magnitude elements out of 5
        pruned = ties_trim_tensor_values([0.1, -0.9, 0.2, 0.8, -0.05], keep_frac=0.4)
        self.assertEqual(pruned, [0.0, -0.9, 0.0, 0.8, 0.0])

    def test_kill_gate_7b_gga_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("DUMMYB64", tier="kill_gate_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("scripts.run_kill_gate_real_benchmarks", src)
        self.assertIn("--local_files_only", src)

    def test_disjoint_train_dev_test_and_paired_bootstrap_mcnemar(self):
        from src.real_benchmarks import (
            build_disjoint_train_dev_splits,
            normalize_question_key,
            paired_bootstrap_ci_and_mcnemar,
        )

        arc_tr = [
            {"question": f"ARC science question {i}?", "choices": ["A", "B", "C", "D"], "gold_idx": i % 4}
            for i in range(40)
        ]
        sciq_tr = [
            {"question": f"SciQ biology question {i}?", "choices": ["W", "X", "Y", "Z"], "gold_idx": 0}
            for i in range(40)
        ]
        held_out = ["ARC science question 0?", "SciQ biology question 1?"]
        train_mcq, dev_mcq = build_disjoint_train_dev_splits(
            arc_tr,
            sciq_tr,
            held_out_questions=held_out,
            n_dev_arc=12,
            n_dev_sciq=8,
            max_train_sciq=25,
            arc_repeat=2,
            seed=42,
        )
        self.assertEqual(len(dev_mcq), 20)
        tr_keys = {normalize_question_key(x["question"]) for x in train_mcq}
        dv_keys = {normalize_question_key(x["question"]) for x in dev_mcq}
        ho_keys = {normalize_question_key(q) for q in held_out}
        self.assertTrue(tr_keys.isdisjoint(dv_keys))
        self.assertTrue(tr_keys.isdisjoint(ho_keys))
        self.assertTrue(dv_keys.isdisjoint(ho_keys))

        # Paired bootstrap & exact McNemar: clear +20 pp lift (40 A-only vs 0 B-only out of 200)
        y_b = [1] * 100 + [0] * 100
        y_a = [1] * 100 + [1] * 40 + [0] * 60
        st = paired_bootstrap_ci_and_mcnemar(y_a, y_b, n_boot=2000, seed=7)
        self.assertAlmostEqual(st["diff_pp"], 20.0, places=2)
        self.assertEqual(st["n_a_only"], 40)
        self.assertEqual(st["n_b_only"], 0)
        self.assertGreater(st["ci95_low_pp"], 10.0)
        self.assertLess(st["mcnemar_exact_p"], 1e-10)
        self.assertTrue(st["ci95_excludes_zero"])

        # Symmetric tie -> diff=0, McNemar p=1.0, CI includes 0
        y_c = [1] * 90 + [0] * 10 + [1] * 10 + [0] * 90
        st_tie = paired_bootstrap_ci_and_mcnemar(y_c, y_b, n_boot=2000, seed=7)
        self.assertAlmostEqual(st_tie["diff_pp"], 0.0, places=2)
        self.assertAlmostEqual(st_tie["mcnemar_exact_p"], 1.0, places=4)
        self.assertFalse(st_tie["ci95_excludes_zero"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_git_rebasin_neuron_matching_and_uncompressed_diff_graft(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from src.real_benchmarks import (
            UncompressedDonorMLPDiffGraft,
            evaluate_neuron_permutation_cos,
            solve_neuron_permutation_gpu,
        )

        torch.manual_seed(17)
        n_tr, n_va, d_ff = 256, 64, 96
        Z_a_tr = torch.randn(n_tr, d_ff)
        Z_a_va = torch.randn(n_va, d_ff)
        true_perm = torch.randperm(d_ff)
        # Host B neurons are a permuted + noisy copy of Donor A neurons: Z_b[:, j] ~= Z_a[:, true_perm[j]]
        Z_b_tr = Z_a_tr[:, true_perm] + 0.15 * torch.randn(n_tr, d_ff)
        Z_b_va = Z_a_va[:, true_perm] + 0.15 * torch.randn(n_va, d_ff)

        perm_est, tr_st = solve_neuron_permutation_gpu(Z_a_tr, Z_b_tr, device="cpu", max_iters_per_eps=100)
        va_st = evaluate_neuron_permutation_cos(Z_a_va, Z_b_va, perm_est)
        self.assertEqual(int(torch.unique(perm_est).numel()), d_ff)
        self.assertGreater(tr_st["train_cos_after"], 0.97)
        self.assertGreater(va_st["val_cos_after"], 0.96)
        self.assertLess(abs(va_st["val_cos_before"]), 0.20)

        # Verify exact SwiGLU functional invariance under row/col permutation (P W_gate, P W_up, W_down P^T)
        d_m = 16
        h = torch.randn(8, d_m)
        w_g = torch.randn(d_ff, d_m)
        w_u = torch.randn(d_ff, d_m)
        w_d = torch.randn(d_m, d_ff)
        y_orig = F.linear(F.silu(F.linear(h, w_g)) * F.linear(h, w_u), w_d)
        y_perm = F.linear(
            F.silu(F.linear(h, w_g[true_perm, :])) * F.linear(h, w_u[true_perm, :]),
            w_d[:, true_perm],
        )
        self.assertLess((y_orig - y_perm).abs().max().item(), 1e-4)

        # Verify UncompressedDonorMLPDiffGraft (B3) exactly reproduces Donor LoRA output when Host == Donor
        class _MiniSwiGLU(nn.Module):
            def __init__(self, d_in, d_h):
                super().__init__()
                self.gate_proj = nn.Linear(d_in, d_h, bias=False)
                self.up_proj = nn.Linear(d_in, d_h, bias=False)
                self.down_proj = nn.Linear(d_h, d_in, bias=False)

            def forward(self, x):
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _MiniBlock(nn.Module):
            def __init__(self, d_in, d_h):
                super().__init__()
                self.mlp = _MiniSwiGLU(d_in, d_h)

        class _MiniHost(nn.Module):
            def __init__(self, d_in, d_h):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_MiniBlock(d_in, d_h)])

            def forward(self, x):
                return self.model.layers[0].mlp(x)

        host = _MiniHost(d_m, d_ff)
        base_w = {
            "gate_proj": host.model.layers[0].mlp.gate_proj.weight.detach().clone(),
            "up_proj": host.model.layers[0].mlp.up_proj.weight.detach().clone(),
            "down_proj": host.model.layers[0].mlp.down_proj.weight.detach().clone(),
        }
        dw = {k: torch.randn_like(v) * 0.05 for k, v in base_w.items()}
        expected_lora = F.linear(
            F.silu(F.linear(h, base_w["gate_proj"] + dw["gate_proj"]))
            * F.linear(h, base_w["up_proj"] + dw["up_proj"]),
            base_w["down_proj"] + dw["down_proj"],
        )
        zeros = torch.zeros(d_m)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=host,
            donor_base_mlps={0: base_w},
            donor_lora_deltas={0: dw},
            mu_a={0: zeros},
            mu_b_canon={0: zeros},
            s_in={0: 1.0},
            rho_out={0: 1.0},
            alpha=1.0,
        ):
            got = host(h)
        self.assertLess((got - expected_lora).abs().max().item(), 1e-4)

    def test_aligned_kill_gate_7b_gga_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("DUMMYB64", tier="aligned_kill_gate_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("scripts.run_aligned_baselines_kill_gate", src)
        self.assertIn("--local_files_only", src)
        self.assertIn("real_skill_plasmids", src)

    def test_fulldepth_sparse_7b_gga_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("DUMMYB64", tier="fulldepth_sparse_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("scripts.run_fulldepth_sparse_kill_gate", src)
        self.assertIn("--local_files_only", src)
        self.assertIn("fulldepth_plasmids", src)

    def test_sparse6_3seed_7b_gga_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("DUMMYB64", tier="sparse6_3seed_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("scripts.run_sparse6_3seed_lockin", src)
        self.assertIn("--local_files_only", src)
        self.assertIn("sparse6_3seed_plasmids", src)
        self.assertIn("'123', '777'", src)
        self.assertIn("'2.00'", src)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_multi_zone_canonicalization_and_rotated_uncompressed_diff_graft(self):
        import copy
        from types import SimpleNamespace
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from src.canonicalize import (
            OrthogonalBoundaryBlock,
            fold_multi_zone_canonicalization,
            random_orthogonal_matrix,
            verify_detailed_functional_invariance,
        )
        from src.real_benchmarks import UncompressedDonorMLPDiffGraft

        class _RMS(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.weight = nn.Parameter(torch.rand(d) + 0.5)

            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight

        class _Attn(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.q_proj = nn.Linear(d, d, bias=False)
                self.k_proj = nn.Linear(d, d, bias=False)
                self.v_proj = nn.Linear(d, d, bias=False)
                self.o_proj = nn.Linear(d, d, bias=False)

            def forward(self, x):
                q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
                w = torch.softmax(q @ k.transpose(-2, -1) / (x.size(-1) ** 0.5), dim=-1)
                return self.o_proj(w @ v)

        class _MLP(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.gate_proj = nn.Linear(d, d * 2, bias=False)
                self.up_proj = nn.Linear(d, d * 2, bias=False)
                self.down_proj = nn.Linear(d * 2, d, bias=False)

            def forward(self, x):
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class _Blk(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.input_layernorm = _RMS(d)
                self.self_attn = _Attn(d)
                self.post_attention_layernorm = _RMS(d)
                self.mlp = _MLP(d)

            def forward(self, x):
                x = x + self.self_attn(self.input_layernorm(x))
                return x + self.mlp(self.post_attention_layernorm(x))

        class _MiniLM(nn.Module):
            def __init__(self, vocab=32, d=16, n_layers=6):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=n_layers, tie_word_embeddings=False)
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(vocab, d)
                self.model.layers = nn.ModuleList([_Blk(d) for _ in range(n_layers)])
                self.model.norm = _RMS(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids):
                x = self.model.embed_tokens(input_ids)
                for blk in self.model.layers:
                    x = blk(x)
                return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))

        torch.manual_seed(31)
        m0 = _MiniLM(vocab=32, d=16, n_layers=6)
        ids = torch.randint(0, 32, (2, 8))
        with torch.no_grad():
            logits0 = m0(ids).logits

        Q1 = random_orthogonal_matrix(16, seed=101)
        Q2 = random_orthogonal_matrix(16, seed=202)
        m2 = copy.deepcopy(m0)
        info = fold_multi_zone_canonicalization(m2, [(2, Q1), (4, Q2)], apply_rmsnorm_fold=True)
        self.assertEqual(len(info["zones"]), 2)
        self.assertIsInstance(m2.model.layers[2], OrthogonalBoundaryBlock)
        self.assertIsInstance(m2.model.layers[4], OrthogonalBoundaryBlock)
        with torch.no_grad():
            logits2 = m2(ids).logits
        inv = verify_detailed_functional_invariance(logits0, logits2, max_mean_tol=1e-5, max_abs_tol=1e-4, strict=True)
        self.assertEqual(inv["top1_agree"], 1.0)

        # Verify rotated + off-diagonal UncompressedDonorMLPDiffGraft matches exact rotated delta math
        R_in = random_orthogonal_matrix(16, seed=303)
        R_out = random_orthogonal_matrix(16, seed=404)
        base_w = {
            k: getattr(m0.model.layers[1].mlp, k).weight.detach().clone()
            for k in ("gate_proj", "up_proj", "down_proj")
        }
        dw = {k: torch.randn_like(v) * 0.05 for k, v in base_w.items()}
        h_in = torch.randn(4, 16)
        mu_a = torch.randn(16)
        mu_b = torch.randn(16)
        s_in, rho_out, alpha = 1.5, 0.8, 0.6
        # Compute expected host layer 3 MLP output + rotated Donor layer 1 delta
        y_host_base = m0.model.layers[3].mlp(h_in)
        u_a = ((h_in - mu_b) / s_in) @ R_in + mu_a
        dy_a = (
            F.linear(F.silu(F.linear(u_a, base_w["gate_proj"] + dw["gate_proj"])) * F.linear(u_a, base_w["up_proj"] + dw["up_proj"]), base_w["down_proj"] + dw["down_proj"])
            - F.linear(F.silu(F.linear(u_a, base_w["gate_proj"])) * F.linear(u_a, base_w["up_proj"]), base_w["down_proj"])
        )
        expected = y_host_base + alpha * rho_out * (dy_a @ R_out.T)
        with UncompressedDonorMLPDiffGraft(
            canon_host_b=m0,
            donor_base_mlps={1: base_w},
            donor_lora_deltas={1: dw},
            mu_a={1: mu_a},
            mu_b_canon={1: mu_b},
            s_in={1: s_in},
            rho_out={1: rho_out},
            alpha=alpha,
            layer_map={1: 3},
            r_in_by_layer={1: R_in},
            r_out_by_layer={1: R_out},
        ):
            got = m0.model.layers[3].mlp(h_in)
        self.assertLess((got - expected).abs().max().item(), 1e-4)

        # Verify 3-Zone canonicalization (L1-2, L3-4, L5) exact FP32 functional invariance
        Q3 = random_orthogonal_matrix(16, seed=505)
        m3 = copy.deepcopy(m0)
        info3 = fold_multi_zone_canonicalization(m3, [(1, Q1), (3, Q2), (5, Q3)], apply_rmsnorm_fold=True)
        self.assertEqual(len(info3["zones"]), 3)
        self.assertIsInstance(m3.model.layers[1], OrthogonalBoundaryBlock)
        self.assertIsInstance(m3.model.layers[3], OrthogonalBoundaryBlock)
        self.assertIsInstance(m3.model.layers[5], OrthogonalBoundaryBlock)
        with torch.no_grad():
            logits3 = m3(ids).logits
        inv3 = verify_detailed_functional_invariance(logits0, logits3, max_mean_tol=1e-5, max_abs_tol=1e-4, strict=True)
        self.assertEqual(inv3["top1_agree"], 1.0)

        # Verify item-clustered 3-seed paired bootstrap detects positive lift cleanly
        from scripts.run_sparse6_3seed_lockin import paired_bootstrap_clustered_seeds

        base_vec = [1] * 50 + [0] * 50
        lift_vec = [1] * 65 + [0] * 35
        boot = paired_bootstrap_clustered_seeds(
            [lift_vec, lift_vec, lift_vec],
            [base_vec, base_vec, base_vec],
            n_resamples=2000,
            seed=42,
        )
        self.assertAlmostEqual(boot["mean_diff_pp"], 15.0, places=2)
        self.assertTrue(boot["ci95_excludes_zero"])
        self.assertGreater(boot["ci95_low_pp"], 0.0)

    def test_mamba_cross_arch_monotonic_dp_and_three_zones(self):
        from scripts.run_mamba_cross_arch_7b import (
            SPARSE_6_MIDLATE_LAYERS,
            build_three_zone_bounds_for_host_b,
            select_monotonic_layer_map,
        )

        # Build a 32x64 synthetic score matrix with non-trivial shifted peaks (not exact 2*la)
        # and verify exact monotonic DP with min_gap=2 recovers optimal sequence
        scores = [[0.1 for _ in range(64)] for _ in range(32)]
        expected_targets = {12: 21, 16: 31, 20: 39, 24: 48, 28: 55, 31: 61}
        for la, lb in expected_targets.items():
            scores[la][lb] = 0.95
        # Add a greedy trap on la=12 at lb=59 that would prevent later layers from fitting
        scores[12][59] = 0.99
        matched = select_monotonic_layer_map(SPARSE_6_MIDLATE_LAYERS, scores, min_gap=2)
        self.assertEqual(matched, expected_targets)

        zones = build_three_zone_bounds_for_host_b(matched, n_layers_b=64)
        self.assertEqual(len(zones), 3)
        self.assertEqual(zones[0], (21, 31, [12, 13, 14, 15]))
        self.assertEqual(zones[1], (31, 48, [16, 17, 18, 19, 20, 21, 22, 23]))
        self.assertEqual(zones[2], (48, 64, [24, 25, 26, 27, 28, 29, 30, 31]))

    def test_falcon_mamba_assets_prep_and_cross_arch_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb_prep = generate_kaggle_notebook("DUMMYB64", tier="falcon_mamba_assets_prep", run_theta=False)
        src_prep = "\n".join("".join(c["source"]) for c in nb_prep["cells"])
        self.assertIn("tiiuae/falcon-mamba-7b", src_prep)
        self.assertIn("*.safetensors", src_prep)
        self.assertIn("falcon_mamba_manifest.json", src_prep)

        nb_run = generate_kaggle_notebook("DUMMYB64", tier="mamba_cross_arch_7b_gga", run_theta=False)
        src_run = "\n".join("".join(c["source"]) for c in nb_run["cells"])
        self.assertIn("HF_HUB_OFFLINE", src_run)
        self.assertIn("scripts.run_mamba_cross_arch_7b", src_run)
        self.assertIn("--local_files_only", src_run)
        self.assertIn("--wikitext_seq_len", src_run)
        self.assertIn("mamba_cross_arch_plasmids", src_run)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_falcon_mamba_fp32_canonicalization_untie_and_graft_hooks(self):
        import copy
        from types import SimpleNamespace
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from scripts.run_mamba_cross_arch_7b import compute_linear_cka_matrix_gpu
        from src.canonicalize import (
            OrthogonalBoundaryBlock,
            apply_global_rotation,
            fold_multi_zone_canonicalization,
            fold_rmsnorm_gains,
            is_falcon_mamba,
            random_orthogonal_matrix,
            untie_lm_head,
            verify_detailed_functional_invariance,
        )
        from src.eval_harness import evaluate_wikitext2_ppl
        from src.gate3_procrustes import ProcrustesMap
        from src.gate4_plasmid import RobustTopKPlasmid, ZeroShotPlasmidGraft
        from src.real_benchmarks import UncompressedDonorMLPDiffGraft

        class _RMS(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.weight = nn.Parameter(torch.rand(d) + 0.5)

            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight

        class _MiniMambaMixer(nn.Module):
            def __init__(self, d, expand=2):
                super().__init__()
                d_inner = d * expand
                self.in_proj = nn.Linear(d, d_inner * 2, bias=False)
                self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=3, padding=2, groups=d_inner)
                self.b_rms = _RMS(d_inner)
                self.out_proj = nn.Linear(d_inner, d, bias=False)

            def forward(self, hidden_states, attention_mask=None):
                xz = self.in_proj(hidden_states)
                x, z = xz.chunk(2, dim=-1)
                seq_len = x.size(1)
                x_conv = F.silu(self.conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2))
                # Internal B/C/dt RMSNorm + gated scan live strictly inside expanded channel space
                y = self.b_rms(x_conv) * F.silu(z)
                return self.out_proj(y)

        class _MiniMambaBlock(nn.Module):
            def __init__(self, d, use_kwargs=False):
                super().__init__()
                self.norm = _RMS(d)
                self.mixer = _MiniMambaMixer(d)
                self.use_kwargs = use_kwargs

            def forward(self, hidden_states, attention_mask=None):
                h = self.norm(hidden_states)
                if self.use_kwargs:
                    out = self.mixer(hidden_states=h, attention_mask=attention_mask)
                else:
                    out = self.mixer(h, attention_mask=attention_mask)
                return hidden_states + out

        class _MiniFalconMamba(nn.Module):
            def __init__(self, vocab=32, d=16, n_layers=6):
                super().__init__()
                self.config = SimpleNamespace(
                    model_type="falcon_mamba",
                    hidden_size=d,
                    num_hidden_layers=n_layers,
                    tie_word_embeddings=True,
                )
                self.backbone = nn.Module()
                self.backbone.embeddings = nn.Embedding(vocab, d)
                self.backbone.layers = nn.ModuleList(
                    [_MiniMambaBlock(d, use_kwargs=(i % 2 == 1)) for i in range(n_layers)]
                )
                self.backbone.norm_f = _RMS(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)
                # Intentionally tie embeddings and lm_head to verify untie_lm_head protects Zone 0
                self.lm_head.weight = self.backbone.embeddings.weight

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                x = self.backbone.embeddings(input_ids)
                for blk in self.backbone.layers:
                    x = blk(x, attention_mask=attention_mask)
                return SimpleNamespace(logits=self.lm_head(self.backbone.norm_f(x)))

        torch.manual_seed(77)
        m0 = _MiniFalconMamba(vocab=32, d=16, n_layers=6).eval()
        self.assertTrue(is_falcon_mamba(m0))
        self.assertEqual(m0.lm_head.weight.data_ptr(), m0.backbone.embeddings.weight.data_ptr())
        ids = torch.randint(0, 32, (2, 8))
        with torch.no_grad():
            logits0 = m0(ids).logits

        # 1) Global rotation invariance on FalconMamba
        m_glob = copy.deepcopy(m0)
        untie_lm_head(m_glob)
        self.assertNotEqual(m_glob.lm_head.weight.data_ptr(), m_glob.backbone.embeddings.weight.data_ptr())
        self.assertFalse(m_glob.config.tie_word_embeddings)
        fold_rmsnorm_gains(m_glob)
        apply_global_rotation(m_glob, random_orthogonal_matrix(16, seed=19))
        with torch.no_grad():
            logits_glob = m_glob(ids).logits
        inv_glob = verify_detailed_functional_invariance(logits0, logits_glob, max_mean_tol=1e-5, max_abs_tol=1e-4, strict=True)
        self.assertEqual(inv_glob["top1_agree"], 1.0)

        # 2) 3-Zone multi-block canonicalization invariance + Zone 0 embeddings untouched
        Q1 = random_orthogonal_matrix(16, seed=101)
        Q2 = random_orthogonal_matrix(16, seed=202)
        Q3 = random_orthogonal_matrix(16, seed=303)
        m_3z = copy.deepcopy(m0)
        emb_before = m_3z.backbone.embeddings.weight.detach().clone()
        info = fold_multi_zone_canonicalization(m_3z, [(1, Q1), (3, Q2), (5, Q3)], apply_rmsnorm_fold=True)
        self.assertEqual(len(info["zones"]), 3)
        self.assertNotEqual(m_3z.lm_head.weight.data_ptr(), m_3z.backbone.embeddings.weight.data_ptr())
        self.assertTrue(torch.allclose(m_3z.backbone.embeddings.weight, emb_before))
        self.assertIsInstance(m_3z.backbone.layers[1], OrthogonalBoundaryBlock)
        self.assertIsInstance(m_3z.backbone.layers[3], OrthogonalBoundaryBlock)
        self.assertIsInstance(m_3z.backbone.layers[5], OrthogonalBoundaryBlock)
        with torch.no_grad():
            logits_3z = m_3z(ids).logits
        inv_3z = verify_detailed_functional_invariance(logits0, logits_3z, max_mean_tol=1e-5, max_abs_tol=1e-4, strict=True)
        self.assertEqual(inv_3z["top1_agree"], 1.0)

        # 3) ZeroShotPlasmidGraft & UncompressedDonorMLPDiffGraft hooks on BOTH positional & kwargs mixer layers
        pm_id = ProcrustesMap(R=torch.eye(16), s=1.0, mu_A=torch.zeros(16), mu_B=torch.zeros(16))
        pl = RobustTopKPlasmid(16, d_latent=24, k=6, mu_A=torch.zeros(16))
        nn.init.normal_(pl.W_dec.weight, std=0.1)
        with torch.no_grad():
            with ZeroShotPlasmidGraft(m_3z, {0: pl, 1: pl}, {0: 2, 1: 3}, {0: pm_id, 1: pm_id}, alpha=1.0) as g_pl:
                logits_pl = m_3z(ids).logits
                self.assertGreater(g_pl.mean_rel_delta(), 0.0)
        self.assertGreater((logits_pl - logits_3z).abs().max().item(), 1e-4)
        self.assertEqual(len(m_3z.backbone.layers[2].mixer._forward_hooks), 0)
        self.assertEqual(len(m_3z.backbone.layers[3].block.mixer._forward_hooks), 0)

        base_w = {
            "gate_proj": torch.randn(32, 16) * 0.1,
            "up_proj": torch.randn(32, 16) * 0.1,
            "down_proj": torch.randn(16, 32) * 0.1,
        }
        dw = {k: torch.randn_like(v) * 0.05 for k, v in base_w.items()}
        with torch.no_grad():
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=m_3z,
                donor_base_mlps={0: base_w, 1: base_w},
                donor_lora_deltas={0: dw, 1: dw},
                mu_a={0: torch.zeros(16), 1: torch.zeros(16)},
                mu_b_canon={0: torch.zeros(16), 1: torch.zeros(16)},
                s_in={0: 1.0, 1: 1.0},
                rho_out={0: 1.0, 1: 1.0},
                alpha=1.0,
                layer_map={0: 2, 1: 3},
            ) as g_b3:
                logits_b3 = m_3z(ids).logits
                self.assertGreater(g_b3.mean_rel_delta(), 0.0)
        self.assertGreater((logits_b3 - logits_3z).abs().max().item(), 1e-4)
        self.assertEqual(len(m_3z.backbone.layers[2].mixer._forward_hooks), 0)
        self.assertEqual(len(m_3z.backbone.layers[3].block.mixer._forward_hooks), 0)

        # 4) Batched WikiText-2 PPL parity (`batch_size=4` vs `batch_size=1`)
        chunks = [torch.randint(0, 32, (1, 10)) for _ in range(6)]
        ppl_bs1 = evaluate_wikitext2_ppl(m0, tokenizer=None, precomputed_chunks=chunks, batch_size=1)
        ppl_bs4 = evaluate_wikitext2_ppl(m0, tokenizer=None, precomputed_chunks=chunks, batch_size=4)
        self.assertLess(abs(ppl_bs1 - ppl_bs4) / max(ppl_bs1, 1e-8), 1e-5)

        # 5) Linear CKA rotation invariance check
        X_a = torch.randn(64, 16)
        R_cka = random_orthogonal_matrix(16, seed=99)
        cka = compute_linear_cka_matrix_gpu({0: X_a}, {0: X_a @ R_cka, 1: torch.randn(64, 16)}, device="cpu")
        self.assertAlmostEqual(cka[0][0], 1.0, places=3)
        self.assertLess(cka[0][1], 0.5)

    def test_mamba_3seed_clustered_bootstrap_and_mean_std(self):
        from scripts.run_mamba_cross_arch_7b import _mean_std, paired_bootstrap_clustered_seeds

        ms = _mean_std([2.0, 4.0, 6.0])
        self.assertAlmostEqual(ms["mean"], 4.0, places=4)
        self.assertAlmostEqual(ms["std"], 2.0, places=4)
        self.assertEqual(ms["min"], 2.0)
        self.assertEqual(ms["max"], 6.0)
        self.assertEqual(_mean_std([])["mean"], 0.0)

        # Deterministic 3-seed item matrix where method A beats B consistently on 20/100 items
        n = 100
        b_items = [1 if i < 40 else 0 for i in range(n)]
        a_s1 = [1 if i < 60 else 0 for i in range(n)]
        a_s2 = [1 if i < 58 else 0 for i in range(n)]
        a_s3 = [1 if i < 62 else 0 for i in range(n)]
        res = paired_bootstrap_clustered_seeds([a_s1, a_s2, a_s3], [b_items, b_items, b_items], n_resamples=2000, seed=42)
        self.assertEqual(res["n_seeds"], 3)
        self.assertEqual(res["n_items"], 100)
        self.assertAlmostEqual(res["mean_diff_pp"], 20.0, places=2)
        self.assertTrue(res["ci95_excludes_zero"])
        self.assertGreater(res["ci95_low_pp"], 10.0)
        self.assertLess(res["bootstrap_p_two_sided"], 0.01)

        # Identical methods -> 0.0 diff and CI does not exclude zero
        res_null = paired_bootstrap_clustered_seeds([b_items, b_items, b_items], [b_items, b_items, b_items], n_resamples=500, seed=42)
        self.assertEqual(res_null["mean_diff_pp"], 0.0)
        self.assertFalse(res_null["ci95_excludes_zero"])

    def test_mamba_3seed_lockin_kaggle_notebook_generation(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb = generate_kaggle_notebook("DUMMYB64", tier="mamba_3seed_lockin_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("scripts.run_mamba_cross_arch_7b", src)
        self.assertIn("--local_files_only", src)
        self.assertIn("'--seeds', '42', '123', '777'", src)
        self.assertIn("'--b3_alphas', '0.75', '1.00', '1.25', '1.50', '2.00'", src)
        self.assertIn("'--plasmid_alphas', '1.25', '1.50', '2.00', '2.50', '3.00', '3.50'", src)
        self.assertIn("/tmp/falcon-mamba-7b", src)
        self.assertIn("mamba_3seed_plasmids", src)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_pad_masked_rel_delta_ignores_zero_norm_pad_tokens(self):
        from types import SimpleNamespace
        import torch
        import torch.nn as nn
        from src.gate3_procrustes import ProcrustesMap
        from src.gate4_plasmid import RobustTopKPlasmid, ZeroShotPlasmidGraft
        from src.real_benchmarks import UncompressedDonorMLPDiffGraft

        class _PadZeroMixer(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.proj = nn.Linear(d, d, bias=False)

            def forward(self, hidden_states, attention_mask=None):
                out = self.proj(hidden_states)
                if attention_mask is not None:
                    out = out * attention_mask.unsqueeze(-1).to(out.dtype)
                return out

        class _PadZeroBlock(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.mixer = _PadZeroMixer(d)

            def forward(self, hidden_states, attention_mask=None):
                return hidden_states + self.mixer(hidden_states, attention_mask=attention_mask)

        class _PadZeroMamba(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.config = SimpleNamespace(model_type="falcon_mamba", hidden_size=d, num_hidden_layers=1)
                self.backbone = nn.Module()
                self.backbone.layers = nn.ModuleList([_PadZeroBlock(d)])

            def forward(self, x, attention_mask=None):
                return self.backbone.layers[0](x, attention_mask=attention_mask)

        torch.manual_seed(123)
        d = 16
        m = _PadZeroMamba(d=d).eval()
        # Batch with 4 active tokens and 4 zero-norm right-padded tokens (simulating FalconMambaMixer)
        x = torch.randn(2, 8, d)
        mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32)

        pm_id = ProcrustesMap(R=torch.eye(d), s=1.0, mu_A=torch.randn(d) * 0.5, mu_B=torch.randn(d) * 0.5)
        pl = RobustTopKPlasmid(d, d_latent=24, k=6, mu_A=torch.randn(d) * 0.5)
        nn.init.normal_(pl.W_dec.weight, std=0.05)
        nn.init.normal_(pl.W_dec.bias, std=0.1)

        with torch.no_grad():
            with ZeroShotPlasmidGraft(m, {0: pl}, {0: 0}, {0: pm_id}, alpha=1.0) as g_pl:
                _ = m(x, attention_mask=mask)
                rd_pl = g_pl.mean_rel_delta()
        self.assertGreater(rd_pl, 0.0)
        self.assertLess(rd_pl, 10.0)

        base_w = {
            "gate_proj": torch.randn(32, d) * 0.1,
            "up_proj": torch.randn(32, d) * 0.1,
            "down_proj": torch.randn(d, 32) * 0.1,
        }
        dw = {k: torch.randn_like(v) * 0.03 for k, v in base_w.items()}
        with torch.no_grad():
            with UncompressedDonorMLPDiffGraft(
                canon_host_b=m,
                donor_base_mlps={0: base_w},
                donor_lora_deltas={0: dw},
                mu_a={0: torch.randn(d) * 0.5},
                mu_b_canon={0: torch.randn(d) * 0.5},
                s_in={0: 1.0},
                rho_out={0: 1.0},
                alpha=1.0,
                layer_map={0: 0},
            ) as g_b3:
                _ = m(x, attention_mask=mask)
                rd_b3 = g_b3.mean_rel_delta()
        self.assertGreater(rd_b3, 0.0)
        self.assertLess(rd_b3, 10.0)

    def test_mamba_stage1a_four_zone_bounds_recovery_and_notebook(self):
        from scripts.run_mamba_stage1a_diag_7b import (
            build_four_zone_bounds_for_host_b,
            compute_recovery_pct,
        )
        from scripts.submit_kaggle import generate_kaggle_notebook

        mp = {4: 16, 8: 23, 12: 33, 16: 40, 20: 46, 24: 50, 28: 52, 31: 54}
        z4 = build_four_zone_bounds_for_host_b(mp, n_layers_b=64)
        self.assertEqual(len(z4), 4)
        self.assertEqual(z4[0], (16, 33, [4, 5, 6, 7, 8, 9, 10, 11]))
        self.assertEqual(z4[1], (33, 40, [12, 13, 14, 15]))
        self.assertEqual(z4[2], (40, 50, [16, 17, 18, 19, 20, 21, 22, 23]))
        self.assertEqual(z4[3], (50, 64, [24, 25, 26, 27, 28, 29, 30, 31]))

        self.assertAlmostEqual(compute_recovery_pct(2.05, 17.0), 12.06, places=2)
        self.assertIsNone(compute_recovery_pct(2.0, 0.0))

        nb = generate_kaggle_notebook("DUMMYB64", tier="mamba_stage1a_diag_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("scripts.run_mamba_stage1a_diag_7b", src)
        self.assertIn("--local_files_only", src)
        self.assertIn("'--b4_max_steps', '300'", src)
        self.assertIn("'--b3_alphas', '0.75', '1.00', '1.25', '1.50', '2.00'", src)
        self.assertIn("'--plasmid_alphas', '1.25', '1.50', '2.00', '2.50', '3.00', '3.50'", src)
        self.assertIn("mamba_stage1a_plasmids", src)

    def test_controls_audit_rerun_variance_mistral_zones_and_kaggle_notebook(self):
        from scripts.run_controls_ceilings_audit_7b import (
            MISTRAL_SPARSE6_MAP,
            summarize_rerun_variance,
        )
        from scripts.run_mamba_cross_arch_7b import build_three_zone_bounds_for_host_b
        from scripts.submit_kaggle import generate_kaggle_notebook

        z_mis = build_three_zone_bounds_for_host_b(MISTRAL_SPARSE6_MAP, n_layers_b=32)
        self.assertEqual(z_mis, [(12, 16, [12, 13, 14, 15]), (16, 24, list(range(16, 24))), (24, 32, list(range(24, 32)))])

        rv = summarize_rerun_variance(
            {"arc_gain_pp": 2.99, "obqa_gain_pp": 4.20, "test_ppl_rel_delta_pct": 0.52, "noise_mode": "oof_residual", "alpha": 2.5},
            {"arc_gain_pp": 2.47, "obqa_gain_pp": 4.00, "test_ppl_rel_delta_pct": 0.61, "noise_mode": "universal", "alpha": 2.5},
        )
        self.assertAlmostEqual(rv["arc_abs_diff_pp"], 0.52, places=2)
        self.assertAlmostEqual(rv["obqa_abs_diff_pp"], 0.20, places=2)
        self.assertTrue(rv["bank_flipped"])
        self.assertFalse(rv["alpha_flipped"])

        nb = generate_kaggle_notebook("DUMMYB64", tier="controls_ceilings_audit_7b_gga", run_theta=False)
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("HF_HUB_OFFLINE", src)
        self.assertIn("expandable_segments:True", src)
        self.assertIn("scripts.run_controls_ceilings_audit_7b", src)
        self.assertIn("--model_mistral", src)
        self.assertIn("--model_mamba", src)
        self.assertIn("/tmp/falcon-mamba-7b", src)
        self.assertIn("--local_files_only", src)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_controls_audit_b3_wiener_topk_and_supervised_residual_ceiling(self):
        from types import SimpleNamespace
        import torch
        import torch.nn as nn
        from src.real_benchmarks import (
            UncompressedDonorMLPDiffGraft,
            train_supervised_residual_plasmid_ceiling,
        )

        class _TinyMixerBlock(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.mixer = nn.Linear(d, d, bias=False)

            def forward(self, x):
                return x + self.mixer(x)

        class _TinyMambaLM(nn.Module):
            def __init__(self, vocab=32, d=16, n_layers=3):
                super().__init__()
                self.config = SimpleNamespace(model_type="falcon_mamba", hidden_size=d, num_hidden_layers=n_layers)
                self.backbone = nn.Module()
                self.backbone.embeddings = nn.Embedding(vocab, d)
                self.backbone.layers = nn.ModuleList([_TinyMixerBlock(d) for _ in range(n_layers)])
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                x = self.backbone.embeddings(input_ids)
                for blk in self.backbone.layers:
                    x = blk(x)
                return SimpleNamespace(logits=self.lm_head(x))

        class _TinyTok:
            pad_token_id = 0
            eos_token_id = 1

            def encode(self, text, add_special_tokens=False):
                return [2 + (ord(ch) % 28) for ch in text]

        torch.manual_seed(17)
        d = 16
        m = _TinyMambaLM(vocab=32, d=d, n_layers=3).eval()
        ids = torch.randint(2, 30, (2, 6))

        base_w = {
            "gate_proj": torch.randn(32, d) * 0.15,
            "up_proj": torch.randn(32, d) * 0.15,
            "down_proj": torch.randn(d, 32) * 0.15,
        }
        dw = {k: torch.randn_like(v) * 0.08 for k, v in base_w.items()}
        V_eye = torch.eye(d)

        # 1) B3_wiener with w=1.0 must match B3_raw identically
        with torch.no_grad():
            with UncompressedDonorMLPDiffGraft(
                m, {0: base_w}, {0: dw}, {0: torch.zeros(d)}, {0: torch.zeros(d)}, {0: 1.0}, {0: 1.0},
                alpha=1.0, layer_map={0: 1}, wiener_filters=None, output_topk_frac=None,
            ):
                logits_raw = m(ids).logits.clone()
            with UncompressedDonorMLPDiffGraft(
                m, {0: base_w}, {0: dw}, {0: torch.zeros(d)}, {0: torch.zeros(d)}, {0: 1.0}, {0: 1.0},
                alpha=1.0, layer_map={0: 1}, wiener_filters={0: (V_eye, torch.ones(d))}, output_topk_frac=None,
            ):
                logits_w1 = m(ids).logits.clone()
            self.assertLess((logits_raw - logits_w1).abs().max().item(), 1e-5)

            # 2) B3_wiener with tail attenuation differs from B3_raw; output_topk_frac=0.25 enforces exact sparsity
            w_att = torch.cat([torch.ones(d // 2), torch.full((d // 2,), 0.1)])
            with UncompressedDonorMLPDiffGraft(
                m, {0: base_w}, {0: dw}, {0: torch.zeros(d)}, {0: torch.zeros(d)}, {0: 1.0}, {0: 1.0},
                alpha=1.0, layer_map={0: 1}, wiener_filters={0: (V_eye, w_att)}, output_topk_frac=None,
            ):
                logits_watt = m(ids).logits.clone()
            self.assertGreater((logits_raw - logits_watt).abs().max().item(), 1e-4)

            # Verify exact TopK coordinate gating on layer 1 mixer output delta (4 active coords out of 16 for frac=0.25)
            h_probe = torch.randn(2, 6, d)
            base_mix_out = m.backbone.layers[1].mixer(h_probe).clone()
            with UncompressedDonorMLPDiffGraft(
                m, {0: base_w}, {0: dw}, {0: torch.zeros(d)}, {0: torch.zeros(d)}, {0: 1.0}, {0: 1.0},
                alpha=1.0, layer_map={0: 1}, wiener_filters={0: (V_eye, w_att)}, output_topk_frac=0.25,
            ):
                gated_mix_out = m.backbone.layers[1].mixer(h_probe).clone()
            delta_coords = (gated_mix_out - base_mix_out).abs() > 1e-7
            self.assertTrue((delta_coords.sum(dim=-1) <= 4).all().item())
            self.assertTrue((delta_coords.sum(dim=-1) >= 1).all().item())
            self.assertEqual(len(m.backbone.layers[1].mixer._forward_hooks), 0)

        # 3) train_supervised_residual_plasmid_ceiling freezes host weights bitwise & updates plasmids via frozen downstream layer
        host_before = {n: p.detach().clone() for n, p in m.named_parameters()}
        items = [
            {"prompt": "Question: abcd\nAnswer:", "choices": [" xy", " zw", " pq"], "gold_idx": 0},
            {"prompt": "Question: efgh\nAnswer:", "choices": [" uv", " st", " mn"], "gold_idx": 1},
        ]
        cb_steps_seen = []
        pls, meta = train_supervised_residual_plasmid_ceiling(
            base_model=m,
            tokenizer=_TinyTok(),
            train_items=items,
            target_host_layers=[1],
            d_model=d,
            d_latent=24,
            k=6,
            mu_by_host_layer={1: torch.zeros(d)},
            lr=1e-2,
            max_steps=4,
            grad_accum_items=2,
            sft_weight=0.25,
            seed=42,
            step_callback=lambda step_i, _mod, _el: cb_steps_seen.append(step_i),
            callback_steps=[2, 4],
        )
        self.assertEqual(cb_steps_seen, [2, 4])
        self.assertIn(1, pls)
        self.assertGreater(meta["trainable_params"], 0)
        self.assertGreater(pls[1].W_dec.weight.abs().max().item(), 0.0)
        self.assertEqual(len(m.backbone.layers[1].mixer._forward_hooks), 0)
        for n, p in m.named_parameters():
            self.assertTrue(torch.equal(p, host_before[n]), f"Frozen host weight {n} mutated!")

    def test_gsm8k_utils_parsing_loops_and_disjoint_splits(self):
        from src.gsm8k_utils import (
            build_disjoint_gsm8k_splits,
            extract_gsm8k_gold_answer,
            extract_gsm8k_predicted_answer,
            format_gsm8k_fewshot_prefix,
            format_gsm8k_prompt,
            grade_gsm8k_prediction,
            is_degenerate_loop,
            normalize_numeric_str,
            trim_gsm8k_generation,
        )

        self.assertEqual(normalize_numeric_str("$1,234.00"), "1234")
        self.assertEqual(normalize_numeric_str(" -42.500 "), "-42.5")
        self.assertEqual(extract_gsm8k_gold_answer("Step 1: 2+2=4.\n#### $1,200.00"), "1200")
        self.assertEqual(trim_gsm8k_generation("So 3+4=7.\n#### 7\n\nQuestion: Next?"), "So 3+4=7.\n#### 7")

        self.assertEqual(extract_gsm8k_predicted_answer("Work...\n#### $42.00"), ("42", "hash"))
        self.assertEqual(extract_gsm8k_predicted_answer("Therefore \\boxed{1,024}."), ("1024", "boxed"))
        self.assertEqual(extract_gsm8k_predicted_answer("Thus total is 99 apples."), ("99", "last_number"))
        self.assertEqual(extract_gsm8k_predicted_answer("No digits here."), (None, "none"))

        loop_txt = " ".join(["the total number of apples is clearly ten"] * 4)
        self.assertTrue(is_degenerate_loop(loop_txt))
        self.assertFalse(is_degenerate_loop("First add 3 and 5 to get 8. Then multiply by 2 to get 16. #### 16"))

        g_ok = grade_gsm8k_prediction("3 * 14 = 42.\n#### 42\n\nQuestion: Ignore", "42.0")
        self.assertTrue(g_ok["exact_match"])
        self.assertEqual(g_ok["extract_source"], "hash")
        self.assertFalse(g_ok["is_loop"])

        raw_train = [
            {"question": f"Train Q{i} has apples?", "answer": f"Step 1: {i} + 1 = {i + 1}. " + ("x" * 130) + f"\n#### {i + 1}"}
            for i in range(60)
        ]
        # Inject an intentional duplicate of a test question into raw_train to verify zero-leakage filtering
        raw_test = [
            {"question": "Train Q0 has apples?", "answer": "#### 1"},
            {"question": "Test Q1 unique?", "answer": "Step 1: 5 + 5 = 10.\n#### 10"},
            {"question": "Test Q2 unique?", "answer": "Step 1: 6 + 6 = 12.\n#### 12"},
        ]
        splits = build_disjoint_gsm8k_splits(raw_train, raw_test, n_dev=10, n_fewshot=4, seed=42)
        self.assertEqual(len(splits["test"]), 3)
        self.assertEqual(len(splits["dev"]), 10)
        self.assertEqual(len(splits["fewshot_8"]), 4)
        self.assertEqual(len(splits["train"]), 60 - 1 - 10 - 4)
        tr_qs = {r["question"] for r in splits["train"]}
        dv_qs = {r["question"] for r in splits["dev"]}
        te_qs = {r["question"] for r in splits["test"]}
        fs_qs = {r["question"] for r in splits["fewshot_8"]}
        self.assertTrue(tr_qs.isdisjoint(dv_qs) and tr_qs.isdisjoint(te_qs) and dv_qs.isdisjoint(te_qs))
        self.assertTrue(fs_qs.isdisjoint(tr_qs) and fs_qs.isdisjoint(dv_qs) and fs_qs.isdisjoint(te_qs))
        prefix = format_gsm8k_fewshot_prefix(splits["fewshot_8"], k=2)
        prompt = format_gsm8k_prompt("What is 2+2?", fewshot_prefix=prefix)
        self.assertTrue(prompt.endswith("Question: What is 2+2?\nAnswer:"))

    def test_mistral_closure_and_gsm8k_prep_kaggle_notebooks(self):
        from scripts.submit_kaggle import generate_kaggle_notebook

        nb_mc = generate_kaggle_notebook("DUMMYB64", tier="mistral_mechanistic_closure_7b_gga", run_theta=False)
        src_mc = "\n".join("".join(c["source"]) for c in nb_mc["cells"])
        self.assertIn("HF_HUB_OFFLINE", src_mc)
        self.assertIn("scripts.run_mistral_mechanistic_closure_7b", src_mc)
        self.assertIn("--model_mistral", src_mc)
        self.assertIn("--local_files_only", src_mc)

        nb_gsm = generate_kaggle_notebook("DUMMYB64", tier="gsm8k_assets_prep", run_theta=False)
        src_gsm = "\n".join("".join(c["source"]) for c in nb_gsm["cells"])
        self.assertIn("openai/gsm8k", src_gsm)
        self.assertIn("build_disjoint_gsm8k_splits", src_gsm)
        self.assertIn("gsm8k_manifest.json", src_gsm)
        self.assertIn("gsm8k_fewshot_8.json", src_gsm)

        from scripts.run_mistral_mechanistic_closure_7b import _extract_ci95_pair
        from src.real_benchmarks import paired_bootstrap_ci_and_mcnemar

        bs = paired_bootstrap_ci_and_mcnemar([1, 1, 1, 0, 1, 0], [0, 1, 0, 0, 1, 0], n_boot=500, seed=42)
        pair = _extract_ci95_pair(bs)
        self.assertEqual(len(pair), 2)
        self.assertLessEqual(pair[0], pair[1])
        self.assertIn("mcnemar_exact_p", bs)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_geodesic_rotation_bisection_and_clean_decoder_training(self):
        import tempfile
        import torch
        from scripts.run_mistral_mechanistic_closure_7b import (
            build_rotated_zone_geometry,
            evaluate_mean_zone_val_cos,
            find_theta_for_target_val_cos,
            geodesic_rotate_basis,
            make_skew_orthogonal_generator,
        )
        from src.gate4_plasmid import (
            RobustTopKPlasmid,
            WienerFilteredPlasmid,
            load_robust_plasmid_bank,
            save_robust_plasmid_bank,
        )
        from src.real_benchmarks import train_real_skill_plasmid_bank

        torch.manual_seed(11)
        d = 16
        J = make_skew_orthogonal_generator(d, seed=7)
        self.assertLess((J + J.T).abs().max().item(), 1e-12)
        self.assertLess((J @ J + torch.eye(d, dtype=torch.float64)).abs().max().item(), 1e-12)

        R0 = torch.linalg.qr(torch.randn(d, d))[0]
        R_zero = geodesic_rotate_basis(R0, J, 0.0)
        self.assertLess((R_zero - R0).abs().max().item(), 1e-6)

        R_rot = geodesic_rotate_basis(R0, J, 0.73)
        self.assertLess((R_rot.T @ R_rot - torch.eye(d)).abs().max().item(), 1e-5)
        self.assertAlmostEqual(float(torch.linalg.det(R_rot @ R0.T).item()), 1.0, places=4)

        # Synthetic aligned states with base val_cos ~ 0.85 -> bisect cleanly to 0.50
        n_tr, n_va = 96, 48
        a_tr = torch.randn(n_tr, d)
        a_va = torch.randn(n_va, d)
        b_tr = (a_tr + 0.6 * torch.randn(n_tr, d)) @ R0.T
        b_va = (a_va + 0.6 * torch.randn(n_va, d)) @ R0.T

        c0, _ = evaluate_mean_zone_val_cos(
            [R0], {0: 0}, [0], {0: 0}, {0: a_tr}, {0: a_va}, {0: b_tr}, {0: b_va}, {0: 1.0}
        )
        self.assertGreater(c0, 0.70)
        sol = find_theta_for_target_val_cos(
            [R0], [J], {0: 0}, [0], {0: 0}, {0: a_tr}, {0: a_va}, {0: b_tr}, {0: b_va}, {0: 1.0}, target_val_cos=0.50
        )
        self.assertAlmostEqual(sol["achieved_val_cos"], 0.50, delta=0.005)
        self.assertGreater(sol["theta_deg"], 15.0)

        geom = build_rotated_zone_geometry(
            zone_specs=[(0, 1, [0])],
            rotated_R_list=sol["rotated_R"],
            target_layers_a=[0],
            layer_map={0: 0},
            a_mlp_tr={0: a_tr},
            b_norm_tr={0: b_tr},
            a_mlp_va={0: a_va},
            b_norm_va={0: b_va},
            s_in_by_la={0: 1.0},
            rho_out_by_la={0: 1.0},
            wiener_k=8,
        )
        self.assertAlmostEqual(geom["summary"]["mean_zone_pureid_val_cos"], 0.50, delta=0.005)

        # Verify CleanDecoder (noise_mode="clean") with wiener_filters=None (RobustTopKPlasmid) & with Wiener
        ds = {
            0: {
                "h_task": a_tr[:64],
                "d_task": 0.25 * a_tr[:64],
                "w_task": torch.ones(64),
                "h_null": torch.randn(32, d),
                "mu_A": a_tr.mean(dim=0),
            }
        }
        pl_clean_nw, st_nw = train_real_skill_plasmid_bank(
            ds, d_model=d, wiener_filters=None, noise_mode="clean", d_latent=24, k=6, steps=20, device="cpu", seed=42
        )
        self.assertIsInstance(pl_clean_nw[0], RobustTopKPlasmid)
        self.assertIn("clean_R2", st_nw[0])
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "clean_nw.pt"
            save_robust_plasmid_bank(pl_clean_nw, ckpt, metadata={"mode": "clean_nw"})
            loaded, meta = load_robust_plasmid_bank(ckpt)
            self.assertIsInstance(loaded[0], RobustTopKPlasmid)
            self.assertEqual(meta["mode"], "clean_nw")
            x_p = torch.randn(4, d)
            self.assertLess((pl_clean_nw[0](x_p) - loaded[0](x_p)).abs().max().item(), 1e-6)

        pl_clean_w, _ = train_real_skill_plasmid_bank(
            ds, d_model=d, wiener_filters=geom["wiener"], noise_mode="clean", d_latent=24, k=6, steps=20, device="cpu", seed=42
        )
        self.assertIsInstance(pl_clean_w[0], WienerFilteredPlasmid)


if __name__ == "__main__":
    unittest.main()





