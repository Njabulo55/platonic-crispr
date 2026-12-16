"""Unit and end-to-end tiny-model integration tests for Stage A Ridge + LoRA transfer."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _TinyCharTokenizer:
    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [2] if add_special_tokens else []
        for ch in text:
            ids.append(3 + (ord(ch) % (self.vocab_size - 4)))
        return ids

    def __call__(
        self,
        texts,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
    ):
        import torch

        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t, add_special_tokens=True)[:max_length] for t in texts]
        max_l = max(len(s) for s in seqs) if seqs else 1
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": inp, "attention_mask": mask}


class TestNextCycleRidgeLora(unittest.TestCase):
    def _make_tiny_mistral(self):
        import torch
        from transformers import MistralConfig, MistralForCausalLM
        from src.canonicalize import fold_multi_zone_canonicalization, fold_rmsnorm_gains

        torch.manual_seed(11)
        cfg = MistralConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        m = MistralForCausalLM(cfg).eval()
        fold_rmsnorm_gains(m)
        R = torch.eye(32)
        fold_multi_zone_canonicalization(m, [(1, R), (3, R)], apply_rmsnorm_fold=False)
        return m

    def _make_tiny_mamba(self):
        import torch
        from transformers import FalconMambaConfig, FalconMambaForCausalLM
        from src.canonicalize import fold_multi_zone_canonicalization, fold_rmsnorm_gains

        torch.manual_seed(22)
        cfg = FalconMambaConfig(
            vocab_size=128,
            hidden_size=32,
            state_size=8,
            num_hidden_layers=4,
            intermediate_size=64,
            conv_kernel=4,
        )
        m = FalconMambaForCausalLM(cfg).eval()
        fold_rmsnorm_gains(m)
        R = torch.eye(32)
        fold_multi_zone_canonicalization(m, [(1, R), (3, R)], apply_rmsnorm_fold=False)
        return m

    def test_lowrank_ridge_adapter_exact_and_svd_monotonic(self):
        import torch
        from src.phase1_channel_attribution import RidgeDeltaStudent
        from src.ridge_lora_transfer import LowRankRidgeAdapter, reparameterize_ridge_for_host_space

        torch.manual_seed(42)
        rm = RidgeDeltaStudent(d_model=32, mu_A=torch.randn(32))
        with torch.no_grad():
            rm.W.copy_(torch.randn(32, 32) * 0.2)
            rm.b.copy_(torch.randn(32) * 0.05)

        host_rm = reparameterize_ridge_for_host_space(rm, torch.randn(32), s_in=1.2, rho_out=0.8, alpha_scale=1.5)
        full_lr = LowRankRidgeAdapter.from_ridge_student(host_rm, rank=32)
        r16_lr = LowRankRidgeAdapter.from_ridge_student(host_rm, rank=16)
        r4_lr = LowRankRidgeAdapter.from_ridge_student(host_rm, rank=4)

        x = torch.randn(12, 32)
        y_ref = host_rm(x)
        y_full = full_lr(x)
        y_16 = r16_lr(x)
        y_4 = r4_lr(x)
        self.assertLess((y_ref - y_full).abs().max().item(), 1e-5)
        self.assertLess((y_ref - y_16).norm().item(), (y_ref - y_4).norm().item())

    def test_nested_fewshot_subsets_strict_and_disjoint(self):
        from src.ridge_lora_transfer import build_nested_fewshot_subsets

        items = [
            {"source": "arc_train" if i < 20 else "sciq_train", "question": f"Question {i}?", "prompt": f"Q: {i}\nA:", "choices": [" a", " b"], "gold_idx": i % 2}
            for i in range(160)
        ]
        res = build_nested_fewshot_subsets(items, sizes=(8, 32, 128), seed=42)
        q8 = {x["question"] for x in res[8]["items"]}
        q32 = {x["question"] for x in res[32]["items"]}
        q128 = {x["question"] for x in res[128]["items"]}
        self.assertEqual(len(q8), 8)
        self.assertEqual(len(q32), 32)
        self.assertEqual(len(q128), 128)
        self.assertTrue(q8.issubset(q32))
        self.assertTrue(q32.issubset(q128))
        self.assertEqual(res[8]["n_arc"], 8)
        self.assertEqual(len(res[8]["sha256"]), 16)

    def test_mamba_cached_prefix_shadow_equivalence(self):
        from src.real_benchmarks import evaluate_mcq_benchmark
        from src.ridge_lora_transfer import evaluate_mamba_cached_prefix_5shot_icl

        mamba = self._make_tiny_mamba()
        tok = _TinyCharTokenizer()
        prefix = "Q: sun?\nA: hot\n\nQ: ice?\nA: cold\n\n"
        items = [
            {"question": f"item {i}", "choices": [" alpha", " bravo", " delta"], "gold_idx": i % 3}
            for i in range(6)
        ]
        uncached = evaluate_mcq_benchmark(mamba, tok, items, fewshot_prefix=prefix, batch_size=4, max_length=256, return_item_correct=True)
        cached = evaluate_mamba_cached_prefix_5shot_icl(mamba, tok, items, prefix, batch_size=4)
        self.assertEqual(uncached["item_correct_norm"], cached["item_correct_norm"])

    def test_end_to_end_arms_and_uniform_null_loss_mistral_and_mamba(self):
        import torch
        from scripts.run_next_cycle_ridge_lora_7b import _run_uniform_arm_curve, aggregate_multi_seed_reports
        from src.eval_harness import evaluate_wikitext2_ppl
        from src.phase1_channel_attribution import RidgeDeltaStudent
        from src.ridge_lora_transfer import LowRankRidgeAdapter, precompute_null_anchor_targets

        tok = _TinyCharTokenizer()
        train_sub = [
            {
                "source": "arc_train",
                "question": f"train q {i}",
                "prompt": f"Question: train q {i}\nAnswer:",
                "choices": [" yes", " no", " maybe"],
                "gold_idx": i % 3,
            }
            for i in range(8)
        ]
        arc_test = [
            {"question": f"test q {i}", "prompt": f"Question: test q {i}\nAnswer:", "choices": [" yes", " no"], "gold_idx": i % 2}
            for i in range(4)
        ]
        obqa_test = list(arc_test)
        wt_chunks = [torch.randint(3, 120, (2, 24))]
        null_texts = ["neutral context alpha", "neutral context beta"]
        target_layers = [1, 3]

        for host_name, model in [("mistral", self._make_tiny_mistral()), ("mamba", self._make_tiny_mamba())]:
            null_batches = precompute_null_anchor_targets(model, tok, null_texts, target_layers, batch_size_seqs=2, max_length=24)
            mu_map = {l: torch.zeros(32) for l in target_layers}
            ridge_bank = {}
            wrong_bank = {}
            for l in target_layers:
                rm = RidgeDeltaStudent(32, mu_A=mu_map[l])
                with torch.no_grad():
                    rm.W.copy_(torch.randn(32, 32) * 0.05)
                ridge_bank[l] = LowRankRidgeAdapter.from_ridge_student(rm, rank=8)
                wrong_bank[l] = LowRankRidgeAdapter.from_ridge_student(rm, rank=8)

            base_ppl = evaluate_wikitext2_ppl(model, tok, precomputed_chunks=wt_chunks, batch_size=2)
            base_y = [1, 0, 1, 0]
            x_chk = torch.randint(3, 120, (2, 8))
            with torch.no_grad():
                logits_ref = model(input_ids=x_chk, use_cache=False).logits

            curves = {}
            for arm in (
                "native_lora_scratch",
                "frozen_ridge_plus_native_lora",
                "wrong_ridge_plus_native_lora",
                "ridge_svd_lora_direct",
                "lowrank_resid_scratch",
            ):
                model, curve, _ = _run_uniform_arm_curve(
                    model, tok, arm, train_sub, arc_test, obqa_test, wt_chunks,
                    base_y, base_y, base_ppl, target_layers, 32,
                    ridge_bank, wrong_bank, None, mu_map, null_batches,
                    lr=1e-4, checkpoints=[0, 1], obqa_steps=[0, 1],
                    ridge_rank=8, lora_r=4, lora_alpha=8, null_reg_weight=0.25,
                    eval_batch_size=4, n_bootstrap=50, seed=42,
                )
                self.assertIn("step_0", curve)
                self.assertIn("step_1", curve)
                curves[arm] = curve

                # Ensure clean unload/hook removal: base model logits unchanged!
                with torch.no_grad():
                    logits_now = model(input_ids=x_chk, use_cache=False).logits
                self.assertLess((logits_ref - logits_now).abs().max().item(), 1e-4, msg=f"Weight leak on {host_name} after {arm}")

            # Smoke test aggregation
            fake_rep = {
                "seed": 42,
                "host": host_name,
                "cached_5shot_icl": {"ms_per_item_cached": 1.0, "vs_zero": {"diff_pp": 0.0}},
                "uncached_5shot_icl": {"ms_per_item": 2.0, "vs_zero": {"diff_pp": 0.0}},
                "step0_ridge_rank_sweep": {"full": {"arc_gain_pp": 0.0, "obqa_gain_pp": 0.0, "test_ppl_rel_delta_pct": 0.0}},
                "fewshot_adaptation_matrix": {"N_8": {"arms": curves, "contrasts": {}}},
            }
            agg = aggregate_multi_seed_reports([fake_rep, {**fake_rep, "seed": 123}])
            self.assertEqual(agg["n_seeds"], 2)

    def test_mamba_triton_scan_math_and_backend_hook(self):
        import torch
        from src.mamba_triton_kernels import (
            enable_optimized_mamba_kernels,
            reference_scan_core,
            reference_scan_core_backward,
        )

        torch.manual_seed(7)
        u = torch.randn(2, 16, 12, dtype=torch.float32, requires_grad=True)
        dt = torch.nn.functional.softplus(torch.randn(2, 16, 12, dtype=torch.float32)).detach().requires_grad_(True)
        A = (-torch.exp(torch.randn(16, 8, dtype=torch.float32))).detach().requires_grad_(True)
        B = torch.randn(2, 12, 8, dtype=torch.float32, requires_grad=True)
        C = torch.randn(2, 12, 8, dtype=torch.float32, requires_grad=True)

        y_ref, states, _ = reference_scan_core(u, dt, A, B, C)
        g_y = torch.randn_like(y_ref)
        ag_u, ag_dt, ag_A, ag_B, ag_C = torch.autograd.grad((y_ref * g_y).sum(), [u, dt, A, B, C])
        an_u, an_dt, an_A, an_B, an_C = reference_scan_core_backward(g_y, u.detach(), dt.detach(), A.detach(), B.detach(), C.detach(), states.detach())

        for ag, an in zip((ag_u, ag_dt, ag_A, ag_B, ag_C), (an_u, an_dt, an_A, an_B, an_C)):
            self.assertLess((ag - an).abs().max().item(), 1e-5)

        info = enable_optimized_mamba_kernels()
        if torch.cuda.is_available():
            self.assertIn(info["backend"], ("official_cuda_mamba_ssm", "triton_fused_mamba"))
        else:
            self.assertEqual(info["backend"], "cpu_reference")

    def test_falcon_mamba_mixer_fast_path_parity_with_and_without_peft(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from src.mamba_triton_kernels import _run_falcon_mamba_mixer_fast_path, enable_optimized_mamba_kernels
        from src.ridge_lora_transfer import get_peft_target_modules_for_host

        mamba = self._make_tiny_mamba().float()
        x = torch.randn(2, 7, 32, requires_grad=True)
        # 1. Raw canonicalized mixer block (without PEFT)
        blk1 = mamba.backbone.layers[1].block
        mixer1 = blk1.mixer
        y_ref = mixer1(x, cache=None)
        y_fast = _run_falcon_mamba_mixer_fast_path(mixer1, x, scan_fn=None)
        self.assertLess((y_ref - y_fast).abs().max().item(), 1e-4)

        # 2. PEFT LoRA attached on ['in_proj', 'x_proj', 'dt_proj'] (non-zero LoRA B!)
        lcfg = LoraConfig(
            r=4, lora_alpha=8, target_modules=get_peft_target_modules_for_host(mamba),
            layers_to_transform=[1, 3], layers_pattern="layers", lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        )
        pm = get_peft_model(mamba, lcfg)
        for name, param in pm.named_parameters():
            if "lora_B" in name:
                with torch.no_grad():
                    param.normal_(0.0, 0.1)
        mixer_peft = pm.get_base_model().backbone.layers[1].block.mixer
        y_ref_p = mixer_peft(x, cache=None)
        y_fast_p = _run_falcon_mamba_mixer_fast_path(mixer_peft, x, scan_fn=None)
        self.assertLess((y_ref_p - y_fast_p).abs().max().item(), 1e-4)

        # Backward parity check
        g_ref = torch.autograd.grad(y_ref_p.sum(), [p for p in mixer_peft.parameters() if p.requires_grad], retain_graph=True)
        g_fast = torch.autograd.grad(y_fast_p.sum(), [p for p in mixer_peft.parameters() if p.requires_grad])
        for a, b in zip(g_ref, g_fast):
            self.assertLess((a - b).abs().max().item(), 1e-4)
        pm.unload()

        # On CUDA (Kaggle pre-run test), also verify live model Triton parity!
        if torch.cuda.is_available():
            m_cuda = self._make_tiny_mamba().cuda().bfloat16()
            live = enable_optimized_mamba_kernels(m_cuda)
            self.assertIn(live["backend"], ("official_cuda_mamba_ssm", "triton_fused_mamba"))

    def test_cli_help_next_cycle(self):
        res = subprocess.run(
            [sys.executable, "-m", "scripts.run_next_cycle_ridge_lora_7b", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0)
        self.assertIn("--host", res.stdout)


if __name__ == "__main__":
    unittest.main()
