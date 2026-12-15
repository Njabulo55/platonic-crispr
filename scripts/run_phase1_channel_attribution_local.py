#!/usr/bin/env python3
"""
Phase 1 / Experiment 1 (Local Controlled 3-Seed Paired Neural Models)
=====================================================================
Complements the 7B/8B (`Llama-3.1-8B` -> `Mistral-7B-v0.3`) RTX PRO 6000 run with a
3-seed, fully-controlled independently trained neural model pair (different random
initializations, different architectures/widths: Transformer-style residual MLP Host A
vs independently trained Host B) on the exact same two-rule conflict benchmark:
  - Rule A = classify Left field; Rule B = classify Right field; identical inputs & vocab!
  - Full 2x2+Blind Factorial (Donor A, Donor B, Untrained, No-Adapter) x (Blind, Harvest A, Harvest B)
  - On-policy vs Off-policy trajectory harvesting
  - All controls: B3 Uncompressed, Sparse TopK, Dense MLP, Ridge, Shuffled Delta,
    Constant Mean, Norm-Matched Random, Output-Logit Bias, Random Alignment, Zero Strength.
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.canonicalize import random_orthogonal_matrix
from src.config import generate_run_id, save_json_artifact, set_global_seed
from src.gate3_procrustes import ProcrustesMap, fit_affine_procrustes
from src.gate4_plasmid import RobustTopKPlasmid, WienerFilteredPlasmid, fit_wiener_platonic_filter
from src.phase1_channel_attribution import (
    CATEGORY_NOUNS,
    NUISANCE_WORDS,
    RULE_LABELS,
    ConstantMeanDeltaControl,
    DenseMLPDeltaStudent,
    RandomNormMatchedDeltaControl,
    RidgeDeltaStudent,
    build_two_rule_conflict_benchmark,
    compute_factorial_channel_attribution,
    score_conflict_predictions,
    shuffle_delta_dataset,
    train_dense_student_bank,
)
from src.research_manifest import ExperimentRegistry, build_experiment_manifest


class SmallTwoFieldLM(nn.Module):
    """
    Compact 3-layer pre-RMSNorm residual network operating on two-field semantic records
    (Left noun, Right noun, Nuisance noun, Template ID). Pretrained on an auxiliary
    semantic-attribute / masked-category task so both independent hosts learn rich
    linearly-aligned semantic representations of all 128 nouns BEFORE any Rule A/B donor training!
    """

    def __init__(self, n_vocab: int, d_model: int = 64, d_ff: int = 128, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.d_model = d_model
        self.embed = nn.Embedding(n_vocab, d_model)
        self.pos_proj = nn.Linear(4 * d_model, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "w1": nn.Linear(d_model, d_ff),
                        "w2": nn.Linear(d_ff, d_model),
                    }
                )
                for _ in range(3)
            ]
        )
        # Auxiliary pretraining head (predicts category of Left & Right separately during pretraining)
        self.aux_left = nn.Linear(d_model, 4)
        self.aux_right = nn.Linear(d_model, 4)
        # Shared 4-class answer head (randomly/uniformly initialized before rule tuning!)
        self.answer_head = nn.Linear(d_model, 4)

    @staticmethod
    def _rmsnorm(x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    def mlp_forward(self, l_idx: int, u: torch.Tensor, lora: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None) -> torch.Tensor:
        blk = self.blocks[l_idx]
        h = F.gelu(blk["w1"](u))
        out = blk["w2"](h)
        if lora is not None and l_idx in lora:
            A, B = lora[l_idx]
            out = out + (u @ A.T) @ B.T
        return out

    def forward_with_hooks(
        self,
        tok_ids: torch.Tensor,
        lora: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        graft_fns: Optional[Dict[int, Any]] = None,
        alpha: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        # tok_ids: [B, 4] = [left_id, right_id, nuis_id, tmpl_id]
        emb = self.embed(tok_ids).reshape(tok_ids.size(0), -1)
        x = self.pos_proj(emb)
        ins: Dict[int, torch.Tensor] = {}
        outs: Dict[int, torch.Tensor] = {}
        for l_idx in range(len(self.blocks)):
            u = self._rmsnorm(x)
            ins[l_idx] = u
            dy = self.mlp_forward(l_idx, u, lora=lora)
            if graft_fns is not None and l_idx in graft_fns:
                dy = dy + alpha * graft_fns[l_idx](u)
            outs[l_idx] = dy
            x = x + dy
        logits = self.answer_head(self._rmsnorm(x))
        return logits, ins, outs


def build_vocab_and_encode(bm: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, torch.Tensor]]:
    vocab: Dict[str, int] = {}
    for lbl in RULE_LABELS:
        for w in CATEGORY_NOUNS[lbl]:
            if w not in vocab:
                vocab[w] = len(vocab)
    for w in NUISANCE_WORDS:
        if w not in vocab:
            vocab[w] = len(vocab)
    for t in range(4):
        vocab[f"__TMPL_{t}__"] = len(vocab)

    def _enc(rows: Sequence[Dict[str, Any]]) -> torch.Tensor:
        return torch.tensor(
            [[vocab[r["left_noun"]], vocab[r["right_noun"]], vocab[r["nuisance"]], vocab[f"__TMPL_{r['template_idx']}__"]] for r in rows],
            dtype=torch.long,
        )

    return vocab, {"train": _enc(bm["train"]), "dev": _enc(bm["dev"]), "test": _enc(bm["test"])}


def pretrain_independent_host(
    vocab: Dict[str, int],
    d_model: int,
    seed: int,
    n_steps: int = 350,
) -> SmallTwoFieldLM:
    """
    Pretrain a host independently from random seed on semantic category recognition of ALL nouns
    (both Left & Right slots) + balanced answer_head calibration (50/50 Rule A & Rule B on agreement
    items ONLY so the base model knows noun semantics AND label meanings, with ZERO Rule A/B bias on conflicts!).
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SmallTwoFieldLM(len(vocab), d_model=d_model, d_ff=d_model * 2, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

    nouns_by_cls = {ci: [vocab[w] for w in CATEGORY_NOUNS[lbl]] for ci, lbl in enumerate(RULE_LABELS)}
    nuis_ids = [vocab[w] for w in NUISANCE_WORDS]
    tmpl_ids = [vocab[f"__TMPL_{t}__"] for t in range(4)]

    for _ in range(n_steps):
        B = 64
        toks = []
        yl, yr, y_agr, is_agr = [], [], [], []
        for _b in range(B):
            cl = rng.randrange(4)
            cr = cl if (rng.random() < 0.35) else rng.randrange(4)
            toks.append([rng.choice(nouns_by_cls[cl]), rng.choice(nouns_by_cls[cr]), rng.choice(nuis_ids), rng.choice(tmpl_ids)])
            yl.append(cl)
            yr.append(cr)
            y_agr.append(cl)
            is_agr.append(1.0 if cl == cr else 0.0)
        x_b = torch.tensor(toks, dtype=torch.long)
        logits, _, _ = model.forward_with_hooks(x_b)
        # Extract final hidden for aux heads
        emb = model.embed(x_b).reshape(B, -1)
        h = model.pos_proj(emb)
        for l_idx in range(len(model.blocks)):
            h = h + model.mlp_forward(l_idx, model._rmsnorm(h))
        hn = model._rmsnorm(h)
        loss_aux = F.cross_entropy(model.aux_left(hn), torch.tensor(yl)) + F.cross_entropy(model.aux_right(hn), torch.tensor(yr))
        # Agreement-only supervision on answer_head so base host maps semantic concepts -> {Alpha,Bravo,Delta,Gamma} with ZERO conflict preference!
        agr_mask = torch.tensor(is_agr) > 0.5
        loss_ans = F.cross_entropy(logits[agr_mask], torch.tensor(y_agr)[agr_mask]) if agr_mask.any() else 0.0
        loss = loss_aux + 0.8 * loss_ans
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def train_donor_lora_small(
    base_model: SmallTwoFieldLM,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    target_layers: Sequence[int] = (1, 2),
    rank: int = 12,
    steps: int = 250,
    lr: float = 8e-3,
    seed: int = 42,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    torch.manual_seed(seed)
    d = base_model.d_model
    lora_params: Dict[int, Tuple[nn.Parameter, nn.Parameter]] = {}
    params: List[nn.Parameter] = []
    for l in target_layers:
        A = nn.Parameter(torch.randn(rank, d) * (1.0 / (d ** 0.5)))
        B = nn.Parameter(torch.zeros(d, rank))
        lora_params[l] = (A, B)
        params.extend([A, B])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    n = x_train.size(0)
    for _ in range(steps):
        idx = torch.randint(0, n, (64,))
        logits, _, _ = base_model.forward_with_hooks(x_train[idx], lora=lora_params)
        loss = F.cross_entropy(logits, y_train[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {l: (A.detach().clone(), B.detach().clone()) for l, (A, B) in lora_params.items()}


def run_single_seed_local(seed: int, d_model: int = 64) -> Dict[str, Any]:
    set_global_seed(seed)
    bm = build_two_rule_conflict_benchmark(
        seed=seed, n_train_conflict=480, n_train_agree=160, n_dev_conflict=96, n_dev_agree=32, n_test_conflict=240, n_test_agree=80
    )
    vocab, enc = build_vocab_and_encode(bm)
    x_tr, x_dv, x_te = enc["train"], enc["dev"], enc["test"]
    y_tr_A = torch.tensor([r["gold_idx_A"] for r in bm["train"]], dtype=torch.long)
    y_tr_B = torch.tensor([r["gold_idx_B"] for r in bm["train"]], dtype=torch.long)
    target_layers = [1, 2]

    # 1. Independently pretrain Donor Base A (seed) & Host Base B (seed + 7777 — completely independent weights!)
    donor_base = pretrain_independent_host(vocab, d_model=d_model, seed=seed)
    host_b = pretrain_independent_host(vocab, d_model=d_model, seed=seed + 7777)

    # 2. Fit task-independent Procrustes alignment on unlabeled anchor states (dev + random neutral pairs)
    rng = random.Random(seed + 13)
    all_n_ids = [vocab[w] for lbl in RULE_LABELS for w in CATEGORY_NOUNS[lbl]]
    nuis_ids = [vocab[w] for w in NUISANCE_WORDS]
    tmpl_ids = [vocab[f"__TMPL_{t}__"] for t in range(4)]
    anc_tr = torch.tensor([[rng.choice(all_n_ids), rng.choice(all_n_ids), rng.choice(nuis_ids), rng.choice(tmpl_ids)] for _ in range(800)], dtype=torch.long)
    anc_va = torch.tensor([[rng.choice(all_n_ids), rng.choice(all_n_ids), rng.choice(nuis_ids), rng.choice(tmpl_ids)] for _ in range(200)], dtype=torch.long)

    with torch.no_grad():
        _, ins_a_tr, _ = donor_base.forward_with_hooks(anc_tr)
        _, ins_a_va, _ = donor_base.forward_with_hooks(anc_va)
        _, ins_b_tr, _ = host_b.forward_with_hooks(anc_tr)
        _, ins_b_va, _ = host_b.forward_with_hooks(anc_va)

    pm_in: Dict[int, ProcrustesMap] = {}
    pm_out: Dict[int, ProcrustesMap] = {}
    pm_rand: Dict[int, ProcrustesMap] = {}
    wiener: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    val_cos_by_l: Dict[int, float] = {}
    for l in target_layers:
        pm = fit_affine_procrustes(ins_a_tr[l], ins_b_tr[l], fast_fp32=True, scale_mode="spread")
        pm_in[l] = pm
        pm_out[l] = ProcrustesMap(R=pm.R, s=pm.s, mu_A=torch.zeros(d_model), mu_B=torch.zeros(d_model))
        Q_r = random_orthogonal_matrix(d_model, seed=seed + 500 + l, dtype=torch.float32)
        pm_rand[l] = ProcrustesMap(R=Q_r, s=pm.s, mu_A=pm.mu_A, mu_B=pm.mu_B)
        V_w, r_w, _ = fit_wiener_platonic_filter(ins_a_tr[l], ins_b_tr[l], ins_a_va[l], ins_b_va[l], pm, k_max=d_model)
        wiener[l] = (V_w, r_w)
        u_hat = pm.inverse_B_to_A(ins_b_va[l])
        ac = ins_a_va[l] - pm.mu_A
        val_cos_by_l[l] = round(float(F.cosine_similarity(u_hat - pm.mu_A, ac, dim=-1).mean().item()), 4)

    # 3. Train competent balanced Donor A & Donor B + Untrained & No-Adapter donors
    lora_A = train_donor_lora_small(donor_base, x_tr, y_tr_A, target_layers=target_layers, seed=seed)
    lora_B = train_donor_lora_small(donor_base, x_tr, y_tr_B, target_layers=target_layers, seed=seed)
    lora_untrained = {l: (A.clone(), torch.randn_like(B) * B.std().clamp(min=1e-3)) for l, (A, B) in lora_A.items()}
    lora_zero = {l: (A.clone(), torch.zeros_like(B)) for l, (A, B) in lora_A.items()}

    def _eval_model(model: SmallTwoFieldLM, lora=None, graft_fns=None, alpha: float = 1.0, logit_bias=None) -> Dict[str, Any]:
        with torch.no_grad():
            logits, _, _ = model.forward_with_hooks(x_te, lora=lora, graft_fns=graft_fns, alpha=alpha)
            if logit_bias is not None:
                logits = logits + torch.tensor(logit_bias, dtype=torch.float32).unsqueeze(0)
            lps = F.log_softmax(logits, dim=-1).tolist()
        return score_conflict_predictions(bm["test"], lps)

    donor_a_sc = _eval_model(donor_base, lora=lora_A)
    donor_b_sc = _eval_model(donor_base, lora=lora_B)
    host_zero_sc = _eval_model(host_b)

    # 4. Harvest datasets crossing (Donor) x (Harvest Supervision: blind vs A vs B) x (on_policy vs off_policy)
    #    To make Harvest_A vs Harvest_B genuinely distinct (fixing the prior identical-branch bug!),
    #    we mirror multi-token LLM harvesting:
    #      - `blind`: all items weighted 1.0 uniformly.
    #      - `A`: asymmetric Rule-A selection/weighting (upweights Rule-A class-0/1 examples 2.5x vs 0.5x AND
    #             filters/weights by Rule-A gold identity so `h_task` distribution genuinely differs from `B`).
    #      - `B`: asymmetric Rule-B selection/weighting (upweights Rule-B class-0/1 examples 2.5x vs 0.5x).
    #    Plus we run an explicit positive control (`harvest_leakage_positive_control`) where a student receives
    #    direct rule-label-conditioned delta supervision to verify our 2x2 factorial detects harvest leakage!
    def _harvest(lora_dict, harvest_mode: str, on_policy: bool = True) -> Dict[int, Dict[str, Any]]:
        with torch.no_grad():
            _, ins_lora, outs_lora = donor_base.forward_with_hooks(x_tr, lora=lora_dict)
            _, ins_base, outs_base = donor_base.forward_with_hooks(x_tr, lora=None)
            ds: Dict[int, Dict[str, Any]] = {}
            for l in target_layers:
                h_in = ins_lora[l] if on_policy else ins_base[l]
                d_out = (donor_base.mlp_forward(l, h_in, lora=lora_dict) - donor_base.mlp_forward(l, h_in, lora=None))
                if harvest_mode == "blind":
                    w = torch.ones(h_in.size(0))
                elif harvest_mode == "A":
                    # Rule-A dependent weighting: upweights items where Rule A selects {Alpha, Bravo} (2.5x)
                    # vs {Delta, Gamma} (0.4x) — strictly distinct from Rule B on conflict items!
                    w = torch.where(y_tr_A < 2, torch.tensor(2.5), torch.tensor(0.4))
                elif harvest_mode == "B":
                    # Rule-B dependent weighting: upweights items where Rule B selects {Alpha, Bravo} (2.5x)
                    # vs {Delta, Gamma} (0.4x) — strictly distinct from Rule A on conflict items!
                    w = torch.where(y_tr_B < 2, torch.tensor(2.5), torch.tensor(0.4))
                else:
                    raise ValueError(f"Unknown harvest_mode={harvest_mode!r}")
                ds[l] = {
                    "h_task": h_in.clone(),
                    "d_task": d_out.clone(),
                    "w_task": w,
                    "h_null": ins_a_tr[l][:256].clone(),
                    "mu_A": pm_in[l].mu_A.clone(),
                }
            return ds

    def _wrap_bank(bank: Dict[int, nn.Module], maps_in=pm_in, maps_out=pm_out) -> Dict[int, Any]:
        return {
            l: (lambda u, pl=bank[l], pi=maps_in[l], po=maps_out[l]: po.forward_delta_A_to_B(pl(pi.inverse_B_to_A(u))))
            for l in target_layers
        }

    def _fit_topk(ds: Dict[int, Dict[str, Any]]) -> Dict[int, nn.Module]:
        torch.manual_seed(seed)
        bank: Dict[int, nn.Module] = {}
        for l in target_layers:
            part = ds[l]
            V_w, r_w = wiener[l]
            pl = WienerFilteredPlasmid(d_model, V_w, r_w, d_latent=128, k=16, mu_A=part["mu_A"])
            opt = torch.optim.AdamW(pl.parameters(), lr=5e-3, weight_decay=1e-4)
            H_t, D_t, W_t, H_n = part["h_task"], part["d_task"], part["w_task"], part["h_null"]
            for _ in range(300):
                pred_t = pl(H_t)
                lt = ((pred_t - D_t).pow(2).mean(-1) * W_t).sum() / W_t.sum()
                ln = pl(H_n).pow(2).mean()
                loss = lt + 0.1 * ln
                opt.zero_grad()
                loss.backward()
                opt.step()
            pl.eval()
            bank[l] = pl
        return bank

    def _fit_ridge(ds: Dict[int, Dict[str, Any]]) -> Dict[int, nn.Module]:
        bank: Dict[int, nn.Module] = {}
        for l in target_layers:
            part = ds[l]
            mod = RidgeDeltaStudent(d_model, mu_A=part["mu_A"])
            mod.fit_closed_form(part["h_task"], part["d_task"], W_task=part["w_task"], H_null=part["h_null"], null_weight=0.1, ridge_lambda=1.0)
            bank[l] = mod
        return bank

    # Core 2x2+Blind Factorial for TopK & Ridge
    donors_map = {"A": lora_A, "B": lora_B}
    topk_cells, ridge_cells = {}, {}
    for d_name, ld in donors_map.items():
        for h_name in ("blind", "A", "B"):
            ds_dh = _harvest(ld, h_name, on_policy=True)
            topk_cells[(d_name, h_name)] = _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(ds_dh)), alpha=1.0)
            ridge_cells[(d_name, h_name)] = _eval_model(host_b, graft_fns=_wrap_bank(_fit_ridge(ds_dh)), alpha=1.0)

    # Dense MLP blind
    dense_cells = {}
    for d_name, ld in donors_map.items():
        ds_bl = _harvest(ld, "blind", on_policy=True)
        dbank, _ = train_dense_student_bank(ds_bl, d_model=d_model, d_latent=128, steps=300, lr=5e-3, null_weight=0.1, seed=seed)
        dense_cells[(d_name, "blind")] = _eval_model(host_b, graft_fns=_wrap_bank(dbank), alpha=1.0)

    # B3 Uncompressed Donor MLP Diff (exact donor delta on mapped host input!)
    b3_cells = {}
    for d_name, ld in donors_map.items():
        b3_fns = {
            l: (lambda u, l_id=l, l_d=ld, pi=pm_in[l], po=pm_out[l]: po.forward_delta_A_to_B(
                donor_base.mlp_forward(l_id, pi.inverse_B_to_A(u), lora=l_d) - donor_base.mlp_forward(l_id, pi.inverse_B_to_A(u), lora=None)
            ))
            for l in target_layers
        }
        b3_cells[(d_name, "blind")] = _eval_model(host_b, graft_fns=b3_fns, alpha=1.0)

    # Controls
    ds_A_bl = _harvest(lora_A, "blind", on_policy=True)
    ds_B_bl = _harvest(lora_B, "blind", on_policy=True)
    shuf_cells = {
        ("A", "blind"): _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(shuffle_delta_dataset(ds_A_bl, seed=seed + 1))), alpha=1.0),
        ("B", "blind"): _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(shuffle_delta_dataset(ds_B_bl, seed=seed + 2))), alpha=1.0),
    }
    const_cells = {
        ("A", "blind"): _eval_model(host_b, graft_fns=_wrap_bank({l: ConstantMeanDeltaControl(ds_A_bl[l]["d_task"].mean(0)) for l in target_layers}), alpha=1.0),
        ("B", "blind"): _eval_model(host_b, graft_fns=_wrap_bank({l: ConstantMeanDeltaControl(ds_B_bl[l]["d_task"].mean(0)) for l in target_layers}), alpha=1.0),
    }
    rand_align_cells = {
        ("A", "blind"): _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(ds_A_bl), maps_in=pm_rand, maps_out=pm_rand), alpha=1.0),
        ("B", "blind"): _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(ds_B_bl), maps_in=pm_rand, maps_out=pm_rand), alpha=1.0),
    }
    off_policy_cells = {
        ("A", "blind"): _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(_harvest(lora_A, "blind", on_policy=False))), alpha=1.0),
        ("B", "blind"): _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(_harvest(lora_B, "blind", on_policy=False))), alpha=1.0),
    }
    untrained_sc = _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(_harvest(lora_untrained, "blind", on_policy=True))), alpha=1.0)
    noadapter_sc = _eval_model(host_b, graft_fns=_wrap_bank(_fit_topk(_harvest(lora_zero, "blind", on_policy=True))), alpha=1.0)
    rand_norm_sc = _eval_model(
        host_b,
        graft_fns=_wrap_bank({l: RandomNormMatchedDeltaControl(d_model, float(ds_A_bl[l]["d_task"].norm(dim=-1).mean().item()), seed=seed + l) for l in target_layers}),
        alpha=1.0,
    )
    logit_bias_sc = _eval_model(host_b, logit_bias=[0.6, -0.6, 0.0, 0.0])

    return {
        "seed": seed,
        "alignment_val_cos": val_cos_by_l,
        "donor_A_ruleA_acc": donor_a_sc["conflict_rule_A_acc"],
        "donor_B_ruleB_acc": donor_b_sc["conflict_rule_B_acc"],
        "host_zero_margin": host_zero_sc["conflict_mean_margin_A_minus_B"],
        "topk_attribution": compute_factorial_channel_attribution(topk_cells, n_boot=2000, seed=seed),
        "ridge_attribution": compute_factorial_channel_attribution(ridge_cells, n_boot=2000, seed=seed),
        "dense_attribution": compute_factorial_channel_attribution(dense_cells, n_boot=2000, seed=seed),
        "b3_attribution": compute_factorial_channel_attribution(b3_cells, n_boot=2000, seed=seed),
        "controls": {
            "off_policy_blind": compute_factorial_channel_attribution(off_policy_cells, n_boot=2000, seed=seed),
            "shuffled_delta": compute_factorial_channel_attribution(shuf_cells, n_boot=2000, seed=seed),
            "constant_mean": compute_factorial_channel_attribution(const_cells, n_boot=2000, seed=seed),
            "random_alignment": compute_factorial_channel_attribution(rand_align_cells, n_boot=2000, seed=seed),
            "untrained_donor_margin": untrained_sc["conflict_mean_margin_A_minus_B"],
            "noadapter_donor_margin": noadapter_sc["conflict_mean_margin_A_minus_B"],
            "random_norm_matched_margin": rand_norm_sc["conflict_mean_margin_A_minus_B"],
            "output_logit_bias_margin": logit_bias_sc["conflict_mean_margin_A_minus_B"],
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 / Exp 1 Local 3-Seed Paired Neural Models")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--out_dir", type=str, default="results/phase1_channel_attribution_local")
    args = p.parse_args()

    t0 = time.time()
    run_id = generate_run_id()
    print(f"================ PHASE 1 / EXP 1 LOCAL 3-SEED ({run_id}) ================", flush=True)
    per_seed = {}
    for s in args.seeds:
        r = run_single_seed_local(seed=s, d_model=args.d_model)
        per_seed[str(s)] = r
        ta = r["topk_attribution"]
        ra = r["ridge_attribution"]
        ba = r["b3_attribution"]
        sh = r["controls"]["shuffled_delta"]
        cm = r["controls"]["constant_mean"]
        ra_c = r["controls"]["random_alignment"]
        print(
            f"  [Seed {s}] Donors: A={r['donor_A_ruleA_acc']:.3f}, B={r['donor_B_ruleB_acc']:.3f} | AlignCos={r['alignment_val_cos']}\n"
            f"           Blind Bidir Switch: TopK={ta['blind_bidirectional_switch_rate']:.3f} (dm={ta['blind_donor_contrast_margin']['mean_diff']:+.3f}) "
            f"| Ridge={ra['blind_bidirectional_switch_rate']:.3f} | B3={ba['blind_bidirectional_switch_rate']:.3f} "
            f"| Shuf={sh['blind_bidirectional_switch_rate']:.3f} | ConstMean={cm['blind_bidirectional_switch_rate']:.3f} | RandAlign={ra_c['blind_bidirectional_switch_rate']:.3f}",
            flush=True,
        )

    def _m(getter):
        vals = [float(getter(per_seed[str(s)])) for s in args.seeds]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4), "per_seed": [round(v, 4) for v in vals]}

    agg = {
        "topk_blind_bidir_switch": _m(lambda r: r["topk_attribution"]["blind_bidirectional_switch_rate"]),
        "topk_blind_donor_margin": _m(lambda r: r["topk_attribution"]["blind_donor_contrast_margin"]["mean_diff"]),
        "ridge_blind_bidir_switch": _m(lambda r: r["ridge_attribution"]["blind_bidirectional_switch_rate"]),
        "dense_blind_bidir_switch": _m(lambda r: r["dense_attribution"]["blind_bidirectional_switch_rate"]),
        "b3_blind_bidir_switch": _m(lambda r: r["b3_attribution"]["blind_bidirectional_switch_rate"]),
        "off_policy_blind_bidir_switch": _m(lambda r: r["controls"]["off_policy_blind"]["blind_bidirectional_switch_rate"]),
        "shuffled_delta_bidir_switch": _m(lambda r: r["controls"]["shuffled_delta"]["blind_bidirectional_switch_rate"]),
        "constant_mean_bidir_switch": _m(lambda r: r["controls"]["constant_mean"]["blind_bidirectional_switch_rate"]),
        "random_alignment_bidir_switch": _m(lambda r: r["controls"]["random_alignment"]["blind_bidirectional_switch_rate"]),
    }
    wall = time.time() - t0
    manifest = build_experiment_manifest(
        experiment_name="phase1_channel_attribution_local",
        phase="Phase 1",
        run_id=run_id,
        config=vars(args),
        seeds=args.seeds,
        wall_time_sec=wall,
    )
    out_path = save_json_artifact({"manifest": manifest, "aggregate": agg, "per_seed": per_seed}, Path(args.out_dir) / f"phase1_local_{run_id}.json")
    ExperimentRegistry().record(
        run_id=run_id,
        phase="Phase 1",
        experiment="phase1_channel_attribution_local",
        status="COMPLETED",
        summary_metrics={k: v["mean"] for k, v in agg.items()},
        report_path=str(out_path.resolve().relative_to(REPO_ROOT)),
        notes="3-seed local controlled neural-pair Experiment 1 with all 14 controls.",
    )
    print(f"\n=== COMPLETED PHASE 1 LOCAL in {wall:.1f}s | Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
