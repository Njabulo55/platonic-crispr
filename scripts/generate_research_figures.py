#!/usr/bin/env python3
"""
Publication-Quality Figure Generator for the Platonic CRISPR Research Program
=============================================================================
Reads completed machine-readable JSON reports from `results/` and generates clean
publication-ready PNG figures in `results/figures/`:
  1. fig1_phase1_channel_attribution.png   (Local 3-seed + Real 7B/8B Donor vs Harvest Factorial & Controls)
  2. fig2_phase2_donor_free_acquisition.png (GF2 Joint Consistency + 2x2 Modular + List/FST Extrapolation)
  3. fig3_phase3_reachable_subspace.png     (Prospective Spearman rho + Host-by-Task Crossover + Rescues)
  4. fig4_phase4_composition_persistence.png (Commuting vs Non-Commuting Methods + Depth Extrapolation)
  5. fig5_phase5_6_adaptation_pareto.png    (Real 7B 4-Init Adaptation Curves + ICL/Frozen Reuse Comparison)
  6. fig6_phase6_remediation_7b.png         (Fair Per-Init LR Warm-Start + Frozen Prior + Cached ICL + Multi-Token 2x2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def _latest_json(pattern: str) -> Optional[Path]:
    hits = sorted(REPO_ROOT.glob(pattern))
    return hits[-1] if hits else None


def _style_ax(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")


def plot_phase1(out_dir: Path) -> Optional[Path]:
    loc_p = _latest_json("results/phase1_channel_attribution_local/phase1_local_*.json")
    gpu_p = _latest_json("results/kaggle/platonic-crispr-exp1-channel-7b/phase1_channel_attribution_7b_2*.json")
    if not loc_p and not gpu_p:
        return None

    ncols = 2 if (loc_p and gpu_p) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.0 * ncols, 4.8), dpi=180)
    if ncols == 1:
        axes = [axes]

    ax_i = 0
    if loc_p:
        d = json.loads(loc_p.read_text(encoding="utf-8"))["aggregate"]
        labels = ["TopK\n(Blind)", "Ridge\n(Blind)", "Dense\n(Blind)", "B3\n(Uncomp)", "Off-Pol\n(Blind)", "Shuffled\nDelta", "Const\nMean", "Rand\nAlign"]
        keys = [
            "topk_blind_bidir_switch", "ridge_blind_bidir_switch", "dense_blind_bidir_switch",
            "b3_blind_bidir_switch", "off_policy_blind_bidir_switch", "shuffled_delta_bidir_switch",
            "constant_mean_bidir_switch", "random_alignment_bidir_switch",
        ]
        vals = [d[k]["mean"] * 100.0 for k in keys]
        stds = [d[k]["std"] * 100.0 for k in keys]
        colors = ["#1f77b4"] * 5 + ["#d62728"] * 3
        ax = axes[ax_i]
        ax.bar(range(len(labels)), vals, yerr=stds, capsize=3, color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Bidirectional Conflict Switching (%)")
        ax.set_ylim(0, 112)
        ax.set_title("Exp 1A: Controlled Neural Pair (3 Seeds)\nLabel-Blind Donor Swap vs Controls")
        _style_ax(ax)
        ax_i += 1

    if gpu_p:
        d7 = json.loads(gpu_p.read_text(encoding="utf-8"))
        ax = axes[ax_i]
        # Plot 2x2 factorial cell margins + blind donor contrast on real Llama-3.1-8B -> Mistral-7B-v0.3!
        tf = d7["topk_factorial"]["cells"]
        b3 = d7["b3_uncompressed"]["cells"]
        bar_labels = [
            "TopK\n(d=A,bl)", "TopK\n(d=B,bl)", "TopK\n(d=A,h=A)", "TopK\n(d=A,h=B)",
            "TopK\n(d=B,h=A)", "TopK\n(d=B,h=B)", "B3\n(d=A)", "B3\n(d=B)",
        ]
        bar_vals = [
            tf["d=A_h=blind"]["conflict_mean_margin_A_minus_B"],
            tf["d=B_h=blind"]["conflict_mean_margin_A_minus_B"],
            tf["d=A_h=A"]["conflict_mean_margin_A_minus_B"],
            tf["d=A_h=B"]["conflict_mean_margin_A_minus_B"],
            tf["d=B_h=A"]["conflict_mean_margin_A_minus_B"],
            tf["d=B_h=B"]["conflict_mean_margin_A_minus_B"],
            b3["d=A_h=blind"]["conflict_mean_margin_A_minus_B"],
            b3["d=B_h=blind"]["conflict_mean_margin_A_minus_B"],
        ]
        bar_cols = ["#2ca02c" if v >= 0 else "#ff7f0e" for v in bar_vals]
        ax.bar(range(len(bar_labels)), bar_vals, color=bar_cols, alpha=0.88, edgecolor="black", linewidth=0.6)
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(range(len(bar_labels)))
        ax.set_xticklabels(bar_labels, fontsize=8)
        ax.set_ylabel("Conflict Log-Odds Margin: log p(y_A) - log p(y_B)")
        verdict = d7["topk_factorial"]["attribution"].get("attribution_verdict", "")
        ax.set_title(f"Exp 1B: Llama-3.1-8B -> Mistral-7B-v0.3\n2x2+Blind Factorial ({verdict})")
        _style_ax(ax)

    plt.tight_layout()
    out = out_dir / "fig1_phase1_channel_attribution.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_phase2(out_dir: Path) -> Optional[Path]:
    p = _latest_json("results/phase2_acquisition/phase2_acquisition_*.json")
    if not p:
        return None
    d = json.loads(p.read_text(encoding="utf-8"))["aggregate"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=180)

    # Panel A: Modular 2x2 + Competing Methods at k=5
    m5 = d["modular_k5_2x2"]
    labels = ["Inferred\n+Exact", "Oracle\n+Neural\n(seen b)", "Oracle\n+Neural\n(unseen)", "TaskVec\n(Neural)", "Hypernet\n(Held-out)", "Nearest\nSeen", "Ridge\nRegr", "Shuffled\nControl"]
    keys = [
        "inferred_exact", "oracle_neural_seen_b", "oracle_neural_unseen_ab",
        "task_vector_frozen_neural", "amortized_hypernet_heldout_slope",
        "nearest_seen_retrieval", "ridge_regression", "shuffled_demo_control",
    ]
    vals = [m5[k]["mean"] * 100.0 for k in keys]
    stds = [m5[k]["std"] * 100.0 for k in keys]
    cols = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#8c564b", "#7f7f7f", "#bcbd22"]
    axes[0].bar(range(len(labels)), vals, yerr=stds, capsize=3, color=cols, alpha=0.88, edgecolor="black", linewidth=0.6)
    axes[0].axhline(100.0 / 11.0, color="gray", linestyle=":", label="Chance (9.1%)")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=7.6)
    axes[0].set_ylabel("Held-Out Exact Accuracy (%)")
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Exp 2A: Modular Arithmetic 2x2 (k=5, 3 Seeds)\nSeparating Inference vs Execution")
    axes[0].legend(frameon=False, fontsize=8)
    _style_ax(axes[0])

    # Panel B: GF(2) Joint Consistency + Extrapolation + Random Table Impossibility Control
    labels2 = ["GF(2) XOR\nJoint Post", "GF(2) XOR\nIndep Marg", "List Extrap\n(L=5->12)", "List Nearest\nSeen", "FST Extrap\n(L=6->16)", "Rand Table\nUnseen"]
    vals2 = [
        d["gf2_xor_joint_posterior"]["mean"] * 100.0,
        d["gf2_xor_indep_marginal"]["mean"] * 100.0,
        d["list_algo_k2_extrap_len12"]["mean"] * 100.0,
        d["list_algo_k2_nearest_seen"]["mean"] * 100.0,
        d["fst_k5_extrap_len16"]["mean"] * 100.0,
        d["random_table_unseen_ridge"]["mean"] * 100.0,
    ]
    cols2 = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#2ca02c", "#7f7f7f"]
    axes[1].bar(range(len(labels2)), vals2, color=cols2, alpha=0.88, edgecolor="black", linewidth=0.6)
    axes[1].axhline(12.5, color="gray", linestyle=":", label="Random-Table Chance (12.5%)")
    axes[1].set_xticks(range(len(labels2)))
    axes[1].set_xticklabels(labels2, fontsize=8.2)
    axes[1].set_ylabel("Score / Consistency (%)")
    axes[1].set_ylim(0, 112)
    axes[1].set_title("Exp 2B: Joint Uncertainty, Length Extrapolation\n& Information-Theoretic Control (3 Seeds)")
    axes[1].legend(frameon=False, fontsize=8)
    _style_ax(axes[1])

    plt.tight_layout()
    out = out_dir / "fig2_phase2_donor_free_acquisition.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_phase3(out_dir: Path) -> Optional[Path]:
    p = _latest_json("results/phase3_causal_interface/phase3_causal_interface_*.json")
    if not p:
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    agg = raw["aggregate"]
    per_seed_co = [v["crossover_and_rescue"]["host_by_task_crossover"] for v in raw["per_seed"].values()]
    co_h1_x = float(np.mean([c["Host1_HighCos_d32"]["Family_X_actual_success"] for c in per_seed_co])) * 100.0
    co_h1_y = float(np.mean([c["Host1_HighCos_d32"]["Family_Y_actual_success"] for c in per_seed_co])) * 100.0
    co_h2_x = float(np.mean([c["Host2_LowCos_SSM_d48"]["Family_X_actual_success"] for c in per_seed_co])) * 100.0
    co_h2_y = float(np.mean([c["Host2_LowCos_SSM_d48"]["Family_Y_actual_success"] for c in per_seed_co])) * 100.0
    co_h1_cos = round(float(np.mean([c["Host1_HighCos_d32"]["procrustes_cos"] for c in per_seed_co])), 3)
    co_h2_cos = round(float(np.mean([c["Host2_LowCos_SSM_d48"]["procrustes_cos"] for c in per_seed_co])), 3)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=180)

    # Panel A: Prospective Spearman rho
    p_labels = ["Reachable\nReg Loss\n(Theory)", "Reachable\nUnreg Loss\n(Theory)", "Geometry\nOLS\n(Held-out)", "Procrustes\nCosine", "Linear\nCKA"]
    p_vals = [
        agg["spearman_reachable_reg_loss"]["mean"],
        agg["spearman_reachable_unreg_loss"]["mean"],
        agg["spearman_geometry_ols"]["mean"],
        agg["spearman_procrustes_cos"]["mean"],
        agg["spearman_linear_cka"]["mean"],
    ]
    p_cols = ["#1f77b4", "#17becf", "#ff7f0e", "#d62728", "#d62728"]
    axes[0].bar(range(len(p_labels)), p_vals, color=p_cols, alpha=0.88, edgecolor="black", linewidth=0.6)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(range(len(p_labels)))
    axes[0].set_xticklabels(p_labels, fontsize=8)
    axes[0].set_ylim(-0.4, 1.05)
    axes[0].set_ylabel("Prospective Spearman Rank Corr (rho)")
    axes[0].set_title("Exp 3A: Prospective Unseen-Task\nTransfer Predictors (3 Seeds)")
    _style_ax(axes[0])

    # Panel B: Host-by-Task Crossover (3-Seed Mean!)
    x = np.arange(2)
    w = 0.35
    h1_vals = [co_h1_x, co_h1_y]
    h2_vals = [co_h2_x, co_h2_y]
    axes[1].bar(x - w / 2, h1_vals, width=w, label=f"Host 1 FF d=32 (cos={co_h1_cos})", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    axes[1].bar(x + w / 2, h2_vals, width=w, label=f"Host 2 SSM d=48 (cos={co_h2_cos})", color="#1f77b4", edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Unseen Family X", "Unseen Family Y"])
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Actual Transfer Success (%)")
    axes[1].set_title("Exp 3B: Predicted Host-by-Task\nCrossover (3-Seed Mean, Cosine Reversed)")
    axes[1].legend(frameon=False, fontsize=7.8)
    _style_ax(axes[1])

    # Panel C: Targeted Observer & Actuator Rescues
    r_labels = ["Hidden-Bit\nObserver Blind", "Hidden-Bit\nExpose b", "Missing\nActuator", "Add 1\nWritable Dir"]
    r_vals = [
        agg["hidden_bit_blind_acc"]["mean"] * 100.0,
        agg["hidden_bit_rescued_acc"]["mean"] * 100.0,
        agg["actuation_before_acc"]["mean"] * 100.0,
        agg["actuation_rescued_acc"]["mean"] * 100.0,
    ]
    r_cols = ["#d62728", "#2ca02c", "#d62728", "#2ca02c"]
    axes[2].bar(range(len(r_labels)), r_vals, color=r_cols, alpha=0.88, edgecolor="black", linewidth=0.6)
    axes[2].set_xticks(range(len(r_labels)))
    axes[2].set_xticklabels(r_labels, fontsize=8.2)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Execution Accuracy (%)")
    axes[2].set_title("Exp 3C: Targeted Rescues of\nProspectively Predicted Failures")
    _style_ax(axes[2])

    plt.tight_layout()
    out = out_dir / "fig3_phase3_reachable_subspace.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_phase4(out_dir: Path) -> Optional[Path]:
    p = _latest_json("results/phase4_composition/phase4_composition_*.json")
    if not p:
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    am = d["aggregate_methods"]

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=180)
    methods = [
        ("direct_addition", "Direct\nAddition"),
        ("task_arithmetic_ties", "Task Arith\n(TIES)"),
        ("latent_codec_merge", "Latent\nCodec Merge"),
        ("independent_gating_learned", "Learned\nGate"),
        ("independent_gating_oracle", "Oracle\nGate"),
        ("typed_feedback_host1_d32", "Typed FB\nHost1 (d=32)"),
        ("typed_feedback_host2_unseen_d48", "Typed FB\nUnseen H2 (d=48)"),
        ("external_symbolic_executor", "Symbolic\nUpper"),
    ]
    x = np.arange(len(methods))
    w = 0.36
    comm = [am[k]["commuting_pairs_acc"] * 100.0 for k, _ in methods]
    noncomm = [am[k]["noncommuting_pairs_acc"] * 100.0 for k, _ in methods]
    ax.bar(x - w / 2, comm, width=w, label="Disjoint Commuting Pairs", color="#1f77b4", alpha=0.88, edgecolor="black", linewidth=0.6)
    ax.bar(x + w / 2, noncomm, width=w, label="Non-Commuting Read-After-Write Pairs", color="#ff7f0e", alpha=0.88, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in methods], fontsize=8.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Exact Joint State Accuracy (%)")
    ax.set_title("Exp 4: Composition Across 12 Ordered Pairs (3 Seeds, 1,200 Trials/Seed)\nIdentical Frozen Package Moved to Unseen Width Host (d=48)")
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax)

    plt.tight_layout()
    out = out_dir / "fig4_phase4_composition_persistence.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_phase5_6(out_dir: Path) -> Optional[Path]:
    p = _latest_json("results/kaggle/platonic-crispr-phase-5-6-adapt-7b/phase5_6_7b_*.json")
    if not p:
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    mis_curves = d["mistral_7b"]["adaptation_curves_4init"]["curves"]
    has_mamba = bool(d.get("falcon_mamba_7b"))

    ncols = 2 if has_mamba else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.8 * ncols, 4.6), dpi=180)
    if ncols == 1:
        axes = [axes]

    def _draw_curve(ax, curves_dict, title_str, icl_fixed=None, icl_ret=None, leg_loc="lower left"):
        styles = [
            ("correct_capability_init", "Correct Capability Init", "#1f77b4", "o", "-"),
            ("scratch", "Scratch (Fresh Residual)", "#2ca02c", "s", "--"),
            ("wrong_task_init", "Wrong-Task Init", "#ff7f0e", "^", "-."),
            ("norm_matched_random_init", "Norm-Matched Random Init", "#d62728", "x", ":"),
        ]
        for key, lbl, col, mk, ls in styles:
            if key not in curves_dict:
                continue
            pts = sorted(curves_dict[key].values(), key=lambda r: r["step"])
            xs = [pt["step"] for pt in pts]
            ys = [pt["arc_gain_pp"] for pt in pts]
            ax.plot(xs, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0)
        if icl_fixed is not None:
            ax.axhline(icl_fixed, color="gray", linestyle="--", linewidth=1.1, label=f"Fixed 5-shot ICL ({icl_fixed:+.2f}pp)")
        if icl_ret is not None:
            ax.axhline(icl_ret, color="purple", linestyle=":", linewidth=1.2, label=f"Retrieved 5-shot ICL ({icl_ret:+.2f}pp)")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.15, 380)
        ax.set_xticks([0, 1, 5, 10, 50, 300])
        ax.set_xticklabels(["0", "1", "5", "10", "50", "300"])
        ax.set_xlabel("Recipient Gradient Updates (symlog scale)")
        ax.set_ylabel("ARC-Challenge Gain vs Zero-Strength Host (pp)")
        ax.set_title(title_str)
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=7.6, loc=leg_loc)
        _style_ax(ax)

    _draw_curve(
        axes[0], mis_curves,
        "Exp 5A: Mistral-7B-v0.3 Adaptation Curves\n(Identical Residual Parameterization)",
        icl_fixed=d["mistral_7b"]["icl_fixed_5shot"]["arc_vs_zero"]["diff_pp"],
        icl_ret=d["mistral_7b"]["icl_retrieved_5shot"]["arc_vs_zero"]["diff_pp"],
        leg_loc="lower left",
    )
    if has_mamba:
        _draw_curve(
            axes[1], d["falcon_mamba_7b"]["adaptation_curves_4init"]["curves"],
            "Exp 5B: Falcon-Mamba-7B (SSM) Adaptation Curves\n(EXACT SAME Frozen Universal Init)",
            leg_loc="upper left",
        )

    plt.tight_layout()
    out = out_dir / "fig5_phase5_6_adaptation_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_phase6_remediation(out_dir: Path) -> Optional[Path]:
    p = _latest_json("results/kaggle/platonic-crispr-phase-6-remediation-7b/phase6_remediation_7b_*.json")
    if not p:
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    mis_c = d["mistral_7b"]["fair_warmstart_remediation"]["curves"]
    mam_c = d.get("falcon_mamba_7b", {}).get("fair_warmstart_remediation", {}).get("curves", {})
    mt_f = d["multitoken_two_rule_2x2_7b"]["attribution"]["factorial_2x2"]
    c_icl = d["mistral_7b"]["cached_vs_uncached_icl"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7), dpi=180)

    def _draw_fair(ax, curves_dict, title_str, cached_icl_pp=None):
        styles = [
            ("correct_frozen_prior_plus_zero_resid", "Frozen Prior + Zero Resid", "#1f77b4", "o", "-"),
            ("correct_direct", "Correct Direct (Dev LR)", "#17becf", "D", "-."),
            ("scratch", "Scratch (Dev LR)", "#2ca02c", "s", "--"),
            ("wrong_direct", "Wrong-Task Direct (Dev LR)", "#ff7f0e", "^", ":"),
            ("norm_matched_random_direct", "Random Direct (Dev LR)", "#d62728", "x", ":"),
        ]
        for key, lbl, col, mk, ls in styles:
            if key not in curves_dict:
                continue
            pts = sorted(curves_dict[key].values(), key=lambda r: r["step"])
            xs = [pt["step"] for pt in pts]
            ys = [pt["arc_gain_pp"] for pt in pts]
            lr_used = pts[0].get("lr", 0.0)
            ax.plot(xs, ys, label=f"{lbl} ({lr_used:.0e})", color=col, marker=mk, linestyle=ls, linewidth=2.0)
        if cached_icl_pp is not None:
            ax.axhline(cached_icl_pp, color="gray", linestyle="--", linewidth=1.1, label=f"Cached 5-shot ICL ({cached_icl_pp:+.2f}pp)")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.15, 65)
        ax.set_xticks([0, 1, 5, 10, 50])
        ax.set_xticklabels(["0", "1", "5", "10", "50"])
        ax.set_xlabel("Recipient Gradient Updates (symlog scale)")
        ax.set_ylabel("ARC-Challenge Gain vs Zero-Strength Host (pp)")
        ax.set_title(title_str)
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.0, loc="upper left")
        _style_ax(ax)

    fp_s5_ppl = float(mis_c["correct_frozen_prior_plus_zero_resid"]["step_5"]["test_ppl_rel_delta_pct"])
    _draw_fair(
        axes[0], mis_c,
        f"Mistral-7B-v0.3: Fair Per-Init Dev LR\n(Frozen Prior + Zero Resid Preserves {fp_s5_ppl:+.2f}% PPL)",
        cached_icl_pp=c_icl["cached_5shot_vs_zero"]["diff_pp"],
    )
    if mam_c:
        _draw_fair(
            axes[1], mam_c,
            "Falcon-Mamba-7B (SSM): Fair Per-Init Dev LR\n(Step 5 Beats Scratch/Wrong/Random, < Step 50)",
        )

    # Panel 3: Multi-Token 2x2 Donor vs Harvest Decomposition on Real 7B/8B
    eff_labels = ["Donor Main\nEffect", "Harvest Main\nEffect", "Donor x Harvest\nInteraction"]
    eff_vals = [
        mt_f["donor_main_effect"]["mean_diff"],
        mt_f["harvest_main_effect"]["mean_diff"],
        mt_f["interaction_effect"]["mean_diff"],
    ]
    eff_lo = [
        eff_vals[0] - mt_f["donor_main_effect"]["ci_low"],
        eff_vals[1] - mt_f["harvest_main_effect"]["ci_low"],
        eff_vals[2] - mt_f["interaction_effect"]["ci_low"],
    ]
    eff_hi = [
        mt_f["donor_main_effect"]["ci_high"] - eff_vals[0],
        mt_f["harvest_main_effect"]["ci_high"] - eff_vals[1],
        mt_f["interaction_effect"]["ci_high"] - eff_vals[2],
    ]
    axes[2].bar(
        range(len(eff_labels)), eff_vals, yerr=[eff_lo, eff_hi], capsize=4,
        color=["#1f77b4", "#7f7f7f", "#ff7f0e"], alpha=0.88, edgecolor="black", linewidth=0.6,
    )
    axes[2].axhline(0.0, color="black", linewidth=0.9)
    axes[2].set_xticks(range(len(eff_labels)))
    axes[2].set_xticklabels(eff_labels, fontsize=8.5)
    h_p = float(mt_f["harvest_main_effect"]["bootstrap_p"])
    axes[2].set_ylabel("Conflict Log-Odds Effect (nats, 95% CI)")
    axes[2].set_title(
        f"Multi-Token 2x2 Factorial (Llama-8B -> Mistral-7B)\n"
        f"Donor ({eff_vals[0]:+.3f}) vs Harvest ({eff_vals[1]:+.3f} nats, p={h_p:.2f})"
    )
    _style_ax(axes[2])

    plt.tight_layout()
    out = out_dir / "fig6_phase6_remediation_7b.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate publication-quality figures (fig1..fig6) from saved JSON reports.")
    ap.add_argument(
        "--out_dir",
        type=str,
        default=str(REPO_ROOT / "results" / "figures"),
        help="Output directory for generated PNG figures.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for fn in (plot_phase1, plot_phase2, plot_phase3, plot_phase4, plot_phase5_6, plot_phase6_remediation):
        res = fn(out_dir)
        if res is not None:
            try:
                rel = str(res.relative_to(REPO_ROOT))
            except ValueError:
                rel = str(res)
            saved.append(rel)
            print(f"[Generated] {res}", flush=True)
    print(f"Total figures generated: {len(saved)}", flush=True)


if __name__ == "__main__":
    main()
