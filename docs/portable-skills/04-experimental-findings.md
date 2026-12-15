# Platonic CRISPR — Experimental Discovery Program Report (Phases 0–6)

**Date:** 14–15 December 2026 • **Repository:** `Njabulo55/platonic-crispr` • **Thesis Reference:** [`README.md`](./README.md), [`01-evidence.md`](./01-evidence.md), [`02-literature.md`](./02-literature.md), [`03-theory.md`](./03-theory.md)

---

## Executive Scientific Answer

> **Central Question:** *Can we infer a persistent computational capability from minimal evidence, express it independently of a particular neural implementation, and instantiate it across frozen models through a reusable interface without relearning the capability separately in each recipient?*

**Defensible Scientific Verdict: PARTIAL — with a sharp, empirically characterized boundary.**

1. **What IS genuinely demonstrated (including on real 7B/8B cross-family models on RTX PRO 6000):**
   - **Harvest-label leakage is decisively refuted on BOTH ecological 7B/8B QA transfer and a non-degenerate multi-token 2×2 factorial (`Meta-Llama-3.1-8B` $\to$ `Mistral-7B-v0.3`).** Under **100% label-blind harvesting** (all 4 choices weighted equally `1.0`) at a **locked** injection strength ($\alpha = 1.5$, zero dev-label rule selection), the Science Donor plasmid lifts Mistral-7B-v0.3 by **+6.66 pp** on ARC-Challenge (`[+4.95, +8.36]`, McNemar $p = 2.51 \times 10^{-14}$) and **+6.40 pp** on OpenBookQA (`[+3.80, +9.00]`, $p = 9.43 \times 10^{-7}$) at **+0.07% WikiText-2 PPL** — outperforming weighted harvesting (`+6.23 / +6.20 pp`). Swapping in a **competent wrong-task MCQ donor** (96.9% accurate on its own MCQ task) with science harvest labels yields **+0.43 pp** ARC ($p = 0.54$) and **−0.80 pp** OBQA ($p = 0.50$); an untrained donor yields **+0.00 pp** ($p = 1.0$). On the non-degenerate 2-token conflict benchmark (`" Alpha Code"` etc., 11 bytes, where `Harvest_A` vs `Harvest_B` diverge in token count and positions), closed-form off-policy Ridge yields **+0.3946 nats** donor main effect (`[+0.2680, +0.5196]`, $p = 9.999 \times 10^{-5}$) vs **+0.0019 nats** harvest main effect ($p = 0.394$, **208× smaller**, null) and **−0.0026 nats** interaction ($p = 0.541$).
   - **Input-dependent donor fields genuinely cross aligned models, but attenuate sharply with alignment quality and cross-tokenizer shift.** On controlled independently trained neural pairs (`val_cos = 0.83–0.92`, 3 seeds), blind donor swapping achieves **99.7%–100.0% bidirectional conflict rule switching** (`TopK`, `Ridge`, `Dense`, `B3`), collapsing to `6.9%–21.5%` under shuffled deltas, constant mean, and random alignment. On real cross-tokenizer 7B/8B (`Llama-3.1-8B` $\to$ `Mistral-7B-v0.3`, `val_cos ≈ 0.56`), semantic category-to-code mapping transfers strongly (**+22.6 pp** on Agreement items: `26.6% → 49.2%`), and a statistically significant, input-paired donor contrast crosses on Conflict items (**$\Delta m = +0.165$ nats** on-policy TopK, **+0.168 nats** closed-form Ridge, **+0.257 nats** B3, **+0.343 nats** off-policy single-token TopK, and **+0.395 nats** off-policy multi-token Ridge; all $p < 10^{-4}$, while shuffled, constant-mean, and random-alignment controls collapse to null $p > 0.13$).
   - **Step-0 head start + drift control under frozen-prior adaptation, with small practical step-5 savings (~2s Mistral, ~20–34s Mamba) and no 5-vs-50 rescue:** With independent per-arm dev LR selection, the step-1 AdamW perplexity explosion disappears. Freezing the transferred capability as an immutable step-0 prior and training a zero-initialized additive residual keeps perplexity stable at step 50 (`+0.62%` vs. `+11.90%` for `correct_direct` at identical `lr=1e-5` and `null_reg_weight=0.25` on `Mistral-7B-v0.3`). On Mistral, step 5 reaches `+6.14 pp` vs. `+3.67 pp` scratch ($p = 7.67 \times 10^{-4}$), but `+5.38 pp` comes from the step-0 head start (only `+0.76 pp` from training), scratch catches up by step 10 (`+7.68` vs. `+7.17 pp`), and saving ~7–8 steps equals ~2s of compute (`1.38s` at step 5, `2.79s` at step 10) vs. ~100s of donor acquisition.
   - **Real 7B/8B reachability comparison cuts against local-reachability-only explanations:** On our non-leaky, RMS-normalized 4-site real-7B probe (`sci_dev`), `Falcon-Mamba-7B` has *lower* local unreachable loss (`0.172` vs. `0.238` on `Mistral-7B-v0.3`) yet much weaker zero-shot ARC transfer (`+0.60–1.28 pp` vs. `+5.03–5.38 pp`), demonstrating empirically that local reachability alone does not predict cross-architecture transfer. (Synthetic Phase 3 checks verifying the algebra of $\lambda_i(b)$ are separated below under *Algebraic Unit-Level Verifications* rather than treated as empirical evidence.)
   - **Donor-free capability acquisition & non-commuting composition require typed, uncertainty-preserving symbolic/programmatic structure — with sharp grammar & paraphrase boundaries.** Exact Bayesian/MDL program inference preserves `100.0%` joint XOR consistency on GF(2) parity (`0.6931` vs `1.3863` nats true joint log-loss; `51.0%` independent marginals), `90.5%–99.0%` length extrapolation on held-out list algorithms and FSTs, clean abstention (`100%`) on out-of-grammar missing primitives (`(x^2 + 3) mod 11`), and `100.0%` non-commuting order sensitivity when paired with discrete feedback re-anchoring across unseen-width frozen hosts (`d=32` $\to$ `d=48`) and cross-process child-subprocess restarts, whereas direct addition (`21.5%`), TIES (`21.5%`), nonlinear latent merge (`21.6%`), and even an oracle independent gate (`29.9%`) fail read-after-write chaining — and brittle bag-of-words description scoring collapses on zero-shot paraphrases (`10.3%`).

2. **What FAILS or hits a hard scientific boundary:**
   - **Fine-grained novel procedural routing attenuates ~98–99% across cross-tokenizer 7B/8B MLP-only grafts.** Donor A/B margins of `+24.6 / −29.6` nats (single-token) and `+34.8 / −37.6` nats (multi-token) on Llama-3.1-8B attenuate to `+0.30 / +0.13` and `+0.17 / −0.23` nats on Mistral-7B-v0.3, yielding only **3.65%–7.03% bidirectional MCQ conflict switching** (failing our preregistered 15% criterion) and **0.0% unconstrained free-generation rule switching** (Mistral base without choices emits conversational text instead of `" Alpha"/" Bravo"/" Delta"/" Gamma"`).
   - **Closed-form linear Ridge matches the 50M-parameter / 192 MiB Sparse TopK student on BOTH 7B conflict transfer (`+0.1683` vs `+0.1647` nats) AND zero-shot Mistral Science QA (`+5.20 / +5.20 pp` vs `+5.38 / +4.80 pp`), while off-policy base-state harvesting DOUBLES conflict contrast (`+0.3428` / `+0.3949` nats).** Heavy nonlinear TopK distillation is not essential for the cross-model gain, and adapted-trajectory harvesting hurts cross-model alignment.
   - **KV-prefix caching eliminates the frozen plasmid's serving-latency edge over Fixed 5-shot ICL (`Q*_cached = None`):** On Mistral-7B-v0.3, true cached KV-prefix 5-shot ICL (`146` prefix tokens, `0.034s` one-time prefill) drops marginal serving latency from `38.01 ms/q` to **`10.93 ms/q`** (`58.79%` ARC, `98.98%` shadow agreement with uncached), slightly *faster* than the Frozen Universal Package (`11.59 ms/q`, `59.39%` ARC). The remaining `+0.60 pp` (~7 items out of 1,172) has heavily overlapping 95% CIs and is likely noise, leaving zero KV-cache/context-window footprint and prompt-free persistence as the practical differences.
   - **Zero-shot frozen package reuse degrades sharply on pure SSM (`Falcon-Mamba-7B`), consistent with cross-architecture alignment error — NOT intrinsic Mamba unreachability:** The exact same 192.22 MiB frozen file lifts Mamba OBQA by `+4.20 pp` ($p = 1.94 \times 10^{-5}$) at `+0.57%` PPL, but yields only `+0.60`–`+1.28 pp` on ARC-Challenge. Crucially, our **non-leaky, RMS-normalized 4-site real-7B remediation probe** (`sci_dev`, 2 disjoint probe sets) overturned our initial unnormalized Phase 5B probe (`M50 = 0.278` vs `L24 = 0.184`, confounded by Mamba's `3.6×` larger layer RMS): in scale-invariant units, Falcon-Mamba has *lower* local unreachable loss (`0.172` mean across 4 sites vs `0.238` on Mistral), explaining why fresh supervised residuals lift Mamba rapidly (`+4.01 / +9.13 pp`). This is consistent with cross-architecture alignment error (`val_cos = 0.47`), which prior dose-response evidence suggests accounts for roughly 30–60% of the gap, though not necessarily all of it.
   - **Preregistered `5 initialized steps >= 50 scratch steps` FAILS decisively even after fair per-init LR tuning and frozen-prior + zero-init residual, and all runs sample from the full ARC+SciQ split:** Naive shared-LR direct fine-tuning collapses catastrophically (`−11.86 pp` Mistral @ `+1,463%` PPL; `−3.67 pp` Mamba with random init beating correct init). Even after Phase 6B remediation with independent dev LR selection and frozen-prior + zero-init residuals, step 5 still trails 50 scratch steps by **`−7.17 pp`** on Mistral (`+6.14` vs `+13.31 pp`, $p = 6.59 \times 10^{-12}$) and **`−3.75 pp`** on Falcon-Mamba (`+5.38` vs `+9.13 pp`, $p = 2.51 \times 10^{-4}$), saving ~7–8 scratch steps (~2s on Mistral, ~20–34s on Mamba vs ~100s donor acquisition). Furthermore, `step_1=8, step_5=40, step_10=80, step_50=400` examples were drawn from the full ~4,769-question ARC+SciQ split (no genuine few-shot `N in {8, 32, 128}` labeled-data regime was tested), and `scratch` ran with `use_null_reg=False` in Phase 6B, confounding its `+5.05%` vs `+0.62%` PPL comparison.
   - **Amortized hypernetworks and frozen neural executors collapse on genuinely held-out rule families** (`8.8%` and `8.6%` vs `9.1%` chance on held-out modular slopes/pairs) — even when handed the oracle program!
   - **No method beats the information-theoretic floor on freshly randomized lookup tables** (`13.5%` unseen accuracy vs `12.5%` chance ceiling; leakage audit passed).

---

## Phase 0 — Infrastructure Audit & Methodological Remediation

Implemented in [`src/research_manifest.py`](../../src/research_manifest.py) and [`scripts/run_phase0_audit.py`](../../scripts/run_phase0_audit.py).

- **Codebase Defects Fixed:**
  1. Escaped unescaped `50%` format string in [`scripts/run_direct_delta_isolation.py`](../../scripts/run_direct_delta_isolation.py#L76) (`50%%`).
  2. Removed silent hard-coded historical recovery numerators (`8.47`, `5.40`) from [`scripts/run_controls_ceilings_audit_7b.py`](../../scripts/run_controls_ceilings_audit_7b.py), replacing them with provenance-tracked `--reference_mistral_report` (resolving `aggregate_3seed_summary.plasmid_3zone`).
  3. Implemented genuine K-fold out-of-fold pooled zone Procrustes residuals with fold-local median-RMS scaling and full-zone fitting (`compute_oof_zone_residuals` in `src/research_manifest.py`) and wired `--zone_residual_mode {oof_kfold,in_sample}` into [`scripts/run_sparse6_3seed_lockin.py`](../../scripts/run_sparse6_3seed_lockin.py) and [`scripts/run_mamba_cross_arch_7b.py`](../../scripts/run_mamba_cross_arch_7b.py), harmonizing WikiText default sequence length to `512`.
  4. Added Falcon-Mamba `mixer` support to `harvest_mlp_output_median_rms` in [`src/gate4_plasmid.py`](../../src/gate4_plasmid.py#L999), lazy-imported `datasets` in `src/anchors.py` and `src/eval_harness.py`, fixed POSIX shell-check invocation in `tests/test_pure_logic.py`, and hardened `scripts/run_phase0_audit.py` to parse canonical `unittest` summaries even when warnings split `... ` and `ok`, bringing BOTH Kaggle Linux and local Windows test suites to **68/68 passing (0 skipped, 0 failed)** and **34/34 CLI `--help` smoke tests passing**.
- **Historical JSON & Dataset Leakage Verification** ([`phase0_audit_20261215T221727Z.json`](../../results/phase0_audit/phase0_audit_20261215T221727Z.json)):
  - Recomputed Mistral 3-seed base (`ARC 54.35%`, `OBQA 44.40%`) & gains (`[8.70, 9.64, 7.08] → 8.4733 pp`; `[5.8, 5.8, 4.6] → 5.40 pp`), Mamba 3-seed gains (`[2.99, 4.27, 3.07] → 3.4433 pp`; `[2.4, 5.2, 4.4] → 4.00 pp`), controls audit (`Mistral B4 6-site = 16.8133 pp`, `Mamba fresh residual step 5 = +3.84 pp`, `step 300 = +14.68 pp @ +24.55% PPL`), and verified the Mamba cosine inversion (`diag_val_cos = 0.48570 > z3_val_cos = 0.46675`).
  - SQuAD offline anchors (`5,000` train / `500` val): `0` exact / `0` normalized overlap, **but `975` 8-gram collisions** from shared Wikipedia articles (flagged for future document-level splitting).
  - GSM8K offline splits (`7,065` train / `400` dev / `1,319` test / `8` few-shot): `0` exact / `0` normalized overlap across all pairs.

---

## Phase 1 (Experiment 1) — Which Channel Carries the Answer?

Implemented in [`src/phase1_channel_attribution.py`](../../src/phase1_channel_attribution.py), [`scripts/run_phase1_channel_attribution_local.py`](../../scripts/run_phase1_channel_attribution_local.py), and [`scripts/run_phase1_channel_attribution_7b.py`](../../scripts/run_phase1_channel_attribution_7b.py).

![Phase 1 Channel Attribution](../../results/figures/fig1_phase1_channel_attribution.png)

### 1A. Controlled Independently Trained Neural Pair (3 Seeds: 42, 123, 777)
Report: [`results/phase1_channel_attribution_local/phase1_local_20261215T023001Z.json`](../../results/phase1_channel_attribution_local/phase1_local_20261215T023001Z.json) *(with genuinely distinct Rule-A vs Rule-B harvest weighting: seed-42 TopK donor main effect `+12.83` nats vs harvest main effect `−0.04` nats `p=0.43`; Ridge donor `+13.21` vs harvest `+0.11` nats — 122× smaller)*

| Condition (Label-Blind Harvest, Locked $\alpha = 1.0$) | Bidirectional Conflict Switch (Mean ± SD) | Per-Seed `[42, 123, 777]` |
|---|---:|---|
| Sparse TopK Student (Wiener + TopK) | **99.72% ± 0.24%** ($\Delta m = +13.50$ nats) | `1.000, 0.996, 0.996` |
| Closed-Form Ridge Student | **100.00% ± 0.00%** | `1.000, 1.000, 1.000` |
| Dense Nonlinear MLP Student | **100.00% ± 0.00%** | `1.000, 1.000, 1.000` |
| Uncompressed B3 Donor Diff | **100.00% ± 0.00%** | `1.000, 1.000, 1.000` |
| Off-Policy (Base Trajectory) TopK | **100.00% ± 0.00%** | `1.000, 1.000, 1.000` |
| Control: Shuffled Input–Delta Pairing | 13.34% ± 2.89% | `0.117, 0.167, 0.117` |
| Control: Constant Mean Correction | 6.95% ± 5.18% | `0.129, 0.042, 0.038` |
| Control: Random Orthogonal Alignment | 21.53% ± 5.09% | `0.171, 0.204, 0.271` |

### 1B. Real 7B/8B Cross-Family Pair (`Meta-Llama-3.1-8B` $\to$ `Mistral-7B-v0.3`, NVIDIA RTX PRO 6000)
Report: [`results/kaggle/platonic-crispr-exp1-channel-7b/phase1_channel_attribution_7b_20261214T232042Z.json`](../../results/kaggle/platonic-crispr-exp1-channel-7b/phase1_channel_attribution_7b_20261214T232042Z.json) (wall time `1,409.5s`, A1-vs-A2 determinism `max_abs_diff = 0.0`, 3-zone BF16 `top1_agree = 1.0000`).

#### Part 1: Ecological Science-QA Wrong-Task Donor Arm (ARC-C n=1,172, OBQA n=500, Locked $\alpha = 1.5$ / B3 $\alpha = 1.0$)

| Condition (vs. Exact Zero-Strength 3-Zone Host: ARC 54.35%, OBQA 44.80%) | ARC-C Gain (pp) [95% CI] | McNemar $p$ | OBQA Gain (pp) [95% CI] | Test $\Delta$PPL |
|---|---:|---:|---:|---:|
| **TopK: Science Donor + Label-Blind Harvest** (all 4 choices, wt=1.0) | **+6.66 [+4.95, +8.36]** | **$2.51 \times 10^{-14}$** | **+6.40 [+3.80, +9.00]** | **+0.07%** |
| TopK: Science Donor + Weighted Harvest (1.5 / 1.0) | +6.23 | $< 10^{-12}$ | +6.20 [+3.60, +8.80] | −0.01% |
| **TopK: Wrong-Task Rule-A Donor + Science Weighted Harvest** | **+0.43 [−0.68, +1.54]** | **0.542** | **−0.80 [−2.60, +1.00]** | +0.28% |
| TopK: Wrong-Task Rule-A Donor + Science Blind Harvest | +1.02 [−0.09, +2.13] | 0.104 | −0.60 [−2.40, +1.00] | +0.30% |
| TopK: Untrained Donor + Science Weighted Harvest | +0.00 [−0.51, +0.51] | 1.000 | −0.20 [−0.60, +0.00] | +0.02% |
| Uncompressed B3: Science Donor | +4.44 [+3.07, +5.89] | $1.28 \times 10^{-10}$ | +4.60 [+2.40, +6.80] | +0.95% |
| Uncompressed B3: Wrong-Task Rule-A Donor | +0.34 [−0.60, +1.28] | 0.597 | +0.40 [−1.00, +1.80] | +0.64% |

#### Part 2: Symmetric Two-Rule Conflict Benchmark (Rule A = Left, Rule B = Right, n=384 Conflicts, n=128 Agreements)
*Donors on held-out unseen nouns:* `Donor A` = `96.9%` conflict (`96.9%` free-gen, $m = +24.64$ nats); `Donor B` = `97.9%` conflict (`97.9%` free-gen, $m = -29.62$ nats).

| Method / Control on `Mistral-7B-v0.3` (Locked $\alpha$) | Blind Donor Contrast $\Delta m$ [95% CI] | Cluster 95% CI (300 clusters) | Bootstrap $p$ | Agreement Acc (d=A / d=B) | Bidir MCQ Switch | Free-Gen Switch |
|---|---:|---:|---:|---:|---:|---:|
| **Off-Policy TopK (Base States, Blind)** | **+0.3428 [+0.2368, +0.4510]** | `[+0.2147, +0.4495]` | **$9.99 \times 10^{-5}$** | **50.0% / 49.2%** | 7.03% | — |
| **Uncompressed B3 (Label-Blind)** | **+0.2569 [+0.1669, +0.3469]** | `[+0.1716, +0.3757]` | **$9.99 \times 10^{-5}$** | — | 4.69% | 0.00% |
| **Closed-Form Ridge Student (Blind)** | **+0.1683 [+0.1036, +0.2355]** | — | **$9.99 \times 10^{-5}$** | — | — | — |
| **Sparse TopK Student (On-Policy, Blind)** | **+0.1647 [+0.1037, +0.2271]** | `[+0.0909, +0.2244]` | **$9.99 \times 10^{-5}$** | **49.2% / 47.7%** | 3.91% | 0.00% |
| Dense Nonlinear MLP Student (No TopK) | +0.0683 [−0.0112, +0.1494] | — | 0.0914 | — | — | — |
| Control: Shuffled Input–Delta | −0.0641 [−0.1473, +0.0178] | `[−0.1554, +0.0296]` | 0.1380 | 25.0% / 45.3% | 0.26% | — |
| Control: Constant Mean Delta | −0.0148 [−0.1277, +0.0999] | `[−0.1342, +0.1180]` | 0.7958 | — | 0.52% | — |
| Control: Random Orthogonal Alignment | +0.0097 [−0.0283, +0.0474] | `[−0.0382, +0.0469]` | 0.6164 | 27.3% / 25.0% | 0.00% | — |
| Control: Untrained / No-Adapter / RandNorm / Bias | `m ∈ [+0.055, +0.061]` (Zero Host `+0.061`) | — | n.s. | 25.0%–26.6% | 0.00% | — |

*Methodological transparency note:* For the single-token 6-byte answers (`" Alpha"`, `" Bravo"`, `" Delta"`, `" Gamma"`), only the final prompt token position `p_len - 1` is harvested across choices, so `Harvest_A` and `Harvest_B` share the exact same prompt-final hidden state `h_in` and donor delta `d_out` (yielding exact 0.000 harvest main effect in the single-token 2×2). In the multi-token ecological ARC/OBQA arm where continuation tokens genuinely differ across choices, `Harvest_Blind` (`+6.66 pp`) still outperformed `Harvest_Weighted` (`+6.23 pp`), confirming that multi-token harvest weighting is not driving the QA gains.

---

## Phase 2 (Experiment 2) — Donor-Free Acquisition & Inference vs. Execution

Implemented in [`src/phase2_acquisition.py`](../../src/phase2_acquisition.py) and [`scripts/run_phase2_acquisition.py`](../../scripts/run_phase2_acquisition.py). Report (3 seeds): [`results/phase2_acquisition/phase2_acquisition_20261215T022958Z.json`](../../results/phase2_acquisition/phase2_acquisition_20261215T022958Z.json).

![Phase 2 Donor-Free Acquisition](../../results/figures/fig2_phase2_donor_free_acquisition.png)

| Task Family & Contrast (3-Seed Mean ± SD) | Exact Bayesian / MDL Program | Best Neural / Parametric Comparator | Key Scientific Takeaway |
|---|---:|---:|---|
| **GF(2) Parity** — Determined Queries | **100.0% ± 0.0%** | Ridge: 68.0% ± 1.3% | Linear regression fails parity mod 2 |
| **GF(2) Parity** — Coupled XOR Consistency & Joint NLL (Part III) | **100.0% ± 0.0%** (`0.6931` nats, `q1` bal `0.508`) | Indep Marginal: **51.0% ± 1.4%** (`1.3863` nats) | Persistent latent posterior draw saves exact `ln 2` nats/pair |
| **Modular 2×2 (`k=5`, held-out slopes $a \ge 6$)** | **Inferred + Exact: 100.0%** | Oracle + Neural (seen $b$): 100.0% / **(unseen $a,b$): 8.6% ± 1.3%** | Even an *oracle* program fails if recipient lacks neural execution |
| **Modular (`k=5`)** — Competing Acquisitions | Exact MDL: **100.0%** | Non-peeking TaskVec: **11.7%**, PromptTrace: **9.7%**, Hypernet: **8.8%**, Ridge/RBF/Retrieval: **0.0%** | Neural/parametric acquisition collapses to chance (`9.1%`) on held-out slopes |
| **Missing Primitive Negative Control** (`(x^2+3) mod 11`) | **100% Clean Abstention** (`0` consistent) | — | Symbolic grammar abstains loudly instead of hallucinating |
| **List Algorithms (`k=2`, held-out order, extrap $L=5 \to 12$)** | **90.5% ± 1.6%** (Exact desc: **100.0%**, Paraphrase: **10.3%**) | Nearest-Seen Retrieval: **28.6% ± 0.0%** (Restricted enum abstains **71.4%**) | Strong length/order extrapolation, but lexical description scorer fails paraphrases |
| **2-State Mealy FSTs (`k=5`, extrap $L=6 \to 16$)** | **99.0% ± 1.7%** | — | Exact finite-state transduction over 2.7× longer horizons |
| **Fresh Random Table (Information-Theoretic Control)** | Persistent Memory (seen): **100.0%** | Unseen Ridge: **13.5% ± 1.1%** (chance = **12.5%**) | Zero leakage; incompressible facts require memory, not compression |

---

## Phase 3 (Experiment 3) — Causal Computational Interface & Algebraic Unit-Level Verifications

Implemented in [`src/phase3_causal_interface.py`](../../src/phase3_causal_interface.py) and [`scripts/run_phase3_causal_interface.py`](../../scripts/run_phase3_causal_interface.py). Report (3 seeds): [`results/phase3_causal_interface/phase3_causal_interface_20261215T023006Z.json`](../../results/phase3_causal_interface/phase3_causal_interface_20261215T023006Z.json).

> [!WARNING]
> **Methodological Audit — Algebraic Identities vs. Empirical Validation:** The synthetic Phase 3 numbers below (`Spearman = +0.9998`, `R² = 1.000`, Host 4 actuation rescue, and hidden-bit rescue) are **algebraic unit-level verifications of the formalism**, not independent empirical evidence. In `src/phase3_causal_interface.py`: (1) `probe_fn(u) = J_true @ u + 0.08 * tanh(J_true @ u)^3` is >92% linear, and both the prospective predictor and downstream controller use the exact same `J_eff` and `lam = 0.05`, so `1 - actual_success` equals `reg_loss` up to the small cubic term by mathematical identity; (2) Host 4's actuation rescue appends the target vector `t0_d` directly as a new column of `J_rescued_full`; and (3) the hidden-bit rescue is a 5-line NumPy check of `(a ^ b) == a` vs. `((a ^ b) ^ b) == a`. For the **actual empirical test** of local reachability on real neural networks, see the `Falcon-Mamba-7B` vs. `Mistral-7B-v0.3` comparison in **Section 6B.2**, where Mamba exhibits lower local unreachable loss (`0.172` vs. `0.238`) yet weaker zero-shot transfer (`+0.60–1.28 pp` vs. `+5.03–5.38 pp`), falsifying any claim that local reachability alone predicts cross-architecture transfer.

![Phase 3 Reachable Subspace](../../results/figures/fig3_phase3_reachable_subspace.png)

| Synthetic Algebraic Check (4 Hosts, Widths $d \in \{32, 48, 64\}$, FF + Recurrent SSM, 3 Seeds) | Metric (Mean ± SD) | Audit Status / Interpretation |
|---|---:|---|
| **PSR Cross-Host Linear Rank Obstruction** | Stack rank = `2` (per-host `1`), cert. LB = `0.943 > 0` | Algebraic/finite-sample check: shared rank-1 linear decoder rejected |
| **Synthetic Reachable Loss $\lambda_i(b)$ vs. Controller Error** | Spearman $\rho = +0.9998 \pm 0.0001$ ($R^2 = 1.000$) | **Algebraic identity** (same `J_eff`, `lam=0.05`, >92% linear `probe_fn`) |
| **Synthetic Procrustes Cosine / Linear CKA** | Spearman $\rho = -0.1846 \pm 0.0348$ ($R^2 = 0.018$) | Constructed nuisance-variance decoupling check |
| **Synthetic Held-Out Geometry OLS** | Spearman $\rho = +0.4081 \pm 0.0843$ | Linear regression over geometry scalars |
| **Synthetic Host-by-Task Crossover** (`Host1 FF d=32 cos=0.977` vs `Host2 SSM d=48 cos=0.286`) | Family X: `13.7%` vs `67.7%`; Family Y: `66.4%` vs `17.3%` | Constructed rank-reversal test (`all_seeds_crossover_verified = true`) |
| **Part IV Hidden-Bit ($u \oplus b$) Algebraic Check** | Blind: `50.5% ± 1.2%` $\to$ Expose $b$: `100.0% ± 0.0%` | 5-line XOR identity check (no representation change) |
| **Missing-Actuator Construction (Host 4)** | Before: `0.0%` $\to$ Append `t0_d` column: `99.91% ± 0.01%` | Appends exact target direction `t0_d` to `J_rescued_full` |
| **Nonlinear Recurrent SSM Rollout Exposure Shift ($H=1 \to 8$)** | Teacher-forced step err: `4.6%–6.5%` vs Autonomous traj err: `6.5% → 95.8%` | Synthetic dynamical-system check of off-manifold state drift |

---

## Phase 4 (Experiment 4) — Composition, Persistence, Locality & Reversibility

Implemented in [`src/phase4_composition.py`](../../src/phase4_composition.py) and [`scripts/run_phase4_composition.py`](../../scripts/run_phase4_composition.py). Report (3 seeds, 1,200 ordered pair evaluations/seed): [`results/phase4_composition/phase4_composition_20261215T023055Z.json`](../../results/phase4_composition/phase4_composition_20261215T023055Z.json).

![Phase 4 Composition](../../results/figures/fig4_phase4_composition_persistence.png)

| Composition Mechanism (3-Seed Mean across 12 Ordered Pairs) | Commuting Disjoint Pairs | Non-Commuting Read-After-Write Pairs | Order Sensitivity | Protected Locality |
|---|---:|---:|---:|---:|
| Direct Vector Addition ($W_A + W_B$) | 100.0% | 21.5% | 0.0% | 100.0% |
| Task Arithmetic / TIES | 100.0% | 21.5% | 0.0% | 100.0% |
| Nonlinear Latent Codec Merge | 100.0% | 21.6% | 0.0% | 100.0% |
| Independent Gating (Learned Router) | 0.0% | 16.5% | 72.1% | 100.0% |
| Independent Gating (Oracle Router) | 0.0% | 29.9% | 70.9% | 100.0% |
| **Typed Program + Feedback (Host 1, $d=32$)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Typed Program + Feedback (Unseen Host 2, $d=48$, IDENTICAL Package)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| External Symbolic Executor (Upper Comparator) | 100.0% | 100.0% | 100.0% | 100.0% |

- **Equal-Noise Long-Horizon Extrapolation ($\sigma = 0.22$, Depth $L=12$):** Typed Feedback-Anchored Execution sustains **84.6%** (`0.813, 0.863, 0.863`), while Open-Loop Continuous Chaining collapses to **8.3%** (`0.050, 0.088, 0.113`) under the *exact same* per-step noise vectors.
- **Cross-Process Persistence, Reversibility, Conflict Refusal & Registry Distractor Interference:** `100%` SHA-256 verified and `100.0%` exact execution inside an independent **child Python subprocess** on a newly instantiated `d=48` host; `100%` bit-exact host rollback & identical reinstall fingerprint (`fp_before == fp_after_remove`, `fp_installed == fp_reinstalled`); `100%` static conflict refusal (`C1_set0_zero` vs `C2_set0_five`); and live registry distractor co-installation drops unscoped accuracy `100.0% → 0.0%` while scoped execution stays `100.0%` and uninstalling distractors restores `100.0%`.

---

## Phase 5 & Phase 6 (Experiment 5) — Real 7B/8B Frozen Reuse, GSM8K, ICL & 4-Init Adaptation Curves

Implemented in [`scripts/run_phase5_6_transfer_adaptation_7b.py`](../../scripts/run_phase5_6_transfer_adaptation_7b.py). Executed strictly offline on **NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)** (`wall_time = 9,269.4s`, peak VRAM `49.35 GB`, seed `42`).
Report: [`results/kaggle/platonic-crispr-phase-5-6-adapt-7b/phase5_6_7b_20261214T233056Z.json`](../../results/kaggle/platonic-crispr-phase-5-6-adapt-7b/phase5_6_7b_20261214T233056Z.json) • Log: [`run_output.log`](../../results/kaggle/platonic-crispr-phase-5-6-adapt-7b/run_output.log).

![Phase 5 & 6 Adaptation Curves](../../results/figures/fig5_phase5_6_adaptation_pareto.png)

### 5A. Zero-Shot Reuse of One Identical Frozen Package Across Architectures (`192.22 MiB`, SHA-256 `1d30f9be6307e928...`, Donor Acq `99.84s`)

| Host & Method (Zero Recipient Gradient Steps) | ARC-C Gain (pp) [95% CI] | McNemar $p$ | OBQA Gain (pp) [95% CI] | Test $\Delta$PPL | Latency (ms/q) |
|---|---:|---:|---:|---:|---:|
| **Mistral-7B-v0.3** — Zero-Strength Canonical Base | `54.35%` (ref) | — | `44.80%` (ref) | `0.00%` (7.671) | 9.20 |
| **Mistral-7B-v0.3** — Fixed 5-Shot ICL | +4.61 [+2.56, +6.66] | $1.07 \times 10^{-5}$ | — | — | 38.15 |
| **Mistral-7B-v0.3** — Similarity-Retrieved 5-Shot ICL | **+6.14 [+4.10, +8.19]** | $3.38 \times 10^{-9}$ | — | — | 44.11 |
| **Mistral-7B-v0.3** — **Frozen Universal Package** ($\alpha=1.5$) | **+5.38 [+3.92, +6.91]** | **$1.29 \times 10^{-12}$** | **+4.80 [+2.60, +7.20]** | **+0.12%** | **11.63** |
| **Mistral-7B-v0.3** — **Closed-Form Ridge Projection** ($\alpha=1.5$) | **+5.20 [+3.75, +6.74]** | **$1.80 \times 10^{-12}$** | **+5.20 [+3.00, +7.60]** | — | — |
| **Falcon-Mamba-7B** — Zero-Strength Canonical Base | `59.39%` (ref) | — | `47.40%` (ref) | `0.00%` (5.895) | 76.85 |
| **Falcon-Mamba-7B** — **EXACT SAME Frozen Package** ($\alpha=2.0$) | **+0.60 [−0.68, +1.88]** | **0.435 (n.s.)** | **+4.20 [+2.40, +6.20]** | **+0.57%** | **78.97** |

- **Pareto Amortization Crossover (Mistral-7B-v0.3):** The Frozen Universal Package beats uncached Fixed 5-shot ICL on *both* accuracy (`+5.38` vs `+4.61 pp`) and serving latency (`11.63` vs `38.15 ms/q`, `3.28×` faster), amortizing the `99.84s` donor acquisition cost after **`Q* = 3,765` queries**. However, Similarity-Retrieved 5-shot ICL beats it on accuracy (`+6.14 pp`) at `3.79×` higher latency (`44.11 ms/q`).
- **Closed-Form Linear Ridge Parity:** Zero-SGD closed-form Ridge matches the 192.22 MiB Sparse TopK student on ARC (`+5.20` vs `+5.38 pp`) and edges it out on OBQA (`+5.20` vs `+4.80 pp`).

### 5B. Real-7B Centered Finite-Difference Reachable-Subspace Probe (`16` PCA dirs, $\eta = 0.35$, `24` ARC probes — see caveat below!)

| Host & Site | Frobenius $\|J_u\|_F$ | Effective Rank | Top-1 Energy | Unnormalized Reg. Loss $\lambda_i(d_{\text{all}+})$ | Observed Frozen ARC Transfer |
|---|---:|---:|---:|---:|---:|
| **Mistral-7B-v0.3 (L24)** | `5.147` | `11.65` | `25.2%` | **`0.1836`** (more reachable) | **`+5.38 pp`** |
| **Falcon-Mamba-7B (M50)** | `16.280` (`3.16×` gain) | `11.29` | `27.6%` | **`0.2778`** (`+51%` higher loss) | **`+0.60 pp`** |

*Methodological audit note (Phase 5B):* The initial run above probed `arc_test[:24]` with unnormalized `eta=0.35` across hosts with differing residual RMS (violating strict disjoint-probe and basis-invariant action-metric requirements). See **Section 6B** below for the completed strictly disjoint (`sci_dev`), RMS-normalized 4-site remediation probe, which overturns the unnormalized comparison above.

### 5C. Open-Ended Generative GSM8K (`n = 80` Held-Out Problems, `Mistral-7B-v0.3`)

- **Zero-Shot:** `12.50%` exact match (`loop_rate = 5.0%`, `26.05s`)
- **4-Shot ICL:** **`31.25%`** exact match (`+18.75 pp` `[+7.50, +30.00]`, $p = 0.0026$, `loop_rate = 7.5%`)
- **4-Shot ICL + Frozen Science Plasmid (Collateral Check):** `28.75%` (`−2.50 pp` `[−10.00, +3.75]`, $p = 0.727$, non-significant collateral shift, `loop_rate = 7.5%`).

### 6. Four-Initialization Adaptation Curves (`{0, 1, 5, 10, 50, 300}` Steps, Shared `lr = 2e-4`, Identical Batch Order & Residual Parameterization)

| Host & Initialization | Step 0 ARC (PPL) | Step 1 ARC (PPL) | Step 5 ARC (PPL) | Step 10 ARC (PPL) | Step 50 ARC (PPL) | Step 300 ARC (PPL) |
|---|---:|---:|---:|---:|---:|---:|
| **Mistral: Scratch (Fresh Residual)** | `+0.00` (`+0.0%`) | `+1.62` (`+0.4%`) | **`+2.90`** (`+7.7%`) | **`+7.00`** (`+14.6%`) | **`+8.96`** (`+26.3%`) | **`+11.60`** (`+68.8%`) |
| Mistral: Correct Capability Init | **`+5.20`** (`+0.1%`) | `+0.77` (`+71.1%`) | `−2.90` (`+1463%`) | `+0.09` (`+844%`) | `+5.20` (`+2843%`) | `+0.94` (`+245501%`) |
| Mistral: Wrong-Task Init | `+0.09` (`+0.3%`) | `−4.27` (`+37.8%`) | `−6.57` (`+186%`) | `−9.04` (`+288%`) | `−7.34` (`+832%`) | `−1.11` (`+12402%`) |
| Mistral: Norm-Matched Random Init | `−1.28` (`+1.7%`) | `−10.67` (`+64.2%`) | `−13.65` (`+570%`) | `−19.28` (`+1131%`) | `−18.43` (`+9959%`) | `−6.31` (`+57332%`) |
| **Mamba: Scratch (Fresh Residual)** | `+0.34` (`−0.2%`) | `+0.09` (`+0.1%`) | **`+4.01`** (`+2.7%`) | **`+6.31`** (`+7.5%`) | **`+9.13`** (`+12.6%`) | **`+13.23`** (`+59.0%`) |
| Mamba: Correct Capability Init | `+0.60` (`+0.7%`) | `+1.62` (`+3.8%`) | `+5.46` (`+95.6%`) | `+5.63` (`+179%`) | `+7.76` (`+180%`) | `+11.86` (`+543%`) |
| Mamba: Wrong-Task Init | `+0.09` (`+1.1%`) | `+0.60` (`+3.3%`) | `+5.29` (`+59.8%`) | `+5.38` (`+69.9%`) | `+6.06` (`+97.9%`) | `+10.67` (`+332%`) |
| Mamba: Norm-Matched Random Init | `−0.51` (`+7.7%`) | `+0.94` (`+9.3%`) | **`+6.74`** (`+60.3%`) | `+4.61` (`+86.5%`) | `+5.29` (`+136%`) | `+7.59` (`+654%`) |

- **Preregistered Noninferiority Verdict (`correct_step5` vs `scratch_step50`):**
  - **Mistral-7B-v0.3:** **`−11.86 pp`** `[−14.85, −8.96]`, McNemar $p = 6.11 \times 10^{-15}$ — **FALSIFIED**.
  - **Falcon-Mamba-7B:** **`−3.67 pp`** `[−5.63, −1.71]`, McNemar $p = 3.33 \times 10^{-4}$ — **FALSIFIED**.
- **Conditioning-Artifact Proof on Falcon-Mamba:** At step 5, `correct_capability_init` (`+5.46 pp`) does **not** beat `wrong_task_init` (`+5.29 pp`, `diff = +0.17 pp`, $p = 0.902$) and loses to `norm_matched_random_init` (`+6.74 pp`, `diff = −1.28 pp`, $p = 0.151$), while `scratch` (`W_dec = 0`) reproduces and exceeds the historical 5-step Mamba baseline (`+4.01 pp` in `14.65s` at only `+2.70%` PPL) and dominates every warm-start at 10, 50, and 300 steps with 5×–400× less WikiText-2 PPL damage!
- **Methodological Caveat (Resolved in Section 6B below):** All four initializations above used a single shared `lr = 2e-4` (the scratch LR) without independent per-init LR selection or null-anchor preservation, causing immediate step-1 AdamW divergence (`+71% → +1,463% → +245,501%` PPL) on non-zero warm-start weights. Thus the table above falsifies *naive shared-LR direct fine-tuning* rather than all warm-start regimes.

---

## Phase 6B — Completed 7B/8B Remediation Stress-Test (RTX PRO 6000)

Implemented in [`scripts/run_phase6_remediation_7b.py`](../../scripts/run_phase6_remediation_7b.py). Executed strictly offline on **NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)** (`wall_time = 7,379.8s`, peak VRAM `46.04 GB`, seed `42`, `66/66` in-kernel unit tests passing).
Report: [`results/kaggle/platonic-crispr-phase-6-remediation-7b/phase6_remediation_7b_20261215T032246Z.json`](../../results/kaggle/platonic-crispr-phase-6-remediation-7b/phase6_remediation_7b_20261215T032246Z.json) • Log: [`run_output.log`](../../results/kaggle/platonic-crispr-phase-6-remediation-7b/run_output.log).

![Phase 6 Remediation 7B](../../results/figures/fig6_phase6_remediation_7b.png)

### 6B.1 Fair Per-Init Dev-LR Warm-Start Adaptation (`sci_dev` LR grid `{1e-5, 5e-5, 2e-4}`, `<= +15%` dev PPL guardrail, Null-Anchor L2 Preservation)

| Host & Parameterization (Dev-Selected LR) | Step 0 ARC (PPL) | Step 1 ARC (PPL) | Step 5 ARC (PPL) | Step 10 ARC (PPL) | Step 50 ARC (PPL) | Step 5 vs `scratch@5` | Step 5 vs `scratch@50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mistral: Scratch** (`lr=5e-5`) | `+0.00` (`+0.00%`) | `+0.94` (`−0.01%`) | `+3.67` (`+0.39%`) | `+7.68` (`+1.13%`) | **`+13.31`** (`+5.05%`) | ref | ref |
| **Mistral: Correct Direct** (`lr=1e-5`) | `+5.38` (`+0.06%`) | `+5.72` (`+0.01%`) | **`+6.40`** (`+0.46%`) | `+7.85` (`+1.57%`) | `+12.71` (`+11.90%`) | **`+2.73 pp`** ($p=1.31\times10^{-4}$) | `−6.91 pp` ($p=4.69\times10^{-11}$) |
| **Mistral: Frozen Prior + Zero Resid** (`lr=1e-5`) | `+5.38` (`+0.06%`) | `+5.72` (`+0.06%`) | **`+6.14`** (**`+0.03%`**) | `+7.17` (**`+0.04%`**) | `+12.12` (**`+0.62%`**) | **`+2.47 pp`** ($p=7.67\times10^{-4}$) | `−7.17 pp` ($p=6.59\times10^{-12}$) |
| Mistral: Wrong-Task Direct (`lr=1e-5`) | `+0.68` (`+0.55%`) | `+1.88` (`+0.56%`) | `+2.99` (`+0.88%`) | `+5.80` (`+1.66%`) | `+11.69` (`+6.23%`) | `−0.68 pp` | — |
| Mistral: Norm-Matched Random Direct (`lr=1e-5`) | `−1.02` (`+2.08%`) | `−0.34` (`+2.03%`) | `+2.13` (`+2.33%`) | `+5.29` (`+3.09%`) | `+12.63` (`+7.93%`) | `−1.54 pp` | — |
| **Mamba: Scratch** (`lr=2e-4`) | `+0.34` (`−0.09%`) | `+0.09` (`+0.04%`) | `+4.01` (`+2.36%`) | `+6.31` (`+6.37%`) | **`+9.13`** (`+10.20%`) | ref | ref |
| Mamba: Correct Direct (`lr=1e-5`) | `+1.28` (`+0.42%`) | `+1.37` (`+0.34%`) | `+1.88` (`+0.40%`) | `+1.88` (`+0.92%`) | `+5.89` (`+10.14%`) | `−2.13 pp` ($p=0.0165$) | `−7.25 pp` ($p=5.30\times10^{-11}$) |
| **Mamba: Frozen Prior + Zero Resid** (`lr=2e-4`) | `+1.28` (`+0.42%`) | `+2.22` (`+0.34%`) | **`+5.38`** (`+2.76%`) | `+5.97` (`+7.31%`) | `+8.45` (`+10.54%`) | **`+1.37 pp`** ($p=0.0365$) | `−3.75 pp` ($p=2.51\times10^{-4}$) |
| Mamba: Wrong-Task Direct (`lr=1e-5`) | `−0.26` (`+0.84%`) | `+0.00` (`+0.73%`) | `+0.60` (`+1.00%`) | `+2.99` (`+1.40%`) | `+4.69` (`+9.31%`) | `−3.41 pp` | — |
| Mamba: Norm-Matched Random Direct (`lr=1e-5`) | `−0.85` (`+5.79%`) | `−0.85` (`+5.91%`) | `+0.51` (`+6.01%`) | `+2.90` (`+5.97%`) | `+5.46` (`+14.04%`) | `−3.50 pp` | — |

- **Scientific Resolution of Phase 6:**
  1. **Step-0 head start + drift control, not a warm-start rescue:** With per-arm dev LR selection, the earlier step-1 PPL blowup disappears. Against `correct_direct` (`lr=1e-5`, `null_reg_weight=0.25` — the only clean apples-to-apples drift comparison), `correct_frozen_prior_plus_zero_resid` keeps step-50 PPL at `+0.62%` vs. `+11.90%` at comparable accuracy (`+12.12` vs. `+12.71 pp`). However, at step 5 on Mistral (`+6.14 pp` vs. `+3.67 pp` scratch), `+5.38 pp` comes from the step-0 transferred prior itself (training adds `+0.76 pp`), scratch overtakes by step 10 (`+7.68` vs. `+7.17 pp` Mistral; `+6.31` vs. `+5.97 pp` Mamba), and saving ~7–8 steps equals only **~2 seconds** on Mistral (`1.38s` at step 5, `2.79s` at step 10) and **~20–34 seconds** on Mamba (`14.61s` at step 5, `33.95s` at step 10) against **~100s** of task-specific package acquisition. By step 50 on Mistral, `correct` (`+12.71`), `wrong` (`+11.69`), and `random` (`+12.63 pp`) all converge.
  2. **The `5 initialized steps >= 50 scratch steps` hypothesis remains FALSIFIED on both hosts:** even with independent dev LR selection and frozen-prior + zero-init residuals, step 5 trails 50 scratch steps by `−7.17 pp` (Mistral) and `−3.75 pp` (Mamba).
  3. **Methodological Confounds & Few-Shot Gap Remaining in Phase 6B:** In `scripts/run_phase6_remediation_7b.py`, `scratch` trained with `use_null_reg=False` (and `lr=5e-5` on Mistral), so the `+0.62%` vs. `+5.05%` Mistral PPL difference against `scratch` partly reflects null-anchor regularization and LR rather than initialization alone. Furthermore, steps `{1, 5, 10, 50}` correspond to `{8, 40, 80, 400}` examples sampled from the **full** ARC+SciQ training split (~4,769 unique questions) — no Phase 6B curve tested a genuinely few-shot labeled dataset (`N in {8, 32, 128}`).

### 6B.2 Cached KV-Prefix 5-Shot ICL (`Mistral-7B-v0.3`), Non-Leaky RMS-Normalized 4-Site Reachability, and Multi-Token 2×2 Factorial

- **Cached KV-Prefix 5-Shot ICL (`146` prefix tokens, `0.0339s` prefill, `98.98%` shadow agreement with uncached):**
  - Uncached Fixed 5-Shot ICL: `58.96%` ARC @ `38.01 ms/q`.
  - **Cached KV-Prefix 5-Shot ICL:** `58.79%` ARC (`+4.44 pp` `[+2.39, +6.48]`, $p = 2.02 \times 10^{-5}$) @ **`10.93 ms/q`** (`3.48×` faster than uncached).
  - **Frozen Universal Package:** `59.39%` ARC (`+5.03 pp` `[+3.67, +6.48]`, $p = 3.85 \times 10^{-13}$) @ **`11.59 ms/q`** *(evaluated via clamped `ZeroShotPlasmidGraft` with `clamp_ratio=0.5`; the unclamped reparameterized step-0 prior in §6B.1 scores `59.73%` / `+5.38 pp`, a 4-item difference)*.
  - **Result:** `Q*_cached = None` — once KV-prefix caching is enabled, 5-shot ICL is slightly faster per query than the 6-layer TopK plasmid (`10.93` vs `11.59 ms/q`), erasing the pure-latency amortization claim against cached ICL. The `+0.60 pp` (~7 items out of 1,172) difference has heavily overlapping 95% CIs and is likely noise, leaving zero context/KV-cache overhead and prompt-free persistence as the practical differentiators.
- **Non-Leaky, Basis-Invariant (RMS-Normalized) 4-Site Real-7B Reachability (`sci_dev`, `2` disjoint 24-item sets, `rel_eta = 0.05`):**
  - **Mistral-7B-v0.3** (`L12/L20/L24/L28` median RMS `1.29 / 4.21 / 4.59 / 6.78`): site-mean unreachable loss = `0.318 / 0.262 / 0.238 / 0.136` (overall mean **`0.238`**, scale stability `0.474–0.873`, effective rank `9.1–11.9`).
  - **Falcon-Mamba-7B** (`M34/M46/M50/M52` median RMS `3.39 / 12.79 / 16.56 / 20.00`): site-mean unreachable loss = `0.166 / 0.191 / 0.189 / 0.141` (overall mean **`0.172`**, scale stability `0.722–0.891`, effective rank `10.2–12.1`).
  - *Self-correction & transparency note:* Normalizing by layer RMS (`M50` RMS is `3.6×` larger than `L24`) overturns the unnormalized Phase 5B comparison: Mamba is *more* locally reachable than Mistral (`0.172` vs `0.238`), showing empirically that local reachability alone does not predict cross-architecture transfer. By elimination, Mamba's weak zero-shot ARC transfer (`+0.60–1.28 pp`) is consistent with cross-architecture alignment error (`val_cos = 0.47`, which prior dose-response evidence suggests accounts for roughly 30–60% of the gap, not necessarily all of it). Because RMS-scaled `||J||_F ~ 861–2,199` (`sv^2 >> 0.05`), `reg_loss_frac` equaled `unreg_loss_frac` to 4 decimals.
- **Non-Degenerate Multi-Token 2×2 Donor × Harvest Factorial (`" Alpha Code"` etc., 11 bytes, 2 tokens, Off-Policy Closed-Form Ridge on `Llama-3.1-8B` $\to$ `Mistral-7B-v0.3`):**
  - Harvest token counts genuinely differ across cells (`blind = 2,880`, `A = 1,440`, `B = 1,440`); donors achieve `100.0%` Rule A (`+34.78` nats) and `100.0%` Rule B (`−37.62` nats).
  - Cell margins: `d=A,h=A: +0.1634`, `d=A,h=B: +0.1628`, `d=B,h=A: −0.2299`, `d=B,h=B: −0.2331`.
  - **Donor main effect:** **`+0.3946` nats** `[+0.2680, +0.5196]` ($p = 9.999 \times 10^{-5}$; blind contrast `+0.3949`, 300-cluster CI `[+0.2746, +0.5643]`).
  - **Harvest main effect:** **`+0.0019` nats** `[−0.0025, +0.0062]` ($p = 0.3936$, null, **208× smaller**); **Interaction:** `−0.0026` ($p = 0.5410$).
  - **Verdict:** `DONOR_CHANNEL_DOMINATES` (with fine-grained bidirectional conflict switching remaining `3.65%`, agreement `49.22%`).

---

## Prioritized Recommendation for the Next Research Cycle

### Stage A — Confound-Free 3-Seed 7B/8B Benchmark (Existing Hosts: `Mistral-7B-v0.3`, `Falcon-Mamba-7B`)
1. **Promote closed-form Ridge to the primary method and demote the 50M-parameter Sparse TopK plasmid to an ablation:** Closed-form Ridge matched Sparse TopK on both Experiment 1B (`+0.1683` vs `+0.1647` nats) and Phase 5 Mistral QA (`+5.20 / +5.20 pp` vs `+5.38 / +4.80 pp`), while off-policy base-state harvesting doubled cross-model conflict contrast (`+0.3428` / `+0.3949` nats). Test full-rank and SVD low-rank Ridge (`r in {16, 64, 256, full}`) as the primary representation.
2. **Test plasmid/Ridge-initialized LoRA vs. LoRA-from-scratch across genuine few-shot data sizes (`N in {8, 32, 128, full}`) and 3 seeds (`42, 123, 777`):** Enforce **identical optimizer (`AdamW`) and identical sublayer null-anchor regularization (`null_reg_weight = 0.25`) across every arm**, removing Phase 6B's `use_null_reg=False` scratch confound and directly testing whether transferred priors help when labeled recipient examples are scarce.
3. **Re-measure latency under optimized kernels on both hosts:** Compare zero-shot base, uncached 5-shot ICL, cached KV-prefix (Mistral) / cached recurrent-state (Falcon-Mamba) 5-shot ICL, Ridge (`full` and `r=64`), TopK plasmid ablation, and merged native LoRA (`0 ms/q` inference overhead).

### Stage B — Third Host Family of Unseen Width (`Qwen2.5-7B`, `d = 3584 != 4096`)
4. **Extend to `Qwen2.5-7B` after Stage A 3-seed replication:** Because `Llama-3.1-8B`, `Mistral-7B-v0.3`, and `Falcon-Mamba-7B` all share width `d = 4096`, `Qwen2.5-7B` (`d = 3584`, whose attention biases are already covered by our canonicalization unit tests) forces a non-square **semi-orthogonal** Procrustes map where exact fold-invariance no longer holds unchanged — testing a genuine cross-width mechanism extension rather than just another `4096`-dim checkpoint.
5. **Use Typed Symbolic/Programmatic Memory (Phases 2 & 4) for algorithmic, non-commuting, and high-precision capabilities:** Neural residual perturbations do not reliably transport novel discrete conflict rules across tokenizers (`3.9%` MCQ / `0%` free-gen) or compose non-commuting read-after-write chains (`21.5%`).

---

## Exact Reproduction Commands

```bash
# Phase 0 Audit
python -m scripts.run_phase0_audit

# Phase 1 Local (3 seeds) & 7B/8B RTX PRO 6000
python -m scripts.run_phase1_channel_attribution_local --seeds 42 123 777
python -m scripts.push_gga_experiment push --slug platonic-crispr-exp1-channel-7b --title "Platonic CRISPR Exp1 Channel 7B" --module scripts.run_phase1_channel_attribution_7b

# Phase 2, Phase 3, Phase 4 (3 seeds each)
python -m scripts.run_phase2_acquisition --seeds 42 123 777
python -m scripts.run_phase3_causal_interface --seeds 42 123 777
python -m scripts.run_phase4_composition --seeds 42 123 777

# Phase 5 & Phase 6 + Remediation (Mistral-7B-v0.3 + Falcon-Mamba-7B + GSM8K on RTX PRO 6000)
python -m scripts.push_gga_experiment push --slug platonic-crispr-phase-5-6-adapt-7b --title "Platonic CRISPR Phase 5 6 Adapt 7B" --module scripts.run_phase5_6_transfer_adaptation_7b --include_mamba --include_gsm8k
python -m scripts.push_gga_experiment push --slug platonic-crispr-phase-6-remediation-7b --title "Platonic CRISPR Phase 6 Remediation 7B" --module scripts.run_phase6_remediation_7b --include_mamba

# Poll & pull completed Kaggle GPU outputs
python -m scripts.push_gga_experiment status --slug platonic-crispr-phase-6-remediation-7b
python -m scripts.push_gga_experiment pull --slug platonic-crispr-phase-6-remediation-7b

# Figures & Unit Tests
python -m scripts.generate_research_figures
python -m unittest discover -s tests -v
```
