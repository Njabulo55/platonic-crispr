# platonic-crispr: Portable Skills Across Frozen Neural Networks (Gates 3–4 & Phases 0–6)

Falsification research codebase investigating whether computational capabilities can be inferred from minimal evidence, expressed independently of a particular neural implementation, and instantiated across independently trained frozen neural networks — combining activation-space Orthogonal Procrustes canonicalization (**Plato's Key / Gate 3**), **Platonic Skill Plasmids (Gate 4)**, and the full **Phases 0–6 Experimental Discovery Program** ([`docs/portable-skills/04-experimental-findings.md`](docs/portable-skills/04-experimental-findings.md)).

## Portable Skills Research Program (Phases 0–6)

See the thesis ([`docs/portable-skills/README.md`](docs/portable-skills/README.md), [`01-evidence.md`](docs/portable-skills/01-evidence.md), [`02-literature.md`](docs/portable-skills/02-literature.md), [`03-theory.md`](docs/portable-skills/03-theory.md)) and the completed experimental findings report ([`docs/portable-skills/04-experimental-findings.md`](docs/portable-skills/04-experimental-findings.md)):

- **Phase 0 (Trustworthy Infrastructure & Audit):** Reproducible SHA-256 experiment manifests, leakage audits, K-fold out-of-fold Procrustes residuals, exact paired McNemar/bootstrap/cluster-bootstrap statistics, and automated CLI + unit-test audit (`scripts/run_phase0_audit.py`).
- **Phase 1 (Experiment 1 — Channel Attribution):** 2×2+Blind Donor × Harvest factorial on both a 3-seed controlled neural pair (`scripts/run_phase1_channel_attribution_local.py`) and real 7B/8B cross-family models (`Meta-Llama-3.1-8B` → `Mistral-7B-v0.3`, `scripts/run_phase1_channel_attribution_7b.py`) testing donor vs. harvest-label channels, on-policy vs. off-policy harvesting, and 14 controls.
- **Phase 2 (Experiment 2 — Donor-Free Acquisition):** Controlled 3-seed comparison of Bayesian/MDL program inference, sufficient statistics, ridge/kernel regression, function/task vectors, hypernetworks, and persistent memory across GF(2) parity, modular arithmetic (2×2 inference vs. execution), algorithmic list transforms, nested records, Mealy FSTs, and fresh random tables (`scripts/run_phase2_acquisition.py`).
- **Phase 3 (Experiment 3 — Causal Interface & Reachable-Subspace Checks):** Model-specific observers, primitive action dictionaries, finite-difference Jacobians, PSR cross-host rank obstruction, synthetic algebraic checks of $\lambda_i(b)$ vs. Procrustes cosine/CKA, and rollout exposure-shift (`scripts/run_phase3_causal_interface.py`). Empirical tests of local reachability on real 7B models are in `scripts/run_phase6_remediation_7b.py`.
- **Phase 4 (Experiment 4 — Composition, Persistence & Reversibility):** Commuting vs. non-commuting read-after-write composition across 8 mechanisms, cross-width frozen package reuse ($d=32 \to d=48$), child-subprocess SHA-256 persistence, bit-exact rollback/reinstallation, static conflict refusal, and distractor isolation (`scripts/run_phase4_composition.py`).
- **Phases 5 & 6 (Experiment 5 — 7B/8B Frozen Reuse, ICL & Warm-Start Adaptation):** Offline RTX PRO 6000 evaluation of one identical frozen package across `Mistral-7B-v0.3` and `Falcon-Mamba-7B`, closed-form Ridge parity, open-ended GSM8K, fixed/retrieved/cached-KV 5-shot ICL Pareto crossovers, real-7B reachability probes, and multi-initialization adaptation curves (`scripts/run_phase5_6_transfer_adaptation_7b.py`, `scripts/run_phase6_remediation_7b.py`).

## Historical Gate 3 & Gate 4 Experiments

1. **Gate 3 (Global Residual Gauge Canonicalization):**
   Tests whether a single global orthogonal matrix $R \in O(d)$—solved via origin-fixed SVD on 600 unlabeled anchor prompts after exact pre-RMSNorm gain folding—aligns independently trained Transformers across all layers, or whether representations exhibit measurable **rotational depth drift** ($\|R_{l+1} R_l^\top - I\|_F / \sqrt{2d}$). Includes piecewise-constant block canonicalization ($R_{\text{early}}, R_{\text{mid}}, R_{\text{late}}$) and same-architecture Linear Mode Connectivity (LMC) barrier evaluation.
2. **Gate 3 × Theta Section 2.2 Symmetry Test:**
   Directly tests Weight Space Labs Theta's deliberate omission of symmetry equivariance (`wsl-theta`, `weightspacelabs/theta-3B`): encodes independently trained RMSNorm models $A$ and $B$ (with LAPE + text description) before and after rotating $B$ into $A$'s basis via Gate 3's global $R$, measuring latent-space distance, linear latent interpolation, and reconstruction MSE.
3. **Upgraded Gate 1 (Theta-3B Plasmid Roundtrip & AdaLN Conditioning):**
   Passes Gate 4 `TopKResidualPlasmid` modules (or MLP Donor LoRAs) directly through `WeightSpacePipeline.from_pretrained("weightspacelabs/theta-3B")` with LAPE + task description conditioning to measure encode–decode roundtrip fidelity and AdaLN text-steered interpolation between two distinct skill plasmids (`[ZORVIX]` and `[KALDOR]`).
4. **Gate 4 (Platonic Skill Plasmids):**
   Distills an MLP-only Donor LoRA on Model $A$ into a per-layer **Sparse TopK Residual Transcoder** $T_l$ with neutral null-preservation regularization, then **zero-shot grafts** $T_l$ into frozen Model $B$ across an $\alpha$-sweep with WikiText-2 perplexity monitoring, layer ablation, and an optional Fast-Absorption Distillation fallback.

## Repository Structure

```text
platonic-crispr/
├── README.md
├── requirements.txt
├── pyproject.toml
├── docs/
│   └── portable-skills/
│       ├── README.md                              # Research thesis overview
│       ├── 01-evidence.md                         # Historical evidence & methodological audit
│       ├── 02-literature.md                       # Competing mechanisms & literature review
│       ├── 03-theory.md                           # Causal computational interface & reachability theory
│       └── 04-experimental-findings.md            # Complete Phases 0–6 experimental findings report
├── configs/
│   ├── phase1_channel_attribution.yaml            # Phase 1 local + 7B/8B factorial config
│   ├── phase2_acquisition.yaml                    # Phase 2 donor-free acquisition config
│   ├── phase3_causal_interface.yaml               # Phase 3 reachable-subspace & PSR config
│   ├── phase4_composition.yaml                    # Phase 4 composition & persistence config
│   ├── phase5_6_transfer_adaptation.yaml          # Phase 5 & 6 7B/8B RTX PRO 6000 config
│   ├── phase6_remediation.yaml                    # Phase 6 fair LR, cached ICL, RMS probe & multi-token 2x2
│   ├── tier0_twin.yaml                            # Mandatory synthetic rotated-twin control
│   ├── tier1_cleanroom.yaml                       # Same-arch, same-tokenizer, 2-seed pair (LMC + Theta 2.2)
│   └── tier2_cross_model.yaml                     # Cross-family RMSNorm pair (SmolLM2-1.7B -> TinyLlama-1.1B)
├── src/
│   ├── __init__.py
│   ├── config.py                                  # Config loader, layer parser, seeding, JSON reporting
│   ├── canonicalize.py                            # Exact RMSNorm folding, untie lm_head, global/multi-zone O(d) rotation
│   ├── anchors.py                                 # Neutral SQuAD anchor loader & last-token harvester
│   ├── gate3_procrustes.py                        # Origin-fixed/affine/centered Procrustes, R^2 layer matching, drift, LMC
│   ├── synthetic_skill.py                         # Contamination-free Tasks 4.1 ([ZORVIX]), 4.1b ([KALDOR]), 4.2 (KEX-01..128)
│   ├── train_donor_lora.py                        # MLP-only LoRA fine-tuning on Model A
│   ├── gate4_plasmid.py                           # Delta harvesting, TopK Transcoder, Wiener filter, zero-shot graft
│   ├── eval_harness.py                            # Deterministic routing eval, alpha-sweep, WikiText-2 PPL, kill-gate verdicts
│   ├── real_benchmarks.py                         # Offline ARC-Challenge / OpenBookQA / SciQ MCQ + LoRA + plasmid harness
│   ├── gsm8k_utils.py                             # Offline GSM8K loader & exact numeric grading utilities
│   ├── research_manifest.py                       # Phase 0: manifests, leakage audits, OOF zone residuals, paired stats, registry
│   ├── phase1_channel_attribution.py              # Phase 1: symmetric two-rule benchmark, factorial attribution, Ridge/MLP/controls
│   ├── phase2_acquisition.py                      # Phase 2: GF(2), modular 2x2, lists, records, FSTs, hypernet, random tables
│   ├── phase3_causal_interface.py                 # Phase 3: observers, actuators, PSR rank test, locality-constrained reachability
│   ├── phase4_composition.py                      # Phase 4: typed contracts, 8 composition methods, rollback, subprocess persistence
│   └── theta_bridge.py                            # Weight Space Labs Theta (wsl-theta) Section 2.2 & Plasmid roundtrip/AdaLN tests
├── scripts/
│   ├── __init__.py
│   ├── run_phase0_audit.py                        # Phase 0: unit tests, CLI smoke checks, leakage & historical claim audit
│   ├── run_phase1_channel_attribution_local.py    # Phase 1A: 3-seed controlled neural-pair Experiment 1 (14 controls)
│   ├── run_phase1_channel_attribution_7b.py       # Phase 1B: 7B/8B RTX PRO 6000 Experiment 1 (two-rule + ecological Science QA)
│   ├── run_phase2_acquisition.py                  # Phase 2: 3-seed donor-free acquisition across 7 task families
│   ├── run_phase3_causal_interface.py             # Phase 3: 3-seed causal interface, reachability, crossover & rescues
│   ├── run_phase4_composition.py                  # Phase 4: 3-seed composition, depth extrapolation, rollback & persistence
│   ├── run_phase5_6_transfer_adaptation_7b.py     # Phases 5 & 6: 7B/8B frozen reuse, GSM8K, ICL & 4-init adaptation curves
│   ├── run_phase6_remediation_7b.py               # Phase 6 remediation: per-init dev LR, frozen prior + zero resid, cached ICL, RMS probe
│   ├── generate_research_figures.py               # Publication-quality PNG figure generator (results/figures/fig1..fig6)
│   ├── push_gga_experiment.py                     # Offline Kaggle RTX PRO 6000 launcher (`push` / `status` / `pull`)
│   ├── run_tier0_control.py                       # Stage 0: FP32 invariance + rotated-twin Gate 3 & Gate 4 sanity check
│   ├── run_gate3.py                               # Stage 1: Gate 3 alignment, R^2 matrix, depth drift, piecewise blocks
│   ├── run_donor_lora.py                          # Stage 2: MLP-only Donor LoRA training on Model A
│   ├── run_train_plasmids.py                      # Stage 3: Delta harvesting + TopK Plasmid training
│   ├── run_gate4_eval.py                          # Stage 4: Zero-shot graft, alpha-sweep, WikiText-2 PPL, kill-gate report
│   ├── run_theta_gate3_symmetry.py                # Theta Section 2.2 symmetry falsification test
│   ├── run_theta_plasmid_roundtrip.py             # Upgraded Gate 1: Theta-3B plasmid roundtrip & AdaLN interpolation
│   ├── run_pipeline.sh                            # End-to-end reproducible runbook
│   └── submit_kaggle.py                           # Kaggle GPU kernel packaging & submission CLI
├── results/
│   ├── experiment_registry.jsonl                  # Machine-readable registry of completed, failed & queued runs
│   └── figures/                                   # Publication-ready figures (fig1..fig6)
├── notebooks/
│   └── kaggle_runner.ipynb                        # Ready-to-run Kaggle GPU notebook
└── tests/
    ├── __init__.py
    ├── test_pure_logic.py                         # Gate 3/4 pure Python + PyTorch unit tests
    └── test_research_program.py                   # Phases 0–6 unit & integration tests
```

## Quickstart

### Local GPU (16–24 GB VRAM)

```bash
pip install -r requirements.txt
# Optional: Weight Space Labs Theta experiments
pip install wsl-theta

# Run unit tests
python3 -m unittest discover -s tests -v

# Execute end-to-end Tier 0 + Tier 2 pipeline
bash scripts/run_pipeline.sh
```

### Reproducing Phases 0–6 (Portable Skills Discovery Program)

```bash
# Phase 0: Full test suite, CLI smoke checks, dataset leakage & historical verification
python -m scripts.run_phase0_audit

# Phase 1A (3-seed local controlled pair) & Phase 1B (7B/8B RTX PRO 6000)
python -m scripts.run_phase1_channel_attribution_local --seeds 42 123 777
python -m scripts.push_gga_experiment push --slug platonic-crispr-exp1-channel-7b --title "Platonic CRISPR Exp1 Channel 7B" --module scripts.run_phase1_channel_attribution_7b

# Phases 2, 3, and 4 (3 seeds each, CPU-friendly)
python -m scripts.run_phase2_acquisition --seeds 42 123 777
python -m scripts.run_phase3_causal_interface --seeds 42 123 777
python -m scripts.run_phase4_composition --seeds 42 123 777

# Phases 5 & 6 + Remediation (Mistral-7B-v0.3 + Falcon-Mamba-7B + GSM8K on RTX PRO 6000)
python -m scripts.push_gga_experiment push --slug platonic-crispr-phase-5-6-adapt-7b --title "Platonic CRISPR Phase 5 6 Adapt 7B" --module scripts.run_phase5_6_transfer_adaptation_7b --include_mamba --include_gsm8k
python -m scripts.push_gga_experiment push --slug platonic-crispr-phase-6-remediation-7b --title "Platonic CRISPR Phase 6 Remediation 7B" --module scripts.run_phase6_remediation_7b --include_mamba

# Poll & pull completed Kaggle GPU artifacts
python -m scripts.push_gga_experiment status --slug platonic-crispr-phase-6-remediation-7b
python -m scripts.push_gga_experiment pull --slug platonic-crispr-phase-6-remediation-7b

# Regenerate publication figures & run full unit test suite (68/68)
python -m scripts.generate_research_figures
python -m unittest discover -s tests -v
```

### Individual Historical Gate 3 / Gate 4 Stages

```bash
# Stage 0: Verify folding & global rotation invariance (< 2 min)
python -m scripts.run_tier0_control \
  --model HuggingFaceTB/SmolLM2-1.7B \
  --seed 42 \
  --dtype float32

# Stage 1: Gate 3 Alignment & Rotational Depth Drift on Tier 2 pair
python -m scripts.run_gate3 \
  --model_a HuggingFaceTB/SmolLM2-1.7B \
  --model_b TinyLlama/TinyLlama_v1.1 \
  --n_train_anchors 600 \
  --n_val_anchors 200 \
  --out_dir artifacts/gate3_smol_tiny

# Stage 2: Train MLP-only Donor LoRA on Model A (middle 50% layers: L6..L18)
python -m scripts.run_donor_lora \
  --model_a HuggingFaceTB/SmolLM2-1.7B \
  --target_layers 6-18 \
  --rank 16 \
  --epochs 6 \
  --out_dir artifacts/donor_lora_smol

# Stage 3: Harvest deltas (with neutral null-preservation) & train TopK Plasmids
python -m scripts.run_train_plasmids \
  --model_a HuggingFaceTB/SmolLM2-1.7B \
  --lora_dir artifacts/donor_lora_smol \
  --d_latent 1024 \
  --topk 32 \
  --steps 1200 \
  --out_dir artifacts/plasmids_smol

# Stage 4: Zero-shot graft into frozen Model B + alpha sweep + WikiText-2 PPL
python -m scripts.run_gate4_eval \
  --model_b TinyLlama/TinyLlama_v1.1 \
  --gate3_dir artifacts/gate3_smol_tiny \
  --plasmid_dir artifacts/plasmids_smol \
  --map_mode both \
  --alphas 0.0 0.25 0.5 0.75 1.0 1.25 1.5

# Theta Section 2.2 Symmetry Test (requires `pip install wsl-theta`)
python -m scripts.run_theta_gate3_symmetry \
  --model_a HuggingFaceTB/SmolLM2-1.7B \
  --model_b TinyLlama/TinyLlama_v1.1 \
  --gate3_dir artifacts/gate3_smol_tiny \
  --theta_model weightspacelabs/theta-3B \
  --out_dir results/theta_gate3_symmetry

# Upgraded Gate 1: Theta-3B Plasmid Roundtrip & AdaLN Conditioning
python -m scripts.run_theta_plasmid_roundtrip \
  --plasmid_dir_a artifacts/plasmids_smol \
  --theta_model weightspacelabs/theta-3B \
  --out_dir results/theta_plasmid_roundtrip
```

### Running on Kaggle GPU

Configure `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME` + `KAGGLE_KEY` environment variables), then push the packaged experiment kernel directly:

```bash
pip install kaggle
python -m scripts.submit_kaggle \
  --username "$KAGGLE_USERNAME" \
  --slug platonic-crispr-gate3-gate4 \
  --tier tier2 \
  --push
```

Or upload `notebooks/kaggle_runner.ipynb` directly to Kaggle with GPU accelerator enabled (`T4 x2` or `P100`).
