# platonic-crispr: Gate 3 & Gate 4 — Platonic Gauge Canonicalization & Skill Plasmid Transfer

Falsification research codebase testing whether activation-space Orthogonal Procrustes alignment (**Plato's Key**) induces a universal residual-stream coordinate system for weight-space operations (**Weight Space Labs Theta / AI CRISPR**).

## Research Experiments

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
├── configs/
│   ├── tier0_twin.yaml                # Mandatory synthetic rotated-twin control
│   ├── tier1_cleanroom.yaml           # Same-arch, same-tokenizer, 2-seed pair (LMC + Theta 2.2)
│   └── tier2_cross_model.yaml         # Cross-family RMSNorm pair (SmolLM2-1.7B -> TinyLlama-1.1B)
├── src/
│   ├── __init__.py
│   ├── config.py                      # Config loader, layer parser, seeding, JSON reporting
│   ├── canonicalize.py                # Exact RMSNorm folding, untie lm_head, global O(d) rotation, LayerNorm helper
│   ├── anchors.py                     # 600-prompt neutral SQuAD anchor loader & last-token harvester
│   ├── gate3_procrustes.py            # Origin-fixed/affine/centered Procrustes, R^2 layer matching, drift, piecewise blocks, LMC
│   ├── synthetic_skill.py             # Contamination-free Tasks 4.1 ([ZORVIX]), 4.1b ([KALDOR]), 4.2 (KEX-01..128)
│   ├── train_donor_lora.py            # MLP-only LoRA fine-tuning on Model A
│   ├── gate4_plasmid.py               # Delta harvesting, TopK Transcoder, zero-shot graft, fast-absorption fallback
│   ├── eval_harness.py                # Deterministic routing eval, alpha-sweep, WikiText-2 PPL, kill-gate verdicts
│   └── theta_bridge.py                # Weight Space Labs Theta (wsl-theta) Section 2.2 & Plasmid roundtrip/AdaLN tests
├── scripts/
│   ├── __init__.py
│   ├── run_tier0_control.py           # Stage 0: FP32 invariance + rotated-twin Gate 3 & Gate 4 sanity check
│   ├── run_gate3.py                   # Stage 1: Gate 3 alignment, R^2 matrix, depth drift, piecewise blocks
│   ├── run_donor_lora.py              # Stage 2: MLP-only Donor LoRA training on Model A
│   ├── run_train_plasmids.py          # Stage 3: Delta harvesting + TopK Plasmid training
│   ├── run_gate4_eval.py              # Stage 4: Zero-shot graft, alpha-sweep, WikiText-2 PPL, kill-gate report
│   ├── run_theta_gate3_symmetry.py    # Theta Section 2.2 symmetry falsification test
│   ├── run_theta_plasmid_roundtrip.py # Upgraded Gate 1: Theta-3B plasmid roundtrip & AdaLN interpolation
│   ├── run_pipeline.sh                # End-to-end reproducible runbook
│   └── submit_kaggle.py               # Kaggle GPU kernel packaging & submission CLI
├── notebooks/
│   └── kaggle_runner.ipynb            # Ready-to-run Kaggle GPU notebook
└── tests/
    ├── __init__.py
    └── test_pure_logic.py             # Unit tests (pure Python + conditional PyTorch suite)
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

### Individual Stages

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
