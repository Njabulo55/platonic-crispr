#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducible runbook for Gate 3 & Gate 4:
# Platonic Gauge Canonicalization & Skill Plasmid Transfer (+ optional Weight Space Labs Theta stages)

MODEL_A="${MODEL_A:-HuggingFaceTB/SmolLM2-1.7B}"
MODEL_B="${MODEL_B:-TinyLlama/TinyLlama_v1.1}"
TARGET_LAYERS="${TARGET_LAYERS:-6-18}"
SEED="${SEED:-42}"
RUN_THETA="${RUN_THETA:-0}"
SKIP_TIER0="${SKIP_TIER0:-0}"
THETA_MODEL="${THETA_MODEL:-weightspacelabs/theta-3B}"

if [[ "${SKIP_TIER0}" != "1" ]]; then
  echo "============================================================"
  echo " Stage 0: Tier 0 Rotated-Twin Control (FP32 invariance)"
  echo "============================================================"
  python3 -m scripts.run_tier0_control \
    --model "${MODEL_A}" \
    --seed "${SEED}" \
    --dtype float32 \
    --full_gate4
fi

echo "============================================================"
echo " Stage 1: Gate 3 Alignment & Rotational Depth Drift (Tier 2)"
echo "============================================================"
python3 -m scripts.run_gate3 \
  --model_a "${MODEL_A}" \
  --model_b "${MODEL_B}" \
  --n_train_anchors 2500 \
  --n_val_anchors 300 \
  --batch_size 32 \
  --out_dir artifacts/gate3_smol_tiny

echo "============================================================"
echo " Stage 2: MLP-Only Donor LoRA on Model A (${TARGET_LAYERS})"
echo "============================================================"
python3 -m scripts.run_donor_lora \
  --model_a "${MODEL_A}" \
  --task procedural \
  --target_layers "${TARGET_LAYERS}" \
  --rank 16 \
  --epochs 6 \
  --out_dir artifacts/donor_lora_smol

echo "============================================================"
echo " Stage 3: Delta Harvesting & TopK Residual Plasmid Training"
echo "============================================================"
python3 -m scripts.run_train_plasmids \
  --model_a "${MODEL_A}" \
  --lora_dir artifacts/donor_lora_smol \
  --d_latent 1024 \
  --topk 32 \
  --steps 1200 \
  --out_dir artifacts/plasmids_smol

echo "============================================================"
echo " Stage 4: Zero-Shot Graft into Frozen Model B + Alpha Sweep"
echo "============================================================"
python3 -m scripts.run_gate4_eval \
  --model_b "${MODEL_B}" \
  --gate3_dir artifacts/gate3_smol_tiny \
  --plasmid_dir artifacts/plasmids_smol \
  --map_mode both \
  --alphas 0.0 0.25 0.5 0.75 1.0 1.25 1.5 \
  --layer_ablation

if [[ "${RUN_THETA}" == "1" ]]; then
  echo "============================================================"
  echo " Optional Theta Stage A: Gate 3 x Theta Sec 2.2 Symmetry"
  echo "============================================================"
  python3 -m scripts.run_theta_gate3_symmetry \
    --model_a "${MODEL_A}" \
    --model_b "${MODEL_B}" \
    --gate3_dir artifacts/gate3_smol_tiny \
    --theta_model "${THETA_MODEL}" \
    --out_dir results/theta_gate3_symmetry

  echo "============================================================"
  echo " Optional Theta Stage B: Secondary [KALDOR] Plasmid + Gate 1"
  echo "============================================================"
  python3 -m scripts.run_donor_lora \
    --model_a "${MODEL_A}" \
    --task procedural_alt \
    --target_layers "${TARGET_LAYERS}" \
    --rank 16 \
    --epochs 6 \
    --out_dir artifacts/donor_lora_smol_kaldor

  python3 -m scripts.run_train_plasmids \
    --model_a "${MODEL_A}" \
    --lora_dir artifacts/donor_lora_smol_kaldor \
    --d_latent 1024 \
    --topk 32 \
    --steps 1200 \
    --out_dir artifacts/plasmids_smol_kaldor

  python3 -m scripts.run_theta_plasmid_roundtrip \
    --plasmid_dir_a artifacts/plasmids_smol \
    --plasmid_dir_b artifacts/plasmids_smol_kaldor \
    --theta_model "${THETA_MODEL}" \
    --host_model "${MODEL_A}" \
    --out_dir results/theta_plasmid_roundtrip
fi

echo "Pipeline complete. Inspect results/ for JSON verdict artifacts."
