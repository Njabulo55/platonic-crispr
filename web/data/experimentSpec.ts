export interface ModelTierRow {
  tier: string;
  donor: string;
  host: string;
  architecture: string;
  passRequirement: string;
  configFile: string;
}

export const MODEL_MATRIX: ModelTierRow[] = [
  {
    tier: 'Tier 0 (Control)',
    donor: 'HuggingFaceTB/SmolLM2-1.7B',
    host: 'Copy rotated by random R in O(2048)',
    architecture: 'LlamaForCausalLM (d=2048, L=24, pre-RMSNorm)',
    passRequirement: 'Max logit diff < 1e-4 (FP32); Gate 3 recovers R to machine precision; Gate 4 hits 98%–100% parity.',
    configFile: 'configs/tier0_twin.yaml',
  },
  {
    tier: 'Tier 1 (Same-Arch)',
    donor: 'allenai/DataDecide-dclm-baseline-1B',
    host: 'allenai/DataDecide-c4-1B (independent init)',
    architecture: 'Identical d, L & tokenizer (LayerNorm mean-centering)',
    passRequirement: 'Measures Linear Mode Connectivity barrier drop and Theta Section 2.2 latent distance collapse.',
    configFile: 'configs/tier1_cleanroom.yaml',
  },
  {
    tier: 'Tier 2 (Cross-Model)',
    donor: 'HuggingFaceTB/SmolLM2-1.7B',
    host: 'TinyLlama/TinyLlama_v1.1 (d=2048, L=22)',
    architecture: 'Ungated pre-RMSNorm LlamaForCausalLM, different tokenizers & depth',
    passRequirement: 'Primary Gate 3 & Gate 4 falsification: >40% zero-shot recovery on unseen test nouns with delta PPL < 10%.',
    configFile: 'configs/tier2_cross_model.yaml',
  },
];

export interface PipelineStage {
  index: string;
  title: string;
  runtime: string;
  script: string;
  summary: string;
  command: string;
}

export const PIPELINE_STAGES: PipelineStage[] = [
  {
    index: '00',
    title: 'Tier 0 Rotated-Twin Control',
    runtime: '< 2 min (invariance)',
    script: 'scripts/run_tier0_control.py',
    summary: 'Unties lm_head, absorbs RMSNorm gains in FP64, applies random O(d) rotation, and proves zero-bug invariance.',
    command: `python3 -m scripts.run_tier0_control \\\n  --model HuggingFaceTB/SmolLM2-1.7B \\\n  --seed 42 \\\n  --dtype float32 \\\n  --full_gate4`,
  },
  {
    index: '01',
    title: 'Gate 3 Alignment & Rotational Depth Drift',
    runtime: '~5 min',
    script: 'scripts/run_gate3.py',
    summary: 'Harvests 600 train / 200 val SQuAD last-token states, computes L_A x L_B Procrustes R^2, global R, piecewise blocks, and drift.',
    command: `python3 -m scripts.run_gate3 \\\n  --model_a HuggingFaceTB/SmolLM2-1.7B \\\n  --model_b TinyLlama/TinyLlama_v1.1 \\\n  --n_train_anchors 600 \\\n  --n_val_anchors 200 \\\n  --out_dir artifacts/gate3_smol_tiny`,
  },
  {
    index: '02',
    title: 'MLP-Only Donor LoRA Fine-Tuning',
    runtime: '~6 min',
    script: 'scripts/run_donor_lora.py',
    summary: 'Trains a rank-16 MLP-only LoRA (gate/up/down) on middle 50% layers (L6–L18) over the contamination-free [ZORVIX] split.',
    command: `python3 -m scripts.run_donor_lora \\\n  --model_a HuggingFaceTB/SmolLM2-1.7B \\\n  --target_layers 6-18 \\\n  --rank 16 \\\n  --epochs 6 \\\n  --out_dir artifacts/donor_lora_smol`,
  },
  {
    index: '03',
    title: 'Delta Harvesting & TopK Residual Plasmids',
    runtime: '~8 min',
    script: 'scripts/run_train_plasmids.py',
    summary: 'Captures exact MLP deltas on task prompts plus zero-target neutral anchors to prevent WikiText-2 perplexity collapse.',
    command: `python3 -m scripts.run_train_plasmids \\\n  --model_a HuggingFaceTB/SmolLM2-1.7B \\\n  --lora_dir artifacts/donor_lora_smol \\\n  --d_latent 1024 \\\n  --topk 32 \\\n  --steps 1200 \\\n  --out_dir artifacts/plasmids_smol`,
  },
  {
    index: '04',
    title: 'Zero-Shot Graft, Alpha Sweep & Fallback Check',
    runtime: '~5 min',
    script: 'scripts/run_gate4_eval.py',
    summary: 'A/B tests global vs local_affine Procrustes grafts across alpha in [0.0..1.5], WikiText-2 PPL, layer ablation, and 50-step fallback.',
    command: `python3 -m scripts.run_gate4_eval \\\n  --model_b TinyLlama/TinyLlama_v1.1 \\\n  --gate3_dir artifacts/gate3_smol_tiny \\\n  --plasmid_dir artifacts/plasmids_smol \\\n  --map_mode both \\\n  --alphas 0.0 0.25 0.5 0.75 1.0 1.25 1.5 \\\n  --layer_ablation`,
  },
];
