from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Dict, List


INCLUDE_PATHS = ["src", "scripts", "configs", "notebooks", "tests", "requirements.txt", "pyproject.toml", "README.md"]


def build_repo_bundle_b64(root: Path) -> str:
    """Packs the repository source into a compact base64-encoded tar.gz archive for Kaggle execution."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in INCLUDE_PATHS:
            full = root / rel
            if not full.exists():
                continue
            tar.add(
                full,
                arcname=rel,
                filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti,
            )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_kaggle_notebook(bundle_b64: str, tier: str = "tier2", run_theta: bool = False) -> Dict:
    """Builds a self-contained Kaggle GPU notebook that unpacks the repo and executes the pipeline."""
    env_run_theta = "1" if run_theta else "0"
    if tier == "tier0":
        cmd = "python3 -m scripts.run_tier0_control --model HuggingFaceTB/SmolLM2-1.7B --seed 42 --dtype float32 --full_gate4"
    elif tier == "tier1":
        cmd = (
            "python3 -m scripts.run_tier0_control "
            "--model allenai/DataDecide-dclm-baseline-1B --revision step69369-seed-default "
            "--norm_type auto --dtype float32 --n_train_anchors 200 --n_val_anchors 64 && "
            "python3 -m scripts.run_gate3 --tier tier1a_same_corpus_seeds --norm_type auto "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--run_lmc --out_dir artifacts/gate3_tier1a_seeds && "
            "python3 -m scripts.run_gate3 --tier tier1b_cross_corpus --norm_type auto "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-c4-1B --revision_b step69369-seed-default "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--run_lmc --out_dir artifacts/gate3_tier1b_cross_corpus"
        )
    elif tier == "tier1a_gate4":
        cmd = (
            "python3 -m scripts.run_gate3 --tier tier1a_same_corpus_seeds --norm_type auto "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--out_dir artifacts/gate3_tier1a_seeds && "
            "python3 -m scripts.run_donor_lora "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision step69369-seed-default "
            "--target_layers 6-13 --norm_type auto --epochs 6 --out_dir artifacts/donor_lora_t1a_l6_13 && "
            "python3 -m scripts.run_train_plasmids "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision step69369-seed-default "
            "--lora_dir artifacts/donor_lora_t1a_l6_13 --norm_type auto --steps 1200 "
            "--out_dir artifacts/plasmids_t1a_l6_13 && "
            "python3 -m scripts.run_gate4_eval --tier tier1a_l6_13 "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--gate3_dir artifacts/gate3_tier1a_seeds --plasmid_dir artifacts/plasmids_t1a_l6_13 "
            "--map_mode all --norm_type auto --layer_ablation --run_alphaedit "
            "--run_fallback_distillation --fallback_steps 50 && "
            "python3 -m scripts.run_donor_lora "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision step69369-seed-default "
            "--target_layers 10-13 --norm_type auto --epochs 6 --out_dir artifacts/donor_lora_t1a_l10_13 && "
            "python3 -m scripts.run_train_plasmids "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision step69369-seed-default "
            "--lora_dir artifacts/donor_lora_t1a_l10_13 --norm_type auto --steps 1200 "
            "--out_dir artifacts/plasmids_t1a_l10_13 && "
            "python3 -m scripts.run_gate4_eval --tier tier1a_l10_13 "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--gate3_dir artifacts/gate3_tier1a_seeds --plasmid_dir artifacts/plasmids_t1a_l10_13 "
            "--map_mode all --norm_type auto --layer_ablation --run_alphaedit "
            "--run_fallback_distillation --fallback_steps 50"
        )
    elif tier == "tier1a_direct_delta":
        cmd = (
            "python3 -m scripts.run_gate3 --tier tier1a_same_corpus_seeds --norm_type auto "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--out_dir artifacts/gate3_tier1a_seeds && "
            "python3 -m scripts.run_direct_delta_isolation --tier tier1a_direct_delta "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--gate3_dir artifacts/gate3_tier1a_seeds --windows 10-13 14-15 "
            "--alphas 0.5 1.0 1.5 --distill_steps 50 --norm_type auto"
        )
    elif tier == "tier1b_tier2_direct_delta":
        cmd = (
            "python3 -m scripts.run_gate3 --tier tier1b_cross_corpus --norm_type auto "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-c4-1B --revision_b step69369-seed-default "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--out_dir artifacts/gate3_tier1b_cross_corpus && "
            "python3 -m scripts.run_direct_delta_isolation --tier tier1b_direct_delta "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-c4-1B --revision_b step69369-seed-default "
            "--gate3_dir artifacts/gate3_tier1b_cross_corpus --windows 10-13 "
            "--alphas 0.5 1.0 1.5 --decision_token_only --skip_distillation "
            "--run_multiskill_composition --norm_type auto && "
            "python3 -m scripts.run_gate3 --tier tier2_cross_model --norm_type auto "
            "--model_a HuggingFaceTB/SmolLM2-1.7B --model_b TinyLlama/TinyLlama_v1.1 "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--out_dir artifacts/gate3_tier2_smol_tiny && "
            "python3 -m scripts.run_direct_delta_isolation --tier tier2_direct_delta "
            "--model_a HuggingFaceTB/SmolLM2-1.7B --model_b TinyLlama/TinyLlama_v1.1 "
            "--gate3_dir artifacts/gate3_tier2_smol_tiny --windows 15-18 20-23 "
            "--alphas 0.5 1.0 1.5 --decision_token_only --skip_distillation "
            "--run_multiskill_composition --norm_type auto"
        )
    elif tier == "tier2_refinement":
        cmd = (
            "python3 -m scripts.run_gate3 --tier tier2_refinement_gate3 --norm_type auto "
            "--model_a HuggingFaceTB/SmolLM2-1.7B --model_b TinyLlama/TinyLlama_v1.1 "
            "--anchor_style content_prefix --scale_mode median_rms --layer_map_mode proportional_1to1 "
            "--n_train_anchors 2500 --n_val_anchors 300 --batch_size 32 --pca_k 256 "
            "--out_dir artifacts/gate3_tier2_refined && "
            "python3 -m scripts.run_direct_delta_isolation --tier tier2_refinement_dd "
            "--model_a HuggingFaceTB/SmolLM2-1.7B --model_b TinyLlama/TinyLlama_v1.1 "
            "--gate3_dir artifacts/gate3_tier2_refined --windows 18-21 20-23 "
            "--alphas 0.5 1.0 1.5 2.0 2.5 --sup_steps 100 --sup_lr 5e-4 "
            "--anchor_style content_prefix --use_mlp_median_rms_scale "
            "--preserve_pca_delta_norm --decision_token_only --skip_distillation --norm_type auto"
        )
    elif tier == "theta_t1_t2":
        cmd = (
            "python3 -m scripts.run_theta_t1_t2 "
            "--theta_model weightspacelabs/theta-3B --theta_fallback weightspacelabs/theta-1B "
            "--theta_batch_size 2 --svd_rank 32 --target_rms 0.02 "
            "--t1_embed_rows 4096 --t1_lm_head_chunk_rows 4096 "
            "--n_train_anchors 2500 --n_val_anchors 300 --wikitext_chunks 16 --wikitext_seq_len 256"
        )
    elif tier == "gate35_gate45":
        cmd = (
            "python3 -m scripts.run_gate35_gate45 "
            "--tier tier1a_gate35_gate45 "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-dclm-baseline-1B --revision_b step69369-seed-large-aux-2 "
            "--windows 10-13 14-15 --split_layer 8 "
            "--n_train_anchors 2500 --n_val_anchors 300 --anchor_style content_prefix "
            "--batch_size 32 --donor_epochs 6 --plasmid_steps 1200 --wiener_k 512 "
            "--alphas 0.5 1.0 1.5 2.0 --wikitext_chunks 16 --wikitext_seq_len 256"
        )
    elif tier == "tier1b_cograft":
        cmd = (
            "python3 -m scripts.run_tier1b_cograft "
            "--tier tier1b_cograft "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-c4-1B --revision_b step69369-seed-default "
            "--split_layer 8 --n_train_anchors 2500 --n_val_anchors 300 "
            "--anchor_style content_prefix --batch_size 32 --donor_epochs 6 "
            "--plasmid_steps 1200 --wiener_k 512 --wikitext_chunks 16 --wikitext_seq_len 256"
        )
    elif tier == "tier2_gate35_gate45":
        cmd = (
            "python3 -m scripts.run_tier2_gate35_gate45 "
            "--tier tier2_gate35_gate45 "
            "--model_a HuggingFaceTB/SmolLM2-1.7B "
            "--model_b TinyLlama/TinyLlama_v1.1 "
            "--split_layer 12 --windows 18-21 21-23 "
            "--n_train_anchors 2500 --n_val_anchors 300 "
            "--anchor_style content_prefix --scale_mode median_rms "
            "--batch_size 32 --donor_epochs 6 --plasmid_steps 1200 --wiener_k 512 "
            "--alphas 0.75 1.0 1.25 1.5 2.0 --wikitext_chunks 16 --wikitext_seq_len 256"
        )
    elif tier == "option_a_cograft_rescue":
        cmd = (
            "python3 -m scripts.run_option_a_cograft_rescue "
            "--tier option_a_cograft_rescue "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-c4-1B --revision_b step69369-seed-default "
            "--split_layer 8 --n_train_anchors 2500 --n_val_anchors 300 "
            "--anchor_style content_prefix --batch_size 32 --donor_epochs 6 "
            "--plasmid_steps 1200 --wiener_k 512 "
            "--null_weight 1.0 --stripped_weight 0.75 --opposing_weight 0.50 "
            "--alphas 1.0 1.25 1.5 --wikitext_chunks 16 --wikitext_seq_len 256"
        )
    elif tier == "distinct_domain_cograft":
        cmd = (
            "python3 -m scripts.run_distinct_domain_cograft "
            "--tier distinct_domain_cograft "
            "--model_a allenai/DataDecide-dclm-baseline-1B --revision_a step69369-seed-default "
            "--model_b allenai/DataDecide-c4-1B --revision_b step69369-seed-default "
            "--split_layer 8 --n_train_anchors 2500 --n_val_anchors 300 "
            "--anchor_style content_prefix --batch_size 32 --donor_epochs 6 "
            "--plasmid_steps 1200 --wiener_k 512 "
            "--null_weight 1.0 --s1_stripped_weight 0.75 "
            "--alphas 1.0 1.25 1.5 --wikitext_chunks 16 --wikitext_seq_len 256 "
            "--artifacts_dir artifacts/distinct_domain_plasmids"
        )
    elif tier == "theta_push3":
        cmd = (
            "python3 -m scripts.run_theta_push3 "
            "--theta_models weightspacelabs/theta-200M weightspacelabs/theta-1B weightspacelabs/theta-3B "
            "--theta_batch_size 2 --target_rms 0.0 --refine_steps 10 --refine_step_size 0.75 "
            "--lm_head_rows 4096 --alphas 1.0 1.25 --interp_ts 0.0 0.25 0.5 0.75 1.0 "
            "--wikitext_chunks 16 --wikitext_seq_len 256"
        )
    elif tier == "offline_assets_prep":
        prep_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Offline Assets Prep (SQuAD Anchors + WikiText-2 + Public Benchmarks + Offline Wheels)\n",
                    "Produces offline JSON bundles for ARC-Challenge, SciQ, OpenBookQA, WinoGrande, PIQA, SQuAD anchors, WikiText-2, and wheels.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, tarfile, pathlib, sys\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-prep-assets",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import importlib, json, pathlib, subprocess, sys\n",
                    "sys.path.insert(0, '/kaggle/working/platonic-crispr')\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "wheels_dir = out_root / 'wheels'\n",
                    "bench_dir = out_root / 'benchmarks'\n",
                    "wheels_dir.mkdir(parents=True, exist_ok=True)\n",
                    "bench_dir.mkdir(parents=True, exist_ok=True)\n",
                    "\n",
                    "pkgs = ['torch', 'transformers', 'accelerate', 'peft', 'datasets', 'safetensors', 'scipy', 'numpy', 'huggingface_hub']\n",
                    "installed = {}\n",
                    "for p in pkgs:\n",
                    "    try:\n",
                    "        m = importlib.import_module(p)\n",
                    "        installed[p] = getattr(m, '__version__', 'installed')\n",
                    "    except Exception as e:\n",
                    "        installed[p] = f'MISSING ({type(e).__name__})'\n",
                    "print('Pre-installed packages:', json.dumps(installed, indent=2))\n",
                    "\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', 'peft', '-d', str(wheels_dir)], check=True)\n",
                    "\n",
                    "# 1. SQuAD 5,000 train / 500 val content_prefix anchors\n",
                    "from src.anchors import load_anchor_prompts\n",
                    "train_anchors, val_anchors = load_anchor_prompts(n_train=5000, n_val=500, seed=42, anchor_style='content_prefix')\n",
                    "anchors_path = out_root / 'anchors_5000_500_content_prefix.json'\n",
                    "anchors_path.write_text(json.dumps({'train_anchors': train_anchors, 'val_anchors': val_anchors, 'seed': 42, 'anchor_style': 'content_prefix'}), encoding='utf-8')\n",
                    "\n",
                    "# 2. WikiText-2 test split\n",
                    "from datasets import load_dataset\n",
                    "ds_wt = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')\n",
                    "wt_text = '\\n\\n'.join(x for x in ds_wt['text'] if len(x.strip()) > 0)\n",
                    "wt_path = out_root / 'wikitext2_test.txt'\n",
                    "wt_path.write_text(wt_text, encoding='utf-8')\n",
                    "\n",
                    "# 3. Public Real Benchmarks (ARC-Challenge, SciQ, OpenBookQA, WinoGrande, PIQA)\n",
                    "def _save_bench(name, rows):\n",
                    "    p = bench_dir / f'{name}.json'\n",
                    "    p.write_text(json.dumps(rows), encoding='utf-8')\n",
                    "    print(f'Saved {p.name}: {len(rows)} rows ({p.stat().st_size} bytes)')\n",
                    "    return len(rows)\n",
                    "\n",
                    "counts = {}\n",
                    "for sp_name, out_name in [('train', 'arc_challenge_train'), ('test', 'arc_challenge_test')]:\n",
                    "    ds = load_dataset('allenai/ai2_arc', 'ARC-Challenge', split=sp_name)\n",
                    "    rows = []\n",
                    "    for r in ds:\n",
                    "        labels = list(r['choices']['label'])\n",
                    "        texts = list(r['choices']['text'])\n",
                    "        if r['answerKey'] in labels:\n",
                    "            rows.append({'id': r['id'], 'question': r['question'], 'choices': texts, 'gold_idx': labels.index(r['answerKey'])})\n",
                    "    counts[out_name] = _save_bench(out_name, rows)\n",
                    "\n",
                    "ds_sciq = load_dataset('allenai/sciq', split='train')\n",
                    "sciq_rows = [\n",
                    "    {'question': r['question'], 'choices': [r['correct_answer'], r['distractor1'], r['distractor2'], r['distractor3']], 'gold_idx': 0}\n",
                    "    for r in ds_sciq\n",
                    "]\n",
                    "counts['sciq_train'] = _save_bench('sciq_train', sciq_rows)\n",
                    "\n",
                    "ds_obqa = load_dataset('allenai/openbookqa', 'main', split='test')\n",
                    "obqa_rows = []\n",
                    "for r in ds_obqa:\n",
                    "    labels = list(r['choices']['label'])\n",
                    "    texts = list(r['choices']['text'])\n",
                    "    if r['answerKey'] in labels:\n",
                    "        obqa_rows.append({'id': r['id'], 'question': r['question_stem'], 'choices': texts, 'gold_idx': labels.index(r['answerKey'])})\n",
                    "counts['openbookqa_test'] = _save_bench('openbookqa_test', obqa_rows)\n",
                    "\n",
                    "ds_wg = load_dataset('allenai/winogrande', 'winogrande_xl', split='validation')\n",
                    "wg_rows = [\n",
                    "    {'sentence': r['sentence'], 'option1': r['option1'], 'option2': r['option2'], 'gold_idx': int(r['answer']) - 1}\n",
                    "    for r in ds_wg if str(r['answer']) in ('1', '2') and '_' in r['sentence']\n",
                    "]\n",
                    "counts['winogrande_val'] = _save_bench('winogrande_val', wg_rows)\n",
                    "\n",
                    "ds_piqa = None\n",
                    "for piqa_repo in ['baber/piqa', 'lighteval/piqa', 'regisss/piqa', 'ybisk/piqa']:\n",
                    "    try:\n",
                    "        ds_piqa = load_dataset(piqa_repo, split='validation')\n",
                    "        print('Loaded PIQA from', piqa_repo)\n",
                    "        break\n",
                    "    except Exception as e:\n",
                    "        print(f'PIQA fallback skip {piqa_repo}: {e}')\n",
                    "assert ds_piqa is not None, 'Failed to load PIQA from all parquet mirrors!'\n",
                    "piqa_rows = [\n",
                    "    {'goal': r['goal'], 'choices': [r['sol1'], r['sol2']], 'gold_idx': int(r['label'])}\n",
                    "    for r in ds_piqa if int(r['label']) in (0, 1)\n",
                    "]\n",
                    "counts['piqa_val'] = _save_bench('piqa_val', piqa_rows)\n",
                    "\n",
                    "manifest = {\n",
                    "    'python_version': sys.version,\n",
                    "    'preinstalled': installed,\n",
                    "    'anchors_file': anchors_path.name,\n",
                    "    'n_train_anchors': len(train_anchors),\n",
                    "    'n_val_anchors': len(val_anchors),\n",
                    "    'wikitext_file': wt_path.name,\n",
                    "    'wikitext_bytes': wt_path.stat().st_size,\n",
                    "    'benchmarks': counts,\n",
                    "    'wheels': [p.name for p in sorted(wheels_dir.glob('*'))],\n",
                    "}\n",
                    "(out_root / 'offline_assets_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')\n",
                    "print('MANIFEST:', json.dumps(manifest, indent=2))\n",
                ],
            },
        ]
        return {
            "cells": prep_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "falcon_mamba_assets_prep":
        fm_prep_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Stage Pure Base `tiiuae/falcon-mamba-7b` Offline\n",
                    "Downloads BF16 safetensors + config + tokenizer cleanly under Kaggle's 20 GB `/kaggle/working` cap (keeping HF cache in `/tmp`).\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-stage-falcon-mamba",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, shutil, time\n",
                    "os.environ['HF_HOME'] = '/tmp/hf_cache'\n",
                    "os.environ['HF_HUB_CACHE'] = '/tmp/hf_cache/hub'\n",
                    "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'\n",
                    "from huggingface_hub import snapshot_download\n",
                    "\n",
                    "t0 = time.time()\n",
                    "out_dir = pathlib.Path('/kaggle/working/falcon-mamba-7b')\n",
                    "out_dir.mkdir(parents=True, exist_ok=True)\n",
                    "print('Downloading tiiuae/falcon-mamba-7b (safetensors + json + tokenizer) to', out_dir, flush=True)\n",
                    "snapshot_download(\n",
                    "    repo_id='tiiuae/falcon-mamba-7b',\n",
                    "    local_dir=str(out_dir),\n",
                    "    cache_dir='/tmp/hf_cache/hub',\n",
                    "    allow_patterns=['*.safetensors', '*.json', 'tokenizer*'],\n",
                    "    ignore_patterns=['*.bin', '*.pth', '*.msgpack', '*.h5', '*.ot', '*.onnx'],\n",
                    ")\n",
                    "# Clean any hidden HF metadata folder inside local_dir so only clean model files stay in /kaggle/working\n",
                    "hf_meta = out_dir / '.cache'\n",
                    "if hf_meta.exists():\n",
                    "    shutil.rmtree(hf_meta, ignore_errors=True)\n",
                    "\n",
                    "files = sorted(p for p in out_dir.rglob('*') if p.is_file())\n",
                    "total_bytes = sum(p.stat().st_size for p in files)\n",
                    "total_gb = total_bytes / (1024 ** 3)\n",
                    "cfg = json.loads((out_dir / 'config.json').read_text(encoding='utf-8'))\n",
                    "manifest = {\n",
                    "    'repo_id': 'tiiuae/falcon-mamba-7b',\n",
                    "    'local_dir': str(out_dir),\n",
                    "    'elapsed_sec': round(time.time() - t0, 2),\n",
                    "    'num_files': len(files),\n",
                    "    'total_bytes': total_bytes,\n",
                    "    'total_gb': round(total_gb, 3),\n",
                    "    'files': [{'name': p.name, 'gb': round(p.stat().st_size / (1024 ** 3), 4)} for p in files],\n",
                    "    'model_type': cfg.get('model_type'),\n",
                    "    'architectures': cfg.get('architectures'),\n",
                    "    'hidden_size': cfg.get('hidden_size'),\n",
                    "    'num_hidden_layers': cfg.get('num_hidden_layers'),\n",
                    "    'vocab_size': cfg.get('vocab_size'),\n",
                    "    'tie_word_embeddings': cfg.get('tie_word_embeddings'),\n",
                    "    'mixer_rms_eps': cfg.get('mixer_rms_eps'),\n",
                    "    'rms_norm_eps': cfg.get('rms_norm_eps'),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/falcon_mamba_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')\n",
                    "print('MANIFEST:', json.dumps(manifest, indent=2), flush=True)\n",
                    "assert any(p.suffix == '.safetensors' for p in files), 'No safetensors downloaded!'\n",
                    "assert total_gb < 19.0, f'Output exceeds safe Kaggle 20 GB limit: {total_gb:.2f} GB'\n",
                    "print(f'SUCCESS: staged tiiuae/falcon-mamba-7b in {total_gb:.2f} GB ({manifest[\"elapsed_sec\"]}s)', flush=True)\n",
                ],
            },
        ]
        return {
            "cells": fm_prep_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "kill_gate_7b_gga":
        kg_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Offline GGA RTX 6000 Pro — 15-Min Cross-Family 7B/8B Real-Benchmark Kill Gate\n",
                    "Donor A: `Meta-Llama-3.1-8B` (32L/4096d Tiktoken) -> Host B: `Mistral-7B-v0.3` (32L/4096d SentencePiece) | **Strict Offline (`enableInternet=false`)**\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt'\n",
                    "assert bench_hits, 'Missing offline benchmarks/arc_challenge_test.json'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'peft missing and no offline wheel found'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "print('Discovered HF model dirs:', [str(d) for d in cfg_dirs])\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    low = str(d).lower()\n",
                    "    if 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "    elif 'mistral' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Mistral-7B-v0.3 in {cfg_dirs}'\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_kill_gate_real_benchmarks',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_kill_gate_real_benchmarks failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    print(json.dumps(json.load(open(p)), indent=2)[:6000])\n",
                ],
            },
        ]
        return {
            "cells": kg_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "aligned_kill_gate_7b_gga":
        akg_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Offline GGA RTX 6000 Pro — Strict Dev/Test Aligned Baselines & L16-31 Kill Gate (Run A)\n",
                    "Donor A: `Meta-Llama-3.1-8B` $\\to$ Host B: `Mistral-7B-v0.3` | **Strict Offline Mode (`enableInternet=false`)**\n",
                    "Compares B1 (`R_late` TV), B2 (`R_late+P_l` Git Re-Basin TV), B3 (Uncompressed Donor-MLP Diff), B4 (Full `L0-31` & Matched Host-B LoRA), and Platonic CRISPR Plasmids with strict Dev-only selection & 10,000-resample paired bootstrap CIs.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json under /kaggle/input'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt under /kaggle/input'\n",
                    "assert bench_hits, 'Missing offline benchmarks/arc_challenge_test.json under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "print('Discovered HF model dirs:', [str(d) for d in cfg_dirs])\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    low = str(d).lower()\n",
                    "    if 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "    elif 'mistral' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Mistral-7B-v0.3 in {cfg_dirs}'\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_aligned_baselines_kill_gate',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--eval_batch_size', '64',\n",
                    "    '--seeds', '42',\n",
                    "    '--artifacts_dir', '/kaggle/working/real_skill_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_aligned_baselines_kill_gate failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    print(json.dumps(json.load(open(p))['aggregate_summary'], indent=2))\n",
                    "pts = sorted(glob.glob('/kaggle/working/real_skill_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} real-skill plasmid checkpoints to /kaggle/working/real_skill_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": akg_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "fulldepth_sparse_7b_gga":
        fds_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Offline GGA RTX 6000 Pro — Full-Depth L0-31 Atlas & Sparse / Two-Block Kill Gate\n",
                    "Donor A: `Meta-Llama-3.1-8B` $\\to$ Host B: `Mistral-7B-v0.3` | **Strict Offline Mode (`enableInternet=false`)**\n",
                    "Maps full `L0-31` (`32x32` CKA + diagonal/off-diagonal Procrustes) and tests concentrated 6-layer sparse full-depth grafting (`[6,12,18,24,29,31]`, `[12,16,20,24,28,31]`) vs Two-Block Canonicalized `R_mid + R_late` (`L16-31`) with zero test peeking & 10,000-resample paired bootstrap CIs.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json under /kaggle/input'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt under /kaggle/input'\n",
                    "assert bench_hits, 'Missing offline benchmarks/arc_challenge_test.json under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    low = str(d).lower()\n",
                    "    if 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "    elif 'mistral' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Mistral-7B-v0.3 in {cfg_dirs}'\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_fulldepth_sparse_kill_gate',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--eval_batch_size', '64',\n",
                    "    '--seed', '42',\n",
                    "    '--artifacts_dir', '/kaggle/working/fulldepth_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_fulldepth_sparse_kill_gate failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    print(json.dumps(json.load(open(p))['paired_bootstrap_arc_test'], indent=2)[:4000])\n",
                    "pts = sorted(glob.glob('/kaggle/working/fulldepth_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} full-depth plasmid checkpoints to /kaggle/working/fulldepth_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": fds_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "sparse6_3seed_7b_gga":
        s6_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Offline GGA RTX 6000 Pro — Lean 3-Seed Peak-Alpha & 3-Zone Pure-ID Case 1 Lock-In\n",
                    "Donor A: `Meta-Llama-3.1-8B` $\\to$ Host B: `Mistral-7B-v0.3` | **Strict Offline Mode (`enableInternet=false`)**\n",
                    "Locks in `sparse_6_midlate` (`[12, 16, 20, 24, 28, 31]`) across 3 seeds (`42, 123, 777`) and extended alphas (`0.75..2.00`), comparing apples-to-apples `Plasmid(diag)` vs `B3(diag)` and 3-Zone Canonicalized `CanonHostB_3Zone` (`L12-15 / L16-23 / L24-31`, Zero Runtime Rotation FLOPs).\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json under /kaggle/input'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt under /kaggle/input'\n",
                    "assert bench_hits, 'Missing offline benchmarks/arc_challenge_test.json under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    low = str(d).lower()\n",
                    "    if 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "    elif 'mistral' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Mistral-7B-v0.3 in {cfg_dirs}'\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_sparse6_3seed_lockin',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--eval_batch_size', '64',\n",
                    "    '--seeds', '42', '123', '777',\n",
                    "    '--alphas', '0.75', '1.00', '1.25', '1.50', '1.75', '2.00',\n",
                    "    '--artifacts_dir', '/kaggle/working/sparse6_3seed_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_sparse6_3seed_lockin failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    print(json.dumps(json.load(open(p))['aggregate_3seed_summary'], indent=2)[:4000])\n",
                    "pts = sorted(glob.glob('/kaggle/working/sparse6_3seed_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} 3-seed sparse6 plasmid checkpoints to /kaggle/working/sparse6_3seed_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": s6_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "mamba_cross_arch_7b_gga":
        mamba_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Option 1 Cross-Architecture Transformer -> Pure SSM Transplant\n",
                    "Donor A: `Meta-Llama-3.1-8B` (32L Transformer, `d=4096`) -> Host B: `tiiuae/falcon-mamba-7b` (64L Pure SSM, `d=4096`) | **Strict Offline (`enableInternet=false`)**\n",
                    "Runs 32x64 CKA+Procrustes Atlas, exact 3-Zone Pure-ID FalconMamba FP32 canonicalization, seed=42 `sparse_6_midlate` Plasmid vs B3 (`diag` & `3-Zone Pure-ID`), 5-shot ICL, and B4 SSM LoRA.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json under /kaggle/input'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt under /kaggle/input'\n",
                    "assert bench_hits, 'Missing offline benchmarks/arc_challenge_test.json under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "print('Discovered HF model dirs:', [str(d) for d in cfg_dirs])\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    try:\n",
                    "        cfg_d = json.loads((d / 'config.json').read_text(encoding='utf-8'))\n",
                    "    except Exception:\n",
                    "        cfg_d = {}\n",
                    "    mtype = str(cfg_d.get('model_type', '')).lower()\n",
                    "    low = str(d).lower()\n",
                    "    if mtype == 'falcon_mamba' or 'mamba' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "    elif mtype == 'llama' or 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Falcon-Mamba-7B in {cfg_dirs}'\n",
                    "import shutil, time\n",
                    "tmp_free_gb = shutil.disk_usage('/tmp').free / (1024 ** 3)\n",
                    "print(f'/tmp free space: {tmp_free_gb:.1f} GB', flush=True)\n",
                    "if tmp_free_gb >= 18.0 and model_b_dir.startswith('/kaggle/input/'):\n",
                    "    t_cp = time.time()\n",
                    "    local_b = pathlib.Path('/tmp/falcon-mamba-7b')\n",
                    "    if local_b.exists():\n",
                    "        shutil.rmtree(local_b)\n",
                    "    shutil.copytree(model_b_dir, local_b)\n",
                    "    print(f'Staged Falcon-Mamba-7B to local SSD {local_b} in {time.time() - t_cp:.1f}s', flush=True)\n",
                    "    model_b_dir = str(local_b)\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_mamba_cross_arch_7b',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--seed', '42',\n",
                    "    '--eval_batch_size', '64',\n",
                    "    '--wikitext_seq_len', '512',\n",
                    "    '--alphas', '0.75', '1.00', '1.25', '1.50', '1.75', '2.00',\n",
                    "    '--artifacts_dir', '/kaggle/working/mamba_cross_arch_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_mamba_cross_arch_7b failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    d = json.load(open(p))\n",
                    "    print(json.dumps(d.get('headline_summary', d), indent=2)[:4000])\n",
                    "pts = sorted(glob.glob('/kaggle/working/mamba_cross_arch_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} cross-arch plasmid checkpoints to /kaggle/working/mamba_cross_arch_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": mamba_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "mamba_3seed_lockin_7b_gga":
        mamba3_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Step 1 — 3-Seed + Extended-Alpha Cross-Architecture Lock-In\n",
                    "Donor A: `Meta-Llama-3.1-8B` (32L Transformer, `d=4096`) -> Host B: `tiiuae/falcon-mamba-7b` (64L Pure SSM, `d=4096`) | **Strict Offline (`enableInternet=false`)**\n",
                    "Runs 3 seeds (`42, 123, 777`) with split Dev-selected alpha grids (`B3: [0.75..2.00]`, `Plasmid: [1.25..3.50]`), matched `B4` 5-step SSM LoRA (`6 matched` & `full 64L`) across all 3 seeds, both `diag` & `3-Zone Pure-ID`, pad-masked `mean_rel_delta()`, and 3-seed item-clustered paired bootstrap CIs.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json under /kaggle/input'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt under /kaggle/input'\n",
                    "assert bench_hits, 'Missing offline benchmarks/arc_challenge_test.json under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "print('Discovered HF model dirs:', [str(d) for d in cfg_dirs])\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    try:\n",
                    "        cfg_d = json.loads((d / 'config.json').read_text(encoding='utf-8'))\n",
                    "    except Exception:\n",
                    "        cfg_d = {}\n",
                    "    mtype = str(cfg_d.get('model_type', '')).lower()\n",
                    "    low = str(d).lower()\n",
                    "    if mtype == 'falcon_mamba' or 'mamba' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "    elif mtype == 'llama' or 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Falcon-Mamba-7B in {cfg_dirs}'\n",
                    "import shutil, time\n",
                    "tmp_free_gb = shutil.disk_usage('/tmp').free / (1024 ** 3)\n",
                    "print(f'/tmp free space: {tmp_free_gb:.1f} GB', flush=True)\n",
                    "if tmp_free_gb >= 18.0 and '/kaggle/input/notebooks/' in model_b_dir:\n",
                    "    t_cp = time.time()\n",
                    "    local_b = pathlib.Path('/tmp/falcon-mamba-7b')\n",
                    "    if local_b.exists():\n",
                    "        shutil.rmtree(local_b)\n",
                    "    shutil.copytree(model_b_dir, local_b)\n",
                    "    print(f'Staged Falcon-Mamba-7B to local SSD {local_b} in {time.time() - t_cp:.1f}s', flush=True)\n",
                    "    model_b_dir = str(local_b)\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_mamba_cross_arch_7b',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--seeds', '42', '123', '777',\n",
                    "    '--eval_batch_size', '128',\n",
                    "    '--icl_batch_size', '64',\n",
                    "    '--wikitext_seq_len', '512',\n",
                    "    '--b3_alphas', '0.75', '1.00', '1.25', '1.50', '2.00',\n",
                    "    '--plasmid_alphas', '1.25', '1.50', '2.00', '2.50', '3.00', '3.50',\n",
                    "    '--artifacts_dir', '/kaggle/working/mamba_3seed_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_mamba_cross_arch_7b (3-seed lock-in) failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    d = json.load(open(p))\n",
                    "    print(json.dumps(d.get('headline_summary', d), indent=2)[:4000])\n",
                    "pts = sorted(glob.glob('/kaggle/working/mamba_3seed_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} 3-seed cross-arch plasmid checkpoints to /kaggle/working/mamba_3seed_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": mamba3_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "mamba_stage1a_diag_7b_gga":
        s1a_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Stage 1A — Falcon-Mamba-7B Depth + 300-Step B4 Ceiling + Extended-Alpha Diagnostic\n",
                    "Donor A: `Meta-Llama-3.1-8B` (32L Transformer) -> Host B: `tiiuae/falcon-mamba-7b` (64L Pure SSM) | **Strict Offline (`enableInternet=false`)**\n",
                    "Resolves all 6 critique items on `seed=42`: pad-masked `mean_rel_delta()`, matched 300-step Host-B SSM LoRA ceilings (`6matched`, `8matched`, `full64` + 5-step ref), matched 5-shot ICL CI, `sparse_6_midlate` (3-Zone) vs `sparse_8_fulldepth` (4-Zone + `diag`, covering `M0-M33`), and extended `Plasmid` alpha up to `3.50`.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, shutil, subprocess, sys, time\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits and wikitext_hits and bench_hits, 'Missing offline assets under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    try:\n",
                    "        cfg_d = json.loads((d / 'config.json').read_text(encoding='utf-8'))\n",
                    "    except Exception:\n",
                    "        cfg_d = {}\n",
                    "    mtype = str(cfg_d.get('model_type', '')).lower()\n",
                    "    low = str(d).lower()\n",
                    "    if mtype == 'falcon_mamba' or 'mamba' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "    elif mtype == 'llama' or 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve Llama-3.1-8B and Falcon-Mamba-7B in {cfg_dirs}'\n",
                    "tmp_free_gb = shutil.disk_usage('/tmp').free / (1024 ** 3)\n",
                    "print(f'/tmp free space: {tmp_free_gb:.1f} GB', flush=True)\n",
                    "if tmp_free_gb >= 18.0 and '/kaggle/input/notebooks/' in model_b_dir:\n",
                    "    t_cp = time.time()\n",
                    "    local_b = pathlib.Path('/tmp/falcon-mamba-7b')\n",
                    "    if local_b.exists():\n",
                    "        shutil.rmtree(local_b)\n",
                    "    shutil.copytree(model_b_dir, local_b)\n",
                    "    print(f'Staged Falcon-Mamba-7B to local SSD {local_b} in {time.time() - t_cp:.1f}s', flush=True)\n",
                    "    model_b_dir = str(local_b)\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_mamba_stage1a_diag_7b',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--seed', '42',\n",
                    "    '--eval_batch_size', '128',\n",
                    "    '--icl_batch_size', '64',\n",
                    "    '--wikitext_seq_len', '512',\n",
                    "    '--b4_ref_step', '5',\n",
                    "    '--b4_max_steps', '300',\n",
                    "    '--b3_alphas', '0.75', '1.00', '1.25', '1.50', '2.00',\n",
                    "    '--plasmid_alphas', '1.25', '1.50', '2.00', '2.50', '3.00', '3.50',\n",
                    "    '--artifacts_dir', '/kaggle/working/mamba_stage1a_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_mamba_stage1a_diag_7b failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    d = json.load(open(p))\n",
                    "    print(json.dumps(d.get('headline_summary', d), indent=2)[:4000])\n",
                    "pts = sorted(glob.glob('/kaggle/working/mamba_stage1a_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} Stage 1A plasmid checkpoints to /kaggle/working/mamba_stage1a_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": s1a_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "controls_ceilings_audit_7b_gga":
        audit_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Single-Pass Controls & Ceilings Audit (Blocks A–D, Offline RTX PRO 6000)\n",
                    "Donor A: `Meta-Llama-3.1-8B` -> Hosts: `Mistral-7B-v0.3` & `tiiuae/falcon-mamba-7b` | **Strict Offline (`enableInternet=false`)**\n",
                    "- **Block A:** 3-seed 300-step sparse Host-B LoRA ceiling on Mistral-7B-v0.3 (`6-matched` + `full-32L`)\n",
                    "- **Block B:** Extended low-alpha `B3_raw` vs. `B3_wiener` vs. `B3_wiener_topk` vs. Zero-Shot `Plasmid` on BOTH hosts\n",
                    "- **Block C:** 300-step Supervised Residual-Stream-Only Ceiling on frozen Falcon-Mamba-7B (`M34–M54`)\n",
                    "- **Block D:** Identical-seed (`seed=42`) consecutive rerun variance (`run_a` vs. `run_b`) + apples-to-apples alignment dump\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pathlib, shutil, subprocess, sys, time\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "bench_hits = sorted(inp.rglob('arc_challenge_test.json'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits and wikitext_hits and bench_hits, 'Missing offline assets under /kaggle/input'\n",
                    "\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft preinstalled:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'Missing offline peft wheel'\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(wheel_hits[0].parent), '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('peft installed offline:', peft.__version__)\n",
                    "\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if any((p.parent / fn).exists() for fn in ('tokenizer.json', 'tokenizer.model', 'vocab.json'))]\n",
                    "print('Discovered HF model dirs:', [str(d) for d in cfg_dirs])\n",
                    "model_a_dir, model_mistral_dir, model_mamba_dir = None, None, None\n",
                    "for d in cfg_dirs:\n",
                    "    try:\n",
                    "        cfg_d = json.loads((d / 'config.json').read_text(encoding='utf-8'))\n",
                    "    except Exception:\n",
                    "        cfg_d = {}\n",
                    "    mtype = str(cfg_d.get('model_type', '')).lower()\n",
                    "    low = str(d).lower()\n",
                    "    if mtype == 'falcon_mamba' or 'mamba' in low:\n",
                    "        model_mamba_dir = str(d)\n",
                    "    elif mtype == 'mistral' or 'mistral' in low:\n",
                    "        model_mistral_dir = str(d)\n",
                    "    elif mtype == 'llama' or 'llama' in low:\n",
                    "        model_a_dir = str(d)\n",
                    "assert model_a_dir and model_mistral_dir and model_mamba_dir, (\n",
                    "    f'Could not resolve Llama-3.1-8B, Mistral-7B-v0.3, and Falcon-Mamba-7B in {cfg_dirs}'\n",
                    ")\n",
                    "tmp_free_gb = shutil.disk_usage('/tmp').free / (1024 ** 3)\n",
                    "print(f'/tmp free space: {tmp_free_gb:.1f} GB', flush=True)\n",
                    "if tmp_free_gb >= 18.0 and model_mamba_dir.startswith('/kaggle/input/'):\n",
                    "    t_cp = time.time()\n",
                    "    local_mam = pathlib.Path('/tmp/falcon-mamba-7b')\n",
                    "    if local_mam.exists():\n",
                    "        shutil.rmtree(local_mam)\n",
                    "    shutil.copytree(model_mamba_dir, local_mam)\n",
                    "    print(f'Staged Falcon-Mamba-7B to local SSD {local_mam} in {time.time() - t_cp:.1f}s', flush=True)\n",
                    "    model_mamba_dir = str(local_mam)\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_mistral': model_mistral_dir,\n",
                    "    'model_mamba': model_mamba_dir,\n",
                    "    'benchmarks_dir': str(bench_hits[0].parent),\n",
                    "    'anchors_json': str(anchors_hits[0]),\n",
                    "    'wikitext_file': str(wikitext_hits[0]),\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n",
                    "\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_controls_ceilings_audit_7b',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_mistral', paths['model_mistral'],\n",
                    "    '--model_mamba', paths['model_mamba'],\n",
                    "    '--benchmarks_dir', paths['benchmarks_dir'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--mistral_b4_seeds', '42,123,777',\n",
                    "    '--audit_seed', '42',\n",
                    "    '--eval_batch_size', '128',\n",
                    "    '--harvest_batch_size', '64',\n",
                    "    '--wikitext_seq_len', '512',\n",
                    "    '--artifacts_dir', '/kaggle/working/controls_audit_plasmids',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_controls_ceilings_audit_7b failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                    "    dst = out_root / pathlib.Path(p).name\n",
                    "    shutil.copy2(p, dst)\n",
                    "    print('=== EXPORTED', dst.name, '===')\n",
                    "    d = json.load(open(p))\n",
                    "    print(json.dumps(d.get('headline_summary', d), indent=2)[:5000])\n",
                    "pts = sorted(glob.glob('/kaggle/working/controls_audit_plasmids/*.pt'))\n",
                    "print(f'Exported {len(pts)} audit plasmid checkpoints to /kaggle/working/controls_audit_plasmids/')\n",
                ],
            },
        ]
        return {
            "cells": audit_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    elif tier == "multitoken_7b_gga":
        gga_cells: List[Dict] = [
            {
                "cell_type": "markdown",
                "id": "cell-header",
                "metadata": {},
                "source": [
                    "# platonic-crispr: Offline GGA RTX 6000 Pro — 7B Multi-Token Structured-Skill Transfer\n",
                    "Track 7B-A: `Qwen2.5-7B -> Qwen2.5-Coder-7B` | **Strict Offline Mode (`enableInternet=false`)**\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-extract",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import base64, io, os, pathlib, sys, tarfile\n",
                    "os.environ['HF_HUB_OFFLINE'] = '1'\n",
                    "os.environ['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                    "root.mkdir(parents=True, exist_ok=True)\n",
                    f"BUNDLE_B64 = '{bundle_b64}'\n",
                    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                    "    if sys.version_info >= (3, 12):\n",
                    "        tar.extractall(root, filter='data')\n",
                    "    else:\n",
                    "        tar.extractall(root)\n",
                    "print('Extracted platonic-crispr to', root, '| Python:', sys.version)\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-offline-setup",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import importlib, json, os, pathlib, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=False)\n",
                    "# Offline safeguard: remove conflicting preinstalled torchao if present (needs no internet)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'], check=False)\n",
                    "\n",
                    "inp = pathlib.Path('/kaggle/input')\n",
                    "print('Top-level /kaggle/input:', [str(p) for p in sorted(inp.iterdir())] if inp.exists() else [])\n",
                    "\n",
                    "# Locate offline anchors, wikitext2, and wheels\n",
                    "anchors_hits = sorted(inp.rglob('anchors_5000_500_content_prefix.json'))\n",
                    "wikitext_hits = sorted(inp.rglob('wikitext2_test.txt'))\n",
                    "wheel_hits = sorted(inp.rglob('peft-*.whl'))\n",
                    "assert anchors_hits, 'Missing offline anchors_5000_500_content_prefix.json under /kaggle/input'\n",
                    "assert wikitext_hits, 'Missing offline wikitext2_test.txt under /kaggle/input'\n",
                    "ANCHORS_JSON = str(anchors_hits[0])\n",
                    "WIKITEXT_FILE = str(wikitext_hits[0])\n",
                    "\n",
                    "# Install peft offline only if not already importable\n",
                    "try:\n",
                    "    import peft\n",
                    "    print('peft already installed:', peft.__version__)\n",
                    "except ImportError:\n",
                    "    assert wheel_hits, 'peft not preinstalled and no peft-*.whl found under /kaggle/input'\n",
                    "    wheels_dir = str(wheel_hits[0].parent)\n",
                    "    print('Installing peft offline from', wheels_dir)\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', wheels_dir, '--no-deps', 'peft'], check=True)\n",
                    "    import peft\n",
                    "    print('Installed peft offline:', peft.__version__)\n",
                    "\n",
                    "# Auto-discover mounted Qwen2.5-7B and Qwen2.5-Coder-7B directories\n",
                    "cfg_dirs = [p.parent for p in sorted(inp.rglob('config.json')) if (p.parent / 'tokenizer.json').exists() or (p.parent / 'vocab.json').exists()]\n",
                    "print('Discovered HF model dirs:', [str(d) for d in cfg_dirs])\n",
                    "model_a_dir, model_b_dir = None, None\n",
                    "for d in cfg_dirs:\n",
                    "    low = str(d).lower()\n",
                    "    if 'coder' in low:\n",
                    "        model_b_dir = str(d)\n",
                    "    elif ('qwen2.5' in low or 'qwen2-5' in low) and ('math' not in low) and ('coder' not in low):\n",
                    "        model_a_dir = str(d)\n",
                    "assert model_a_dir and model_b_dir, f'Could not resolve both Qwen2.5-7B and Qwen2.5-Coder-7B in {cfg_dirs}'\n",
                    "resolved = {\n",
                    "    'model_a': model_a_dir,\n",
                    "    'model_b': model_b_dir,\n",
                    "    'anchors_json': ANCHORS_JSON,\n",
                    "    'wikitext_file': WIKITEXT_FILE,\n",
                    "}\n",
                    "pathlib.Path('/kaggle/working/resolved_offline_paths.json').write_text(json.dumps(resolved, indent=2), encoding='utf-8')\n",
                    "print('Resolved offline paths:', json.dumps(resolved, indent=2))\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-run",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, os, pathlib, subprocess, sys\n",
                    "os.chdir('/kaggle/working/platonic-crispr')\n",
                    "env = dict(os.environ)\n",
                    "env['PYTHONUNBUFFERED'] = '1'\n",
                    "env['HF_HUB_OFFLINE'] = '1'\n",
                    "env['TRANSFORMERS_OFFLINE'] = '1'\n",
                    "env['TOKENIZERS_PARALLELISM'] = 'false'\n",
                    "\n",
                    "# 1. Run full unit test suite on GPU (verifies Qwen2.5 bias rotation invariance + trajectory alignment)\n",
                    "with open('/kaggle/working/unittest.log', 'w', encoding='utf-8') as f:\n",
                    "    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n",
                    "    print(p.stdout)\n",
                    "    f.write(p.stdout)\n",
                    "    assert p.returncode == 0, f'Unit tests failed with rc={p.returncode}'\n",
                    "\n",
                    "# 2. Run 7B Multi-Token Stages 0, 1, 2 (+ secondary blind multi-token co-graft) strictly offline\n",
                    "paths = json.loads(pathlib.Path('/kaggle/working/resolved_offline_paths.json').read_text(encoding='utf-8'))\n",
                    "cmd = [\n",
                    "    sys.executable, '-m', 'scripts.run_7b_multitoken',\n",
                    "    '--track', '7b_a',\n",
                    "    '--model_a', paths['model_a'],\n",
                    "    '--model_b', paths['model_b'],\n",
                    "    '--anchors_json', paths['anchors_json'],\n",
                    "    '--wikitext_file', paths['wikitext_file'],\n",
                    "    '--local_files_only',\n",
                    "    '--stages', '0', '1', '2',\n",
                    "    '--run_secondary_cograft',\n",
                    "]\n",
                    "print('Executing:', ' '.join(cmd), flush=True)\n",
                    "with open('/kaggle/working/run_output.log', 'w', encoding='utf-8') as logf:\n",
                    "    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    assert proc.stdout is not None\n",
                    "    for line in proc.stdout:\n",
                    "        sys.stdout.write(line)\n",
                    "        sys.stdout.flush()\n",
                    "        logf.write(line)\n",
                    "        logf.flush()\n",
                    "    rc = proc.wait()\n",
                    "assert rc == 0, f'run_7b_multitoken failed with rc={rc}'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "cell-export",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob, json, pathlib, shutil\n",
                    "out_root = pathlib.Path('/kaggle/working')\n",
                    "for pat in [\n",
                    "    '/kaggle/working/platonic-crispr/results/**/*.json',\n",
                    "    '/kaggle/working/platonic-crispr/artifacts/7b_multitoken/**/*_summary.json',\n",
                    "]:\n",
                    "    for p in sorted(glob.glob(pat, recursive=True)):\n",
                    "        dst = out_root / pathlib.Path(p).name\n",
                    "        shutil.copy2(p, dst)\n",
                    "        print('=== EXPORTED', dst.name, '===')\n",
                    "        print(json.dumps(json.load(open(p)), indent=2)[:4000])\n",
                    "pt_dir = out_root / 'multitoken_7b_plasmids'\n",
                    "pts = sorted(glob.glob('/kaggle/working/platonic-crispr/artifacts/7b_multitoken/**/plasmids_*.pt', recursive=True))\n",
                    "if pts:\n",
                    "    pt_dir.mkdir(parents=True, exist_ok=True)\n",
                    "    for p in pts:\n",
                    "        shutil.copy2(p, pt_dir / pathlib.Path(p).name)\n",
                    "    print(f'Exported {len(pts)} plasmid checkpoints to {pt_dir}')\n",
                ],
            },
        ]
        return {
            "cells": gga_cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    else:
        cmd = f"SKIP_TIER0=1 RUN_THETA={env_run_theta} bash scripts/run_pipeline.sh"

    install_extra = ""
    if tier in (
        "tier1",
        "tier1a_gate4",
        "tier1a_direct_delta",
        "tier1b_tier2_direct_delta",
        "theta_t1_t2",
        "theta_push3",
        "gate35_gate45",
        "tier1b_cograft",
        "option_a_cograft_rescue",
        "distinct_domain_cograft",
    ):
        # Install ai2-olmo with --no-deps so numpy<2 constraint does not break Kaggle's Python 3.13 numpy>=2
        install_extra += " && pip install -q --no-deps ai2-olmo && pip install -q omegaconf cached-path"
    if run_theta or tier in ("theta_t1_t2", "theta_push3"):
        install_extra += " && pip install -q wsl-theta"
    cells: List[Dict] = [
        {
            "cell_type": "markdown",
            "id": "cell-header",
            "metadata": {},
            "source": [
                "# platonic-crispr: Gate 3 & Gate 4 Automated Kaggle GPU Runner\n",
                f"Configured tier: `{tier}` | Theta stages enabled: `{run_theta}`\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-extract",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64, io, tarfile, pathlib, sys\n",
                "root = pathlib.Path('/kaggle/working/platonic-crispr')\n",
                "root.mkdir(parents=True, exist_ok=True)\n",
                f"BUNDLE_B64 = '{bundle_b64}'\n",
                "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE_B64)), mode='r:gz') as tar:\n",
                "    if sys.version_info >= (3, 12):\n",
                "        tar.extractall(root, filter='data')\n",
                "    else:\n",
                "        tar.extractall(root)\n",
                "print('Extracted platonic-crispr to', root)\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-install",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!pip uninstall -y -q torchao || true\n",
                f"!pip install -q -r /kaggle/working/platonic-crispr/requirements.txt{install_extra}\n",
                "!nvidia-smi\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-run",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "%cd /kaggle/working/platonic-crispr\n",
                "!PYTHONUNBUFFERED=1 python3 -m unittest discover -s tests -v 2>&1 | tee /kaggle/working/unittest.log\n",
                f"!bash -lc 'set -o pipefail; export PYTHONUNBUFFERED=1; {{ {cmd}; }} 2>&1 | tee /kaggle/working/run_output.log'\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "cell-export",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import glob, json, shutil, pathlib\n",
                "out_root = pathlib.Path('/kaggle/working')\n",
                "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/results/**/*.json', recursive=True)):\n",
                "    shutil.copy2(p, out_root / pathlib.Path(p).name)\n",
                "    print('===', p, '===')\n",
                "    print(json.dumps(json.load(open(p)), indent=2)[:4000])\n",
                "for p in sorted(glob.glob('/kaggle/working/platonic-crispr/artifacts/**/*.png', recursive=True)):\n",
                "    shutil.copy2(p, out_root / pathlib.Path(p).name)\n",
                "pt_dir = out_root / 'distinct_domain_plasmids'\n",
                "pts = sorted(glob.glob('/kaggle/working/platonic-crispr/artifacts/distinct_domain_plasmids/*.pt'))\n",
                "if pts:\n",
                "    pt_dir.mkdir(parents=True, exist_ok=True)\n",
                "    for p in pts:\n",
                "        shutil.copy2(p, pt_dir / pathlib.Path(p).name)\n",
                "    print(f'Exported {len(pts)} plasmid checkpoints to {pt_dir}')\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def check_kaggle_credentials() -> bool:
    """Return True if Kaggle credentials are available in env or ~/.kaggle/kaggle.json."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and (
        os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_KEY")
    ):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Package and submit platonic-crispr experiments to Kaggle GPU")
    p.add_argument("--username", type=str, default=os.environ.get("KAGGLE_USERNAME", ""))
    p.add_argument("--slug", type=str, default="platonic-crispr-gate3-gate4")
    p.add_argument(
        "--tier",
        type=str,
        choices=[
            "tier0",
            "tier1",
            "tier1a_gate4",
            "tier1a_direct_delta",
            "tier1b_tier2_direct_delta",
            "tier2_refinement",
            "theta_t1_t2",
            "gate35_gate45",
            "tier1b_cograft",
            "tier2_gate35_gate45",
            "option_a_cograft_rescue",
            "distinct_domain_cograft",
            "theta_push3",
            "offline_assets_prep",
            "falcon_mamba_assets_prep",
            "multitoken_7b_gga",
            "kill_gate_7b_gga",
            "aligned_kill_gate_7b_gga",
            "fulldepth_sparse_7b_gga",
            "sparse6_3seed_7b_gga",
            "mamba_cross_arch_7b_gga",
            "mamba_3seed_lockin_7b_gga",
            "mamba_stage1a_diag_7b_gga",
            "controls_ceilings_audit_7b_gga",
            "tier2",
        ],
        default="tier2",
    )
    p.add_argument("--run_theta", action="store_true")
    p.add_argument("--kernel_sources", type=str, nargs="*", default=[])
    p.add_argument("--staging_dir", type=str, default="kaggle_build")
    p.add_argument("--push", action="store_true", help="Invoke `kaggle kernels push` after staging")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    staging = repo_root / args.staging_dir
    staging.mkdir(parents=True, exist_ok=True)

    bundle = build_repo_bundle_b64(repo_root)
    nb = generate_kaggle_notebook(bundle, tier=args.tier, run_theta=args.run_theta)
    nb_path = staging / f"{args.slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    username = args.username or "<YOUR_KAGGLE_USERNAME>"
    kernel_meta = {
        "id": f"{username}/{args.slug}",
        "title": f"Platonic CRISPR {args.tier.upper()} Experiment",
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": list(args.kernel_sources or []),
    }
    meta_path = staging / "kernel-metadata.json"
    meta_path.write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")
    print(f"[Kaggle] Staged notebook and metadata in {staging}")

    if args.push:
        if not check_kaggle_credentials():
            print(
                "[Kaggle] Missing Kaggle credentials (set KAGGLE_USERNAME & KAGGLE_KEY or ~/.kaggle/kaggle.json).",
                file=sys.stderr,
            )
            sys.exit(1)
        subprocess.run(["kaggle", "kernels", "push", "-p", str(staging)], check=True)


if __name__ == "__main__":
    main()
