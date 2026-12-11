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
