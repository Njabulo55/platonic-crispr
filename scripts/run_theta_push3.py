from __future__ import annotations

import argparse
import copy
import gc
import glob
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.anchors import load_anchor_prompts
from src.canonicalize import (
    detect_norm_type,
    fold_late_zone_canonicalization,
    fold_rmsnorm_gains,
    get_hidden_size,
    get_num_layers,
    get_transformer_blocks,
    is_hf_olmo,
    load_causal_lm,
    random_orthogonal_matrix,
    untie_lm_head,
)
from src.config import (
    generate_run_id,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import (
    evaluate_routing_accuracy,
    evaluate_wikitext2_ppl,
    load_wikitext2_chunks,
)
from src.gate3_procrustes import ProcrustesMap
from src.gate4_plasmid import (
    MultiPlasmidZeroShotGraft,
    ZeroShotPlasmidGraft,
    evaluate_nontrigger_specificity,
    load_robust_plasmid_bank,
)
from src.synthetic_skill import (
    LABELS,
    TOPIC_LABELS,
    build_procedural_dataset,
    build_topic_sentences_dataset,
)
from src.theta_bridge import (
    LearnedPlasmidWeightsModule,
    SingleMatrixModule,
    compute_latent_distance,
    compute_shared_plasmid_rms_scales,
    compute_state_dict_metrics,
    decode_module,
    encode_module,
    interpolate_encoded,
    interpolate_plasmid_weights_raw,
    linear_combine_encoded,
    linear_combine_plasmid_weights_raw,
    load_theta_pipeline,
    reconstruct_wiener_plasmid_bank,
    refine_theta_latent_steps,
    resolve_lape_for_module,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Push 3 (Theta Bridge): Strictly VRAM-sequenced Exp 3A (Gate 3.5 symmetry in Theta), "
            "Exp 3B (Plasmid roundtrip survival & 10-step refinement across Theta 200M/1B/3B), "
            "and Exp 3C (Theta latent-space plasmid composition vs raw weight interpolation & parallel co-grafting)."
        )
    )
    p.add_argument("--plasmids_dir", type=str, default="", help="Optional explicit directory containing mounted .pt artifacts")
    p.add_argument(
        "--theta_models",
        type=str,
        nargs="+",
        default=[
            "weightspacelabs/theta-200M",
            "weightspacelabs/theta-1B",
            "weightspacelabs/theta-3B",
        ],
    )
    p.add_argument("--theta_batch_size", type=int, default=2)
    p.add_argument("--target_rms", type=float, default=0.02)
    p.add_argument("--refine_steps", type=int, default=10)
    p.add_argument("--refine_step_size", type=float, default=0.75)
    p.add_argument("--lm_head_rows", type=int, default=4096)
    p.add_argument("--alphas", type=float, nargs="+", default=[1.0, 1.25])
    p.add_argument("--interp_ts", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--n_train_anchors", type=int, default=2500)
    p.add_argument("--n_val_anchors", type=int, default=300)
    p.add_argument("--anchor_style", type=str, default="content_prefix")
    p.add_argument("--wikitext_chunks", type=int, default=16)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="float32")
    p.add_argument("--work_dir", type=str, default="/tmp/theta_push3_work")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _gpu_mem_str() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    alloc = torch.cuda.memory_allocated() / (1024**3)
    resv = torch.cuda.memory_reserved() / (1024**3)
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    return f"alloc={alloc:.2f}GB resv={resv:.2f}GB peak={peak:.2f}GB"


def _scale_tag(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1].replace(".", "_")


def locate_mounted_artifacts(explicit_dir: str = "") -> Dict[str, Path]:
    """
    Auto-discovers the 5 checkpoints exported by `njabulobright/platonic-crispr-distinct-domain-cograft`
    across standard Kaggle `/kaggle/input/...` mount paths or local `artifacts/`.
    """
    required = [
        "canonicalization_bundle_dclm_c4.pt",
        "zorvix_nouns_l14_15_p2_oof_residual.pt",
        "zorvix_nouns_l14_15_p2_universal.pt",
        "topic_sentences_l14_15_p2_oof_residual.pt",
        "topic_sentences_l14_15_p2_universal.pt",
    ]
    search_roots: List[Path] = []
    if explicit_dir:
        search_roots.append(Path(explicit_dir))
    search_roots.extend(
        [
            Path("/kaggle/input/platonic-crispr-distinct-domain-cograft/distinct_domain_plasmids"),
            Path("/kaggle/input/platonic-crispr-distinct-domain-cograft"),
            Path("/kaggle/input"),
            Path("artifacts/distinct_domain_plasmids"),
            Path("/kaggle/working/distinct_domain_plasmids"),
        ]
    )

    found: Dict[str, Path] = {}
    for root in search_roots:
        if not root.exists():
            continue
        for fname in required:
            if fname in found:
                continue
            direct = root / fname
            if direct.is_file():
                found[fname] = direct
                continue
            hits = sorted(glob.glob(str(root / "**" / fname), recursive=True))
            if hits:
                found[fname] = Path(hits[0])
        if len(found) == len(required):
            break

    missing = [f for f in required if f not in found]
    if missing:
        avail = []
        if Path("/kaggle/input").exists():
            avail = sorted(glob.glob("/kaggle/input/**/*", recursive=True))[:40]
        raise FileNotFoundError(
            f"Missing required mounted artifacts: {missing}. "
            f"Found: {list(found.keys())}. Sample /kaggle/input entries: {avail}"
        )
    return found


def _extract_late_zone_weights(
    model: nn.Module,
    split_layer: int,
    lm_head_rows: int = 4096,
) -> Dict[str, torch.Tensor]:
    """
    Extracts late-zone Transformer weights (`L{split}..L{n-1}` `attn_out.weight` & `ff_out.weight`
    plus `lm_head[:lm_head_rows]`) as detached CPU float32 tensors for Exp 3A.
    """
    blocks = get_transformer_blocks(model)
    n_layers = get_num_layers(model)
    out: Dict[str, torch.Tensor] = {}

    if is_hf_olmo(model):
        for l in range(split_layer, n_layers):
            blk = blocks[l].block if hasattr(blocks[l], "block") else blocks[l]
            out[f"L{l:02d}_attn_out"] = blk.attn_out.weight.detach().float().cpu().clone()
            out[f"L{l:02d}_ff_out"] = blk.ff_out.weight.detach().float().cpu().clone()
        lm_w = model.model.transformer.ff_out.weight.detach().float().cpu()
    else:
        for l in range(split_layer, n_layers):
            blk = blocks[l].block if hasattr(blocks[l], "block") else blocks[l]
            out[f"L{l:02d}_attn_out"] = blk.self_attn.o_proj.weight.detach().float().cpu().clone()
            out[f"L{l:02d}_ff_out"] = blk.mlp.down_proj.weight.detach().float().cpu().clone()
        lm_w = model.lm_head.weight.detach().float().cpu()

    rows = min(int(lm_head_rows), int(lm_w.size(0)))
    out["lm_head_4096"] = lm_w[:rows, :].clone().contiguous()
    return out


def _lm_head_top1_retrieval_cpu(w_a: torch.Tensor, w_b: torch.Tensor) -> Dict[str, float]:
    """Computes row-wise cosine and top-1 nearest-neighbor retrieval on a shared vocab slice."""
    a_u = torch.nn.functional.normalize(w_a.float(), dim=-1)
    b_u = torch.nn.functional.normalize(w_b.float(), dim=-1)
    diag_cos = (a_u * b_u).sum(dim=-1)
    sims = b_u @ a_u.T
    top1 = (sims.argmax(dim=-1) == torch.arange(a_u.size(0))).float().mean().item()
    return {
        "mean_row_cosine": round(float(diag_cos.mean().item()), 6),
        "top1_retrieval": round(float(top1), 4),
    }


def _verify_shared_wiener_buffers(
    bank_a: Dict[int, nn.Module],
    bank_b: Dict[int, nn.Module],
) -> Dict[str, float]:
    """Asserts that Skill 1 and Skill 2 plasmids share identical analytical Gate 3 Wiener buffers."""
    diffs: Dict[str, float] = {}
    for l in sorted(bank_a.keys()):
        buf_a = dict(bank_a[l].named_buffers())
        buf_b = dict(bank_b[l].named_buffers())
        for bk in ("mu_A", "V_basis", "wiener_w"):
            if bk in buf_a and bk in buf_b:
                d = float((buf_a[bk].float() - buf_b[bk].float()).abs().max().item())
                diffs[f"L{l}_{bk}_max_abs_diff"] = round(d, 8)
                assert d < 1e-4, f"Wiener buffer mismatch on L{l}.{bk}: max_abs_diff={d}"
    return diffs


def run_phase1_extract_weights(
    canon_bundle: Dict[str, Any],
    lm_head_rows: int,
    seed: int,
    work_dir: Path,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Phase 1 (CPU-only, 0 MB GPU VRAM): Extracts DCLM-1B and C4-1B late-zone weights (`L8-15` + `lm_head`)
    under Raw, Random Orthogonal R_rand, and Gate 3.5 Canonicalized R_late^T conditions.
    """
    print("\n=== PHASE 1: CPU Late-Zone Weight Extraction (Zero Theta VRAM) ===", flush=True)
    t0 = time.time()
    model_a_id = str(canon_bundle["model_a"])
    rev_a = canon_bundle.get("revision_a") or None
    model_b_id = str(canon_bundle["model_b"])
    rev_b = canon_bundle.get("revision_b") or None
    split_layer = int(canon_bundle["split_layer"])
    R_late = canon_bundle["R_late"].detach().float().cpu()

    print(f"[Phase 1] Loading Model A ({model_a_id}@{rev_a}) on CPU...", flush=True)
    model_a = load_causal_lm(model_a_id, dtype=torch.float32, revision=rev_a).cpu().eval()
    norm_type = detect_norm_type(model_a)
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a)
    else:
        untie_lm_head(model_a)
    d_model = get_hidden_size(model_a)
    weights_a = _extract_late_zone_weights(model_a, split_layer=split_layer, lm_head_rows=lm_head_rows)
    del model_a
    gc.collect()

    print(f"[Phase 1] Loading Model B ({model_b_id}@{rev_b}) on CPU...", flush=True)
    model_b = load_causal_lm(model_b_id, dtype=torch.float32, revision=rev_b).cpu().eval()
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_b)
    else:
        untie_lm_head(model_b)

    weights_b_raw = _extract_late_zone_weights(model_b, split_layer=split_layer, lm_head_rows=lm_head_rows)

    # Random orthogonal control R_rand in O(d_model)
    R_rand = random_orthogonal_matrix(d_model, seed=seed + 1337, device="cpu", dtype=torch.float32)
    model_b_rand = copy.deepcopy(model_b)
    fold_late_zone_canonicalization(model_b_rand, R_late=R_rand, split_layer=split_layer, apply_rmsnorm_fold=False)
    weights_b_rand = _extract_late_zone_weights(model_b_rand, split_layer=split_layer, lm_head_rows=lm_head_rows)
    del model_b_rand
    gc.collect()

    # Gate 3.5 Canonicalized: rotate B -> A via R_late.T
    fold_late_zone_canonicalization(model_b, R_late=R_late.T, split_layer=split_layer, apply_rmsnorm_fold=False)
    weights_b_canon = _extract_late_zone_weights(model_b, split_layer=split_layer, lm_head_rows=lm_head_rows)
    del model_b
    gc.collect()

    # Compute direct weight-space alignment sanity metrics across all extracted tensors
    direct_weight_metrics: Dict[str, Dict[str, Any]] = {}
    for key in sorted(weights_a.keys()):
        wa = weights_a[key]
        direct_weight_metrics[key] = {
            "shape": list(wa.shape),
            "raw": compute_state_dict_metrics({"w": wa}, {"w": weights_b_raw[key]}),
            "random_ortho": compute_state_dict_metrics({"w": wa}, {"w": weights_b_rand[key]}),
            "gate35_canon": compute_state_dict_metrics({"w": wa}, {"w": weights_b_canon[key]}),
        }

    lm_head_sanity = {
        "raw": _lm_head_top1_retrieval_cpu(weights_a["lm_head_4096"], weights_b_raw["lm_head_4096"]),
        "random_ortho": _lm_head_top1_retrieval_cpu(weights_a["lm_head_4096"], weights_b_rand["lm_head_4096"]),
        "gate35_canon": _lm_head_top1_retrieval_cpu(weights_a["lm_head_4096"], weights_b_canon["lm_head_4096"]),
    }
    print(
        f"[Phase 1 Done in {time.time() - t0:.1f}s] lm_head_4096 retrieval: "
        f"raw={lm_head_sanity['raw']['top1_retrieval']:.4f} (cos={lm_head_sanity['raw']['mean_row_cosine']:.4f}) | "
        f"rand={lm_head_sanity['random_ortho']['top1_retrieval']:.4f} | "
        f"canon={lm_head_sanity['gate35_canon']['top1_retrieval']:.4f} "
        f"(cos={lm_head_sanity['gate35_canon']['mean_row_cosine']:.4f})",
        flush=True,
    )

    out_path = work_dir / "exp3a_weights.pt"
    torch.save(
        {
            "d_model": d_model,
            "norm_type": norm_type,
            "split_layer": split_layer,
            "A_ref": weights_a,
            "B_raw": weights_b_raw,
            "B_rand": weights_b_rand,
            "B_canon": weights_b_canon,
        },
        out_path,
    )
    meta = {
        "d_model": d_model,
        "norm_type": norm_type,
        "split_layer": split_layer,
        "keys_extracted": sorted(weights_a.keys()),
        "lm_head_4096_sanity": lm_head_sanity,
        "direct_weight_metrics": direct_weight_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return out_path, meta


def _role_hint_for_exp3a_key(key: str) -> Dict[str, str]:
    if "lm_head" in key:
        return {"weight": "lm_head.weight"}
    if "ff_out" in key:
        return {"weight": "down_proj.weight"}
    return {"weight": "o_proj.weight"}


def _run_exp3a_for_scale(
    pipeline: Any,
    weights_payload: Dict[str, Any],
    batch_size: int,
    scale_tag: str,
) -> Dict[str, Any]:
    """
    Experiment 3A: Theta Section 2.2 Symmetry Test on late-zone weights (`L8-L15` + `lm_head_4096`)
    comparing Raw unaligned vs. Random orthogonal R_rand vs. Gate 3.5 canonicalized R_late^T.
    """
    t0 = time.time()
    A_ref: Dict[str, torch.Tensor] = weights_payload["A_ref"]
    B_raw: Dict[str, torch.Tensor] = weights_payload["B_raw"]
    B_rand: Dict[str, torch.Tensor] = weights_payload["B_rand"]
    B_canon: Dict[str, torch.Tensor] = weights_payload["B_canon"]

    # Always run lm_head_4096 first to measure per-window throughput on this Theta scale
    lm_keys = ["lm_head_4096"]
    attn_keys = sorted(k for k in A_ref.keys() if k.endswith("_attn_out"))
    ff_keys = sorted(k for k in A_ref.keys() if k.endswith("_ff_out"))

    per_tensor: Dict[str, Any] = {}
    t_lm0 = time.time()

    def _eval_one_matrix(key: str, do_decode: bool = True) -> Dict[str, Any]:
        hints = _role_hint_for_exp3a_key(key)
        mod_a = SingleMatrixModule(A_ref[key], param_name="weight")
        lape, lape_src = resolve_lape_for_module(pipeline, mod_a, role_hints=hints)
        enc_a = encode_module(pipeline, mod_a, lape=lape, batch_size=batch_size, role_hints=hints)

        cond_map = {"raw": B_raw[key], "random_ortho": B_rand[key], "gate35_canon": B_canon[key]}
        res: Dict[str, Any] = {
            "shape": list(A_ref[key].shape),
            "lape_source": lape_src.get("weight", "unknown"),
            "decoded": bool(do_decode),
        }
        for cname, mat_b in cond_map.items():
            mod_b = SingleMatrixModule(mat_b, param_name="weight")
            enc_b = encode_module(pipeline, mod_b, lape=lape, batch_size=batch_size, role_hints=hints)
            lat_dist = compute_latent_distance(enc_a, enc_b)
            entry: Dict[str, Any] = {
                "direct_weight": compute_state_dict_metrics(mod_a.state_dict(), mod_b.state_dict()),
                "theta_latent_vs_a": lat_dist,
            }
            if do_decode:
                dec_b = decode_module(pipeline, enc_b, lape=lape, description=None, batch_size=batch_size, role_hints=hints)
                entry["theta_recon_of_b"] = compute_state_dict_metrics(mod_b.state_dict(), dec_b)
            res[cname] = entry
            del mod_b, enc_b
        del mod_a, enc_a
        return res

    # 1) lm_head_4096 (always encoded & decoded)
    for k in lm_keys:
        per_tensor[k] = _eval_one_matrix(k, do_decode=True)
    lm_dt = time.time() - t_lm0
    lm_r = per_tensor["lm_head_4096"]
    print(
        f"[Exp 3A | {scale_tag} | lm_head_4096 ({lm_dt:.1f}s)] "
        f"lat_cos: raw={lm_r['raw']['theta_latent_vs_a']['latent_cosine_sim']:.4f} | "
        f"rand={lm_r['random_ortho']['theta_latent_vs_a']['latent_cosine_sim']:.4f} | "
        f"canon={lm_r['gate35_canon']['theta_latent_vs_a']['latent_cosine_sim']:.4f} | "
        f"pool128_cos: raw={lm_r['raw']['theta_latent_vs_a'].get('pooled_128d_cosine_sim', 0):.4f} -> "
        f"canon={lm_r['gate35_canon']['theta_latent_vs_a'].get('pooled_128d_cosine_sim', 0):.4f} | "
        f"recon_relL2: raw={lm_r['raw']['theta_recon_of_b']['relative_l2_error']:.4f} -> "
        f"canon={lm_r['gate35_canon']['theta_recon_of_b']['relative_l2_error']:.4f}",
        flush=True,
    )

    # Adaptive layer/decode budget so Theta-1B/3B finish cleanly within ~25 min total on T4
    if lm_dt > 25.0:
        keep_tags = ("L08_", "L10_", "L12_", "L14_", "L15_")
        attn_keys = [k for k in attn_keys if any(t in k for t in keep_tags)]
        ff_keys = [k for k in ff_keys if any(t in k for t in keep_tags)]
    decode_all_ff = lm_dt < 22.0
    # 2) Late-zone attn_out (encoded & decoded)
    for k in attn_keys:
        per_tensor[k] = _eval_one_matrix(k, do_decode=True)
    # 3) Late-zone ff_out (all selected layers encoded; decoded for all if fast else L08/L14/L15)
    for k in ff_keys:
        do_dec = decode_all_ff or any(tag in k for tag in ("L08_", "L14_", "L15_"))
        per_tensor[k] = _eval_one_matrix(k, do_decode=do_dec)

    def _agg(keys_sub: List[str]) -> Dict[str, Any]:
        out_agg: Dict[str, Any] = {}
        for cname in ("raw", "random_ortho", "gate35_canon"):
            lat_cos = [per_tensor[k][cname]["theta_latent_vs_a"]["latent_cosine_sim"] for k in keys_sub]
            lat_l2 = [per_tensor[k][cname]["theta_latent_vs_a"]["latent_l2"] for k in keys_sub]
            p_cos = [
                per_tensor[k][cname]["theta_latent_vs_a"]["pooled_128d_cosine_sim"]
                for k in keys_sub
                if "pooled_128d_cosine_sim" in per_tensor[k][cname]["theta_latent_vs_a"]
            ]
            p_l2 = [
                per_tensor[k][cname]["theta_latent_vs_a"]["pooled_128d_l2"]
                for k in keys_sub
                if "pooled_128d_l2" in per_tensor[k][cname]["theta_latent_vs_a"]
            ]
            rec_mse = [
                per_tensor[k][cname]["theta_recon_of_b"]["recon_mse"]
                for k in keys_sub
                if "theta_recon_of_b" in per_tensor[k][cname]
            ]
            rec_rl2 = [
                per_tensor[k][cname]["theta_recon_of_b"]["relative_l2_error"]
                for k in keys_sub
                if "theta_recon_of_b" in per_tensor[k][cname]
            ]
            out_agg[cname] = {
                "mean_latent_cosine_sim": round(sum(lat_cos) / max(len(lat_cos), 1), 6),
                "mean_latent_l2": round(sum(lat_l2) / max(len(lat_l2), 1), 4),
                "mean_pooled_128d_cosine_sim": round(sum(p_cos) / max(len(p_cos), 1), 6) if p_cos else None,
                "mean_pooled_128d_l2": round(sum(p_l2) / max(len(p_l2), 1), 4) if p_l2 else None,
                "mean_recon_mse": round(sum(rec_mse) / max(len(rec_mse), 1), 8) if rec_mse else None,
                "mean_recon_rel_l2": round(sum(rec_rl2) / max(len(rec_rl2), 1), 6) if rec_rl2 else None,
            }
        return out_agg

    summary = {
        "lm_head_4096": _agg(lm_keys),
        "late_attn_out_L8_15": _agg(attn_keys),
        "late_ff_out_L8_15": _agg(ff_keys),
        "all_late_zone": _agg(lm_keys + attn_keys + ff_keys),
    }
    print(
        f"[Exp 3A Summary | {scale_tag} | {time.time() - t0:.1f}s] "
        f"attn_out lat_cos: raw={summary['late_attn_out_L8_15']['raw']['mean_latent_cosine_sim']:.4f} | "
        f"rand={summary['late_attn_out_L8_15']['random_ortho']['mean_latent_cosine_sim']:.4f} | "
        f"canon={summary['late_attn_out_L8_15']['gate35_canon']['mean_latent_cosine_sim']:.4f} || "
        f"ff_out lat_cos: raw={summary['late_ff_out_L8_15']['raw']['mean_latent_cosine_sim']:.4f} | "
        f"rand={summary['late_ff_out_L8_15']['random_ortho']['mean_latent_cosine_sim']:.4f} | "
        f"canon={summary['late_ff_out_L8_15']['gate35_canon']['mean_latent_cosine_sim']:.4f}",
        flush=True,
    )
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "decode_all_ff": decode_all_ff,
        "summary": summary,
        "per_tensor": per_tensor,
    }


def _run_exp3b_and_3c_for_scale(
    pipeline: Any,
    plasmids_by_mode: Dict[str, Dict[str, Dict[int, nn.Module]]],
    target_rms: float,
    refine_steps: int,
    refine_step_size: float,
    interp_ts: List[float],
    batch_size: int,
    scale_tag: str,
    save_dir: Path,
) -> Dict[str, Any]:
    """
    Runs Exp 3B (plasmid encode-decode roundtrip + 10-step Bregman weight-reconstruction refinement)
    and Exp 3C (Theta latent interpolation & latent addition decoded to single fused cassettes),
    saving every decoded state_dict to disk for Phase 3 Host B evaluation.
    """
    t0 = time.time()
    scale_dir = save_dir / scale_tag
    scale_dir.mkdir(parents=True, exist_ok=True)

    exp3b_report: Dict[str, Any] = {}
    exp3c_report: Dict[str, Any] = {}

    for nm in ("oof_residual", "universal"):
        s1_bank = plasmids_by_mode[nm]["zorvix_nouns"]
        s2_bank = plasmids_by_mode[nm]["topic_sentences"]
        shared_scales, raw_rms = compute_shared_plasmid_rms_scales([s1_bank, s2_bank], target_rms=target_rms)

        exp3b_report[nm] = {
            "target_rms": target_rms,
            "raw_rms_by_param": raw_rms,
            "shared_scales": {k: round(v, 6) for k, v in shared_scales.items()},
            "skills": {},
        }

        encoded_raw_pair: Dict[str, Any] = {}
        encoded_ref_pair: Dict[str, Any] = {}
        mod_pair: Dict[str, LearnedPlasmidWeightsModule] = {}
        lape_shared: Optional[Dict[str, torch.Tensor]] = None
        hints_shared: Optional[Dict[str, str]] = None

        for skill_name, bank in (("zorvix_nouns", s1_bank), ("topic_sentences", s2_bank)):
            mod = LearnedPlasmidWeightsModule(bank, scale_factors=shared_scales)
            mod_pair[skill_name] = mod
            if lape_shared is None:
                hints_shared = mod.role_hints()
                lape_shared, lape_src = resolve_lape_for_module(pipeline, mod, role_hints=hints_shared)
                exp3b_report[nm]["lape_sources"] = lape_src

            orig_unscaled = mod.to_unscaled_param_dict()

            # 1) Raw encode-decode roundtrip
            t_enc = time.time()
            z_raw = encode_module(pipeline, mod, lape=lape_shared, batch_size=batch_size, role_hints=hints_shared)
            dec_raw_scaled = decode_module(
                pipeline, z_raw, lape=lape_shared, description=None, batch_size=batch_size, role_hints=hints_shared
            )
            m_raw_scaled = compute_state_dict_metrics(mod.state_dict(), dec_raw_scaled)
            m_raw_unscaled = compute_state_dict_metrics(orig_unscaled, mod.to_unscaled_param_dict(dec_raw_scaled))

            raw_ckpt = scale_dir / f"exp3b_{nm}_{skill_name}_raw.pt"
            torch.save(
                {
                    "decoded_module_sd": {k: v.detach().float().cpu() for k, v in dec_raw_scaled.items()},
                    "scale_factors": shared_scales,
                    "skill": skill_name,
                    "noise_mode": nm,
                    "variant": "raw_roundtrip",
                    "theta_scale": scale_tag,
                },
                raw_ckpt,
            )

            # 2) 10-step Bregman latent refinement (pure weight MSE, zero Host B data/labels/grads)
            z_ref, dec_ref_scaled, ref_log = refine_theta_latent_steps(
                pipeline=pipeline,
                encoded_init=z_raw,
                target_module=mod,
                lape=lape_shared,
                steps=refine_steps,
                step_size=refine_step_size,
                batch_size=batch_size,
                description=None,
                role_hints=hints_shared,
            )
            m_ref_scaled = compute_state_dict_metrics(mod.state_dict(), dec_ref_scaled)
            m_ref_unscaled = compute_state_dict_metrics(orig_unscaled, mod.to_unscaled_param_dict(dec_ref_scaled))

            ref_ckpt = scale_dir / f"exp3b_{nm}_{skill_name}_refined{refine_steps}.pt"
            torch.save(
                {
                    "decoded_module_sd": {k: v.detach().float().cpu() for k, v in dec_ref_scaled.items()},
                    "scale_factors": shared_scales,
                    "skill": skill_name,
                    "noise_mode": nm,
                    "variant": f"refined_{refine_steps}step",
                    "theta_scale": scale_tag,
                },
                ref_ckpt,
            )

            encoded_raw_pair[skill_name] = z_raw
            encoded_ref_pair[skill_name] = z_ref

            exp3b_report[nm]["skills"][skill_name] = {
                "num_learned_params": sum(p.numel() for p in mod.parameters()),
                "elapsed_sec": round(time.time() - t_enc, 2),
                "raw_roundtrip": {
                    "ckpt_path": str(raw_ckpt),
                    "scaled_weight_metrics": m_raw_scaled,
                    "unscaled_weight_metrics": m_raw_unscaled,
                },
                "refined_10step": {
                    "ckpt_path": str(ref_ckpt),
                    "scaled_weight_metrics": m_ref_scaled,
                    "unscaled_weight_metrics": m_ref_unscaled,
                    "refinement_log": ref_log,
                },
            }
            print(
                f"[Exp 3B | {scale_tag} | {nm:12s} | {skill_name:15s}] "
                f"raw relL2={m_raw_unscaled['relative_l2_error']:.4f} (cos={m_raw_unscaled['weight_cosine_sim']:.4f}) -> "
                f"ref{refine_steps}(step={ref_log['best_step']}) relL2={m_ref_unscaled['relative_l2_error']:.4f} "
                f"(cos={m_ref_unscaled['weight_cosine_sim']:.4f}, MSE_drop={ref_log['mse_reduction_pct']:+.1f}%)",
                flush=True,
            )

        # Complementary scale ablation on oof_residual zorvix_nouns (0.02 if primary is raw, else raw)
        if nm == "oof_residual":
            alt_rms: Optional[float] = 0.02 if (target_rms is None or target_rms <= 0.0) else None
            alt_label = "rms002_raw_roundtrip" if alt_rms is not None else "unnormalized_raw_roundtrip"
            alt_scales, _ = compute_shared_plasmid_rms_scales([s1_bank, s2_bank], target_rms=alt_rms)
            mod_alt = LearnedPlasmidWeightsModule(s1_bank, scale_factors=alt_scales)
            orig_alt_unscaled = mod_alt.to_unscaled_param_dict()
            z_alt = encode_module(pipeline, mod_alt, lape=lape_shared, batch_size=batch_size, role_hints=hints_shared)
            dec_alt = decode_module(
                pipeline, z_alt, lape=lape_shared, description=None, batch_size=batch_size, role_hints=hints_shared
            )
            m_alt = compute_state_dict_metrics(orig_alt_unscaled, mod_alt.to_unscaled_param_dict(dec_alt))
            alt_ckpt = scale_dir / f"exp3b_{nm}_zorvix_nouns_{alt_label}.pt"
            torch.save(
                {
                    "decoded_module_sd": {k: v.detach().float().cpu() for k, v in dec_alt.items()},
                    "scale_factors": alt_scales,
                    "skill": "zorvix_nouns",
                    "noise_mode": nm,
                    "variant": alt_label,
                    "theta_scale": scale_tag,
                },
                alt_ckpt,
            )
            exp3b_report[nm]["scale_ablation"] = {
                "skill": "zorvix_nouns",
                "alt_target_rms": alt_rms,
                "variant": alt_label,
                "ckpt_path": str(alt_ckpt),
                "unscaled_weight_metrics": m_alt,
            }
            print(
                f"[Exp 3B Scale Ablation ({alt_label}) | {scale_tag}] "
                f"relL2={m_alt['relative_l2_error']:.4f} (cos={m_alt['weight_cosine_sim']:.4f})",
                flush=True,
            )

        # Experiment 3C (primary oof_residual): Theta latent interpolation z(t) and latent addition z1 + z2
        if nm == "oof_residual":
            w1_unscaled = mod_pair["zorvix_nouns"].to_unscaled_param_dict()
            w2_unscaled = mod_pair["topic_sentences"].to_unscaled_param_dict()
            pair_lat_dist_raw = compute_latent_distance(encoded_raw_pair["zorvix_nouns"], encoded_raw_pair["topic_sentences"])
            pair_lat_dist_ref = compute_latent_distance(encoded_ref_pair["zorvix_nouns"], encoded_ref_pair["topic_sentences"])

            exp3c_report = {
                "noise_mode": nm,
                "pair_latent_distance_raw": pair_lat_dist_raw,
                "pair_latent_distance_refined": pair_lat_dist_ref,
                "sweeps": {},
            }

            for lat_source, z_pair in (("raw_latent", encoded_raw_pair), ("refined_latent", encoded_ref_pair)):
                z1 = z_pair["zorvix_nouns"]
                z2 = z_pair["topic_sentences"]
                entries: List[Dict[str, Any]] = []

                configs: List[Tuple[str, float, float, Any]] = []
                for t in interp_ts:
                    configs.append((f"interp_t{t:.2f}", 1.0 - float(t), float(t), interpolate_encoded(z1, z2, float(t))))
                configs.append(("latent_add_1.0_1.0", 1.0, 1.0, linear_combine_encoded(z1, z2, 1.0, 1.0)))

                for cname, b1, b2, z_mix in configs:
                    dec_mix_scaled = decode_module(
                        pipeline, z_mix, lape=lape_shared, description=None, batch_size=batch_size, role_hints=hints_shared
                    )
                    dec_mix_unscaled = mod_pair["zorvix_nouns"].to_unscaled_param_dict(dec_mix_scaled)

                    # Exact raw weight-space linear target b1*W1 + b2*W2
                    w_lin_target = {k: b1 * w1_unscaled[k] + b2 * w2_unscaled[k] for k in w1_unscaled}
                    m_vs_lin = compute_state_dict_metrics(w_lin_target, dec_mix_unscaled)
                    m_vs_s1 = compute_state_dict_metrics(w1_unscaled, dec_mix_unscaled)
                    m_vs_s2 = compute_state_dict_metrics(w2_unscaled, dec_mix_unscaled)

                    ckpt_p = scale_dir / f"exp3c_{lat_source}_{cname}.pt"
                    torch.save(
                        {
                            "decoded_module_sd": {k: v.detach().float().cpu() for k, v in dec_mix_scaled.items()},
                            "scale_factors": shared_scales,
                            "config": cname,
                            "beta_s1": b1,
                            "beta_s2": b2,
                            "latent_source": lat_source,
                            "theta_scale": scale_tag,
                        },
                        ckpt_p,
                    )
                    entries.append(
                        {
                            "config": cname,
                            "beta_s1": b1,
                            "beta_s2": b2,
                            "ckpt_path": str(ckpt_p),
                            "vs_linear_weight_target": m_vs_lin,
                            "cos_to_s1": m_vs_s1["weight_cosine_sim"],
                            "cos_to_s2": m_vs_s2["weight_cosine_sim"],
                        }
                    )
                exp3c_report["sweeps"][lat_source] = entries
                mid = next((e for e in entries if e["config"] == "interp_t0.50"), entries[0])
                add_e = next((e for e in entries if e["config"] == "latent_add_1.0_1.0"), entries[-1])
                print(
                    f"[Exp 3C Decode | {scale_tag} | {lat_source:14s}] "
                    f"t=0.50 vs_lin relL2={mid['vs_linear_weight_target']['relative_l2_error']:.4f} "
                    f"(cosS1={mid['cos_to_s1']:.3f}, cosS2={mid['cos_to_s2']:.3f}) | "
                    f"z1+z2 vs_lin relL2={add_e['vs_linear_weight_target']['relative_l2_error']:.4f} "
                    f"(cosS1={add_e['cos_to_s1']:.3f}, cosS2={add_e['cos_to_s2']:.3f})",
                    flush=True,
                )

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "exp3b": exp3b_report,
        "exp3c": exp3c_report,
    }


def _eval_single_plasmid_on_host_b(
    host_b_canon: nn.Module,
    tok_b: Any,
    plasmids: Dict[int, nn.Module],
    skill_name: str,
    test_rows: List[Dict[str, Any]],
    neutral_ctrl_prompts: List[str],
    layer_map: Dict[int, int],
    pmaps_in_pure_id: Dict[int, ProcrustesMap],
    pmaps_out_identity: Dict[int, ProcrustesMap],
    wikitext_chunks: List[torch.Tensor],
    base_b_ppl: float,
    alpha: float,
) -> Dict[str, Any]:
    labels = LABELS if skill_name == "zorvix_nouns" else TOPIC_LABELS
    with ZeroShotPlasmidGraft(
        host_model=host_b_canon,
        plasmids=plasmids,
        layer_map=layer_map,
        procrustes_maps=pmaps_in_pure_id,
        procrustes_maps_out=pmaps_out_identity,
        alpha=float(alpha),
        clamp_ratio=None,
    ) as graft:
        acc = float(evaluate_routing_accuracy(host_b_canon, tok_b, test_rows, labels=labels))
        ppl = float(evaluate_wikitext2_ppl(host_b_canon, tok_b, precomputed_chunks=wikitext_chunks))
        nt = evaluate_nontrigger_specificity(
            host_b_canon,
            tok_b,
            test_rows,
            neutral_ctrl_prompts,
            labels=labels,
        )
        rel_d = float(graft.mean_rel_delta())

    dppl = round(((ppl - base_b_ppl) / max(base_b_ppl, 1e-8)) * 100.0, 2)
    spur = float(nt["neutral_squad_spurious_label_top1_rate"])
    return {
        "alpha": float(alpha),
        "accuracy": round(acc, 4),
        "ppl": round(ppl, 4),
        "delta_ppl_pct": dppl,
        "squad_spurious": round(spur, 4),
        "mean_rel_delta": round(rel_d, 4),
        "pass_bar_50acc_8ppl_0spur": bool(acc > 0.50 and dppl < 8.0 and spur == 0.0),
    }


def _eval_dual_cassette_on_host_b(
    host_b_canon: nn.Module,
    tok_b: Any,
    plasmid_banks: List[Dict[int, nn.Module]],
    alphas: List[float],
    s1_te: List[Dict[str, Any]],
    s2_te: List[Dict[str, Any]],
    neutral_ctrl_prompts: List[str],
    layer_map: Dict[int, int],
    pmaps_in_pure_id: Dict[int, ProcrustesMap],
    pmaps_out_identity: Dict[int, ProcrustesMap],
    wikitext_chunks: List[torch.Tensor],
    base_b_ppl: float,
) -> Dict[str, Any]:
    with MultiPlasmidZeroShotGraft(
        host_model=host_b_canon,
        plasmid_banks=plasmid_banks,
        alphas=alphas,
        layer_map=layer_map,
        procrustes_maps=pmaps_in_pure_id,
        procrustes_maps_out=pmaps_out_identity,
        clamp_ratio=None,
    ) as graft:
        s1_acc = float(evaluate_routing_accuracy(host_b_canon, tok_b, s1_te, labels=LABELS))
        s2_acc = float(evaluate_routing_accuracy(host_b_canon, tok_b, s2_te, labels=TOPIC_LABELS))
        ppl = float(evaluate_wikitext2_ppl(host_b_canon, tok_b, precomputed_chunks=wikitext_chunks))
        nt1 = evaluate_nontrigger_specificity(
            host_b_canon, tok_b, s1_te, neutral_ctrl_prompts, labels=LABELS
        )
        nt2 = evaluate_nontrigger_specificity(
            host_b_canon, tok_b, s2_te, neutral_ctrl_prompts, labels=TOPIC_LABELS
        )
        rel_d = float(graft.mean_rel_delta())

    dppl = round(((ppl - base_b_ppl) / max(base_b_ppl, 1e-8)) * 100.0, 2)
    sp1 = float(nt1["neutral_squad_spurious_label_top1_rate"])
    sp2 = float(nt2["neutral_squad_spurious_label_top1_rate"])
    return {
        "alphas": [float(a) for a in alphas],
        "zorvix_nouns_acc": round(s1_acc, 4),
        "topic_sentences_acc": round(s2_acc, 4),
        "mean_dual_acc": round(0.5 * (s1_acc + s2_acc), 4),
        "min_dual_acc": round(min(s1_acc, s2_acc), 4),
        "ppl": round(ppl, 4),
        "delta_ppl_pct": dppl,
        "s1_squad_spurious": round(sp1, 4),
        "s2_squad_spurious": round(sp2, 4),
        "max_squad_spurious": round(max(sp1, sp2), 4),
        "mean_rel_delta": round(rel_d, 4),
    }


def main() -> None:
    t_total = time.time()
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    decoded_dir = work_dir / "decoded_plasmids"
    decoded_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Push 3 — Theta Bridge] run_id={run_id} | device={device} | scales={args.theta_models} | "
        f"target_rms={args.target_rms} | refine_steps={args.refine_steps}",
        flush=True,
    )

    # =========================================================================
    # Locate & Load Mounted Checkpoints (Zero Retraining!)
    # =========================================================================
    artifact_paths = locate_mounted_artifacts(args.plasmids_dir)
    for k, p in artifact_paths.items():
        print(f"[Mounted Artifact] {k} -> {p}", flush=True)

    canon_bundle = torch.load(
        artifact_paths["canonicalization_bundle_dclm_c4.pt"], map_location="cpu", weights_only=False
    )

    plasmids_by_mode: Dict[str, Dict[str, Dict[int, nn.Module]]] = {"oof_residual": {}, "universal": {}}
    plasmid_meta: Dict[str, Dict[str, Any]] = {"oof_residual": {}, "universal": {}}
    for nm in ("oof_residual", "universal"):
        b1, m1 = load_robust_plasmid_bank(artifact_paths[f"zorvix_nouns_l14_15_p2_{nm}.pt"], map_location="cpu")
        b2, m2 = load_robust_plasmid_bank(artifact_paths[f"topic_sentences_l14_15_p2_{nm}.pt"], map_location="cpu")
        plasmids_by_mode[nm]["zorvix_nouns"] = b1
        plasmids_by_mode[nm]["topic_sentences"] = b2
        plasmid_meta[nm]["zorvix_nouns"] = m1
        plasmid_meta[nm]["topic_sentences"] = m2

    wiener_shared_check = {
        nm: _verify_shared_wiener_buffers(
            plasmids_by_mode[nm]["zorvix_nouns"], plasmids_by_mode[nm]["topic_sentences"]
        )
        for nm in ("oof_residual", "universal")
    }
    print(f"[Wiener Buffer Identity Verified] {wiener_shared_check}", flush=True)

    # =========================================================================
    # PHASE 1: CPU Weight Extraction for Exp 3A (Zero Theta VRAM)
    # =========================================================================
    exp3a_weights_path, phase1_meta = run_phase1_extract_weights(
        canon_bundle=canon_bundle,
        lm_head_rows=args.lm_head_rows,
        seed=args.seed,
        work_dir=work_dir,
    )
    weights_payload = torch.load(exp3a_weights_path, map_location="cpu", weights_only=False)

    # =========================================================================
    # PHASE 2: Theta Scaling Ladder ONLY (200M -> 1B -> 3B, Zero LLM VRAM)
    # =========================================================================
    print("\n=== PHASE 2: Theta Scaling Ladder (Strict Single-Model VRAM Sequencing) ===", flush=True)
    theta_scales_report: Dict[str, Any] = {}
    loaded_scales: List[str] = []

    for model_id in args.theta_models:
        stag = _scale_tag(model_id)
        _free_gpu()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(f"\n--- Loading {model_id} ({_gpu_mem_str()}) ---", flush=True)
        t_m0 = time.time()
        try:
            pipe = load_theta_pipeline(
                model_id=model_id,
                device=device,
                fallback_model_id=None,
            )
            print(
                f"[Loaded {model_id}] dtype={getattr(pipe, '_loaded_dtype', 'unknown')} | "
                f"elapsed={time.time() - t_m0:.1f}s | {_gpu_mem_str()}",
                flush=True,
            )
            exp3a_out = _run_exp3a_for_scale(
                pipeline=pipe,
                weights_payload=weights_payload,
                batch_size=args.theta_batch_size,
                scale_tag=stag,
            )
            exp3bc_out = _run_exp3b_and_3c_for_scale(
                pipeline=pipe,
                plasmids_by_mode=plasmids_by_mode,
                target_rms=args.target_rms,
                refine_steps=args.refine_steps,
                refine_step_size=args.refine_step_size,
                interp_ts=list(args.interp_ts),
                batch_size=args.theta_batch_size,
                scale_tag=stag,
                save_dir=decoded_dir,
            )
            theta_scales_report[stag] = {
                "model_id": model_id,
                "status": "OK",
                "loaded_dtype": getattr(pipe, "_loaded_dtype", "unknown"),
                "peak_vram": _gpu_mem_str(),
                "total_scale_elapsed_sec": round(time.time() - t_m0, 2),
                "exp3a_symmetry": exp3a_out,
                "exp3b_roundtrip": exp3bc_out["exp3b"],
                "exp3c_latent_decode": exp3bc_out["exp3c"],
            }
            loaded_scales.append(stag)
            del pipe
            _free_gpu()
            print(f"[Freed {model_id}] {_gpu_mem_str()}", flush=True)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[WARN] Theta scale {model_id} failed ({err_msg}); cleaning GPU and continuing.", flush=True)
            traceback.print_exc()
            theta_scales_report[stag] = {
                "model_id": model_id,
                "status": "FAILED",
                "error": err_msg,
                "peak_vram": _gpu_mem_str(),
            }
            _free_gpu()

    del weights_payload
    _free_gpu()
    assert loaded_scales, "All Theta models failed to load!"

    # =========================================================================
    # PHASE 3: Frozen CanonPureID C4-1B Evaluation ONLY (Zero Theta VRAM)
    # =========================================================================
    print(f"\n=== PHASE 3: Frozen CanonPureID C4-1B Evaluation ({_gpu_mem_str()}) ===", flush=True)
    t_p3 = time.time()
    model_b_id = str(canon_bundle["model_b"])
    rev_b = canon_bundle.get("revision_b") or None
    split_layer = int(canon_bundle["split_layer"])
    layer_map = {int(k): int(v) for k, v in canon_bundle["layer_map"].items()}
    R_late = canon_bundle["R_late"].detach().float().cpu()
    rho_by_layer = {int(k): float(v) for k, v in canon_bundle["rho_by_layer"].items()}

    tok_b = AutoTokenizer.from_pretrained(model_b_id, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    _, s1_te = build_procedural_dataset(seed=args.seed)
    _, s2_te = build_topic_sentences_dataset(seed=args.seed)
    _, val_anchors = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
        anchor_style=args.anchor_style,
    )
    neutral_ctrl_prompts = val_anchors[:128]
    wikitext_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)

    host_b_canon = load_causal_lm(model_b_id, dtype=dtype, revision=rev_b).to(device).eval()
    norm_type = detect_norm_type(host_b_canon)
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(host_b_canon)
    d_model = get_hidden_size(host_b_canon)
    fold_late_zone_canonicalization(host_b_canon, R_late=R_late.T, split_layer=split_layer, apply_rmsnorm_fold=False)

    pmaps_in_pure_id: Dict[int, ProcrustesMap] = {}
    pmaps_out_identity: Dict[int, ProcrustesMap] = {}
    for l_raw, pm_d in canon_bundle["pmaps_in_pure_id"].items():
        l = int(l_raw)
        pmaps_in_pure_id[l] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32),
            s=float(pm_d["s"]),
            mu_A=pm_d["mu_A"].detach().float().cpu(),
            mu_B=pm_d["mu_B"].detach().float().cpu(),
        )
        pmaps_out_identity[l] = ProcrustesMap(
            R=torch.eye(d_model, dtype=torch.float32),
            s=float(rho_by_layer[l]),
            mu_A=torch.zeros(d_model, dtype=torch.float32),
            mu_B=torch.zeros(d_model, dtype=torch.float32),
        )

    base_b_ppl = float(evaluate_wikitext2_ppl(host_b_canon, tok_b, precomputed_chunks=wikitext_chunks))
    base_b_accs = {
        "zorvix_nouns": round(float(evaluate_routing_accuracy(host_b_canon, tok_b, s1_te, labels=LABELS)), 4),
        "topic_sentences": round(float(evaluate_routing_accuracy(host_b_canon, tok_b, s2_te, labels=TOPIC_LABELS)), 4),
    }
    print(f"[CanonPureID Host B Base] PPL={base_b_ppl:.4f} | accs={base_b_accs}", flush=True)

    # Sanity check: unencoded mounted single-skill & parallel co-grafting baselines
    mounted_baselines: Dict[str, Any] = {}
    for nm in ("oof_residual", "universal"):
        s1_b = plasmids_by_mode[nm]["zorvix_nouns"]
        s2_b = plasmids_by_mode[nm]["topic_sentences"]
        mounted_baselines[nm] = {
            "s1_only": [
                _eval_single_plasmid_on_host_b(
                    host_b_canon, tok_b, s1_b, "zorvix_nouns", s1_te, neutral_ctrl_prompts,
                    layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl, a,
                )
                for a in args.alphas
            ],
            "s2_only": [
                _eval_single_plasmid_on_host_b(
                    host_b_canon, tok_b, s2_b, "topic_sentences", s2_te, neutral_ctrl_prompts,
                    layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl, a,
                )
                for a in args.alphas
            ],
            "parallel_cograft_T1_plus_T2": [
                _eval_dual_cassette_on_host_b(
                    host_b_canon, tok_b, [s1_b, s2_b], [a, a], s1_te, s2_te, neutral_ctrl_prompts,
                    layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl,
                )
                for a in args.alphas
            ],
        }
        co0 = mounted_baselines[nm]["parallel_cograft_T1_plus_T2"][0]
        print(
            f"[Mounted Baseline {nm:12s}] S1(a=1.0)={mounted_baselines[nm]['s1_only'][0]['accuracy']:.4f} | "
            f"S2(a=1.0)={mounted_baselines[nm]['s2_only'][0]['accuracy']:.4f} | "
            f"Parallel(T1+T2,a=1.0)={co0['zorvix_nouns_acc']:.4f}/{co0['topic_sentences_acc']:.4f} "
            f"(dPPL={co0['delta_ppl_pct']:+.2f}%, spur={co0['max_squad_spurious']:.3f})",
            flush=True,
        )

    # --- Evaluate Experiment 3B Decoded Plasmids across ALL loaded Theta scales ---
    print("\n--- Evaluating Exp 3B Decoded Plasmids on Frozen CanonPureID Host B ---", flush=True)
    exp3b_host_eval: Dict[str, Any] = {}
    scale_fidelity_scores: Dict[str, float] = {}

    for stag in loaded_scales:
        exp3b_host_eval[stag] = {}
        s_rep = theta_scales_report[stag]["exp3b_roundtrip"]
        acc_scores_for_scale: List[float] = []

        for nm in ("oof_residual", "universal"):
            exp3b_host_eval[stag][nm] = {"skills": {}}
            for skill_name, te_rows in (("zorvix_nouns", s1_te), ("topic_sentences", s2_te)):
                template_bank = plasmids_by_mode[nm][skill_name]
                sk_info = s_rep[nm]["skills"][skill_name]
                exp3b_host_eval[stag][nm]["skills"][skill_name] = {}

                for variant in ("raw_roundtrip", "refined_10step"):
                    ckpt = torch.load(sk_info[variant]["ckpt_path"], map_location="cpu", weights_only=False)
                    rebuilt = reconstruct_wiener_plasmid_bank(
                        template_bank, ckpt["decoded_module_sd"], ckpt["scale_factors"]
                    )
                    eval_rows = [
                        _eval_single_plasmid_on_host_b(
                            host_b_canon, tok_b, rebuilt, skill_name, te_rows, neutral_ctrl_prompts,
                            layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl, a,
                        )
                        for a in args.alphas
                    ]
                    best_row = max(
                        eval_rows,
                        key=lambda r: (
                            1 if (r["delta_ppl_pct"] < 8.0 and r["squad_spurious"] == 0.0) else 0,
                            r["accuracy"],
                        ),
                    )
                    w_m = sk_info[variant]["unscaled_weight_metrics"]
                    exp3b_host_eval[stag][nm]["skills"][skill_name][variant] = {
                        "weight_relative_l2_error": w_m["relative_l2_error"],
                        "weight_recon_mse": w_m["recon_mse"],
                        "weight_cosine_sim": w_m["weight_cosine_sim"],
                        "by_alpha": eval_rows,
                        "best": best_row,
                    }
                    if nm == "oof_residual":
                        acc_scores_for_scale.append(best_row["accuracy"])
                    print(
                        f"[Exp 3B HostB | {stag:10s} | {nm:12s} | {skill_name:15s} | {variant:14s}] "
                        f"w_relL2={w_m['relative_l2_error']:.4f} | best_acc={best_row['accuracy']:.4f} "
                        f"(a={best_row['alpha']:.2f}, dPPL={best_row['delta_ppl_pct']:+.2f}%, "
                        f"spur={best_row['squad_spurious']:.3f}, pass={best_row['pass_bar_50acc_8ppl_0spur']})",
                        flush=True,
                    )

            # Evaluate complementary scale ablation for oof_residual
            if nm == "oof_residual" and "scale_ablation" in s_rep[nm]:
                ab = s_rep[nm]["scale_ablation"]
                ckpt_ab = torch.load(ab["ckpt_path"], map_location="cpu", weights_only=False)
                rebuilt_ab = reconstruct_wiener_plasmid_bank(
                    plasmids_by_mode[nm]["zorvix_nouns"], ckpt_ab["decoded_module_sd"], ckpt_ab["scale_factors"]
                )
                ab_eval = _eval_single_plasmid_on_host_b(
                    host_b_canon, tok_b, rebuilt_ab, "zorvix_nouns", s1_te, neutral_ctrl_prompts,
                    layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl, 1.0,
                )
                exp3b_host_eval[stag][nm]["scale_ablation"] = {
                    "variant": ab["variant"],
                    "alt_target_rms": ab["alt_target_rms"],
                    "weight_relative_l2_error": ab["unscaled_weight_metrics"]["relative_l2_error"],
                    "weight_cosine_sim": ab["unscaled_weight_metrics"]["weight_cosine_sim"],
                    "host_b_a1_00": ab_eval,
                }
                print(
                    f"[Exp 3B Scale-Ablation ({ab['variant']}) HostB | {stag:10s}] "
                    f"w_relL2={ab['unscaled_weight_metrics']['relative_l2_error']:.4f} | "
                    f"acc={ab_eval['accuracy']:.4f} | dPPL={ab_eval['delta_ppl_pct']:+.2f}%",
                    flush=True,
                )

        scale_fidelity_scores[stag] = sum(acc_scores_for_scale) / max(len(acc_scores_for_scale), 1)

    best_scale_for_3c = max(loaded_scales, key=lambda s: (scale_fidelity_scores[s], loaded_scales.index(s)))
    print(
        f"\n--- Evaluating Exp 3C Composition (Best Theta Scale: {best_scale_for_3c} "
        f"mean_oof_acc={scale_fidelity_scores[best_scale_for_3c]:.4f}) ---",
        flush=True,
    )

    # --- Exp 3C Mandatory Baseline 1: Raw Weight-Space Interpolation (1-t)*W1 + t*W2 and W1 + W2 ---
    s1_oof = plasmids_by_mode["oof_residual"]["zorvix_nouns"]
    s2_oof = plasmids_by_mode["oof_residual"]["topic_sentences"]
    raw_weight_interp_eval: List[Dict[str, Any]] = []
    raw_configs: List[Tuple[str, float, float, Dict[int, nn.Module]]] = []
    for t in args.interp_ts:
        raw_configs.append((f"raw_weight_t{t:.2f}", 1.0 - float(t), float(t), interpolate_plasmid_weights_raw(s1_oof, s2_oof, float(t))))
    raw_configs.append(("raw_weight_add_1.0_1.0", 1.0, 1.0, linear_combine_plasmid_weights_raw(s1_oof, s2_oof, 1.0, 1.0)))

    for cname, b1, b2, fused_bank in raw_configs:
        by_a = [
            _eval_dual_cassette_on_host_b(
                host_b_canon, tok_b, [fused_bank], [a], s1_te, s2_te, neutral_ctrl_prompts,
                layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl,
            )
            for a in args.alphas
        ]
        best_a = max(by_a, key=lambda r: (1 if (r["delta_ppl_pct"] < 8.0 and r["max_squad_spurious"] <= 0.02) else 0, r["min_dual_acc"], r["mean_dual_acc"]))
        raw_weight_interp_eval.append({"config": cname, "beta_s1": b1, "beta_s2": b2, "by_alpha": by_a, "best": best_a})
        print(
            f"[Exp 3C Raw-Weight | {cname:22s}] zorvix={best_a['zorvix_nouns_acc']:.4f} | "
            f"topic={best_a['topic_sentences_acc']:.4f} | mean={best_a['mean_dual_acc']:.4f} | "
            f"min={best_a['min_dual_acc']:.4f} | dPPL={best_a['delta_ppl_pct']:+.2f}% | "
            f"spur={best_a['max_squad_spurious']:.3f}",
            flush=True,
        )

    # --- Exp 3C Theta Latent Composition (Best scale, plus runner-up if 3B & 1B both loaded) ---
    scales_to_eval_3c = [best_scale_for_3c]
    for cand in reversed(loaded_scales):
        if cand not in scales_to_eval_3c and len(scales_to_eval_3c) < 2:
            scales_to_eval_3c.append(cand)

    theta_latent_comp_eval: Dict[str, Any] = {}
    for stag in scales_to_eval_3c:
        theta_latent_comp_eval[stag] = {}
        c_rep = theta_scales_report[stag]["exp3c_latent_decode"]
        for lat_source in ("raw_latent", "refined_latent"):
            rows_out: List[Dict[str, Any]] = []
            for entry in c_rep["sweeps"][lat_source]:
                ckpt = torch.load(entry["ckpt_path"], map_location="cpu", weights_only=False)
                fused_theta_bank = reconstruct_wiener_plasmid_bank(
                    s1_oof, ckpt["decoded_module_sd"], ckpt["scale_factors"]
                )
                by_a = [
                    _eval_dual_cassette_on_host_b(
                        host_b_canon, tok_b, [fused_theta_bank], [a], s1_te, s2_te, neutral_ctrl_prompts,
                        layer_map, pmaps_in_pure_id, pmaps_out_identity, wikitext_chunks, base_b_ppl,
                    )
                    for a in args.alphas
                ]
                best_a = max(
                    by_a,
                    key=lambda r: (
                        1 if (r["delta_ppl_pct"] < 8.0 and r["max_squad_spurious"] <= 0.02) else 0,
                        r["min_dual_acc"],
                        r["mean_dual_acc"],
                    ),
                )
                rows_out.append(
                    {
                        "config": entry["config"],
                        "beta_s1": entry["beta_s1"],
                        "beta_s2": entry["beta_s2"],
                        "vs_linear_weight_rel_l2": entry["vs_linear_weight_target"]["relative_l2_error"],
                        "cos_to_s1": entry["cos_to_s1"],
                        "cos_to_s2": entry["cos_to_s2"],
                        "by_alpha": by_a,
                        "best": best_a,
                    }
                )
                print(
                    f"[Exp 3C Theta {stag:10s} | {lat_source:14s} | {entry['config']:18s}] "
                    f"zorvix={best_a['zorvix_nouns_acc']:.4f} | topic={best_a['topic_sentences_acc']:.4f} | "
                    f"mean={best_a['mean_dual_acc']:.4f} | min={best_a['min_dual_acc']:.4f} | "
                    f"dPPL={best_a['delta_ppl_pct']:+.2f}% | spur={best_a['max_squad_spurious']:.3f}",
                    flush=True,
                )
            theta_latent_comp_eval[stag][lat_source] = rows_out

    # =========================================================================
    # Compute Structured Verdicts across Exp 3A, 3B, 3C
    # =========================================================================
    best_3a_scale = loaded_scales[-1]
    s3a_lm = theta_scales_report[best_3a_scale]["exp3a_symmetry"]["summary"]["lm_head_4096"]
    exp3a_canon_beats_rand = bool(
        s3a_lm["gate35_canon"]["mean_latent_cosine_sim"] > s3a_lm["random_ortho"]["mean_latent_cosine_sim"] + 0.05
    )
    exp3a_canon_beats_raw = bool(
        s3a_lm["gate35_canon"]["mean_latent_cosine_sim"] > s3a_lm["raw"]["mean_latent_cosine_sim"]
    )

    exp3b_best_s1 = exp3b_host_eval[best_scale_for_3c]["oof_residual"]["skills"]["zorvix_nouns"]["refined_10step"]["best"]
    exp3b_best_s2 = exp3b_host_eval[best_scale_for_3c]["oof_residual"]["skills"]["topic_sentences"]["refined_10step"]["best"]
    exp3b_pass = bool(exp3b_best_s1["pass_bar_50acc_8ppl_0spur"] and exp3b_best_s2["pass_bar_50acc_8ppl_0spur"])

    # Best dual-skill composition point across Theta latent vs raw weight interpolation vs parallel T1+T2
    raw_dual_candidates = [r for r in raw_weight_interp_eval if r["beta_s1"] > 0 and r["beta_s2"] > 0]
    best_raw_dual = max(raw_dual_candidates, key=lambda r: (r["best"]["min_dual_acc"], r["best"]["mean_dual_acc"]))

    theta_dual_candidates: List[Dict[str, Any]] = []
    for stag, src_map in theta_latent_comp_eval.items():
        for lsrc, rows in src_map.items():
            for r in rows:
                if r["beta_s1"] > 0 and r["beta_s2"] > 0:
                    theta_dual_candidates.append({"theta_scale": stag, "latent_source": lsrc, **r})
    best_theta_dual = max(theta_dual_candidates, key=lambda r: (r["best"]["min_dual_acc"], r["best"]["mean_dual_acc"]))

    best_parallel_dual = max(
        mounted_baselines["oof_residual"]["parallel_cograft_T1_plus_T2"],
        key=lambda r: (1 if r["delta_ppl_pct"] < 8.0 else 0, r["min_dual_acc"], r["mean_dual_acc"]),
    )

    verdict = {
        "loaded_theta_scales": loaded_scales,
        "best_theta_scale_3b": best_scale_for_3c,
        "exp3a_lm_head_canon_beats_random_ortho": exp3a_canon_beats_rand,
        "exp3a_lm_head_canon_beats_raw_shared_init": exp3a_canon_beats_raw,
        "exp3b_roundtrip_both_skills_pass_50acc_8ppl_0spur": exp3b_pass,
        "exp3b_best_s1_oof_refined": exp3b_best_s1,
        "exp3b_best_s2_oof_refined": exp3b_best_s2,
        "exp3c_best_theta_fused_dual": {
            "theta_scale": best_theta_dual["theta_scale"],
            "latent_source": best_theta_dual["latent_source"],
            "config": best_theta_dual["config"],
            **best_theta_dual["best"],
        },
        "exp3c_best_raw_weight_fused_dual": {
            "config": best_raw_dual["config"],
            **best_raw_dual["best"],
        },
        "exp3c_parallel_cograft_reference": best_parallel_dual,
        "exp3c_theta_beats_raw_weight_interp": bool(
            best_theta_dual["best"]["mean_dual_acc"] > best_raw_dual["best"]["mean_dual_acc"] + 0.01
        ),
    }

    report = {
        "run_id": run_id,
        "experiment": "push3_theta_bridge",
        "elapsed_total_sec": round(time.time() - t_total, 2),
        "phase3_elapsed_sec": round(time.time() - t_p3, 2),
        "config": {
            "theta_models": args.theta_models,
            "target_rms": args.target_rms,
            "refine_steps": args.refine_steps,
            "refine_step_size": args.refine_step_size,
            "alphas": args.alphas,
            "interp_ts": args.interp_ts,
            "lm_head_rows": args.lm_head_rows,
            "seed": args.seed,
            "mounted_artifacts": {k: str(v) for k, v in artifact_paths.items()},
        },
        "wiener_buffer_identity_check": wiener_shared_check,
        "plasmid_checkpoint_metadata": plasmid_meta,
        "phase1_weight_extraction": phase1_meta,
        "phase2_theta_scales": theta_scales_report,
        "phase3_host_b_evaluation": {
            "base_b_ppl": round(base_b_ppl, 4),
            "base_b_accs": base_b_accs,
            "mounted_unencoded_baselines": mounted_baselines,
            "exp3b_decoded_plasmids": exp3b_host_eval,
            "exp3c_raw_weight_interpolation_baseline": raw_weight_interp_eval,
            "exp3c_theta_latent_composition": theta_latent_comp_eval,
        },
        "verdict": verdict,
    }

    out_path = save_json_artifact(report, Path(args.results_dir) / f"theta_push3_{run_id}.json")
    print(f"\n[Push 3 COMPLETE in {time.time() - t_total:.1f}s] Saved report to {out_path}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
