from __future__ import annotations

import argparse
import copy
import gc
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.anchors import harvest_dual_residual_states, load_anchor_prompts
from src.canonicalize import (
    detect_norm_type,
    fold_rmsnorm_gains,
    get_transformer_blocks,
    is_hf_olmo,
    load_causal_lm,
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
from src.gate3_procrustes import (
    ProcrustesMap,
    build_proportional_layer_map,
    evaluate_outer_gauge_weight_alignment,
    fit_centered_orthogonal_procrustes,
    fit_origin_fixed_procrustes,
    mean_center_rows,
    rms_normalize_rows,
    run_gate3_diagnostics,
)
from src.gate4_plasmid import (
    evaluate_nontrigger_specificity,
    harvest_mlp_output_median_rms,
    harvest_per_prompt_mlp_deltas,
    run_direct_delta_alphaedit,
    run_sequential_multiskill_alphaedit,
)
from src.synthetic_skill import build_secondary_procedural_dataset, build_task_dataset
from src.theta_bridge import (
    DenseDeltaBankModule,
    SingleMatrixModule,
    compute_delta_bank_rms,
    compute_latent_distance,
    compute_state_dict_metrics,
    decode_module,
    encode_module,
    evaluate_t2_theta_kill_gate,
    flatten_encoded_latent,
    interpolate_encoded,
    linear_combine_encoded,
    load_theta_pipeline,
    mean_pool_latent_128d,
    pack_deltas_to_svd_cassette,
    pack_pair_to_shared_basis_svd_cassettes,
    resolve_lape_for_module,
    scale_delta_bank,
    unpack_dense_bank_to_deltas,
    unpack_shared_basis_svd_to_deltas,
    unpack_svd_cassette_to_deltas,
)
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Theta-3B/1B Strictly VRAM-Separated Experiments T1 (Outer-Gauge Canonicalization) & T2 (Latent Skill-Cassette Roundtrip & Composition)"
    )
    p.add_argument("--theta_model", type=str, default="weightspacelabs/theta-3B")
    p.add_argument("--theta_fallback", type=str, default="weightspacelabs/theta-1B")
    p.add_argument("--theta_batch_size", type=int, default=2)
    p.add_argument("--svd_rank", type=int, default=32)
    p.add_argument("--target_rms", type=float, default=0.02, help="Pretrained-matched RMS target for RMS-normalized Theta encoding")
    p.add_argument("--t1_embed_rows", type=int, default=4096)
    p.add_argument("--t1_lm_head_chunk_rows", type=int, default=4096)
    p.add_argument("--n_train_anchors", type=int, default=2500)
    p.add_argument("--n_val_anchors", type=int, default=300)
    p.add_argument("--wikitext_chunks", type=int, default=16)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument("--donor_epochs", type=int, default=6)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--work_dir", type=str, default="/tmp/platonic_theta_t1_t2_work")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--skip_t1", action="store_true")
    p.add_argument("--skip_t2_tier2", action="store_true")
    p.add_argument("--keep_work_dir", action="store_true")
    return p.parse_args()


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _extract_outer_weights(model: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if is_hf_olmo(model):
        tr = model.model.transformer
        e_w = tr.wte.weight.detach().cpu().float().clone()
        h_mod = getattr(tr, "ff_out", None)
        h_w = h_mod.weight.detach().cpu().float().clone() if h_mod is not None else e_w.clone()
        return e_w, h_w
    e_w = model.model.embed_tokens.weight.detach().cpu().float().clone()
    h_w = model.lm_head.weight.detach().cpu().float().clone()
    return e_w, h_w


def _get_lm_head_param(model: Any) -> torch.nn.Parameter:
    if is_hf_olmo(model):
        return model.model.transformer.ff_out.weight
    return model.lm_head.weight


def _get_down_proj_param(block: Any) -> torch.nn.Parameter:
    return block.mlp.down_proj.weight if hasattr(block, "mlp") else block.ff_out.weight


@torch.no_grad()
def _row_retrieval_metrics(src: torch.Tensor, tgt: torch.Tensor) -> Dict[str, float]:
    """Computes mean row cosine, MSE, relative L2, and exact top-1 nearest-neighbor retrieval."""
    a = src.detach().float().cpu()
    b = tgt.detach().float().cpu()
    n = min(a.size(0), b.size(0))
    a, b = a[:n], b[:n]
    diff = a - b
    mse = float(diff.pow(2).mean().item())
    rel_l2 = float(diff.norm(p="fro").item() / max(b.norm(p="fro").item(), 1e-12))
    mean_cos = float(F.cosine_similarity(a, b, dim=-1).mean().item())

    # Chunked retrieval matmul so large N (e.g. 4096) stays fast and low-memory
    a_n = F.normalize(a, dim=-1)
    b_n = F.normalize(b, dim=-1)
    correct = 0
    step = 1024
    for i in range(0, n, step):
        sim = a_n[i : i + step] @ b_n.T
        preds = sim.argmax(dim=-1)
        targets = torch.arange(i, min(i + step, n), dtype=torch.long)
        correct += int((preds == targets).sum().item())
    return {
        "n_rows": int(n),
        "mse": round(mse, 8),
        "relative_l2": round(rel_l2, 6),
        "mean_row_cos": round(mean_cos, 6),
        "top1_vocab_retrieval": round(correct / max(n, 1), 6),
    }


def _delta_bank_metrics(ref: Dict[int, torch.Tensor], rec: Dict[int, torch.Tensor]) -> Dict[str, Any]:
    ref_sd = {f"L{l}": v for l, v in ref.items()}
    rec_sd = {f"L{l}": v for l, v in rec.items()}
    return compute_state_dict_metrics(ref_sd, rec_sd)


@torch.no_grad()
def _eval_delta_bank_on_host(
    host_model: Any,
    tokenizer: Any,
    deltas: Dict[int, torch.Tensor],
    zorvix_rows: List[Dict[str, str]],
    wikitext_chunks: List[torch.Tensor],
    base_ppl: float,
    neutral_prompts: List[str],
    kaldor_rows: Optional[List[Dict[str, str]]] = None,
    run_nontrigger: bool = True,
) -> Dict[str, Any]:
    """Temporarily adds `deltas[lb]` into Host B's down_proj/ff_out, evaluates, and restores weights."""
    blocks = get_transformer_blocks(host_model)
    layers = sorted(deltas.keys())
    orig = {lb: _get_down_proj_param(blocks[lb]).data.detach().clone() for lb in layers}
    try:
        for lb in layers:
            wp = _get_down_proj_param(blocks[lb])
            wp.data.copy_(orig[lb] + deltas[lb].to(device=wp.device, dtype=wp.dtype))
        z_acc = float(evaluate_routing_accuracy(host_model, tokenizer, zorvix_rows))
        k_acc = float(evaluate_routing_accuracy(host_model, tokenizer, kaldor_rows)) if kaldor_rows is not None else None
        ppl = float(evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=wikitext_chunks))
        delta_ppl_pct = ((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0
        nt = (
            evaluate_nontrigger_specificity(
                model=host_model,
                tokenizer=tokenizer,
                eval_rows=zorvix_rows,
                neutral_prompts=neutral_prompts,
            )
            if run_nontrigger
            else None
        )
    finally:
        for lb in layers:
            _get_down_proj_param(blocks[lb]).data.copy_(orig[lb])

    out: Dict[str, Any] = {
        "zorvix_acc": round(z_acc, 4),
        "ppl": round(ppl, 4),
        "delta_ppl_pct": round(delta_ppl_pct, 2),
    }
    if k_acc is not None:
        out["kaldor_acc"] = round(k_acc, 4)
        out["mean_dual_acc"] = round(0.5 * (z_acc + k_acc), 4)
    if nt is not None:
        out["nontrigger"] = nt
    return out


@torch.no_grad()
def _eval_lm_head_ppl(
    host_model: Any,
    tokenizer: Any,
    new_lm_head: torch.Tensor,
    wikitext_chunks: List[torch.Tensor],
    base_ppl: float,
) -> Dict[str, Any]:
    wp = _get_lm_head_param(host_model)
    orig = wp.data.detach().clone()
    try:
        wp.data.copy_(new_lm_head.to(device=wp.device, dtype=wp.dtype))
        ppl = float(evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=wikitext_chunks))
    finally:
        wp.data.copy_(orig)
    delta_pct = ((ppl - base_ppl) / max(base_ppl, 1e-8)) * 100.0
    return {
        "ppl": round(ppl, 4),
        "delta_ppl_pct": round(delta_pct, 2),
    }


def _phase1_harvest_and_compile(args: argparse.Namespace, device: str, dtype: torch.dtype, work_dir: Path) -> Dict[str, Any]:
    """
    Phase 1 (LLMs ONLY, zero Theta VRAM):
      - Harvests T1 outer-gauge matrices (DataDecide-dclm-1B seed-default vs seed-large-aux-2)
      - Compiles & evaluates pre-Theta baselines + Controls (a) & (c) for T2 Tier 1A (L10-13 [ZORVIX] + [KALDOR])
      - Compiles & evaluates pre-Theta baselines for T2 Tier 2 (SmolLM2-1.7B -> TinyLlama-1.1B L20-23 -> B 18-21)
    """
    t0 = time.time()
    print("\n================ PHASE 1: LLM HARVEST & ALPHAEDIT COMPILATION ================", flush=True)

    train_anchors, val_anchors = load_anchor_prompts(
        n_train=args.n_train_anchors,
        n_val=args.n_val_anchors,
        seed=args.seed,
        anchor_style="content_prefix",
    )
    neutral_prompts, _ = load_anchor_prompts(
        n_train=96,
        n_val=16,
        seed=args.seed + 11,
        anchor_style="content_prefix",
    )
    z_train, z_test = build_task_dataset("procedural", seed=args.seed)
    k_train, k_test = build_secondary_procedural_dataset(seed=args.seed)
    z_train_prompts = [r["prompt"] for r in z_train]
    k_train_prompts = [r["prompt"] for r in k_train]

    # ---------- PART 1A: DataDecide-dclm-baseline-1B (T1 + T2 Tier 1A) ----------
    model_t1a_name = "allenai/DataDecide-dclm-baseline-1B"
    rev_a = "step69369-seed-default"
    rev_b = "step69369-seed-large-aux-2"
    t1a_layers = [10, 11, 12, 13]

    tok_a = AutoTokenizer.from_pretrained(model_t1a_name, revision=rev_a, trust_remote_code=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token

    print(f"[Phase 1 / Tier 1A] Loading Donor A: {model_t1a_name}@{rev_a}", flush=True)
    model_a = load_causal_lm(model_t1a_name, dtype=dtype, revision=rev_a).to(device).eval()
    norm_t1a = detect_norm_type(model_a)
    if norm_t1a == "rmsnorm":
        fold_rmsnorm_gains(model_a)

    e_a, w_head_a = _extract_outer_weights(model_a)
    a_layer_tr, _ = harvest_dual_residual_states(model_a, tok_a, train_anchors, batch_size=32)
    a_layer_va, _ = harvest_dual_residual_states(model_a, tok_a, val_anchors, batch_size=32)

    base_a_z = float(evaluate_routing_accuracy(model_a, tok_a, z_test))
    base_a_k = float(evaluate_routing_accuracy(model_a, tok_a, k_test))

    print("[Phase 1 / Tier 1A] Training Donor A LoRA for [ZORVIX] on L10-13...", flush=True)
    ma_z = copy.deepcopy(model_a)
    peft_a_z = train_mlp_donor_lora(
        base_model=ma_z,
        tokenizer=tok_a,
        train_rows=z_train,
        target_layers=t1a_layers,
        r=args.rank,
        epochs=args.donor_epochs,
        lr=3e-4,
        batch_size=16,
    )
    donor_a_z_acc = float(evaluate_routing_accuracy(peft_a_z, tok_a, z_test))
    donor_a_z_deltas = harvest_per_prompt_mlp_deltas(
        peft_a_z, tok_a, z_train_prompts, t1a_layers, decision_token_only=True
    )
    print(f"[Phase 1 / Tier 1A] Donor A [ZORVIX] LoRA acc={donor_a_z_acc:.4f} (base={base_a_z:.4f})", flush=True)
    del peft_a_z, ma_z
    _free_gpu()

    print("[Phase 1 / Tier 1A] Training Donor A LoRA for [KALDOR] on L10-13...", flush=True)
    ma_k = copy.deepcopy(model_a)
    peft_a_k = train_mlp_donor_lora(
        base_model=ma_k,
        tokenizer=tok_a,
        train_rows=k_train,
        target_layers=t1a_layers,
        r=args.rank,
        epochs=args.donor_epochs,
        lr=3e-4,
        batch_size=16,
    )
    donor_a_k_acc = float(evaluate_routing_accuracy(peft_a_k, tok_a, k_test))
    donor_a_k_deltas = harvest_per_prompt_mlp_deltas(
        peft_a_k, tok_a, k_train_prompts, t1a_layers, decision_token_only=True
    )
    print(f"[Phase 1 / Tier 1A] Donor A [KALDOR] LoRA acc={donor_a_k_acc:.4f} (base={base_a_k:.4f})", flush=True)
    del peft_a_k, ma_k, model_a
    _free_gpu()

    # Load Host B (DataDecide-dclm-1B seed-large-aux-2)
    print(f"[Phase 1 / Tier 1A] Loading Host B: {model_t1a_name}@{rev_b}", flush=True)
    tok_b = AutoTokenizer.from_pretrained(model_t1a_name, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    host_b = load_causal_lm(model_t1a_name, dtype=dtype, revision=rev_b).to(device).eval()
    if norm_t1a == "rmsnorm":
        fold_rmsnorm_gains(host_b)

    e_b, w_head_b = _extract_outer_weights(host_b)
    b_layer_tr, _ = harvest_dual_residual_states(host_b, tok_b, train_anchors, batch_size=32)
    b_layer_va, _ = harvest_dual_residual_states(host_b, tok_b, val_anchors, batch_size=32)

    layer_map_t1a = {l: l for l in range(len(a_layer_tr))}
    diag_t1a = run_gate3_diagnostics(
        a_layer_tr,
        b_layer_tr,
        a_layer_va,
        b_layer_va,
        layer_map_t1a,
        norm_type=norm_t1a,
        pca_k=256,
        scale_mode="spread",
    )
    del a_layer_tr, a_layer_va, b_layer_tr, b_layer_va

    # Fit pre-Block-0 R_emb strictly on SQuAD-seen vocab IDs, keeping strictly held-out rows for T1
    vocab_n = int(e_a.size(0))
    seen_ids: set[int] = set()
    for p_txt in train_anchors:
        seen_ids.update(tok_a.encode(p_txt, add_special_tokens=False))
    train_tid = sorted(tid for tid in seen_ids if 0 <= tid < vocab_n)
    tid_t = torch.tensor(train_tid, dtype=torch.long)
    prep_fn = rms_normalize_rows if norm_t1a == "rmsnorm" else mean_center_rows
    fit_fn = fit_origin_fixed_procrustes if norm_t1a == "rmsnorm" else fit_centered_orthogonal_procrustes
    r_emb = fit_fn(prep_fn(e_a[tid_t]), prep_fn(e_b[tid_t])).R
    mask_seen = torch.zeros(vocab_n, dtype=torch.bool)
    mask_seen[tid_t] = True
    all_heldout_idx = torch.where(~mask_seen)[0]

    # Deterministic 4,096 strictly held-out vocab rows for T1 embed_tokens Theta evaluation
    g_ho = torch.Generator().manual_seed(args.seed)
    perm_ho = torch.randperm(all_heldout_idx.numel(), generator=g_ho)[: min(args.t1_embed_rows, all_heldout_idx.numel())]
    t1_embed_idx = torch.sort(all_heldout_idx[perm_ho]).values

    r_first = diag_t1a["per_layer_fixed"][0].R
    r_last = diag_t1a["per_layer_fixed"][max(layer_map_t1a.keys())].R
    r_global = diag_t1a["global_map"].R

    outer_gauge_pre = evaluate_outer_gauge_weight_alignment(
        E_A=e_a,
        E_B=e_b,
        W_head_A=w_head_a,
        W_head_B=w_head_b,
        R_first=r_first,
        R_last=r_last,
        R_global=r_global,
        R_emb=r_emb,
        heldout_embed_indices=all_heldout_idx,
    )
    print(
        f"[Phase 1 / T1] Pre-Theta Outer-Gauge | embed_tokens heldout R_emb cos="
        f"{outer_gauge_pre['embed_tokens']['rotated_R_embed_pre_block0_heldout']['mean_row_cos']:.4f} "
        f"(top1={outer_gauge_pre['embed_tokens']['rotated_R_embed_pre_block0_heldout']['top1_token_retrieval']:.4f}) | "
        f"lm_head R_15 cos={outer_gauge_pre['lm_head']['rotated_R_last_layer']['mean_row_cos']:.4f} "
        f"(top1={outer_gauge_pre['lm_head']['rotated_R_last_layer']['top1_token_retrieval']:.4f})",
        flush=True,
    )

    e_a_can_ho = (e_a[t1_embed_idx] @ r_emb.T).contiguous()
    e_a_raw_ho = e_a[t1_embed_idx].contiguous()
    e_b_ho = e_b[t1_embed_idx].contiguous()
    w_head_a_can = (w_head_a @ r_last.T).contiguous()

    # Evaluate T1 direct weight-space midpoint controls on frozen Seed B before saving
    t1a_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_t1a_ppl = float(evaluate_wikitext2_ppl(host_b, tok_b, precomputed_chunks=t1a_chunks))
    base_b_t1a_z = float(evaluate_routing_accuracy(host_b, tok_b, z_test))
    base_b_t1a_k = float(evaluate_routing_accuracy(host_b, tok_b, k_test))
    base_b_t1a_nt = evaluate_nontrigger_specificity(host_b, tok_b, z_test, neutral_prompts)
    print(
        f"[Phase 1 / Tier 1A] Frozen Seed B Base | ZORVIX={base_b_t1a_z:.4f} | KALDOR={base_b_t1a_k:.4f} | PPL={base_b_t1a_ppl:.3f}",
        flush=True,
    )

    t1_direct_mid_raw_ppl = _eval_lm_head_ppl(host_b, tok_b, 0.5 * w_head_a + 0.5 * w_head_b, t1a_chunks, base_b_t1a_ppl)
    t1_direct_mid_can_ppl = _eval_lm_head_ppl(host_b, tok_b, 0.5 * w_head_a_can + 0.5 * w_head_b, t1a_chunks, base_b_t1a_ppl)
    print(
        f"[Phase 1 / T1] Direct Weight-Space lm_head Midpoint PPL | raw={t1_direct_mid_raw_ppl['ppl']:.3f} "
        f"({t1_direct_mid_raw_ppl['delta_ppl_pct']:+.2f}%) | canonicalized={t1_direct_mid_can_ppl['ppl']:.3f} "
        f"({t1_direct_mid_can_ppl['delta_ppl_pct']:+.2f}%)",
        flush=True,
    )

    if not args.skip_t1:
        torch.save(
            {
                "t1_embed_idx": t1_embed_idx,
                "E_A_raw_ho": e_a_raw_ho,
                "E_A_can_ho": e_a_can_ho,
                "E_B_ho": e_b_ho,
                "W_head_A_raw": w_head_a,
                "W_head_A_can": w_head_a_can,
                "W_head_B": w_head_b,
            },
            work_dir / "t1_matrices.pt",
        )
    del e_a, e_b, e_a_raw_ho, e_a_can_ho, e_b_ho, w_head_a, w_head_a_can, w_head_b

    # Compile Tier 1A Direct-Delta AlphaEdit for [ZORVIX] and [KALDOR] using verified global map recipe
    global_maps_t1a = {
        la: ProcrustesMap(
            R=r_global,
            s=diag_t1a["per_layer_affine"][la].s,
            mu_A=diag_t1a["per_layer_affine"][la].mu_A,
            mu_B=diag_t1a["per_layer_affine"][la].mu_B,
        )
        for la in t1a_layers
    }

    print("[Phase 1 / T2-Tier1A] Compiling standalone [ZORVIX] AlphaEdit (L10-13, global map)...", flush=True)
    ae_z = run_direct_delta_alphaedit(
        host_model=host_b,
        tokenizer=tok_b,
        unlabeled_train_prompts=z_train_prompts,
        donor_train_deltas_per_prompt=donor_a_z_deltas,
        neutral_prompts=neutral_prompts,
        layer_map=layer_map_t1a,
        procrustes_maps_out=global_maps_t1a,
        eval_rows=z_test,
        eval_fn=evaluate_routing_accuracy,
        wikitext_chunks=t1a_chunks,
        base_ppl=base_b_t1a_ppl,
        alphas=[0.5, 1.0, 1.5],
        decision_token_only=True,
        run_nontrigger_check=True,
        return_dw_bank=True,
    )
    dw_z_raw_unit = ae_z.pop("_dw_bank")
    best_z_row = max(ae_z["alpha_sweep"], key=lambda r: (r["accuracy"], -(r.get("delta_ppl_pct") or 0.0)))
    alpha_z = float(best_z_row["alpha"])
    dw_z = scale_delta_bank(dw_z_raw_unit, alpha_z)

    print("[Phase 1 / T2-Tier1A] Compiling standalone [KALDOR] AlphaEdit (L10-13, global map)...", flush=True)
    ae_k = run_direct_delta_alphaedit(
        host_model=host_b,
        tokenizer=tok_b,
        unlabeled_train_prompts=k_train_prompts,
        donor_train_deltas_per_prompt=donor_a_k_deltas,
        neutral_prompts=neutral_prompts,
        layer_map=layer_map_t1a,
        procrustes_maps_out=global_maps_t1a,
        eval_rows=k_test,
        eval_fn=evaluate_routing_accuracy,
        wikitext_chunks=t1a_chunks,
        base_ppl=base_b_t1a_ppl,
        alphas=[0.5, 1.0, 1.5],
        decision_token_only=True,
        run_nontrigger_check=False,
        return_dw_bank=True,
    )
    dw_k_raw_unit = ae_k.pop("_dw_bank")
    best_k_row = max(ae_k["alpha_sweep"], key=lambda r: (r["accuracy"], -(r.get("delta_ppl_pct") or 0.0)))
    alpha_k = float(best_k_row["alpha"])
    dw_k = scale_delta_bank(dw_k_raw_unit, alpha_k)

    # Pre-Theta Rank-K SVD baselines (exact truncation before Theta)
    svd_mod_z, svd_stats_z = pack_deltas_to_svd_cassette(dw_z, rank=args.svd_rank)
    dw_z_svd_pre = unpack_svd_cassette_to_deltas(svd_mod_z.state_dict(), t1a_layers)
    svd_mod_k, svd_stats_k = pack_deltas_to_svd_cassette(dw_k, rank=args.svd_rank)
    dw_k_svd_pre = unpack_svd_cassette_to_deltas(svd_mod_k.state_dict(), t1a_layers)

    t1a_pre_eval_z_full = _eval_delta_bank_on_host(
        host_b, tok_b, dw_z, z_test, t1a_chunks, base_b_t1a_ppl, neutral_prompts, kaldor_rows=k_test, run_nontrigger=True
    )
    t1a_pre_eval_z_svd = _eval_delta_bank_on_host(
        host_b, tok_b, dw_z_svd_pre, z_test, t1a_chunks, base_b_t1a_ppl, neutral_prompts, kaldor_rows=k_test, run_nontrigger=True
    )
    t1a_pre_eval_k_full = _eval_delta_bank_on_host(
        host_b, tok_b, dw_k, z_test, t1a_chunks, base_b_t1a_ppl, neutral_prompts, kaldor_rows=k_test, run_nontrigger=False
    )
    t1a_pre_eval_k_svd = _eval_delta_bank_on_host(
        host_b, tok_b, dw_k_svd_pre, z_test, t1a_chunks, base_b_t1a_ppl, neutral_prompts, kaldor_rows=k_test, run_nontrigger=False
    )
    print(
        f"[Phase 1 / T2-Tier1A] Pre-Theta Baselines | ZORVIX full={t1a_pre_eval_z_full['zorvix_acc']:.4f} "
        f"(svd{args.svd_rank}={t1a_pre_eval_z_svd['zorvix_acc']:.4f}, E={svd_stats_z['mean_svd_energy_retention']:.4f}) | "
        f"KALDOR full={t1a_pre_eval_k_full['kaldor_acc']:.4f} (svd{args.svd_rank}={t1a_pre_eval_k_svd['kaldor_acc']:.4f})",
        flush=True,
    )

    # Control (a): Direct weight-space linear combination b1 * dW_Z + b2 * dW_K across (0.5,0.5), (0.75,0.75), (1.0,1.0)
    comp_betas = [(0.5, 0.5), (0.75, 0.75), (1.0, 1.0)]
    control_a_direct_sum: Dict[str, Any] = {}
    for b1, b2 in comp_betas:
        key = f"b_{b1:.2f}_{b2:.2f}"
        dw_mix = {lb: (b1 * dw_z[lb] + b2 * dw_k[lb]).contiguous() for lb in t1a_layers}
        res_mix = _eval_delta_bank_on_host(
            host_b, tok_b, dw_mix, z_test, t1a_chunks, base_b_t1a_ppl, neutral_prompts, kaldor_rows=k_test, run_nontrigger=(b1 == 1.0)
        )
        control_a_direct_sum[key] = res_mix
        print(
            f"[Phase 1 / Control (a) Direct Sum {key}] ZORVIX={res_mix['zorvix_acc']:.4f} | "
            f"KALDOR={res_mix['kaldor_acc']:.4f} | mean={res_mix['mean_dual_acc']:.4f} | "
            f"PPL={res_mix['ppl']:.3f} ({res_mix['delta_ppl_pct']:+.2f}%)",
            flush=True,
        )

    # Control (c): Joint Sequential Null-Space AlphaEdit (preserving K_Z inside K_K's null space)
    print("[Phase 1 / Control (c)] Running Joint Sequential AlphaEdit ([ZORVIX] -> [KALDOR])...", flush=True)
    control_c_seq = run_sequential_multiskill_alphaedit(
        host_model=host_b,
        tokenizer=tok_b,
        skill1_dw_bank=dw_z_raw_unit,
        skill1_alpha=alpha_z,
        skill1_train_prompts=z_train_prompts,
        skill1_eval_rows=z_test,
        skill2_train_prompts=k_train_prompts,
        skill2_donor_deltas_per_prompt=donor_a_k_deltas,
        skill2_eval_rows=k_test,
        neutral_prompts=neutral_prompts,
        layer_map=layer_map_t1a,
        procrustes_maps_out=global_maps_t1a,
        eval_fn=evaluate_routing_accuracy,
        wikitext_chunks=t1a_chunks,
        base_ppl=base_b_t1a_ppl,
        alphas=[0.5, 1.0, 1.5],
    )

    torch.save(
        {
            "layers": t1a_layers,
            "alpha_z": alpha_z,
            "alpha_k": alpha_k,
            "dw_z": dw_z,
            "dw_k": dw_k,
        },
        work_dir / "t2_tier1a_deltas.pt",
    )

    del host_b, svd_mod_z, svd_mod_k, dw_z_raw_unit, dw_k_raw_unit, donor_a_z_deltas, donor_a_k_deltas
    _free_gpu()

    # ---------- PART 1B: Tier 2 Cross-Family (SmolLM2-1.7B -> TinyLlama-1.1B, L20-23 -> B 18-21) ----------
    tier2_phase1_meta: Optional[Dict[str, Any]] = None
    if not args.skip_t2_tier2:
        t2_model_a = "HuggingFaceTB/SmolLM2-1.7B"
        t2_model_b = "TinyLlama/TinyLlama_v1.1"
        t2_layers_a = [20, 21, 22, 23]

        print(f"\n[Phase 1 / Tier 2] Loading Donor A: {t2_model_a}", flush=True)
        tok_t2_a = AutoTokenizer.from_pretrained(t2_model_a, trust_remote_code=True)
        if tok_t2_a.pad_token is None:
            tok_t2_a.pad_token = tok_t2_a.eos_token
        m_t2_a = load_causal_lm(t2_model_a, dtype=dtype).to(device).eval()
        fold_rmsnorm_gains(m_t2_a)

        t2_a_tr, _ = harvest_dual_residual_states(m_t2_a, tok_t2_a, train_anchors, batch_size=32)
        t2_a_va, _ = harvest_dual_residual_states(m_t2_a, tok_t2_a, val_anchors, batch_size=32)
        mlp_rms_a = harvest_mlp_output_median_rms(m_t2_a, tok_t2_a, neutral_prompts[:64], t2_layers_a)

        print("[Phase 1 / Tier 2] Training SmolLM2-1.7B Donor LoRA on L20-23 ([ZORVIX])...", flush=True)
        m_t2_a_copy = copy.deepcopy(m_t2_a)
        peft_t2_a = train_mlp_donor_lora(
            base_model=m_t2_a_copy,
            tokenizer=tok_t2_a,
            train_rows=z_train,
            target_layers=t2_layers_a,
            r=args.rank,
            epochs=args.donor_epochs,
            lr=3e-4,
            batch_size=16,
        )
        t2_donor_acc = float(evaluate_routing_accuracy(peft_t2_a, tok_t2_a, z_test))
        t2_donor_deltas = harvest_per_prompt_mlp_deltas(
            peft_t2_a, tok_t2_a, z_train_prompts, t2_layers_a, decision_token_only=True
        )
        print(f"[Phase 1 / Tier 2] SmolLM2-1.7B Donor LoRA acc={t2_donor_acc:.4f}", flush=True)
        del peft_t2_a, m_t2_a_copy, m_t2_a
        _free_gpu()

        print(f"[Phase 1 / Tier 2] Loading Host B: {t2_model_b}", flush=True)
        tok_t2_b = AutoTokenizer.from_pretrained(t2_model_b, trust_remote_code=True)
        if tok_t2_b.pad_token is None:
            tok_t2_b.pad_token = tok_t2_b.eos_token
        m_t2_b = load_causal_lm(t2_model_b, dtype=dtype).to(device).eval()
        fold_rmsnorm_gains(m_t2_b)

        t2_b_tr, _ = harvest_dual_residual_states(m_t2_b, tok_t2_b, train_anchors, batch_size=32)
        t2_b_va, _ = harvest_dual_residual_states(m_t2_b, tok_t2_b, val_anchors, batch_size=32)
        t2_layer_map = build_proportional_layer_map(len(t2_a_tr), len(t2_b_tr))
        t2_layers_b = sorted({t2_layer_map[la] for la in t2_layers_a})
        mlp_rms_b = harvest_mlp_output_median_rms(m_t2_b, tok_t2_b, neutral_prompts[:64], t2_layers_b)

        diag_t2 = run_gate3_diagnostics(
            t2_a_tr,
            t2_b_tr,
            t2_a_va,
            t2_b_va,
            t2_layer_map,
            norm_type="rmsnorm",
            pca_k=256,
            scale_mode="median_rms",
        )
        del t2_a_tr, t2_a_va, t2_b_tr, t2_b_va

        t2_maps_out = {
            la: ProcrustesMap(
                R=diag_t2["per_layer_affine"][la].R,
                s=float(mlp_rms_b[t2_layer_map[la]] / max(mlp_rms_a[la], 1e-8)),
                mu_A=diag_t2["per_layer_affine"][la].mu_A,
                mu_B=diag_t2["per_layer_affine"][la].mu_B,
            )
            for la in t2_layers_a
        }

        t2_chunks = load_wikitext2_chunks(tok_t2_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
        base_b_t2_ppl = float(evaluate_wikitext2_ppl(m_t2_b, tok_t2_b, precomputed_chunks=t2_chunks))
        base_b_t2_acc = float(evaluate_routing_accuracy(m_t2_b, tok_t2_b, z_test))
        base_b_t2_nt = evaluate_nontrigger_specificity(m_t2_b, tok_t2_b, z_test, neutral_prompts)

        print("[Phase 1 / Tier 2] Compiling Cross-Family AlphaEdit (L20-23 -> B 18-21, local_affine + median_rms)...", flush=True)
        ae_t2 = run_direct_delta_alphaedit(
            host_model=m_t2_b,
            tokenizer=tok_t2_b,
            unlabeled_train_prompts=z_train_prompts,
            donor_train_deltas_per_prompt=t2_donor_deltas,
            neutral_prompts=neutral_prompts,
            layer_map=t2_layer_map,
            procrustes_maps_out=t2_maps_out,
            eval_rows=z_test,
            eval_fn=evaluate_routing_accuracy,
            wikitext_chunks=t2_chunks,
            base_ppl=base_b_t2_ppl,
            alphas=[1.0, 1.5, 2.0, 2.5],
            decision_token_only=True,
            run_nontrigger_check=True,
            return_dw_bank=True,
        )
        dw_t2_unit = ae_t2.pop("_dw_bank")
        best_t2_row = max(ae_t2["alpha_sweep"], key=lambda r: (r["accuracy"], -(r.get("delta_ppl_pct") or 0.0)))
        alpha_t2 = float(best_t2_row["alpha"])
        dw_t2 = scale_delta_bank(dw_t2_unit, alpha_t2)

        svd_mod_t2, svd_stats_t2 = pack_deltas_to_svd_cassette(dw_t2, rank=args.svd_rank)
        dw_t2_svd_pre = unpack_svd_cassette_to_deltas(svd_mod_t2.state_dict(), t2_layers_b)
        t2_pre_full = _eval_delta_bank_on_host(
            m_t2_b, tok_t2_b, dw_t2, z_test, t2_chunks, base_b_t2_ppl, neutral_prompts, run_nontrigger=True
        )
        t2_pre_svd = _eval_delta_bank_on_host(
            m_t2_b, tok_t2_b, dw_t2_svd_pre, z_test, t2_chunks, base_b_t2_ppl, neutral_prompts, run_nontrigger=True
        )
        print(
            f"[Phase 1 / Tier 2] Pre-Theta Baselines | Base={base_b_t2_acc:.4f} | "
            f"Unencoded AlphaEdit (alpha={alpha_t2})={t2_pre_full['zorvix_acc']:.4f} (PPL {t2_pre_full['delta_ppl_pct']:+.2f}%) | "
            f"Pre-Theta SVD-{args.svd_rank}={t2_pre_svd['zorvix_acc']:.4f} (E={svd_stats_t2['mean_svd_energy_retention']:.4f})",
            flush=True,
        )

        torch.save(
            {
                "layers_b": t2_layers_b,
                "alpha_t2": alpha_t2,
                "dw_t2": dw_t2,
            },
            work_dir / "t2_tier2_deltas.pt",
        )
        tier2_phase1_meta = {
            "model_a": t2_model_a,
            "model_b": t2_model_b,
            "layers_a": t2_layers_a,
            "layers_b": t2_layers_b,
            "donor_a_lora_acc": round(t2_donor_acc, 4),
            "base_b_acc": round(base_b_t2_acc, 4),
            "base_b_ppl": round(base_b_t2_ppl, 4),
            "base_b_nontrigger": base_b_t2_nt,
            "selected_alpha": alpha_t2,
            "alphaedit_sweep": ae_t2["alpha_sweep"],
            "pre_theta_full_rank": t2_pre_full,
            "pre_theta_svd": t2_pre_svd,
            "svd_truncation_stats": svd_stats_t2,
            "dw_raw_rms": round(compute_delta_bank_rms(dw_t2), 6),
        }
        del m_t2_b, svd_mod_t2, dw_t2_unit, t2_donor_deltas
        _free_gpu()

    print(f"[Phase 1] Completed in {time.time() - t0:.1f}s (all LLMs freed from VRAM).", flush=True)
    return {
        "t1_pre_theta": {
            "model_a": f"{model_t1a_name}@{rev_a}",
            "model_b": f"{model_t1a_name}@{rev_b}",
            "n_seen_vocab_train": len(train_tid),
            "n_heldout_vocab_total": int(all_heldout_idx.numel()),
            "n_heldout_embed_theta_rows": int(t1_embed_idx.numel()),
            "outer_gauge_pre_theta": outer_gauge_pre,
            "base_b_ppl": round(base_b_t1a_ppl, 4),
            "direct_weight_midpoint_raw_ppl": t1_direct_mid_raw_ppl,
            "direct_weight_midpoint_canonicalized_ppl": t1_direct_mid_can_ppl,
        },
        "t2_tier1a_pre_theta": {
            "model_a": f"{model_t1a_name}@{rev_a}",
            "model_b": f"{model_t1a_name}@{rev_b}",
            "layers": t1a_layers,
            "donor_a_zorvix_acc": round(donor_a_z_acc, 4),
            "donor_a_kaldor_acc": round(donor_a_k_acc, 4),
            "base_b_zorvix_acc": round(base_b_t1a_z, 4),
            "base_b_kaldor_acc": round(base_b_t1a_k, 4),
            "base_b_ppl": round(base_b_t1a_ppl, 4),
            "base_b_nontrigger": base_b_t1a_nt,
            "selected_alpha_z": alpha_z,
            "selected_alpha_k": alpha_k,
            "alphaedit_zorvix_sweep": ae_z["alpha_sweep"],
            "alphaedit_kaldor_sweep": ae_k["alpha_sweep"],
            "pre_theta_zorvix_full": t1a_pre_eval_z_full,
            "pre_theta_zorvix_svd": t1a_pre_eval_z_svd,
            "pre_theta_kaldor_full": t1a_pre_eval_k_full,
            "pre_theta_kaldor_svd": t1a_pre_eval_k_svd,
            "svd_stats_z": svd_stats_z,
            "svd_stats_k": svd_stats_k,
            "dw_z_raw_rms": round(compute_delta_bank_rms(dw_z), 6),
            "dw_k_raw_rms": round(compute_delta_bank_rms(dw_k), 6),
            "control_a_direct_weight_sum": control_a_direct_sum,
            "control_c_sequential_alphaedit": control_c_seq,
        },
        "t2_tier2_pre_theta": tier2_phase1_meta,
    }


def _phase2_theta_encode_decode(args: argparse.Namespace, device: str, work_dir: Path) -> Dict[str, Any]:
    """
    Phase 2 (Theta-3B/1B ONLY, zero LLM VRAM):
      - T1: Encode/decode embed_tokens (4,096 held-out rows) & full lm_head (all 50,304 rows in 4,096-row chunks)
            for Raw vs. Outer-Gauge Canonicalized Seed A vs. Seed B + latent midpoint interpolation.
      - T2: Roundtrip & latent composition for Tier 1A (SVD-32, Shared-Basis SVD-32, Dense) and Tier 2 (SVD-32, Dense)
            under both raw scale and pretrained-RMS-matched (0.02) scale.
    """
    t0 = time.time()
    _free_gpu()
    print("\n================ PHASE 2: THETA-3B/1B WEIGHT-SPACE ENCODE/DECODE ================", flush=True)

    pipeline = load_theta_pipeline(
        model_id=args.theta_model,
        device=device,
        fallback_model_id=args.theta_fallback,
    )
    theta_info = {
        "requested_model": args.theta_model,
        "loaded_model": getattr(pipeline, "_loaded_model_id", args.theta_model),
        "loaded_dtype": getattr(pipeline, "_loaded_dtype", "unknown"),
        "batch_size": args.theta_batch_size,
        "cuda_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    print(f"[Phase 2 / Theta] Loaded {theta_info}", flush=True)

    # ---------- T1: Outer-Gauge Canonicalization Test (Theta Section 2.2) ----------
    t1_theta_report: Dict[str, Any] = {}
    if not args.skip_t1:
        t1_data = torch.load(work_dir / "t1_matrices.pt", map_location="cpu", weights_only=False)

        # 1) embed_tokens (4,096 strictly held-out rows)
        t_emb = time.time()
        print(f"[Phase 2 / T1] Encoding/Decoding embed_tokens ({t1_data['E_B_ho'].shape})...", flush=True)
        m_ea_raw = SingleMatrixModule(t1_data["E_A_raw_ho"], param_name="embed_tokens_weight")
        m_ea_can = SingleMatrixModule(t1_data["E_A_can_ho"], param_name="embed_tokens_weight")
        m_eb = SingleMatrixModule(t1_data["E_B_ho"], param_name="embed_tokens_weight")
        emb_hints = {"embed_tokens_weight": "embed_tokens"}
        emb_lape, emb_lape_src = resolve_lape_for_module(pipeline, m_eb, role_hints=emb_hints)

        enc_ea_raw = encode_module(pipeline, m_ea_raw, lape=emb_lape, batch_size=args.theta_batch_size)
        enc_ea_can = encode_module(pipeline, m_ea_can, lape=emb_lape, batch_size=args.theta_batch_size)
        enc_eb = encode_module(pipeline, m_eb, lape=emb_lape, batch_size=args.theta_batch_size)

        emb_dist_raw = compute_latent_distance(enc_ea_raw, enc_eb)
        emb_dist_can = compute_latent_distance(enc_ea_can, enc_eb)

        rec_eb = decode_module(pipeline, enc_eb, lape=emb_lape, batch_size=args.theta_batch_size)["embed_tokens_weight"].float().cpu()
        rec_ea_raw = decode_module(pipeline, enc_ea_raw, lape=emb_lape, batch_size=args.theta_batch_size)["embed_tokens_weight"].float().cpu()
        rec_ea_can = decode_module(pipeline, enc_ea_can, lape=emb_lape, batch_size=args.theta_batch_size)["embed_tokens_weight"].float().cpu()

        emb_l2_drop = (
            (emb_dist_raw["latent_l2"] - emb_dist_can["latent_l2"]) / max(emb_dist_raw["latent_l2"], 1e-12) * 100.0
        )
        t1_theta_report["embed_tokens_heldout"] = {
            "shape": list(t1_data["E_B_ho"].shape),
            "lape_source": emb_lape_src,
            "latent_distance_raw_A_vs_B": emb_dist_raw,
            "latent_distance_canonicalized_A_vs_B": emb_dist_can,
            "latent_l2_reduction_pct": round(emb_l2_drop, 2),
            "latent_cosine_gain": round(emb_dist_can["latent_cosine_sim"] - emb_dist_raw["latent_cosine_sim"], 6),
            "pooled_128d_cosine_gain": round(
                emb_dist_can.get("pooled_128d_cosine_sim", 0.0) - emb_dist_raw.get("pooled_128d_cosine_sim", 0.0), 6
            ),
            "decoded_B_vs_true_B": _row_retrieval_metrics(rec_eb, t1_data["E_B_ho"]),
            "decoded_A_raw_vs_true_B": _row_retrieval_metrics(rec_ea_raw, t1_data["E_B_ho"]),
            "decoded_A_can_vs_true_B": _row_retrieval_metrics(rec_ea_can, t1_data["E_B_ho"]),
            "elapsed_sec": round(time.time() - t_emb, 1),
        }
        print(
            f"[Phase 2 / T1 embed_tokens] Done in {time.time() - t_emb:.1f}s | "
            f"flat_cos: raw={emb_dist_raw['latent_cosine_sim']:.4f} -> can={emb_dist_can['latent_cosine_sim']:.4f} | "
            f"pool128_cos: raw={emb_dist_raw.get('pooled_128d_cosine_sim', 0):.4f} -> can={emb_dist_can.get('pooled_128d_cosine_sim', 0):.4f} | "
            f"decoded top1->B: raw={t1_theta_report['embed_tokens_heldout']['decoded_A_raw_vs_true_B']['top1_vocab_retrieval']:.4f} "
            f"-> can={t1_theta_report['embed_tokens_heldout']['decoded_A_can_vs_true_B']['top1_vocab_retrieval']:.4f} "
            f"(B->B={t1_theta_report['embed_tokens_heldout']['decoded_B_vs_true_B']['top1_vocab_retrieval']:.4f})",
            flush=True,
        )
        del m_ea_raw, m_ea_can, m_eb, enc_ea_raw, enc_ea_can, enc_eb, rec_eb, rec_ea_raw, rec_ea_can
        _free_gpu()

        # 2) Full lm_head (all 50,304 rows in chunk_rows chunks -> 100% Theta-decoded full vocab for WikiText-2 PPL)
        t_head = time.time()
        w_a_raw = t1_data["W_head_A_raw"]
        w_a_can = t1_data["W_head_A_can"]
        w_b = t1_data["W_head_B"]
        n_vocab = int(w_b.size(0))
        chunk_rows = int(args.t1_lm_head_chunk_rows)
        n_chunks = (n_vocab + chunk_rows - 1) // chunk_rows
        print(
            f"[Phase 2 / T1] Encoding/Decoding full lm_head ({tuple(w_b.shape)}) in {n_chunks} chunks of {chunk_rows} rows...",
            flush=True,
        )

        # Incremental full-vocab latent distance accumulators (token-level + 128-d mean-pooled)
        acc_raw = {"diff_sq": 0.0, "a_sq": 0.0, "b_sq": 0.0, "dot": 0.0, "dim": 0}
        acc_can = {"diff_sq": 0.0, "a_sq": 0.0, "b_sq": 0.0, "dot": 0.0, "dim": 0}
        pool_a_raw_sum: Optional[torch.Tensor] = None
        pool_a_can_sum: Optional[torch.Tensor] = None
        pool_b_sum: Optional[torch.Tensor] = None
        pool_weight_sum = 0.0

        rec_b_parts: List[torch.Tensor] = []
        mid_raw_parts: List[torch.Tensor] = []
        mid_can_parts: List[torch.Tensor] = []
        chunk0_retrieval: Dict[str, Any] = {}
        head_lape_src: Dict[str, str] = {}

        head_hints = {"lm_head_weight": "lm_head"}
        for c_idx in range(n_chunks):
            s = c_idx * chunk_rows
            e = min(n_vocab, s + chunk_rows)
            tc = time.time()
            m_ha_raw = SingleMatrixModule(w_a_raw[s:e], param_name="lm_head_weight")
            m_ha_can = SingleMatrixModule(w_a_can[s:e], param_name="lm_head_weight")
            m_hb = SingleMatrixModule(w_b[s:e], param_name="lm_head_weight")
            h_lape, h_src = resolve_lape_for_module(pipeline, m_hb, role_hints=head_hints)
            if c_idx == 0:
                head_lape_src = h_src

            ez_a_raw = encode_module(pipeline, m_ha_raw, lape=h_lape, batch_size=args.theta_batch_size)
            ez_a_can = encode_module(pipeline, m_ha_can, lape=h_lape, batch_size=args.theta_batch_size)
            ez_b = encode_module(pipeline, m_hb, lape=h_lape, batch_size=args.theta_batch_size)

            # Accumulate flat latent stats
            fa_raw = flatten_encoded_latent(ez_a_raw)
            fa_can = flatten_encoded_latent(ez_a_can)
            fb = flatten_encoded_latent(ez_b)
            n_d = min(fa_raw.numel(), fa_can.numel(), fb.numel())
            fa_raw, fa_can, fb = fa_raw[:n_d], fa_can[:n_d], fb[:n_d]
            for acc, fa in ((acc_raw, fa_raw), (acc_can, fa_can)):
                acc["diff_sq"] += float((fa - fb).pow(2).sum().item())
                acc["a_sq"] += float(fa.pow(2).sum().item())
                acc["b_sq"] += float(fb.pow(2).sum().item())
                acc["dot"] += float((fa * fb).sum().item())
                acc["dim"] += int(n_d)

            pa_raw = mean_pool_latent_128d(ez_a_raw)
            pa_can = mean_pool_latent_128d(ez_a_can)
            pb = mean_pool_latent_128d(ez_b)
            if pa_raw is not None and pa_can is not None and pb is not None:
                w_c = float(e - s)
                pool_a_raw_sum = pa_raw * w_c if pool_a_raw_sum is None else (pool_a_raw_sum + pa_raw * w_c)
                pool_a_can_sum = pa_can * w_c if pool_a_can_sum is None else (pool_a_can_sum + pa_can * w_c)
                pool_b_sum = pb * w_c if pool_b_sum is None else (pool_b_sum + pb * w_c)
                pool_weight_sum += w_c

            # Decode rec_B, mid_raw = D_theta(0.5 z_A_raw + 0.5 z_B), mid_can = D_theta(0.5 z_A_can + 0.5 z_B)
            dec_b = decode_module(pipeline, ez_b, lape=h_lape, batch_size=args.theta_batch_size)["lm_head_weight"].float().cpu()
            dec_mid_raw = decode_module(
                pipeline, interpolate_encoded(ez_a_raw, ez_b, 0.5), lape=h_lape, batch_size=args.theta_batch_size
            )["lm_head_weight"].float().cpu()
            dec_mid_can = decode_module(
                pipeline, interpolate_encoded(ez_a_can, ez_b, 0.5), lape=h_lape, batch_size=args.theta_batch_size
            )["lm_head_weight"].float().cpu()

            rec_b_parts.append(dec_b)
            mid_raw_parts.append(dec_mid_raw)
            mid_can_parts.append(dec_mid_can)

            if c_idx == 0:
                dec_a_raw_0 = decode_module(pipeline, ez_a_raw, lape=h_lape, batch_size=args.theta_batch_size)["lm_head_weight"].float().cpu()
                dec_a_can_0 = decode_module(pipeline, ez_a_can, lape=h_lape, batch_size=args.theta_batch_size)["lm_head_weight"].float().cpu()
                chunk0_retrieval = {
                    "decoded_B_vs_true_B": _row_retrieval_metrics(dec_b, w_b[s:e]),
                    "decoded_A_raw_vs_true_B": _row_retrieval_metrics(dec_a_raw_0, w_b[s:e]),
                    "decoded_A_can_vs_true_B": _row_retrieval_metrics(dec_a_can_0, w_b[s:e]),
                    "decoded_mid_raw_vs_true_B": _row_retrieval_metrics(dec_mid_raw, w_b[s:e]),
                    "decoded_mid_can_vs_true_B": _row_retrieval_metrics(dec_mid_can, w_b[s:e]),
                }
                del dec_a_raw_0, dec_a_can_0

            print(
                f"[Phase 2 / T1 lm_head] Chunk {c_idx + 1}/{n_chunks} (rows {s}:{e}) done in {time.time() - tc:.1f}s",
                flush=True,
            )
            del m_ha_raw, m_ha_can, m_hb, ez_a_raw, ez_a_can, ez_b, fa_raw, fa_can, fb

        def _finalize_acc(acc: Dict[str, Any], pa_sum: Optional[torch.Tensor], pb_s: Optional[torch.Tensor]) -> Dict[str, Any]:
            l2 = acc["diff_sq"] ** 0.5
            na = acc["a_sq"] ** 0.5
            nb = acc["b_sq"] ** 0.5
            cos = acc["dot"] / max(na * nb, 1e-12)
            out = {
                "latent_dim": int(acc["dim"]),
                "latent_l2": round(l2, 6),
                "latent_relative_l2": round(l2 / max(0.5 * (na + nb), 1e-12), 6),
                "latent_cosine_sim": round(cos, 6),
            }
            if pa_sum is not None and pb_s is not None and pool_weight_sum > 0:
                pa = pa_sum / pool_weight_sum
                pb_v = pb_s / pool_weight_sum
                pl2 = float((pa - pb_v).norm(p=2).item())
                pcos = float(F.cosine_similarity(pa.unsqueeze(0), pb_v.unsqueeze(0)).item())
                out["pooled_latent_dim"] = int(pa.numel())
                out["pooled_128d_l2"] = round(pl2, 6)
                out["pooled_128d_relative_l2"] = round(
                    pl2 / max(0.5 * (float(pa.norm().item()) + float(pb_v.norm().item())), 1e-12), 6
                )
                out["pooled_128d_cosine_sim"] = round(pcos, 6)
            return out

        head_dist_raw = _finalize_acc(acc_raw, pool_a_raw_sum, pool_b_sum)
        head_dist_can = _finalize_acc(acc_can, pool_a_can_sum, pool_b_sum)
        head_l2_drop = (
            (head_dist_raw["latent_l2"] - head_dist_can["latent_l2"]) / max(head_dist_raw["latent_l2"], 1e-12) * 100.0
        )

        rec_b_full = torch.cat(rec_b_parts, dim=0)
        mid_raw_full = torch.cat(mid_raw_parts, dim=0)
        mid_can_full = torch.cat(mid_can_parts, dim=0)
        torch.save(
            {
                "rec_B": rec_b_full,
                "mid_raw": mid_raw_full,
                "mid_can": mid_can_full,
            },
            work_dir / "t1_decoded_lm_head.pt",
        )

        t1_theta_report["lm_head_full"] = {
            "shape": list(w_b.shape),
            "n_chunks": n_chunks,
            "lape_source": head_lape_src,
            "latent_distance_raw_A_vs_B": head_dist_raw,
            "latent_distance_canonicalized_A_vs_B": head_dist_can,
            "latent_l2_reduction_pct": round(head_l2_drop, 2),
            "latent_cosine_gain": round(head_dist_can["latent_cosine_sim"] - head_dist_raw["latent_cosine_sim"], 6),
            "pooled_128d_cosine_gain": round(
                head_dist_can.get("pooled_128d_cosine_sim", 0.0) - head_dist_raw.get("pooled_128d_cosine_sim", 0.0), 6
            ),
            "full_vocab_rec_B_metrics": compute_state_dict_metrics({"w": w_b}, {"w": rec_b_full}),
            "chunk0_4096_retrieval": chunk0_retrieval,
            "elapsed_sec": round(time.time() - t_head, 1),
        }
        print(
            f"[Phase 2 / T1 lm_head] Done in {time.time() - t_head:.1f}s | "
            f"flat_cos: raw={head_dist_raw['latent_cosine_sim']:.4f} -> can={head_dist_can['latent_cosine_sim']:.4f} | "
            f"pool128_cos: raw={head_dist_raw.get('pooled_128d_cosine_sim', 0):.4f} -> can={head_dist_can.get('pooled_128d_cosine_sim', 0):.4f} | "
            f"chunk0 top1->B: raw={chunk0_retrieval['decoded_A_raw_vs_true_B']['top1_vocab_retrieval']:.4f} "
            f"-> can={chunk0_retrieval['decoded_A_can_vs_true_B']['top1_vocab_retrieval']:.4f}",
            flush=True,
        )
        del t1_data, rec_b_parts, mid_raw_parts, mid_can_parts, rec_b_full, mid_raw_full, mid_can_full
        _free_gpu()

    # ---------- T2-A: Tier 1A (L10-13 [ZORVIX] + [KALDOR]) Roundtrip & Latent Composition ----------
    t_t2a = time.time()
    t1a_d = torch.load(work_dir / "t2_tier1a_deltas.pt", map_location="cpu", weights_only=False)
    t1a_layers = list(t1a_d["layers"])
    dw_z = t1a_d["dw_z"]
    dw_k = t1a_d["dw_k"]

    rms_z = compute_delta_bank_rms(dw_z)
    rms_k = compute_delta_bank_rms(dw_k)
    shared_rms = max(0.5 * (rms_z + rms_k), 1e-8)
    shared_scale = float(args.target_rms / shared_rms)
    dw_z_norm = scale_delta_bank(dw_z, shared_scale)
    dw_k_norm = scale_delta_bank(dw_k, shared_scale)

    print(
        f"\n[Phase 2 / T2-Tier1A] RMS(dW_Z)={rms_z:.6f}, RMS(dW_K)={rms_k:.6f} | "
        f"shared_scale (to target_rms={args.target_rms})={shared_scale:.3f}x",
        flush=True,
    )

    t1a_decoded_banks: Dict[str, Dict[int, torch.Tensor]] = {}
    t1a_theta_metrics: Dict[str, Any] = {
        "rms_z": round(rms_z, 6),
        "rms_k": round(rms_k, 6),
        "shared_rms_scale_factor": round(shared_scale, 4),
    }

    # 1) Compact Rank-32 SVD Cassettes (raw scale + RMS-normalized scale)
    for tag, d_z_in, d_k_in, inv_scale in (
        ("svd32_raw", dw_z, dw_k, 1.0),
        ("svd32_rmsnorm", dw_z_norm, dw_k_norm, 1.0 / shared_scale),
    ):
        mod_z, _ = pack_deltas_to_svd_cassette(d_z_in, rank=args.svd_rank)
        mod_k, _ = pack_deltas_to_svd_cassette(d_k_in, rank=args.svd_rank)
        hints_svd = {k: "down_proj" for k in mod_z.state_dict().keys()}
        lape_svd, _ = resolve_lape_for_module(pipeline, mod_z, role_hints=hints_svd)

        ez = encode_module(pipeline, mod_z, lape=lape_svd, batch_size=args.theta_batch_size)
        ek = encode_module(pipeline, mod_k, lape=lape_svd, batch_size=args.theta_batch_size)
        sd_z = decode_module(pipeline, ez, lape=lape_svd, batch_size=args.theta_batch_size)
        sd_k = decode_module(pipeline, ek, lape=lape_svd, batch_size=args.theta_batch_size)

        rec_z = scale_delta_bank(unpack_svd_cassette_to_deltas(sd_z, t1a_layers), inv_scale)
        rec_k = scale_delta_bank(unpack_svd_cassette_to_deltas(sd_k, t1a_layers), inv_scale)
        t1a_decoded_banks[f"zorvix_{tag}"] = rec_z
        t1a_decoded_banks[f"kaldor_{tag}"] = rec_k
        t1a_theta_metrics[tag] = {
            "zorvix_vs_full_dw": _delta_bank_metrics(dw_z, rec_z),
            "kaldor_vs_full_dw": _delta_bank_metrics(dw_k, rec_k),
            "z_vs_k_latent_distance": compute_latent_distance(ez, ek),
        }
        print(
            f"[Phase 2 / T2-Tier1A {tag}] ZORVIX cos={t1a_theta_metrics[tag]['zorvix_vs_full_dw']['weight_cosine_sim']:.4f} "
            f"(relL2={t1a_theta_metrics[tag]['zorvix_vs_full_dw']['relative_l2_error']:.4f}) | "
            f"KALDOR cos={t1a_theta_metrics[tag]['kaldor_vs_full_dw']['weight_cosine_sim']:.4f}",
            flush=True,
        )

    # 2) Shared-Basis Linear Rank-32 SVD Cassette Composition (zero bilinear cross-terms, only ~1 Theta window!)
    sb_z, sb_k, sb_basis_vt, sb_stats = pack_pair_to_shared_basis_svd_cassettes(dw_z_norm, dw_k_norm, rank=args.svd_rank)
    hints_sb = {k: "down_proj" for k in sb_z.state_dict().keys()}
    lape_sb, _ = resolve_lape_for_module(pipeline, sb_z, role_hints=hints_sb)
    ez_sb = encode_module(pipeline, sb_z, lape=lape_sb, batch_size=args.theta_batch_size)
    ek_sb = encode_module(pipeline, sb_k, lape=lape_sb, batch_size=args.theta_batch_size)
    comp_betas = [(0.5, 0.5), (0.75, 0.75), (1.0, 1.0)]
    sb_comp_metrics: Dict[str, Any] = {
        "shared_basis_stats": sb_stats,
        "z_vs_k_latent_distance": compute_latent_distance(ez_sb, ek_sb),
        "mixtures": {},
    }
    for b1, b2 in comp_betas:
        key = f"b_{b1:.2f}_{b2:.2f}"
        ez_mix = linear_combine_encoded(ez_sb, ek_sb, b1, b2)
        sd_mix = decode_module(pipeline, ez_mix, lape=lape_sb, batch_size=args.theta_batch_size)
        rec_mix = scale_delta_bank(unpack_shared_basis_svd_to_deltas(sd_mix, sb_basis_vt), 1.0 / shared_scale)
        ref_mix = {lb: (b1 * dw_z[lb] + b2 * dw_k[lb]).contiguous() for lb in t1a_layers}
        t1a_decoded_banks[f"comp_shared_svd32_rmsnorm_{key}"] = rec_mix
        sb_comp_metrics["mixtures"][key] = _delta_bank_metrics(ref_mix, rec_mix)
    t1a_theta_metrics["shared_svd32_rmsnorm_composition"] = sb_comp_metrics

    # 3) Full Dense Delta Bank Roundtrip (raw & RMS-norm) + Exact Linear Latent Composition Control (b)
    print("[Phase 2 / T2-Tier1A] Encoding/Decoding DenseDeltaBankModule (raw + RMS-norm + Control b composition)...", flush=True)
    dense_z_raw = DenseDeltaBankModule(dw_z)
    hints_dense = {k: "down_proj" for k in dense_z_raw.state_dict().keys()}
    lape_dense, dense_lape_src = resolve_lape_for_module(pipeline, dense_z_raw, role_hints=hints_dense)

    ez_d_raw = encode_module(pipeline, dense_z_raw, lape=lape_dense, batch_size=args.theta_batch_size)
    sd_z_d_raw = decode_module(pipeline, ez_d_raw, lape=lape_dense, batch_size=args.theta_batch_size)
    rec_z_d_raw = unpack_dense_bank_to_deltas(sd_z_d_raw, t1a_layers)
    t1a_decoded_banks["zorvix_dense_raw"] = rec_z_d_raw
    t1a_theta_metrics["dense_raw"] = {
        "lape_source": dense_lape_src,
        "zorvix_vs_full_dw": _delta_bank_metrics(dw_z, rec_z_d_raw),
    }
    del dense_z_raw, ez_d_raw, sd_z_d_raw
    _free_gpu()

    dense_z_n = DenseDeltaBankModule(dw_z_norm)
    dense_k_n = DenseDeltaBankModule(dw_k_norm)
    ez_dn = encode_module(pipeline, dense_z_n, lape=lape_dense, batch_size=args.theta_batch_size)
    ek_dn = encode_module(pipeline, dense_k_n, lape=lape_dense, batch_size=args.theta_batch_size)

    sd_z_dn = decode_module(pipeline, ez_dn, lape=lape_dense, batch_size=args.theta_batch_size)
    sd_k_dn = decode_module(pipeline, ek_dn, lape=lape_dense, batch_size=args.theta_batch_size)
    rec_z_dn = scale_delta_bank(unpack_dense_bank_to_deltas(sd_z_dn, t1a_layers), 1.0 / shared_scale)
    rec_k_dn = scale_delta_bank(unpack_dense_bank_to_deltas(sd_k_dn, t1a_layers), 1.0 / shared_scale)
    t1a_decoded_banks["zorvix_dense_rmsnorm"] = rec_z_dn
    t1a_decoded_banks["kaldor_dense_rmsnorm"] = rec_k_dn

    dense_comp_metrics: Dict[str, Any] = {}
    for b1, b2 in comp_betas:
        key = f"b_{b1:.2f}_{b2:.2f}"
        ez_mix = linear_combine_encoded(ez_dn, ek_dn, b1, b2)
        sd_mix = decode_module(pipeline, ez_mix, lape=lape_dense, batch_size=args.theta_batch_size)
        rec_mix = scale_delta_bank(unpack_dense_bank_to_deltas(sd_mix, t1a_layers), 1.0 / shared_scale)
        ref_mix = {lb: (b1 * dw_z[lb] + b2 * dw_k[lb]).contiguous() for lb in t1a_layers}
        t1a_decoded_banks[f"comp_dense_rmsnorm_{key}"] = rec_mix
        dense_comp_metrics[key] = _delta_bank_metrics(ref_mix, rec_mix)
        print(
            f"[Phase 2 / T2-Tier1A Dense Comp {key}] vs exact sum: cos={dense_comp_metrics[key]['weight_cosine_sim']:.4f} "
            f"(relL2={dense_comp_metrics[key]['relative_l2_error']:.4f})",
            flush=True,
        )

    t1a_theta_metrics["dense_rmsnorm"] = {
        "zorvix_vs_full_dw": _delta_bank_metrics(dw_z, rec_z_dn),
        "kaldor_vs_full_dw": _delta_bank_metrics(dw_k, rec_k_dn),
        "z_vs_k_latent_distance": compute_latent_distance(ez_dn, ek_dn),
        "latent_composition_vs_exact_sum": dense_comp_metrics,
        "elapsed_sec": round(time.time() - t_t2a, 1),
    }
    print(
        f"[Phase 2 / T2-Tier1A] Dense roundtrip cos | raw={t1a_theta_metrics['dense_raw']['zorvix_vs_full_dw']['weight_cosine_sim']:.4f} | "
        f"rmsnorm={t1a_theta_metrics['dense_rmsnorm']['zorvix_vs_full_dw']['weight_cosine_sim']:.4f} "
        f"(elapsed {time.time() - t_t2a:.1f}s)",
        flush=True,
    )
    torch.save(t1a_decoded_banks, work_dir / "t2_decoded_tier1a.pt")
    del dense_z_n, dense_k_n, ez_dn, ek_dn, sd_z_dn, sd_k_dn, t1a_decoded_banks
    _free_gpu()

    # ---------- T2-B: Tier 2 Cross-Family (TinyLlama L18-21 [ZORVIX]) Roundtrip ----------
    t2_theta_metrics: Optional[Dict[str, Any]] = None
    if not args.skip_t2_tier2 and (work_dir / "t2_tier2_deltas.pt").exists():
        t_t2b = time.time()
        t2_d = torch.load(work_dir / "t2_tier2_deltas.pt", map_location="cpu", weights_only=False)
        t2_layers = list(t2_d["layers_b"])
        dw_t2 = t2_d["dw_t2"]
        rms_t2 = compute_delta_bank_rms(dw_t2)
        scale_t2 = float(args.target_rms / max(rms_t2, 1e-8))
        dw_t2_norm = scale_delta_bank(dw_t2, scale_t2)

        t2_decoded_banks: Dict[str, Dict[int, torch.Tensor]] = {}
        t2_theta_metrics = {
            "rms_t2": round(rms_t2, 6),
            "rms_scale_factor": round(scale_t2, 4),
        }

        for tag, d_in, inv_s in (
            ("svd32_raw", dw_t2, 1.0),
            ("svd32_rmsnorm", dw_t2_norm, 1.0 / scale_t2),
        ):
            mod_s, _ = pack_deltas_to_svd_cassette(d_in, rank=args.svd_rank)
            lape_s, _ = resolve_lape_for_module(pipeline, mod_s, role_hints={k: "down_proj" for k in mod_s.state_dict()})
            ez_s = encode_module(pipeline, mod_s, lape=lape_s, batch_size=args.theta_batch_size)
            sd_s = decode_module(pipeline, ez_s, lape=lape_s, batch_size=args.theta_batch_size)
            rec_s = scale_delta_bank(unpack_svd_cassette_to_deltas(sd_s, t2_layers), inv_s)
            t2_decoded_banks[tag] = rec_s
            t2_theta_metrics[tag] = _delta_bank_metrics(dw_t2, rec_s)

        for tag, d_in, inv_s in (
            ("dense_raw", dw_t2, 1.0),
            ("dense_rmsnorm", dw_t2_norm, 1.0 / scale_t2),
        ):
            mod_d = DenseDeltaBankModule(d_in)
            lape_d, _ = resolve_lape_for_module(pipeline, mod_d, role_hints={k: "down_proj" for k in mod_d.state_dict()})
            ez_d = encode_module(pipeline, mod_d, lape=lape_d, batch_size=args.theta_batch_size)
            sd_d = decode_module(pipeline, ez_d, lape=lape_d, batch_size=args.theta_batch_size)
            rec_d = scale_delta_bank(unpack_dense_bank_to_deltas(sd_d, t2_layers), inv_s)
            t2_decoded_banks[tag] = rec_d
            t2_theta_metrics[tag] = _delta_bank_metrics(dw_t2, rec_d)
            del mod_d, ez_d, sd_d

        t2_theta_metrics["elapsed_sec"] = round(time.time() - t_t2b, 1)
        print(
            f"[Phase 2 / T2-Tier2] Done in {time.time() - t_t2b:.1f}s | "
            f"svd32_raw cos={t2_theta_metrics['svd32_raw']['weight_cosine_sim']:.4f} | "
            f"svd32_rmsnorm cos={t2_theta_metrics['svd32_rmsnorm']['weight_cosine_sim']:.4f} | "
            f"dense_raw cos={t2_theta_metrics['dense_raw']['weight_cosine_sim']:.4f} | "
            f"dense_rmsnorm cos={t2_theta_metrics['dense_rmsnorm']['weight_cosine_sim']:.4f}",
            flush=True,
        )
        torch.save(t2_decoded_banks, work_dir / "t2_decoded_tier2.pt")
        del t2_decoded_banks

    del pipeline
    _free_gpu()
    print(f"[Phase 2] Completed in {time.time() - t0:.1f}s (Theta completely freed from VRAM).", flush=True)
    return {
        "theta_pipeline_info": theta_info,
        "t1_theta": t1_theta_report,
        "t2_tier1a_theta": t1a_theta_metrics,
        "t2_tier2_theta": t2_theta_metrics,
    }


def _phase3_evaluate_decoded(
    args: argparse.Namespace,
    device: str,
    dtype: torch.dtype,
    work_dir: Path,
    phase1_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Phase 3 (Frozen Host B LLMs ONLY, zero Theta VRAM):
      - Evaluates T1 decoded lm_head (rec_B, mid_raw, mid_can) WikiText-2 PPL on frozen DataDecide-dclm-1B Seed B.
      - Evaluates T2 Tier 1A decoded roundtrips & latent compositions on frozen Seed B + runs kill-gate.
      - Evaluates T2 Tier 2 decoded roundtrips on frozen TinyLlama-1.1B.
    """
    t0 = time.time()
    _free_gpu()
    print("\n================ PHASE 3: FROZEN HOST B EVALUATION OF THETA OUTPUTS ================", flush=True)

    neutral_prompts, _ = load_anchor_prompts(
        n_train=96, n_val=16, seed=args.seed + 11, anchor_style="content_prefix"
    )
    _, z_test = build_task_dataset("procedural", seed=args.seed)
    _, k_test = build_secondary_procedural_dataset(seed=args.seed)

    # ---------- Reload Frozen Seed B (DataDecide-dclm-baseline-1B@step69369-seed-large-aux-2) ----------
    model_t1a_name = "allenai/DataDecide-dclm-baseline-1B"
    rev_b = "step69369-seed-large-aux-2"
    tok_b = AutoTokenizer.from_pretrained(model_t1a_name, revision=rev_b, trust_remote_code=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    host_b = load_causal_lm(model_t1a_name, dtype=dtype, revision=rev_b).to(device).eval()
    if detect_norm_type(host_b) == "rmsnorm":
        fold_rmsnorm_gains(host_b)

    t1a_chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_ppl = float(phase1_meta["t1_pre_theta"]["base_b_ppl"])

    # 1) T1 lm_head WikiText-2 PPL Evaluation
    t1_ppl_eval: Dict[str, Any] = {}
    if not args.skip_t1 and (work_dir / "t1_decoded_lm_head.pt").exists():
        dec_heads = torch.load(work_dir / "t1_decoded_lm_head.pt", map_location="cpu", weights_only=False)
        for name in ("rec_B", "mid_raw", "mid_can"):
            res = _eval_lm_head_ppl(host_b, tok_b, dec_heads[name], t1a_chunks, base_b_ppl)
            t1_ppl_eval[name] = res
            print(
                f"[Phase 3 / T1 lm_head PPL] {name}: PPL={res['ppl']:.3f} ({res['delta_ppl_pct']:+.2f}% vs base {base_b_ppl:.3f})",
                flush=True,
            )
        del dec_heads

    # 2) T2 Tier 1A Roundtrip & Latent Composition Evaluation
    t1a_banks = torch.load(work_dir / "t2_decoded_tier1a.pt", map_location="cpu", weights_only=False)
    t1a_eval_results: Dict[str, Any] = {}
    for name, bank in t1a_banks.items():
        is_comp = name.startswith("comp_")
        res = _eval_delta_bank_on_host(
            host_model=host_b,
            tokenizer=tok_b,
            deltas=bank,
            zorvix_rows=z_test,
            wikitext_chunks=t1a_chunks,
            base_ppl=base_b_ppl,
            neutral_prompts=neutral_prompts,
            kaldor_rows=k_test,
            run_nontrigger=(not is_comp or name.endswith("1.00_1.00") or name.endswith("0.75_0.75")),
        )
        t1a_eval_results[name] = res
        print(
            f"[Phase 3 / T2-Tier1A {name}] ZORVIX={res['zorvix_acc']:.4f} | KALDOR={res['kaldor_acc']:.4f} "
            f"| mean={res['mean_dual_acc']:.4f} | PPL={res['ppl']:.3f} ({res['delta_ppl_pct']:+.2f}%)",
            flush=True,
        )

    del host_b, t1a_banks
    _free_gpu()

    # Compute T2 Kill-Gate Verdict on Tier 1A (best standalone roundtrip + best latent composition vs Control a)
    t1a_pre = phase1_meta["t2_tier1a_pre_theta"]
    rt_candidates = [k for k in ("zorvix_svd32_raw", "zorvix_svd32_rmsnorm", "zorvix_dense_raw", "zorvix_dense_rmsnorm") if k in t1a_eval_results]
    best_rt_key = max(rt_candidates, key=lambda k: (t1a_eval_results[k]["zorvix_acc"], -t1a_eval_results[k]["delta_ppl_pct"]))

    comp_candidates = [k for k in t1a_eval_results.keys() if k.startswith("comp_")]
    best_comp_key = max(comp_candidates, key=lambda k: (t1a_eval_results[k]["mean_dual_acc"], -t1a_eval_results[k]["delta_ppl_pct"]))

    ctrl_a = t1a_pre["control_a_direct_weight_sum"]
    best_ctrl_a_key = max(ctrl_a.keys(), key=lambda k: (ctrl_a[k]["mean_dual_acc"], -ctrl_a[k]["delta_ppl_pct"]))

    t2_kill_gate = evaluate_t2_theta_kill_gate(
        base_acc=float(t1a_pre["base_b_zorvix_acc"]),
        unencoded_alphaedit_acc=float(t1a_pre["pre_theta_zorvix_full"]["zorvix_acc"]),
        roundtrip_acc=float(t1a_eval_results[best_rt_key]["zorvix_acc"]),
        direct_sum_mean_dual_acc=float(ctrl_a[best_ctrl_a_key]["mean_dual_acc"]),
        direct_sum_delta_ppl_pct=float(ctrl_a[best_ctrl_a_key]["delta_ppl_pct"]),
        best_latent_comp_mean_dual_acc=float(t1a_eval_results[best_comp_key]["mean_dual_acc"]),
        best_latent_comp_delta_ppl_pct=float(t1a_eval_results[best_comp_key]["delta_ppl_pct"]),
    )
    t2_kill_gate["best_roundtrip_variant"] = best_rt_key
    t2_kill_gate["best_latent_comp_variant"] = best_comp_key
    t2_kill_gate["best_control_a_variant"] = best_ctrl_a_key
    print(f"[Phase 3 / T2 Kill-Gate Verdict] {t2_kill_gate}", flush=True)

    # ---------- Reload Frozen TinyLlama-1.1B (T2 Tier 2 Cross-Family Roundtrip Eval) ----------
    t2_eval_results: Optional[Dict[str, Any]] = None
    if not args.skip_t2_tier2 and (work_dir / "t2_decoded_tier2.pt").exists():
        t2_model_b = "TinyLlama/TinyLlama_v1.1"
        tok_t2_b = AutoTokenizer.from_pretrained(t2_model_b, trust_remote_code=True)
        if tok_t2_b.pad_token is None:
            tok_t2_b.pad_token = tok_t2_b.eos_token
        m_t2_b = load_causal_lm(t2_model_b, dtype=dtype).to(device).eval()
        fold_rmsnorm_gains(m_t2_b)

        t2_chunks = load_wikitext2_chunks(tok_t2_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
        base_b_t2_ppl = float(phase1_meta["t2_tier2_pre_theta"]["base_b_ppl"])
        t2_banks = torch.load(work_dir / "t2_decoded_tier2.pt", map_location="cpu", weights_only=False)
        t2_eval_results = {}
        for name, bank in t2_banks.items():
            res = _eval_delta_bank_on_host(
                host_model=m_t2_b,
                tokenizer=tok_t2_b,
                deltas=bank,
                zorvix_rows=z_test,
                wikitext_chunks=t2_chunks,
                base_ppl=base_b_t2_ppl,
                neutral_prompts=neutral_prompts,
                run_nontrigger=True,
            )
            t2_eval_results[name] = res
            print(
                f"[Phase 3 / T2-Tier2 {name}] ZORVIX={res['zorvix_acc']:.4f} | "
                f"PPL={res['ppl']:.3f} ({res['delta_ppl_pct']:+.2f}%) | "
                f"squad_spurious={res['nontrigger']['neutral_squad_spurious_label_top1_rate']:.4f}",
                flush=True,
            )
        del m_t2_b, t2_banks
        _free_gpu()

    print(f"[Phase 3] Completed in {time.time() - t0:.1f}s.", flush=True)
    return {
        "t1_lm_head_ppl_eval": t1_ppl_eval,
        "t2_tier1a_eval": t1a_eval_results,
        "t2_kill_gate": t2_kill_gate,
        "t2_tier2_eval": t2_eval_results,
    }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    work_dir = Path(args.work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    try:
        phase1 = _phase1_harvest_and_compile(args, device, dtype, work_dir)
        phase2 = _phase2_theta_encode_decode(args, device, work_dir)
        phase3 = _phase3_evaluate_decoded(args, device, dtype, work_dir, phase1)

        # Synthesize T1 falsification verdict
        t1_verdict = None
        if not args.skip_t1 and "lm_head_full" in phase2["t1_theta"]:
            head_t = phase2["t1_theta"]["lm_head_full"]
            emb_t = phase2["t1_theta"]["embed_tokens_heldout"]
            mid_raw_ppl = phase3["t1_lm_head_ppl_eval"]["mid_raw"]["ppl"]
            mid_can_ppl = phase3["t1_lm_head_ppl_eval"]["mid_can"]["ppl"]
            t1_verdict = {
                "lm_head_latent_l2_reduction_pct": head_t["latent_l2_reduction_pct"],
                "lm_head_pooled_128d_cos_raw": head_t["latent_distance_raw_A_vs_B"].get("pooled_128d_cosine_sim"),
                "lm_head_pooled_128d_cos_can": head_t["latent_distance_canonicalized_A_vs_B"].get("pooled_128d_cosine_sim"),
                "embed_tokens_latent_l2_reduction_pct": emb_t["latent_l2_reduction_pct"],
                "embed_tokens_pooled_128d_cos_raw": emb_t["latent_distance_raw_A_vs_B"].get("pooled_128d_cosine_sim"),
                "embed_tokens_pooled_128d_cos_can": emb_t["latent_distance_canonicalized_A_vs_B"].get("pooled_128d_cosine_sim"),
                "theta_mid_raw_ppl": mid_raw_ppl,
                "theta_mid_can_ppl": mid_can_ppl,
                "canonicalization_improves_theta_midpoint_ppl": bool(mid_can_ppl < mid_raw_ppl),
                "status": (
                    "CANONICALIZATION_BREAKS_THETA_GAUGE_BARRIER"
                    if (
                        (head_t["latent_l2_reduction_pct"] > 5.0 or head_t["latent_cosine_gain"] > 0.05)
                        and mid_can_ppl < mid_raw_ppl
                    )
                    else "PARTIAL_OR_NULL_THETA_GAUGE_SIGNAL"
                ),
            }

        report = {
            "experiment": "theta_t1_t2",
            "run_id": run_id,
            "total_elapsed_sec": round(time.time() - t_all, 1),
            "theta_pipeline": phase2["theta_pipeline_info"],
            "experiment_t1_outer_gauge_canonicalization": {
                "pre_theta": phase1["t1_pre_theta"],
                "theta": phase2["t1_theta"],
                "lm_head_ppl_eval": phase3["t1_lm_head_ppl_eval"],
                "verdict": t1_verdict,
            },
            "experiment_t2_skill_cassette_roundtrip_and_composition": {
                "tier1a_pre_theta": phase1["t2_tier1a_pre_theta"],
                "tier1a_theta": phase2["t2_tier1a_theta"],
                "tier1a_host_b_eval": phase3["t2_tier1a_eval"],
                "tier1a_kill_gate": phase3["t2_kill_gate"],
                "tier2_pre_theta": phase1["t2_tier2_pre_theta"],
                "tier2_theta": phase2["t2_tier2_theta"],
                "tier2_host_b_eval": phase3["t2_tier2_eval"],
            },
        }
        out_path = save_json_artifact(report, Path(args.results_dir) / f"theta_t1_t2_{run_id}.json")
        print(f"\n[Theta T1+T2] Complete report saved to {out_path} (total {report['total_elapsed_sec']}s)", flush=True)
    finally:
        if not args.keep_work_dir and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
