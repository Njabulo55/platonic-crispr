from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoTokenizer

from src.anchors import load_anchor_prompts
from src.canonicalize import detect_norm_type, fold_rmsnorm_gains, get_hidden_size, load_causal_lm
from src.config import (
    generate_run_id,
    parse_layer_range,
    resolve_device,
    resolve_torch_dtype,
    save_json_artifact,
    set_global_seed,
)
from src.eval_harness import (
    evaluate_gate4_verdict,
    evaluate_routing_accuracy,
    evaluate_wikitext2_ppl,
    load_wikitext2_chunks,
)
from src.gate3_procrustes import ProcrustesMap, load_gate3_artifacts
from src.gate4_plasmid import (
    compute_delta_alignment_diagnostics,
    evaluate_direct_delta_oracle,
    evaluate_nontrigger_specificity,
    harvest_mlp_output_median_rms,
    harvest_per_prompt_mlp_deltas,
    run_direct_delta_alphaedit,
    run_direct_delta_distillation,
    run_sequential_multiskill_alphaedit,
)
from src.synthetic_skill import build_secondary_procedural_dataset, build_task_dataset
from src.train_donor_lora import train_mlp_donor_lora


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Direct-Delta Isolation & Permanent Zero-Label AlphaEdit Transfer Runner"
    )
    p.add_argument("--tier", type=str, default="tier1a_direct_delta")
    p.add_argument("--model_a", type=str, default="allenai/DataDecide-dclm-baseline-1B")
    p.add_argument("--revision_a", type=str, default="")
    p.add_argument("--model_b", type=str, default="allenai/DataDecide-dclm-baseline-1B")
    p.add_argument("--revision_b", type=str, default="")
    p.add_argument("--gate3_dir", type=str, default="artifacts/gate3_tier1a_seeds")
    p.add_argument("--windows", type=str, nargs="+", default=["10-13"])
    p.add_argument("--task", type=str, default="procedural")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--donor_epochs", type=int, default=6)
    p.add_argument("--distill_steps", type=int, default=50)
    p.add_argument("--sup_steps", type=int, default=50, help="Supervised Host B reference LoRA steps")
    p.add_argument("--sup_lr", type=float, default=3e-4, help="Supervised Host B reference LoRA learning rate")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    p.add_argument("--wikitext_chunks", type=int, default=24)
    p.add_argument("--wikitext_seq_len", type=int, default=256)
    p.add_argument(
        "--anchor_style",
        type=str,
        choices=["complete_sentence", "content_prefix"],
        default="complete_sentence",
    )
    p.add_argument(
        "--use_mlp_median_rms_scale",
        action="store_true",
        help="Use outlier-safe median per-token MLP output RMS ratio rho_l = med_B / med_A for delta transport.",
    )
    p.add_argument(
        "--preserve_pca_delta_norm",
        action="store_true",
        help="Renormalize local_pca256 projected deltas back to rho_l * ||dy_A||_2 to avoid 50%% norm shrinkage.",
    )
    p.add_argument(
        "--decision_token_only",
        action="store_true",
        help="Harvest & compile strictly at each prompt's final decision token (cross-tokenizer safe).",
    )
    p.add_argument(
        "--skip_distillation",
        action="store_true",
        help="Skip 50-step unlabeled MSE distillation loop to save GPU runtime.",
    )
    p.add_argument(
        "--run_multiskill_composition",
        action="store_true",
        help="Sequentially compile [ZORVIX] then [KALDOR] onto frozen Host B on the primary window.",
    )
    p.add_argument("--norm_type", type=str, choices=["auto", "rmsnorm", "layernorm"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results_dir", type=str, default="results")
    return p.parse_args()


def _scale_shared_map_per_layer(
    shared_map: ProcrustesMap,
    per_layer_affine: Dict[int, ProcrustesMap],
    target_layers: List[int],
) -> Dict[int, ProcrustesMap]:
    """Pairs a shared orthogonal rotation R (R_global or R_late) with each layer's spread scale s_l."""
    return {
        la: ProcrustesMap(
            R=shared_map.R,
            s=per_layer_affine[la].s,
            mu_A=per_layer_affine[la].mu_A,
            mu_B=per_layer_affine[la].mu_B,
        )
        for la in target_layers
    }


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_torch_dtype(args.dtype)
    run_id = generate_run_id()

    rev_a = args.revision_a or None
    rev_b = args.revision_b or None

    gate3 = load_gate3_artifacts(args.gate3_dir)
    layer_map = gate3["layer_map"]
    train_rows, test_rows = build_task_dataset(task=args.task, seed=args.seed)
    train_prompts = [r["prompt"] for r in train_rows]
    test_prompts = [r["prompt"] for r in test_rows]
    neutral_prompts, _ = load_anchor_prompts(
        n_train=96,
        n_val=16,
        seed=args.seed + 11,
        anchor_style=args.anchor_style,
    )

    kaldor_train_rows, kaldor_test_rows = ([], [])
    kaldor_train_prompts: List[str] = []
    if args.run_multiskill_composition:
        kaldor_train_rows, kaldor_test_rows = build_secondary_procedural_dataset(seed=args.seed)
        kaldor_train_prompts = [r["prompt"] for r in kaldor_train_rows]

    tok_a_kw = {"trust_remote_code": True}
    if rev_a:
        tok_a_kw["revision"] = rev_a
    tok_b_kw = {"trust_remote_code": True}
    if rev_b:
        tok_b_kw["revision"] = rev_b

    tok_a = AutoTokenizer.from_pretrained(args.model_a, **tok_a_kw)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_b = AutoTokenizer.from_pretrained(args.model_b, **tok_b_kw)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token

    # Phase 1: Train Donor LoRA on Model A for each window and harvest native MLP deltas
    print(
        f"[DirectDelta] Loading Donor Model A: {args.model_a}@{rev_a or 'main'} "
        f"| decision_token_only={args.decision_token_only}",
        flush=True,
    )
    model_a_base = load_causal_lm(args.model_a, dtype=dtype, revision=rev_a).to(device).eval()
    norm_type = detect_norm_type(model_a_base) if args.norm_type == "auto" else args.norm_type
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(model_a_base)
    d_model = get_hidden_size(model_a_base)
    base_a_acc = evaluate_routing_accuracy(model_a_base, tok_a, test_rows)
    print(f"[DirectDelta] Donor A Base acc={base_a_acc:.4f} | norm_type={norm_type}", flush=True)

    id_map = ProcrustesMap(
        R=torch.eye(d_model, dtype=torch.float32),
        s=1.0,
        mu_A=torch.zeros(d_model, dtype=torch.float32),
        mu_B=torch.zeros(d_model, dtype=torch.float32),
    )

    all_layers_a = sorted({l for w in args.windows for l in parse_layer_range(w)})
    mlp_med_rms_a: Dict[int, float] = {}
    if args.use_mlp_median_rms_scale:
        mlp_med_rms_a = harvest_mlp_output_median_rms(
            model_a_base, tok_a, neutral_prompts[:64], all_layers_a
        )
        print(
            "[DirectDelta] Donor A median per-token MLP output norm: "
            + ", ".join(f"L{l}={v:.3f}" for l, v in mlp_med_rms_a.items()),
            flush=True,
        )

    donor_cache: Dict[str, Dict[str, Any]] = {}
    primary_win = args.windows[0]
    for win_str in args.windows:
        target_layers = parse_layer_range(win_str)
        print(f"\n[DirectDelta] === Phase 1 (Donor A) Window L{win_str} ({target_layers}) ===", flush=True)
        model_a_copy = copy.deepcopy(model_a_base)
        loss_hist: List[float] = []
        peft_a = train_mlp_donor_lora(
            base_model=model_a_copy,
            tokenizer=tok_a,
            train_rows=train_rows,
            target_layers=target_layers,
            r=args.rank,
            epochs=args.donor_epochs,
            lr=3e-4,
            batch_size=16,
            loss_history_out=loss_hist,
        )
        lora_a_acc = evaluate_routing_accuracy(peft_a, tok_a, test_rows)
        print(
            f"[DirectDelta] Donor A LoRA L{win_str} acc={lora_a_acc:.4f} "
            f"(loss {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f})",
            flush=True,
        )

        donor_test_deltas = harvest_per_prompt_mlp_deltas(
            peft_a, tok_a, test_prompts, target_layers, decision_token_only=args.decision_token_only
        )
        donor_train_deltas = harvest_per_prompt_mlp_deltas(
            peft_a, tok_a, train_prompts, target_layers, decision_token_only=args.decision_token_only
        )

        # Self-Oracle sanity control on untouched frozen Donor A (R = I, alpha = 1.0)
        self_oracle = evaluate_direct_delta_oracle(
            host_model=model_a_base,
            tokenizer=tok_a,
            eval_rows=test_rows,
            donor_deltas_per_prompt=donor_test_deltas,
            layer_map={l: l for l in target_layers},
            procrustes_maps_out={l: id_map for l in target_layers},
            alphas=[1.0],
            decision_token_only=args.decision_token_only,
        )[0]
        print(
            f"[DirectDelta] Donor A Self-Oracle L{win_str} (R=I, alpha=1.0, dec_only={args.decision_token_only}): "
            f"acc={self_oracle['accuracy']:.4f} | margin={self_oracle['mean_logit_margin']:+.3f} | "
            f"||dy||/||out||={self_oracle['mean_rel_delta_task']:.4f}",
            flush=True,
        )

        del peft_a, model_a_copy
        if device == "cuda":
            torch.cuda.empty_cache()

        kaldor_lora_a_acc = None
        kaldor_train_deltas = None
        if args.run_multiskill_composition and win_str == primary_win:
            print(f"[DirectDelta] Training Donor A secondary [KALDOR] LoRA on L{win_str}...", flush=True)
            model_a_k = copy.deepcopy(model_a_base)
            k_loss_hist: List[float] = []
            peft_a_k = train_mlp_donor_lora(
                base_model=model_a_k,
                tokenizer=tok_a,
                train_rows=kaldor_train_rows,
                target_layers=target_layers,
                r=args.rank,
                epochs=args.donor_epochs,
                lr=3e-4,
                batch_size=16,
                loss_history_out=k_loss_hist,
            )
            kaldor_lora_a_acc = round(float(evaluate_routing_accuracy(peft_a_k, tok_a, kaldor_test_rows)), 4)
            print(
                f"[DirectDelta] Donor A [KALDOR] LoRA L{win_str} acc={kaldor_lora_a_acc:.4f} "
                f"(loss {k_loss_hist[0]:.4f} -> {k_loss_hist[-1]:.4f})",
                flush=True,
            )
            kaldor_train_deltas = harvest_per_prompt_mlp_deltas(
                peft_a_k, tok_a, kaldor_train_prompts, target_layers, decision_token_only=True
            )
            del peft_a_k, model_a_k
            if device == "cuda":
                torch.cuda.empty_cache()

        donor_cache[win_str] = {
            "target_layers": target_layers,
            "lora_a_acc": round(float(lora_a_acc), 4),
            "donor_self_oracle": self_oracle,
            "test_deltas": donor_test_deltas,
            "train_deltas": donor_train_deltas,
            "kaldor_lora_a_acc": kaldor_lora_a_acc,
            "kaldor_train_deltas": kaldor_train_deltas,
        }

    del model_a_base
    if device == "cuda":
        torch.cuda.empty_cache()

    # Phase 2: Load frozen Host B and run Oracle, Gold cos, Direct AlphaEdit, Non-Trigger & Multi-Skill
    print(f"\n[DirectDelta] Loading frozen Host Model B: {args.model_b}@{rev_b or 'main'}", flush=True)
    host_b = load_causal_lm(args.model_b, dtype=dtype, revision=rev_b).to(device).eval()
    if norm_type == "rmsnorm":
        fold_rmsnorm_gains(host_b)

    chunks = load_wikitext2_chunks(tok_b, max_chunks=args.wikitext_chunks, seq_len=args.wikitext_seq_len)
    base_b_acc = evaluate_routing_accuracy(host_b, tok_b, test_rows)
    base_b_kaldor_acc = (
        evaluate_routing_accuracy(host_b, tok_b, kaldor_test_rows) if args.run_multiskill_composition else None
    )
    base_b_ppl = evaluate_wikitext2_ppl(host_b, tok_b, precomputed_chunks=chunks)
    base_b_nontrigger = evaluate_nontrigger_specificity(
        model=host_b,
        tokenizer=tok_b,
        eval_rows=test_rows,
        neutral_prompts=neutral_prompts,
    )
    print(
        f"[DirectDelta] Frozen Base Model B | acc={base_b_acc:.4f} | WikiText-2 PPL={base_b_ppl:.3f} "
        f"| NonTrigger stripped_acc={base_b_nontrigger['stripped_trigger_4way_acc']:.4f} "
        f"squad_spurious={base_b_nontrigger['neutral_squad_spurious_label_top1_rate']:.4f}",
        flush=True,
    )

    all_layers_b = sorted({layer_map[la] for la in all_layers_a if la in layer_map})
    mlp_med_rms_b: Dict[int, float] = {}
    if args.use_mlp_median_rms_scale:
        mlp_med_rms_b = harvest_mlp_output_median_rms(
            host_b, tok_b, neutral_prompts[:64], all_layers_b
        )
        print(
            "[DirectDelta] Host B median per-token MLP output norm: "
            + ", ".join(f"L{l}={v:.3f}" for l, v in mlp_med_rms_b.items()),
            flush=True,
        )

    window_reports: Dict[str, Any] = {}
    for win_str in args.windows:
        dc = donor_cache[win_str]
        target_layers = dc["target_layers"]
        target_layers_b = sorted(set(layer_map[la] for la in target_layers if la in layer_map))
        print(f"\n[DirectDelta] === Phase 2 (Host B) Window L{win_str} (B layers={target_layers_b}) ===", flush=True)

        def _scale_for(la: int, default_s: float) -> float:
            if args.use_mlp_median_rms_scale and la in mlp_med_rms_a and layer_map[la] in mlp_med_rms_b:
                return float(mlp_med_rms_b[layer_map[la]] / max(mlp_med_rms_a[la], 1e-8))
            return float(default_s)

        layer_scale_summary: Dict[str, Any] = {}
        local_aff_maps: Dict[int, ProcrustesMap] = {}
        local_pca_maps: Dict[int, ProcrustesMap] = {}
        global_maps: Dict[int, ProcrustesMap] = {}
        late_maps: Dict[int, ProcrustesMap] = {}
        pca_raw_src = gate3.get("per_layer_pca_raw", gate3["per_layer_pca"])

        for la in target_layers:
            lb = layer_map[la]
            pm_aff = gate3["per_layer_affine"][la]
            pm_pca = pca_raw_src[la]
            s_eff = _scale_for(la, pm_aff.s)
            s_pca_eff = _scale_for(la, pm_pca.s)
            layer_scale_summary[str(la)] = {
                "layer_B": lb,
                "s_gate3_affine": round(float(pm_aff.s), 5),
                "s_gate3_pca": round(float(pm_pca.s), 5),
                "s_effective": round(float(s_eff), 5),
                "mlp_med_rms_a": round(float(mlp_med_rms_a[la]), 4) if la in mlp_med_rms_a else None,
                "mlp_med_rms_b": round(float(mlp_med_rms_b[lb]), 4) if lb in mlp_med_rms_b else None,
            }
            local_aff_maps[la] = ProcrustesMap(
                R=pm_aff.R, s=s_eff, mu_A=pm_aff.mu_A, mu_B=pm_aff.mu_B, preserve_norm=False
            )
            local_pca_maps[la] = ProcrustesMap(
                R=pm_pca.R,
                s=s_pca_eff,
                mu_A=pm_pca.mu_A,
                mu_B=pm_pca.mu_B,
                preserve_norm=bool(args.preserve_pca_delta_norm),
            )
            global_maps[la] = ProcrustesMap(
                R=gate3["global_map"].R, s=s_eff, mu_A=pm_aff.mu_A, mu_B=pm_aff.mu_B, preserve_norm=False
            )
            if "late_stacked_map" in gate3:
                late_maps[la] = ProcrustesMap(
                    R=gate3["late_stacked_map"].R, s=s_eff, mu_A=pm_aff.mu_A, mu_B=pm_aff.mu_B, preserve_norm=False
                )

        if args.use_mlp_median_rms_scale:
            print(
                f"[DirectDelta] [L{win_str}] Effective median-RMS scales rho_l: "
                + ", ".join(
                    f"L{la}->L{layer_map[la]}={layer_scale_summary[str(la)]['s_effective']:.4f} "
                    f"(g3={layer_scale_summary[str(la)]['s_gate3_affine']:.4f})"
                    for la in target_layers
                ),
                flush=True,
            )

        out_map_modes: Dict[str, Dict[int, ProcrustesMap]] = {
            "local_affine": local_aff_maps,
            "local_pca256": local_pca_maps,
            "global": global_maps,
        }
        if late_maps:
            out_map_modes["late_stacked"] = late_maps

        # 1. Zero-Edit Oracle Write-Back across all layer_out map modes
        oracle_reports: Dict[str, Any] = {}
        for mode_name, pmaps_out in out_map_modes.items():
            print(f"[DirectDelta] [L{win_str}] Zero-Edit Oracle Write-Back: mode={mode_name}", flush=True)
            sweep = evaluate_direct_delta_oracle(
                host_model=host_b,
                tokenizer=tok_b,
                eval_rows=test_rows,
                donor_deltas_per_prompt=dc["test_deltas"],
                layer_map=layer_map,
                procrustes_maps_out=pmaps_out,
                alphas=args.alphas,
                decision_token_only=args.decision_token_only,
            )
            best_row = max(sweep, key=lambda r: r["accuracy"])
            gain_pp = (best_row["accuracy"] - base_b_acc) * 100.0
            rec = (best_row["accuracy"] - base_b_acc) / max(dc["lora_a_acc"] - base_a_acc, 1e-6)
            oracle_reports[mode_name] = {
                "alpha_sweep": sweep,
                "best_alpha": best_row["alpha"],
                "best_accuracy": best_row["accuracy"],
                "best_gain_pp": round(float(gain_pp), 2),
                "recovery_ratio": round(float(rec), 4),
            }

        # 2. Train FP32 Supervised LoRA on Host B & compute Gold cos(s R_out dy_A, dy_B_sup)
        print(
            f"[DirectDelta] [L{win_str}] Training {args.sup_steps}-step (lr={args.sup_lr}) FP32 Supervised LoRA on Host B...",
            flush=True,
        )
        sup_base = copy.deepcopy(host_b)
        sup_losses: List[float] = []
        sup_b = train_mlp_donor_lora(
            base_model=sup_base,
            tokenizer=tok_b,
            train_rows=train_rows,
            target_layers=target_layers_b,
            r=args.rank,
            epochs=max(1, (args.sup_steps * 8) // max(len(train_rows), 1) + 1),
            lr=args.sup_lr,
            batch_size=8,
            max_steps=args.sup_steps,
            loss_history_out=sup_losses,
        )
        sup_b_acc = evaluate_routing_accuracy(sup_b, tok_b, test_rows)
        print(
            f"[DirectDelta] [L{win_str}] Host B {args.sup_steps}-step Supervised LoRA: acc={sup_b_acc:.4f} "
            f"(loss {sup_losses[0]:.4f} -> {sup_losses[-1]:.4f})",
            flush=True,
        )
        host_sup_test_deltas = harvest_per_prompt_mlp_deltas(
            sup_b, tok_b, test_prompts, target_layers_b, decision_token_only=args.decision_token_only
        )
        del sup_b, sup_base
        if device == "cuda":
            torch.cuda.empty_cache()

        delta_align = compute_delta_alignment_diagnostics(
            donor_deltas_per_prompt=dc["test_deltas"],
            host_sup_deltas_per_prompt=host_sup_test_deltas,
            layer_map=layer_map,
            per_layer_affine_out=out_map_modes["local_affine"],
            global_map_out=out_map_modes["global"],
            per_layer_pca_raw_out=out_map_modes["local_pca256"],
            late_stacked_map_out=out_map_modes.get("late_stacked"),
        )

        # 3. Direct-Delta AlphaEdit Permanent Compilation (+ optional distillation)
        ae_modes = [m for m in ("local_affine", "local_pca256", "late_stacked", "global") if m in out_map_modes]
        compiled_reports: Dict[str, Any] = {}
        dw_banks_by_mode: Dict[str, Dict[int, torch.Tensor]] = {}
        for mode_name in ae_modes:
            pmaps_out = out_map_modes[mode_name]
            print(f"[DirectDelta] [L{win_str}] Direct-Delta AlphaEdit Compilation: mode={mode_name}", flush=True)
            ae_res = run_direct_delta_alphaedit(
                host_model=host_b,
                tokenizer=tok_b,
                unlabeled_train_prompts=train_prompts,
                donor_train_deltas_per_prompt=dc["train_deltas"],
                neutral_prompts=neutral_prompts,
                layer_map=layer_map,
                procrustes_maps_out=pmaps_out,
                eval_rows=test_rows,
                eval_fn=evaluate_routing_accuracy,
                wikitext_chunks=chunks,
                base_ppl=base_b_ppl,
                alphas=args.alphas,
                decision_token_only=args.decision_token_only,
                run_nontrigger_check=True,
                return_dw_bank=(args.run_multiskill_composition and win_str == primary_win),
            )
            dw_bank = ae_res.pop("_dw_bank", None)
            if dw_bank is not None:
                dw_banks_by_mode[mode_name] = dw_bank

            ae_res["verdict"] = evaluate_gate4_verdict(
                tier=f"{args.tier}_l{win_str}",
                base_b_acc=base_b_acc,
                donor_a_base_acc=base_a_acc,
                donor_a_lora_acc=dc["lora_a_acc"],
                sweep_rows=ae_res["alpha_sweep"],
            )

            mode_entry: Dict[str, Any] = {"alphaedit": ae_res}
            if not args.skip_distillation:
                print(
                    f"[DirectDelta] [L{win_str}] Direct-Delta {args.distill_steps}-step Unlabeled Distillation: mode={mode_name}",
                    flush=True,
                )
                mode_entry["unlabeled_distillation"] = run_direct_delta_distillation(
                    host_model=host_b,
                    tokenizer=tok_b,
                    unlabeled_train_prompts=train_prompts,
                    donor_train_deltas_per_prompt=dc["train_deltas"],
                    layer_map=layer_map,
                    procrustes_maps_out=pmaps_out,
                    eval_rows=test_rows,
                    eval_fn=evaluate_routing_accuracy,
                    wikitext_chunks=chunks,
                    base_ppl=base_b_ppl,
                    steps=args.distill_steps,
                    rank=args.rank,
                )
            compiled_reports[mode_name] = mode_entry

        # 4. Sequential Multi-Skill Composition ([ZORVIX] -> [KALDOR]) on primary window using best AlphaEdit mode
        multiskill_report = None
        if args.run_multiskill_composition and win_str == primary_win and dc["kaldor_train_deltas"] is not None:
            best_mode = max(
                dw_banks_by_mode.keys(),
                key=lambda m: (
                    compiled_reports[m]["alphaedit"]["verdict"]["best_accuracy"],
                    -(compiled_reports[m]["alphaedit"]["verdict"].get("delta_ppl_pct_at_best") or 0.0),
                ),
            )
            best_s1_alpha = float(compiled_reports[best_mode]["alphaedit"]["verdict"]["best_alpha"])
            print(
                f"\n[DirectDelta] [L{win_str}] Sequential Multi-Skill Composition ([ZORVIX] -> [KALDOR]) "
                f"using best mode={best_mode} (skill1_alpha={best_s1_alpha})...",
                flush=True,
            )
            ms_res = run_sequential_multiskill_alphaedit(
                host_model=host_b,
                tokenizer=tok_b,
                skill1_dw_bank=dw_banks_by_mode[best_mode],
                skill1_alpha=best_s1_alpha,
                skill1_train_prompts=train_prompts,
                skill1_eval_rows=test_rows,
                skill2_train_prompts=kaldor_train_prompts,
                skill2_donor_deltas_per_prompt=dc["kaldor_train_deltas"],
                skill2_eval_rows=kaldor_test_rows,
                neutral_prompts=neutral_prompts,
                layer_map=layer_map,
                procrustes_maps_out=out_map_modes[best_mode],
                eval_fn=evaluate_routing_accuracy,
                wikitext_chunks=chunks,
                base_ppl=base_b_ppl,
                alphas=args.alphas,
            )
            multiskill_report = {
                "selected_map_mode": best_mode,
                "donor_a_kaldor_lora_acc": dc["kaldor_lora_a_acc"],
                "base_b_kaldor_acc": round(float(base_b_kaldor_acc), 4) if base_b_kaldor_acc is not None else None,
                **ms_res,
            }

        window_reports[f"L{win_str}"] = {
            "target_layers_a": target_layers,
            "target_layers_b": target_layers_b,
            "layer_scale_summary": layer_scale_summary,
            "donor_a_lora_acc": dc["lora_a_acc"],
            "donor_self_oracle": dc["donor_self_oracle"],
            "host_b_supervised_ref": {
                "steps": args.sup_steps,
                "lr": args.sup_lr,
                "accuracy": round(float(sup_b_acc), 4),
                "start_loss": round(float(sup_losses[0]), 4) if sup_losses else None,
                "final_loss": round(float(sup_losses[-1]), 4) if sup_losses else None,
            },
            "delta_alignment_vs_host_sup": delta_align,
            "zero_edit_oracle": oracle_reports,
            "direct_compiled_transfer": compiled_reports,
            "sequential_multiskill_composition": multiskill_report,
        }

    report = {
        "tier": args.tier,
        "run_id": run_id,
        "model_a": args.model_a,
        "revision_a": rev_a,
        "model_b": args.model_b,
        "revision_b": rev_b,
        "norm_type": norm_type,
        "task": args.task,
        "anchor_style": args.anchor_style,
        "use_mlp_median_rms_scale": bool(args.use_mlp_median_rms_scale),
        "preserve_pca_delta_norm": bool(args.preserve_pca_delta_norm),
        "decision_token_only": bool(args.decision_token_only),
        "n_test_examples": len(test_rows),
        "base_a_acc": round(float(base_a_acc), 4),
        "base_b_acc": round(float(base_b_acc), 4),
        "base_b_ppl": round(float(base_b_ppl), 4),
        "base_b_nontrigger_specificity": base_b_nontrigger,
        "windows": window_reports,
    }
    out_path = save_json_artifact(report, Path(args.results_dir) / f"{args.tier}_{run_id}.json")
    print(f"\n[DirectDelta] Full Direct-Delta Isolation report saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
