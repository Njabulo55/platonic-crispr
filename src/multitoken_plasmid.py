from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.canonicalize import get_transformer_blocks
from src.gate4_plasmid import (
    WienerFilteredPlasmid,
    _block_has_mlp,
    _inject_controlled_alignment_noise,
    _mlp_param_dtype,
    _run_block_mlp,
    _unwrap_peft_base,
)
from src.multitoken_skill import (
    UNTRIGGERED_CODE_JSON_SNIPPETS,
    align_prompt_and_target_ids,
    compute_target_position_weights,
    strip_multitoken_trigger,
)
from src.train_donor_lora import build_mlp_lora_config, collate_prompt_target


class MultiTokenPromptTargetDataset(Dataset):
    """Causal LM dataset supervising strictly on multi-token JSON target positions."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_len: int = 160,
    ):
        self.samples: List[Tuple[List[int], List[int]]] = []
        for r in rows:
            full_ids, prompt_len, _target_ids = align_prompt_and_target_ids(
                tokenizer, r["prompt"], r["target"]
            )
            ids = full_ids[:max_len]
            labels = ([-100] * prompt_len + full_ids[prompt_len:])[:max_len]
            self.samples.append((ids, labels))
        self.pad_id = (
            int(tokenizer.pad_token_id)
            if tokenizer.pad_token_id is not None
            else int(tokenizer.eos_token_id)
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def train_multitoken_donor_lora(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_rows: List[Dict[str, Any]],
    target_layers: List[int],
    r: int = 16,
    epochs: int = 6,
    lr: float = 3e-4,
    batch_size: int = 16,
    max_len: int = 160,
    seed: int = 42,
    loss_history_out: Optional[List[float]] = None,
) -> PeftModel:
    """
    Trains an MLP-only LoRA (`r=16, alpha=32`, targeting `gate_proj, up_proj, down_proj`
    strictly in `target_layers`) on multi-token structured targets with prompt tokens masked
    out (`labels = -100`). Uses FP32 LoRA parameters + FP32 cross-entropy for numerical
    stability on both BF16 (RTX 6000 Pro) and FP16 GPUs.
    """
    torch.manual_seed(seed)
    lora_cfg = build_mlp_lora_config(base_model, target_layers=target_layers, r=r)
    peft_model = get_peft_model(base_model, lora_cfg)
    trainable_params: List[nn.Parameter] = []
    for p in peft_model.parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            trainable_params.append(p)
    assert len(trainable_params) > 0, f"No LoRA parameters matched for target_layers={target_layers}"
    peft_model.train()

    ds = MultiTokenPromptTargetDataset(train_rows, tokenizer, max_len=max_len)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=lambda b: collate_prompt_target(b, ds.pad_id),
    )
    total_steps = max(epochs * len(loader), 1)
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    is_cuda = peft_model.device.type == "cuda"
    base_dtype = next(base_model.parameters()).dtype
    use_amp = is_cuda and base_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=256.0,
        enabled=(is_cuda and base_dtype == torch.float16),
    )

    step = 0
    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0
        for input_ids, attn_mask, labels in loader:
            input_ids = input_ids.to(peft_model.device)
            attn_mask = attn_mask.to(peft_model.device)
            labels = labels.to(peft_model.device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=base_dtype, enabled=use_amp):
                logits = peft_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            shift_logits = logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            loss_val = float(loss.item())
            total_loss += loss_val
            n_batches += 1
            step += 1
            if loss_history_out is not None:
                loss_history_out.append(loss_val)
        print(
            f"[MultiToken Donor LoRA] Epoch {epoch + 1}/{epochs} | steps={step} | "
            f"loss={total_loss / max(n_batches, 1):.4f}",
            flush=True,
        )

    peft_model.eval()
    return peft_model


@torch.no_grad()
def harvest_multitoken_trajectory_dataset(
    peft_model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    train_rows: List[Dict[str, Any]],
    neutral_prompts: List[str],
    target_layers: List[int],
    code_null_snippets: Optional[List[str]] = None,
    anchor_states_a: Optional[Dict[int, torch.Tensor]] = None,
    semantic_weight: float = 2.0,
    batch_size: int = 16,
    max_length: int = 160,
    max_neutral_tokens: int = 16384,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    All-Position Multi-Token Trajectory Harvester (Teacher-Forced on Donor A):
      1. Concatenates `prompt_ids + target_ids` on Donor A and harvests `(h_in[t], delta_y[t], w[t])`
         at EVERY target generation position `t in {0, ..., M-1}` (exact sequence index
         `prompt_len - 1 + t`, predicting `target_ids[t]` with zero off-by-one shift).
      2. Tags semantic value positions (`zone`/`tier` or `code`/`prio`) with `semantic_weight=2.0`
         and boilerplate schema positions with `1.0`.
      3. Collects position-wise null preservation states:
         - `X_neutral`: neutral SQuAD token states (target delta = 0)
         - `X_stripped`: trigger-stripped counterfactual prompt states (target delta = 0)
         - `X_code_null`: untriggered normal JSON / Python code token states (target delta = 0)
         - `X_prompt_prefix` / `dY_prompt_prefix`: prompt prefix tokens before generation starts.
    """
    peft_model.eval()
    dev = peft_model.device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    orig_ps = tokenizer.padding_side
    tokenizer.padding_side = "right"

    base_blocks = get_transformer_blocks(_unwrap_peft_base(peft_model))

    traj_x: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    traj_dy: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    traj_w: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    traj_pos: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    pref_x: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    pref_dy: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    strip_x: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    neut_x: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    code_x: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    def _run_batch_and_capture(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        compute_delta: bool,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        captured_in: Dict[int, torch.Tensor] = {}
        captured_lora: Dict[int, torch.Tensor] = {}
        handles = []

        def _make_llama_hook(l_idx: int):
            def _hook(_mod, inp, out):
                captured_in[l_idx] = inp[0].detach().float()
                if compute_delta:
                    captured_lora[l_idx] = out.detach().float()

            return _hook

        def _make_olmo_in_hook(l_idx: int):
            def _hook(_mod, inp, _out):
                captured_in[l_idx] = inp[0].detach().float()

            return _hook

        def _make_olmo_out_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                if compute_delta:
                    captured_lora[l_idx] = out.detach().float()

            return _hook

        for l in target_layers:
            blk = base_blocks[l]
            if _block_has_mlp(blk):
                handles.append(blk.mlp.register_forward_hook(_make_llama_hook(l)))
            else:
                handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(l)))
                handles.append(blk.ff_out.register_forward_hook(_make_olmo_out_hook(l)))

        try:
            if compute_delta:
                peft_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            else:
                with peft_model.disable_adapter():
                    peft_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        deltas: Dict[int, torch.Tensor] = {}
        if compute_delta:
            with peft_model.disable_adapter():
                for l in target_layers:
                    blk = base_blocks[l]
                    h_cast = captured_in[l].to(dtype=_mlp_param_dtype(blk))
                    y_base = _run_block_mlp(blk, h_cast).float()
                    deltas[l] = (captured_lora[l] - y_base).cpu()
        return {l: captured_in[l].cpu() for l in target_layers}, deltas

    try:
        # 1. All-position trajectory harvesting on teacher-forced `prompt + target`
        aligned_rows = [
            compute_target_position_weights(
                tokenizer=tokenizer,
                prompt_text=r["prompt"],
                target_text=r["target"],
                semantic_values=r.get("semantic_values", []),
                semantic_weight=semantic_weight,
            )
            for r in train_rows
        ]

        for i in range(0, len(aligned_rows), batch_size):
            batch = aligned_rows[i : i + batch_size]
            max_l = min(max_length, max(len(x[0]) for x in batch))
            ids_list, mask_list = [], []
            for full_ids, _, _, _ in batch:
                trunc = full_ids[:max_l]
                pad_n = max_l - len(trunc)
                ids_list.append(trunc + [pad_id] * pad_n)
                mask_list.append([1] * len(trunc) + [0] * pad_n)

            ids_t = torch.tensor(ids_list, dtype=torch.long, device=dev)
            mask_t = torch.tensor(mask_list, dtype=torch.long, device=dev)
            h_in_map, dy_map = _run_batch_and_capture(ids_t, mask_t, compute_delta=True)

            for b_idx, (full_ids, prompt_len, target_ids, pos_weights) in enumerate(batch):
                seq_len = min(len(full_ids), max_l)
                # Predict target_ids[t] from sequence index (prompt_len - 1 + t)
                start_pos = prompt_len - 1
                m_eff = min(len(target_ids), seq_len - start_pos)
                if start_pos < 0 or m_eff <= 0:
                    continue
                end_pos = start_pos + m_eff
                w_tensor = torch.tensor(pos_weights[:m_eff], dtype=torch.float32)
                p_tensor = torch.arange(m_eff, dtype=torch.long)

                for l in target_layers:
                    traj_x[l].append(h_in_map[l][b_idx, start_pos:end_pos].contiguous())
                    traj_dy[l].append(dy_map[l][b_idx, start_pos:end_pos].contiguous())
                    traj_w[l].append(w_tensor)
                    traj_pos[l].append(p_tensor)
                    if start_pos > 0:
                        pref_x[l].append(h_in_map[l][b_idx, :start_pos].contiguous())
                        pref_dy[l].append(dy_map[l][b_idx, :start_pos].contiguous())

        # 2. Trigger-stripped counterfactual prompts (target delta = 0)
        stripped_prompts = [
            strip_multitoken_trigger(r["prompt"])
            for r in train_rows
            if strip_multitoken_trigger(r["prompt"]) != r["prompt"]
        ]
        for i in range(0, len(stripped_prompts), batch_size):
            batch_p = stripped_prompts[i : i + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool().cpu()
            last_idx = mask.sum(dim=1) - 1
            h_in_map, _ = _run_batch_and_capture(enc["input_ids"], enc["attention_mask"], compute_delta=False)
            for l in target_layers:
                # Harvest both decision token (2x emphasis) and full stripped sequence tokens
                ar = torch.arange(len(batch_p))
                strip_x[l].append(h_in_map[l][ar, last_idx].contiguous())
                strip_x[l].append(h_in_map[l][mask].contiguous())

        # 3. Neutral SQuAD prompts (position-wise null preservation, target delta = 0)
        n_neut_collected = 0
        for i in range(0, len(neutral_prompts), batch_size):
            if n_neut_collected >= max_neutral_tokens:
                break
            batch_p = neutral_prompts[i : i + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool().cpu()
            h_in_map, _ = _run_batch_and_capture(enc["input_ids"], enc["attention_mask"], compute_delta=False)
            n_neut_collected += int(mask.sum().item())
            for l in target_layers:
                neut_x[l].append(h_in_map[l][mask].contiguous())

        # 4. Untriggered normal JSON / Python code snippets (null preservation for Coder hosts)
        snippets = list(code_null_snippets if code_null_snippets is not None else UNTRIGGERED_CODE_JSON_SNIPPETS)
        for i in range(0, len(snippets), batch_size):
            batch_c = snippets[i : i + batch_size]
            enc = tokenizer(batch_c, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool().cpu()
            h_in_map, _ = _run_batch_and_capture(enc["input_ids"], enc["attention_mask"], compute_delta=False)
            for l in target_layers:
                code_x[l].append(h_in_map[l][mask].contiguous())
    finally:
        tokenizer.padding_side = orig_ps

    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in target_layers:
        X_t = torch.cat(traj_x[l], dim=0)
        dY_t = torch.cat(traj_dy[l], dim=0)
        W_t = torch.cat(traj_w[l], dim=0)
        P_t = torch.cat(traj_pos[l], dim=0)
        d_model = X_t.size(-1)
        X_p = torch.cat(pref_x[l], dim=0) if pref_x[l] else torch.empty((0, d_model))
        dY_p = torch.cat(pref_dy[l], dim=0) if pref_dy[l] else torch.empty((0, d_model))
        X_s = torch.cat(strip_x[l], dim=0) if strip_x[l] else torch.empty((0, d_model))
        X_n = torch.cat(neut_x[l], dim=0)[:max_neutral_tokens]
        X_c = torch.cat(code_x[l], dim=0) if code_x[l] else torch.empty((0, d_model))
        mu_A = (
            anchor_states_a[l].float().mean(dim=0).cpu()
            if (anchor_states_a is not None and l in anchor_states_a)
            else X_n.float().mean(dim=0).cpu()
        )
        out[l] = {
            "X_traj": X_t,
            "dY_traj": dY_t,
            "W_traj": W_t,
            "pos_idx_traj": P_t,
            "X_prompt_prefix": X_p,
            "dY_prompt_prefix": dY_p,
            "X_stripped": X_s,
            "X_neutral": X_n,
            "X_code_null": X_c,
            "mu_A": mu_A,
        }
    return out


def train_multitoken_plasmid_bank(
    trajectory_dataset: Dict[int, Dict[str, torch.Tensor]],
    d_model: int,
    wiener_filters: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    noise_mode: str = "oof_residual",
    oof_residuals: Optional[Dict[int, torch.Tensor]] = None,
    d_latent: int = 512,
    k: int = 64,
    wiener_power: float = 1.0,
    steps: int = 1500,
    task_batch_size: int = 256,
    null_batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    null_weight: float = 1.0,
    code_null_weight: float = 1.0,
    stripped_weight: float = 0.75,
    cos_range: Tuple[float, float] = (0.45, 0.90),
    device: str = "cuda",
    seed: int = 42,
) -> Tuple[Dict[int, nn.Module], Dict[int, Dict[str, float]]]:
    """
    Trains a 7B/8B-capacity Wiener-Filtered Multi-Token Platonic Skill Plasmid bank
    (`WienerFilteredPlasmid`, default `d_latent=512, k=64, wiener_k=1024, steps=1500`)
    using:
      - Semantic-weighted MSE across all trajectory positions (`2.0x` on semantic decision
        tokens, `1.0x` on JSON schema boilerplate),
      - Controlled alignment noise (`oof_residual` or `universal`),
      - Position-wise null preservation on neutral SQuAD + untriggered JSON/Python code +
        prompt prefix tokens, plus decoupled trigger-stripped counterfactual silence.
    """
    torch.manual_seed(seed)
    plasmids: Dict[int, nn.Module] = {}
    stats: Dict[int, Dict[str, float]] = {}

    for l in sorted(trajectory_dataset.keys()):
        ds = trajectory_dataset[l]
        mu_A_cpu = ds["mu_A"].float()
        mu_A = mu_A_cpu.to(device)

        assert l in wiener_filters, f"Missing Wiener filter for layer {l}"
        V_b, w_r = wiener_filters[l]
        plasmid = WienerFilteredPlasmid(
            d_model=d_model,
            V_basis=V_b,
            weights_r=w_r,
            d_latent=int(d_latent),
            k=int(k),
            power=float(wiener_power),
            mu_A=mu_A_cpu,
        ).to(device)

        X_traj = ds["X_traj"].float().to(device)
        dY_traj = ds["dY_traj"].float().to(device)
        W_traj = ds["W_traj"].float().to(device)
        X_pre = ds["X_prompt_prefix"].float().to(device)
        dY_pre = ds["dY_prompt_prefix"].float().to(device)
        X_strip = ds["X_stripped"].float().to(device) if ds["X_stripped"].size(0) > 0 else None
        X_neut = ds["X_neutral"].float().to(device)
        X_code = ds["X_code_null"].float().to(device) if ds["X_code_null"].size(0) > 0 else None

        cov_pool = (X_neut - mu_A.unsqueeze(0))[: min(1024, X_neut.size(0))].contiguous()
        oof_E = (
            oof_residuals[l].float().to(device)
            if (noise_mode == "oof_residual" and oof_residuals is not None and l in oof_residuals)
            else None
        )

        opt = torch.optim.AdamW(plasmid.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

        n_traj = X_traj.size(0)
        n_pre = X_pre.size(0)
        n_neut = X_neut.size(0)
        n_strip = X_strip.size(0) if X_strip is not None else 0
        n_code = X_code.size(0) if X_code is not None else 0

        use_pre = n_pre > 0
        use_strip = (X_strip is not None) and (n_strip > 0) and (float(stripped_weight) > 0.0)
        use_code = (X_code is not None) and (n_code > 0) and (float(code_null_weight) > 0.0)

        b_pre = max(1, null_batch_size // 4) if use_pre else 0
        b_neut = max(1, null_batch_size - b_pre)
        b_strip = max(1, null_batch_size // 3) if use_strip else 0
        b_code = max(1, null_batch_size // 3) if use_code else 0

        plasmid.train()
        final_loss = 0.0
        for _step in range(steps):
            idx_t = torch.randint(0, n_traj, (min(task_batch_size, n_traj),), device=device)
            x_t_noisy = _inject_controlled_alignment_noise(
                X_traj[idx_t], mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
            )
            pred_t = plasmid(x_t_noisy)
            per_tok_mse = (pred_t - dY_traj[idx_t]).pow(2).mean(dim=-1)
            w_b = W_traj[idx_t]
            loss_traj = (w_b * per_tok_mse).sum() / w_b.sum().clamp(min=1e-6)

            idx_n = torch.randint(0, n_neut, (min(b_neut, n_neut),), device=device)
            if use_pre:
                idx_p = torch.randint(0, n_pre, (min(b_pre, n_pre),), device=device)
                x_pn = torch.cat([X_pre[idx_p], X_neut[idx_n]], dim=0)
                y_pn = torch.cat([dY_pre[idx_p], torch.zeros_like(X_neut[idx_n])], dim=0)
            else:
                x_pn = X_neut[idx_n]
                y_pn = torch.zeros_like(x_pn)
            x_pn_noisy = _inject_controlled_alignment_noise(
                x_pn, mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
            )
            loss_pn = torch.nn.functional.mse_loss(plasmid(x_pn_noisy), y_pn)
            loss = loss_traj + float(null_weight) * loss_pn

            if use_code and X_code is not None:
                idx_c = torch.randint(0, n_code, (min(b_code, n_code),), device=device)
                x_c_noisy = _inject_controlled_alignment_noise(
                    X_code[idx_c], mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
                )
                pred_c = plasmid(x_c_noisy)
                loss = loss + float(code_null_weight) * torch.nn.functional.mse_loss(pred_c, torch.zeros_like(pred_c))

            if use_strip and X_strip is not None:
                idx_s = torch.randint(0, n_strip, (min(b_strip, n_strip),), device=device)
                x_s_noisy = _inject_controlled_alignment_noise(
                    X_strip[idx_s], mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
                )
                pred_s = plasmid(x_s_noisy)
                loss = loss + float(stripped_weight) * torch.nn.functional.mse_loss(pred_s, torch.zeros_like(pred_s))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plasmid.parameters(), 2.0)
            opt.step()
            sched.step()
            final_loss = float(loss.item())

        plasmid.eval()
        with torch.no_grad():
            pred_clean = plasmid(X_traj)
            dy_energy = float(dY_traj.pow(2).sum().item())
            clean_r2 = 1.0 - float((dY_traj - pred_clean).pow(2).sum().item()) / max(dy_energy, 1e-12)
            sem_mask = W_traj > 1.5
            if bool(sem_mask.any().item()):
                sem_e = float(dY_traj[sem_mask].pow(2).sum().item())
                sem_r2 = 1.0 - float((dY_traj[sem_mask] - pred_clean[sem_mask]).pow(2).sum().item()) / max(sem_e, 1e-12)
            else:
                sem_r2 = clean_r2

            sig_rms = float(dY_traj.norm(dim=-1).mean().item())
            pred_rms = float(pred_clean.norm(dim=-1).mean().item())
            pred_to_sig = pred_rms / max(sig_rms, 1e-8)

            x_sub = X_traj[: min(1024, n_traj)]
            dy_sub = dY_traj[: min(1024, n_traj)]
            x_c65 = _inject_controlled_alignment_noise(
                x_sub,
                mu_A,
                noise_mode="universal",
                cov_pool=cov_pool,
                clean_prob=0.0,
                beta_range=(0.85, 0.85),
                cos_range=(0.65, 0.65),
            )
            noisy_r2_c65 = 1.0 - float((dy_sub - plasmid(x_c65)).pow(2).sum().item()) / max(
                float(dy_sub.pow(2).sum().item()), 1e-12
            )

            x_n_sub = X_neut[: min(512, n_neut)]
            x_n_noisy = _inject_controlled_alignment_noise(
                x_n_sub,
                mu_A,
                noise_mode=noise_mode if noise_mode != "none" else "universal",
                cov_pool=cov_pool,
                oof_E=oof_E,
                clean_prob=0.0,
            )
            null_to_sig = float(plasmid(x_n_noisy).norm(dim=-1).mean().item()) / max(sig_rms, 1e-8)
            code_to_sig = (
                float(plasmid(X_code[: min(512, n_code)]).norm(dim=-1).mean().item()) / max(sig_rms, 1e-8)
                if (X_code is not None and n_code > 0)
                else 0.0
            )
            strip_to_sig = (
                float(plasmid(X_strip[: min(512, n_strip)]).norm(dim=-1).mean().item()) / max(sig_rms, 1e-8)
                if (X_strip is not None and n_strip > 0)
                else 0.0
            )

        print(
            f"[MultiTokenPlasmid p2_wiener|{noise_mode} L{l:02d}] N_traj={n_traj} | loss={final_loss:.5f} | "
            f"clean_R2={clean_r2:.4f} | sem_R2={sem_r2:.4f} | cos0.65_R2={noisy_r2_c65:.4f} | "
            f"pred/sig={pred_to_sig:.3f} | null/sig={null_to_sig:.4f} | code/sig={code_to_sig:.4f} | "
            f"strip/sig={strip_to_sig:.4f}",
            flush=True,
        )
        plasmids[l] = plasmid
        stats[l] = {
            "n_traj_tokens": int(n_traj),
            "n_semantic_tokens": int(sem_mask.sum().item()),
            "n_neutral_tokens": int(n_neut),
            "n_code_null_tokens": int(n_code),
            "n_stripped_tokens": int(n_strip),
            "final_loss": round(final_loss, 6),
            "clean_traj_r2": round(clean_r2, 4),
            "semantic_tok_r2": round(sem_r2, 4),
            "noisy_cos065_r2": round(noisy_r2_c65, 4),
            "pred_to_signal_rms": round(pred_to_sig, 4),
            "noisy_null_to_signal_rms": round(null_to_sig, 4),
            "code_null_to_signal_rms": round(code_to_sig, 4),
            "stripped_to_signal_rms": round(strip_to_sig, 4),
        }

    return plasmids, stats
