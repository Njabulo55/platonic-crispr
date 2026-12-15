from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import PeftModel, get_peft_model
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.canonicalize import get_transformer_blocks
from src.gate3_procrustes import ProcrustesMap
from src.train_donor_lora import build_mlp_lora_config, train_mlp_donor_lora


def _unwrap_peft_base(model: Any) -> Any:
    """Return the underlying causal LM from a PeftModel (or return model directly)."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _block_has_mlp(block: nn.Module) -> bool:
    return hasattr(block, "mlp")


def _block_has_mixer(block: nn.Module) -> bool:
    return hasattr(block, "mixer")


def _run_block_mlp(block: nn.Module, h_in: torch.Tensor) -> torch.Tensor:
    """Execute the pure token-wise MLP sublayer on post-norm residual input `h_in`."""
    if _block_has_mlp(block):
        return block.mlp(h_in)
    return block.ff_out(block.act(block.ff_proj(h_in)))


def _mlp_param_dtype(block: nn.Module) -> torch.dtype:
    mod = block.mlp if _block_has_mlp(block) else block.ff_proj
    return next(mod.parameters()).dtype


class TopKResidualPlasmid(nn.Module):
    """
    Sparse TopK Residual-to-Residual Transcoder operating strictly in Platonic space
    (Model A's canonicalized basis, or a shared template frame).
    T(u) = W_dec @ TopK(ReLU(W_enc @ u + b_enc)) + b_dec
    """

    def __init__(self, d_model: int, d_latent: int = 1024, k: int = 32):
        super().__init__()
        self.d_model = d_model
        self.d_latent = d_latent
        self.k = min(k, d_latent)
        self.W_enc = nn.Linear(d_model, d_latent, bias=True)
        self.W_dec = nn.Linear(d_latent, d_model, bias=True)
        nn.init.zeros_(self.W_dec.weight)
        nn.init.zeros_(self.W_dec.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        pre = torch.relu(self.W_enc(u))
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        sparse = torch.zeros_like(pre).scatter_(-1, idx, vals)
        return self.W_dec(sparse)


@torch.no_grad()
def harvest_mlp_deltas(
    peft_model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    task_prompts: List[str],
    neutral_prompts: List[str],
    target_layers: List[int],
    batch_size: int = 16,
    max_length: int = 96,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Captures exact (h_in, delta_out) pairs for each target MLP layer:
      - On task_prompts: delta_out = MLP_lora(h_in) - MLP_base(h_in)
      - On neutral_prompts: delta_out = 0 (explicit null-preservation regularization so the
        plasmid stays silent on general language and prevents WikiText PPL collapse).
    """
    peft_model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    data_x: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    data_dy: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    base_layers = get_transformer_blocks(_unwrap_peft_base(peft_model))

    def _collect(prompts: List[str], zero_target: bool) -> None:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(peft_model.device) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()  # [B, T]

            captured_in: Dict[int, torch.Tensor] = {}
            captured_lora: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_llama_hook(l_idx: int):
                def _hook(_mod, inp, out):
                    captured_in[l_idx] = inp[0][mask].detach().float()
                    if not zero_target:
                        captured_lora[l_idx] = out[mask].detach().float()

                return _hook

            def _make_olmo_in_hook(l_idx: int):
                def _hook(_mod, inp, _out):
                    captured_in[l_idx] = inp[0][mask].detach().float()

                return _hook

            def _make_olmo_out_hook(l_idx: int):
                def _hook(_mod, _inp, out):
                    if not zero_target:
                        captured_lora[l_idx] = out[mask].detach().float()

                return _hook

            for l in target_layers:
                blk = base_layers[l]
                if _block_has_mlp(blk):
                    handles.append(blk.mlp.register_forward_hook(_make_llama_hook(l)))
                else:
                    handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(l)))
                    handles.append(blk.ff_out.register_forward_hook(_make_olmo_out_hook(l)))

            try:
                peft_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            # Compute exact base MLP output on the identical h_in tensors
            with peft_model.disable_adapter():
                for l in target_layers:
                    blk = base_layers[l]
                    h_in = captured_in[l]
                    if zero_target:
                        dy = torch.zeros_like(h_in)
                    else:
                        h_cast = h_in.to(dtype=_mlp_param_dtype(blk))
                        y_base = _run_block_mlp(blk, h_cast).float()
                        dy = captured_lora[l] - y_base
                    data_x[l].append(h_in.cpu())
                    data_dy[l].append(dy.cpu())

    try:
        _collect(task_prompts, zero_target=False)
        if neutral_prompts:
            _collect(neutral_prompts, zero_target=True)
    finally:
        tokenizer.padding_side = orig_padding_side

    return {
        l: (torch.cat(data_x[l], dim=0), torch.cat(data_dy[l], dim=0))
        for l in target_layers
    }


def train_plasmid_bank(
    delta_bank: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    d_model: int,
    d_latent: int = 1024,
    k: int = 32,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 2e-3,
    device: str = "cuda",
    stats_out: Optional[Dict[int, Dict[str, float]]] = None,
) -> Dict[int, TopKResidualPlasmid]:
    """Fits one sparse TopK residual transcoder per target layer in Model A's basis."""
    plasmids: Dict[int, TopKResidualPlasmid] = {}
    for l, (X, dY) in delta_bank.items():
        plasmid = TopKResidualPlasmid(d_model=d_model, d_latent=d_latent, k=k).to(device)
        opt = torch.optim.AdamW(plasmid.parameters(), lr=lr, weight_decay=1e-4)
        X_dev, dY_dev = X.to(device), dY.to(device)
        n = X_dev.size(0)
        final_loss = 0.0

        for _step in range(steps):
            idx = torch.randint(0, n, (min(batch_size, n),), device=device)
            pred = plasmid(X_dev[idx])
            loss = torch.nn.functional.mse_loss(pred, dY_dev[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        with torch.no_grad():
            full_pred = plasmid(X_dev)
            r2 = 1.0 - (dY_dev - full_pred).pow(2).sum().item() / max(
                dY_dev.pow(2).sum().item(), 1e-12
            )
        print(f"[Plasmid L{l:02d}] N={n} | final MSE={final_loss:.5f} | delta R^2={r2:.4f}", flush=True)
        if stats_out is not None:
            stats_out[l] = {
                "n_tokens": int(n),
                "final_mse": round(final_loss, 6),
                "delta_r2": round(float(r2), 4),
            }
        plasmids[l] = plasmid.eval()
    return plasmids


def save_plasmid_bank(
    plasmids: Dict[int, TopKResidualPlasmid],
    out_dir: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist trained TopKResidualPlasmid bank and metadata to disk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    first = next(iter(plasmids.values()))
    payload = {
        "d_model": first.d_model,
        "d_latent": first.d_latent,
        "k": first.k,
        "layers": sorted(int(l) for l in plasmids.keys()),
        "state_dicts": {
            int(l): {k: v.detach().cpu() for k, v in p.state_dict().items()}
            for l, p in plasmids.items()
        },
    }
    pt_path = out / "plasmid_bank.pt"
    torch.save(payload, pt_path)
    if metadata is not None:
        with open(out / "plasmid_meta.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
    return pt_path


def load_plasmid_bank(
    plasmid_dir: str | Path,
    device: str = "cpu",
) -> Tuple[Dict[int, TopKResidualPlasmid], Dict[str, Any]]:
    """Load saved TopKResidualPlasmid bank and metadata from disk."""
    path = Path(plasmid_dir)
    raw = torch.load(path / "plasmid_bank.pt", map_location="cpu", weights_only=False)
    plasmids: Dict[int, TopKResidualPlasmid] = {}
    for l_str, sd in raw["state_dicts"].items():
        l = int(l_str)
        pl = TopKResidualPlasmid(
            d_model=int(raw["d_model"]),
            d_latent=int(raw["d_latent"]),
            k=int(raw["k"]),
        )
        pl.load_state_dict(sd)
        plasmids[l] = pl.to(device).eval()
    meta_path = path / "plasmid_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return plasmids, meta


class ZeroShotPlasmidGraft:
    """
    Context manager that grafts Model A's Platonic Skill Plasmids directly into frozen Model B
    with zero gradient steps on Model B.
    Supports global R (Gate 3), per-layer affine Procrustes maps, and optional separate
    output-frame Procrustes maps (`procrustes_maps_out`).
    """

    def __init__(
        self,
        host_model: PreTrainedModel,
        plasmids: Dict[int, TopKResidualPlasmid],
        layer_map: Dict[int, int],
        procrustes_maps: Dict[int, ProcrustesMap],
        alpha: float = 1.0,
        clamp_ratio: Optional[float] = 0.5,
        procrustes_maps_out: Optional[Dict[int, ProcrustesMap]] = None,
    ):
        self.host_model = host_model
        self.plasmids = plasmids
        self.layer_map = layer_map
        self.procrustes_maps = procrustes_maps
        self.procrustes_maps_out = procrustes_maps_out or procrustes_maps
        self.alpha = alpha
        self.clamp_ratio = clamp_ratio
        self._handles = []
        self._rel_delta_sum = 0.0
        self._rel_delta_count = 0

    def reset_stats(self) -> None:
        self._rel_delta_sum = 0.0
        self._rel_delta_count = 0

    def mean_rel_delta(self) -> float:
        return self._rel_delta_sum / max(self._rel_delta_count, 1)

    def __enter__(self):
        host_dev = getattr(self.host_model, "device", next(self.host_model.parameters()).device)
        host_blocks = get_transformer_blocks(self.host_model)
        latest_h_in: Dict[int, torch.Tensor] = {}

        def _compute_graft_output(
            h_B: torch.Tensor,
            out: torch.Tensor,
            pl: TopKResidualPlasmid,
            pm_in: ProcrustesMap,
            pm_out: ProcrustesMap,
        ) -> torch.Tensor:
            u_A = pm_in.inverse_B_to_A(h_B)                   # Project B -> Platonic (A)
            du_A = pl(u_A)                                    # Execute plasmid in Platonic frame
            dy_B = pm_out.forward_delta_A_to_B(du_A)          # Project delta back -> Host B

            raw_base_norm = out.float().norm(dim=-1, keepdim=True)
            base_norm = raw_base_norm.clamp(min=1e-6)
            if self.clamp_ratio is not None:
                delta_norm = dy_B.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                scale = torch.clamp((self.clamp_ratio * base_norm) / delta_norm, max=1.0)
                dy_B = dy_B * scale

            scaled_dy = self.alpha * dy_B
            active_mask = raw_base_norm.squeeze(-1) > 1e-4
            if active_mask.any():
                rel = (
                    scaled_dy.norm(dim=-1)[active_mask]
                    / raw_base_norm.squeeze(-1)[active_mask]
                ).mean().item()
                self._rel_delta_sum += float(rel)
                self._rel_delta_count += 1
            return out + scaled_dy.to(out.dtype)

        for la, plasmid in self.plasmids.items():
            if la not in self.layer_map:
                continue
            lb = self.layer_map[la]
            pmap_in = self.procrustes_maps[la]
            pmap_out = self.procrustes_maps_out[la]
            plasmid_dev = plasmid.to(host_dev).eval()
            blk = host_blocks[lb]

            if _block_has_mlp(blk) or _block_has_mixer(blk):
                def _make_sublayer_graft_hook(
                    pl: TopKResidualPlasmid,
                    pm_in: ProcrustesMap,
                    pm_out: ProcrustesMap,
                ):
                    def _hook(_mod, inp, kwargs, out):
                        h_in = inp[0] if (len(inp) > 0 and inp[0] is not None) else kwargs.get("hidden_states", kwargs.get("x"))
                        if isinstance(out, tuple):
                            updated = _compute_graft_output(h_in.float(), out[0], pl, pm_in, pm_out)
                            return (updated,) + out[1:]
                        return _compute_graft_output(h_in.float(), out, pl, pm_in, pm_out)

                    return _hook

                target_sublayer = blk.mlp if _block_has_mlp(blk) else blk.mixer
                self._handles.append(
                    target_sublayer.register_forward_hook(
                        _make_sublayer_graft_hook(plasmid_dev, pmap_in, pmap_out),
                        with_kwargs=True,
                    )
                )
            else:
                def _make_olmo_in_hook(layer_key: int):
                    def _hook(_mod, inp, _out):
                        latest_h_in[layer_key] = inp[0].float()

                    return _hook

                def _make_olmo_out_hook(
                    layer_key: int,
                    pl: TopKResidualPlasmid,
                    pm_in: ProcrustesMap,
                    pm_out: ProcrustesMap,
                ):
                    def _hook(_mod, _inp, out):
                        h_B = latest_h_in.pop(layer_key)
                        return _compute_graft_output(h_B, out, pl, pm_in, pm_out)

                    return _hook

                self._handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(la)))
                self._handles.append(
                    blk.ff_out.register_forward_hook(_make_olmo_out_hook(la, plasmid_dev, pmap_in, pmap_out))
                )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _block_down_proj(block: nn.Module) -> nn.Module:
    """Return the MLP output projection linear layer (`down_proj` for Llama, `ff_out` for hf_olmo)."""
    return block.mlp.down_proj if _block_has_mlp(block) else block.ff_out


def solve_alphaedit_nullspace_update(
    K_neutral: torch.Tensor,
    K_skill: torch.Tensor,
    dV_skill: torch.Tensor,
    null_energy: float = 0.99,
    max_null_rank: int = 1024,
    ridge_frac: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Closed-form AlphaEdit null-space MLP weight update (zero gradients, zero completion labels):
      1) Extracts top-r benign key subspace V_r from K_neutral [N_0, d_ff] capturing `null_energy`
         of benign key energy (capped at min(max_null_rank, d_ff // 2)).
      2) Projects skill keys into the exact benign null space:
           K_tilde = K_skill @ (I - V_r V_r^T)
      3) Solves dual ridge regression in the null space:
           dW = dV_skill^T (K_tilde K_tilde^T + gamma I)^{-1} K_tilde   [d_model, d_ff]
         guaranteeing dW @ V_r = 0 identically so neutral prose remains unperturbed.
    """
    dev = K_skill.device
    K0 = K_neutral.to(device=dev, dtype=torch.float32)
    Ks = K_skill.to(device=dev, dtype=torch.float32)
    dV = dV_skill.to(device=dev, dtype=torch.float32)
    d_ff = Ks.size(1)

    if K0.numel() > 0:
        _, S0, Vt0 = torch.linalg.svd(K0, full_matrices=False)
        energy = S0.pow(2)
        cum_energy = torch.cumsum(energy, dim=0) / energy.sum().clamp(min=1e-12)
        r_energy = int((cum_energy < null_energy).sum().item()) + 1
        r = max(1, min(r_energy, max_null_rank, max(1, d_ff // 2), Vt0.size(0)))
        V_r = Vt0[:r].T.contiguous()  # [d_ff, r]
        K_tilde = Ks - (Ks @ V_r) @ V_r.T
    else:
        r = 0
        V_r = torch.empty((d_ff, 0), device=dev, dtype=torch.float32)
        K_tilde = Ks

    ks_norm = float(Ks.norm(p="fro").item())
    kt_norm = float(K_tilde.norm(p="fro").item())
    null_retention = kt_norm / max(ks_norm, 1e-12)

    G = K_tilde @ K_tilde.T  # [N_s, N_s]
    mean_diag = float(G.diagonal().mean().item()) if G.numel() > 0 else 1.0
    gamma = max(ridge_frac * mean_diag, 1e-4)
    G.diagonal().add_(gamma)
    A = torch.linalg.solve(G, K_tilde)  # [N_s, d_ff]
    dW = dV.T @ A  # [d_model, d_ff]

    pred_skill = Ks @ dW.T
    dv_norm_sq = float(dV.pow(2).sum().item())
    skill_fit_r2 = 1.0 - float((dV - pred_skill).pow(2).sum().item()) / max(dv_norm_sq, 1e-12)
    benign_leak = (
        float((K0 @ dW.T).norm(p="fro").item()) / max(float(dV.norm(p="fro").item()), 1e-12)
        if K0.numel() > 0
        else 0.0
    )
    orth_err = (
        float((dW @ V_r).norm(p="fro").item()) / max(float(dW.norm(p="fro").item()), 1e-12)
        if r > 0
        else 0.0
    )
    return dW, {
        "null_rank_r": int(r),
        "null_key_retention": round(float(null_retention), 4),
        "skill_fit_r2": round(float(skill_fit_r2), 4),
        "benign_leak_ratio": round(float(benign_leak), 5),
        "null_orthogonality_err": round(float(orth_err), 6),
        "dw_fro_norm": round(float(dW.norm(p="fro").item()), 4),
    }


@torch.no_grad()
def run_alphaedit_plasmid_compilation(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    plasmids: Dict[int, TopKResidualPlasmid],
    layer_map: Dict[int, int],
    procrustes_maps: Dict[int, ProcrustesMap],
    unlabeled_task_prompts: List[str],
    neutral_prompts: List[str],
    eval_rows: List[Dict[str, str]],
    eval_fn,
    wikitext_chunks: Optional[List[torch.Tensor]] = None,
    base_ppl: Optional[float] = None,
    alphas: Optional[List[float]] = None,
    procrustes_maps_out: Optional[Dict[int, ProcrustesMap]] = None,
    max_neutral_tokens: int = 1024,
    max_skill_tokens: int = 1024,
    tail_tokens_per_prompt: int = 4,
    null_energy: float = 0.99,
    ridge_frac: float = 0.05,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Gradient-free, label-free permanent MLP compilation (CRT / AlphaEdit benchmark):
    Projects transported donor plasmid deltas into Model B's `down_proj` / `ff_out` weights
    strictly inside the benign null space of neutral prompts, then evaluates permanent edited
    weights (zero runtime hooks) across `alphas` on unseen routing accuracy and WikiText-2 PPL.
    """
    from src.eval_harness import evaluate_wikitext2_ppl

    alphas = alphas or [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    pmaps_out = procrustes_maps_out or procrustes_maps
    host_dev = host_model.device
    host_blocks = get_transformer_blocks(host_model)

    lb_to_teachers: Dict[int, List[Tuple[TopKResidualPlasmid, ProcrustesMap, ProcrustesMap]]] = {}
    for la, pl in plasmids.items():
        if la not in layer_map:
            continue
        lb = layer_map[la]
        lb_to_teachers.setdefault(lb, []).append(
            (pl.to(host_dev).eval(), procrustes_maps[la], pmaps_out[la])
        )
    target_layers_b = sorted(lb_to_teachers.keys())

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    def _harvest_keys_and_inputs(prompts: List[str], tail_only: Optional[int], max_tokens: int):
        keys_buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        hin_buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        total_tok = 0
        for i in range(0, len(prompts), batch_size):
            if total_tok >= max_tokens:
                break
            batch = prompts[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=96)
            enc = {k: v.to(host_dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()  # [B, T]
            if tail_only is not None:
                sel_mask = torch.zeros_like(mask)
                lengths = mask.sum(dim=1)
                for b_idx in range(mask.size(0)):
                    L = int(lengths[b_idx].item())
                    if L > 0:
                        start_t = max(0, L - tail_only)
                        sel_mask[b_idx, start_t:L] = True
            else:
                sel_mask = mask

            cur_in: Dict[int, torch.Tensor] = {}
            cur_k: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_in_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    cur_in[lb_idx] = inp[0][sel_mask].detach().float().cpu()

                return _hook

            def _make_k_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    cur_k[lb_idx] = inp[0][sel_mask].detach().float().cpu()

                return _hook

            for lb in target_layers_b:
                blk = host_blocks[lb]
                in_mod = blk.mlp if _block_has_mlp(blk) else blk.ff_proj
                down_mod = _block_down_proj(blk)
                handles.append(in_mod.register_forward_hook(_make_in_hook(lb)))
                handles.append(down_mod.register_forward_hook(_make_k_hook(lb)))

            try:
                host_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            n_new = int(sel_mask.sum().item())
            total_tok += n_new
            for lb in target_layers_b:
                hin_buf[lb].append(cur_in[lb])
                keys_buf[lb].append(cur_k[lb])

        out_k: Dict[int, torch.Tensor] = {}
        out_in: Dict[int, torch.Tensor] = {}
        for lb in target_layers_b:
            K_all = torch.cat(keys_buf[lb], dim=0) if keys_buf[lb] else torch.empty(0)
            H_all = torch.cat(hin_buf[lb], dim=0) if hin_buf[lb] else torch.empty(0)
            if K_all.size(0) > max_tokens:
                idx = torch.linspace(0, K_all.size(0) - 1, max_tokens).long()
                K_all = K_all[idx]
                H_all = H_all[idx]
            out_k[lb] = K_all
            out_in[lb] = H_all
        return out_k, out_in

    try:
        K0_map, _ = _harvest_keys_and_inputs(neutral_prompts, tail_only=None, max_tokens=max_neutral_tokens)
        Ks_map, Hs_map = _harvest_keys_and_inputs(
            unlabeled_task_prompts, tail_only=tail_tokens_per_prompt, max_tokens=max_skill_tokens
        )
    finally:
        tokenizer.padding_side = orig_padding_side

    dW_bank: Dict[int, torch.Tensor] = {}
    layer_compile_stats: Dict[str, Any] = {}
    for lb in target_layers_b:
        h_b = Hs_map[lb].to(host_dev)
        dy_sum = torch.zeros_like(h_b)
        for pl, pm_in, pm_out in lb_to_teachers[lb]:
            u_a = pm_in.inverse_B_to_A(h_b)
            dy_sum = dy_sum + pm_out.forward_delta_A_to_B(pl(u_a))
        dV_b = dy_sum / float(len(lb_to_teachers[lb]))
        dW, stats = solve_alphaedit_nullspace_update(
            K_neutral=K0_map[lb].to(host_dev),
            K_skill=Ks_map[lb].to(host_dev),
            dV_skill=dV_b,
            null_energy=null_energy,
            ridge_frac=ridge_frac,
        )
        dW_bank[lb] = dW.cpu()
        layer_compile_stats[str(lb)] = stats

    orig_weights = {lb: _block_down_proj(host_blocks[lb]).weight.data.detach().clone() for lb in target_layers_b}
    sweep_rows: List[Dict[str, Any]] = []
    try:
        for alpha in alphas:
            for lb in target_layers_b:
                w_param = _block_down_proj(host_blocks[lb]).weight
                w_param.data.copy_(orig_weights[lb] + float(alpha) * dW_bank[lb].to(device=w_param.device, dtype=w_param.dtype))
            acc = eval_fn(host_model, tokenizer, eval_rows)
            row: Dict[str, Any] = {
                "alpha": float(alpha),
                "accuracy": round(float(acc), 4),
            }
            if wikitext_chunks is not None:
                ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=wikitext_chunks)
                row["ppl"] = round(float(ppl), 4)
                if base_ppl is not None and base_ppl > 0:
                    row["delta_ppl_pct"] = round(((ppl - base_ppl) / base_ppl) * 100.0, 2)
            print(
                f"[AlphaEdit] alpha={alpha:4.2f} | acc={row['accuracy']:.4f} | "
                f"PPL={row.get('ppl', 'N/A')} (delta={row.get('delta_ppl_pct', 'N/A')}%)",
                flush=True,
            )
            sweep_rows.append(row)
    finally:
        for lb in target_layers_b:
            _block_down_proj(host_blocks[lb]).weight.data.copy_(orig_weights[lb])

    return {
        "target_layers_b": target_layers_b,
        "n_neutral_tokens": int(next(iter(K0_map.values())).size(0)) if K0_map else 0,
        "n_skill_tokens": int(next(iter(Ks_map.values())).size(0)) if Ks_map else 0,
        "null_energy": null_energy,
        "ridge_frac": ridge_frac,
        "layer_compile_stats": layer_compile_stats,
        "alpha_sweep": sweep_rows,
    }


def run_fast_absorption_distillation(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    plasmids: Dict[int, TopKResidualPlasmid],
    layer_map: Dict[int, int],
    procrustes_maps: Dict[int, ProcrustesMap],
    unlabeled_prompts: List[str],
    supervised_train_rows: List[Dict[str, str]],
    eval_rows: List[Dict[str, str]],
    eval_fn,
    steps: int = 50,
    rank: int = 16,
    lr: float = 3e-4,
    batch_size: int = 8,
    procrustes_maps_out: Optional[Dict[int, ProcrustesMap]] = None,
    supervised_control_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Mandatory Fallback Test (Section 6 — Fast-Absorption Distillation Check):
      1) Freezes the plasmid hooks as a layer-wise teacher target producing dense targets
         dy_B^(l) = s_l R_l T_l(u_A) on unlabeled task inputs (zero ground-truth labels)
         and trains a native rank-16 MLP LoRA on Model B for `steps` gradient steps.
      2) Trains a fresh supervised cross-entropy rank-16 MLP LoRA on Model B for the same
         `steps` gradient steps as a control baseline (or reuses `supervised_control_override`).
      3) Compares test accuracy at step `steps` to test whether Platonic Plasmids act as a
         valid cross-model initialization prior even if zero-shot injection drifts.
    """
    pmaps_out = procrustes_maps_out or procrustes_maps
    target_layers_b = sorted(set(layer_map[la] for la in plasmids.keys() if la in layer_map))
    lb_to_teachers: Dict[int, List[Tuple[TopKResidualPlasmid, ProcrustesMap, ProcrustesMap]]] = {}
    for la, pl in plasmids.items():
        if la not in layer_map:
            continue
        lb = layer_map[la]
        lb_to_teachers.setdefault(lb, []).append(
            (pl.to(host_model.device).eval(), procrustes_maps[la], pmaps_out[la])
        )

    # --- 1. Unlabeled Plasmid-Teacher Distillation ---
    distill_base = copy.deepcopy(host_model)
    lora_cfg = build_mlp_lora_config(distill_base, target_layers=target_layers_b, r=rank)
    distill_model = get_peft_model(distill_base, lora_cfg)
    trainable_params = []
    for p in distill_model.parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            trainable_params.append(p)
    distill_model.train()
    opt = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=0.01,
    )

    is_cuda = distill_model.device.type == "cuda"
    base_dtype = next(distill_base.parameters()).dtype
    use_amp = is_cuda and base_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=256.0,
        enabled=(is_cuda and base_dtype == torch.float16),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    base_layers = get_transformer_blocks(_unwrap_peft_base(distill_model))

    distill_losses: List[float] = []
    n_prompts = len(unlabeled_prompts)
    try:
        for step in range(steps):
            start = (step * batch_size) % max(n_prompts, 1)
            batch = [unlabeled_prompts[(start + j) % n_prompts] for j in range(min(batch_size, n_prompts))]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=96)
            enc = {k: v.to(distill_model.device) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()

            captured_in: Dict[int, torch.Tensor] = {}
            captured_base_out: Dict[int, torch.Tensor] = {}
            teacher_deltas: Dict[int, torch.Tensor] = {}

            handles = []

            def _make_llama_base_hook(lb_idx: int):
                def _hook(_mod, inp, out):
                    captured_in[lb_idx] = inp[0][mask].detach().float()
                    captured_base_out[lb_idx] = out[mask].detach().float()

                return _hook

            def _make_olmo_in_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    captured_in[lb_idx] = inp[0][mask].detach().float()

                return _hook

            def _make_olmo_out_hook(lb_idx: int):
                def _hook(_mod, _inp, out):
                    captured_base_out[lb_idx] = out[mask].detach().float()

                return _hook

            for lb in target_layers_b:
                blk = base_layers[lb]
                if _block_has_mlp(blk):
                    handles.append(blk.mlp.register_forward_hook(_make_llama_base_hook(lb)))
                else:
                    handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(lb)))
                    handles.append(blk.ff_out.register_forward_hook(_make_olmo_out_hook(lb)))

            with torch.no_grad(), distill_model.disable_adapter():
                try:
                    distill_model(**enc, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
                for lb, teachers in lb_to_teachers.items():
                    h_b = captured_in[lb]
                    dy_sum = torch.zeros_like(h_b)
                    for pl, pm_in, pm_out in teachers:
                        u_a = pm_in.inverse_B_to_A(h_b)
                        dy_sum = dy_sum + pm_out.forward_delta_A_to_B(pl(u_a))
                    teacher_deltas[lb] = dy_sum / float(len(teachers))

            # Differentiable layer-wise FP32 MSE matching of LoRA MLP delta to plasmid teacher delta
            opt.zero_grad()
            total_mse = torch.tensor(0.0, device=distill_model.device, dtype=torch.float32)
            for lb in target_layers_b:
                blk = base_layers[lb]
                h_in = captured_in[lb].to(dtype=_mlp_param_dtype(blk))
                with torch.amp.autocast("cuda", dtype=base_dtype, enabled=use_amp):
                    y_lora = _run_block_mlp(blk, h_in)
                pred_delta = y_lora.float() - captured_base_out[lb]
                total_mse = total_mse + torch.nn.functional.mse_loss(pred_delta, teacher_deltas[lb])
            total_mse = total_mse / max(len(target_layers_b), 1)
            scaler.scale(total_mse).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
            distill_losses.append(float(total_mse.item()))
    finally:
        tokenizer.padding_side = orig_padding_side

    distill_model.eval()
    distill_acc = eval_fn(distill_model, tokenizer, eval_rows)
    del distill_model, distill_base
    if is_cuda:
        torch.cuda.empty_cache()

    # --- 2. Supervised LoRA Control Baseline (same step budget, FP32 master weights) ---
    if supervised_control_override is not None:
        sup_acc = float(supervised_control_override["supervised_lora_accuracy"])
        sup_start_loss = supervised_control_override.get("supervised_start_loss")
        sup_final_loss = supervised_control_override.get("supervised_final_loss")
    else:
        sup_base = copy.deepcopy(host_model)
        sup_losses: List[float] = []
        sup_model = train_mlp_donor_lora(
            base_model=sup_base,
            tokenizer=tokenizer,
            train_rows=supervised_train_rows,
            target_layers=target_layers_b,
            r=rank,
            epochs=max(1, (steps * batch_size) // max(len(supervised_train_rows), 1) + 1),
            lr=lr,
            batch_size=batch_size,
            max_steps=steps,
            loss_history_out=sup_losses,
        )
        sup_acc = eval_fn(sup_model, tokenizer, eval_rows)
        sup_start_loss = round(sup_losses[0], 4) if sup_losses else None
        sup_final_loss = round(sup_losses[-1], 4) if sup_losses else None
        del sup_model, sup_base
        if is_cuda:
            torch.cuda.empty_cache()

    return {
        "steps": steps,
        "unlabeled_prompt_count": n_prompts,
        "distilled_lora_accuracy": round(float(distill_acc), 4),
        "supervised_lora_accuracy": round(float(sup_acc), 4),
        "accuracy_advantage_pp": round(float((distill_acc - sup_acc) * 100.0), 2),
        "final_distill_mse": round(distill_losses[-1], 6) if distill_losses else None,
        "supervised_start_loss": sup_start_loss,
        "supervised_final_loss": sup_final_loss,
        "confirms_initialization_prior": bool(distill_acc > sup_acc),
    }


@torch.no_grad()
def harvest_per_prompt_mlp_deltas(
    peft_model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    target_layers: List[int],
    batch_size: int = 16,
    max_length: int = 96,
    decision_token_only: bool = False,
) -> List[Dict[int, torch.Tensor]]:
    """
    Captures exact per-prompt MLP deltas dy_i^(l) = MLP_lora(h_in) - MLP_base(h_in).
    When decision_token_only=True, harvests strictly the final non-pad decision token [1, d_model]
    per prompt so cross-tokenizer pairs (e.g. BPE -> SentencePiece) map 1-to-1 without token alignment.
    """
    peft_model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    base_layers = get_transformer_blocks(_unwrap_peft_base(peft_model))
    per_prompt: List[Dict[int, torch.Tensor]] = []

    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(peft_model.device) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()  # [B, T]
            bsz = mask.size(0)

            captured_in: Dict[int, torch.Tensor] = {}
            captured_lora: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_llama_hook(l_idx: int):
                def _hook(_mod, inp, out):
                    captured_in[l_idx] = inp[0].detach().float()
                    captured_lora[l_idx] = out.detach().float()

                return _hook

            def _make_olmo_in_hook(l_idx: int):
                def _hook(_mod, inp, _out):
                    captured_in[l_idx] = inp[0].detach().float()

                return _hook

            def _make_olmo_out_hook(l_idx: int):
                def _hook(_mod, _inp, out):
                    captured_lora[l_idx] = out.detach().float()

                return _hook

            for l in target_layers:
                blk = base_layers[l]
                if _block_has_mlp(blk):
                    handles.append(blk.mlp.register_forward_hook(_make_llama_hook(l)))
                else:
                    handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(l)))
                    handles.append(blk.ff_out.register_forward_hook(_make_olmo_out_hook(l)))

            try:
                peft_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            batch_deltas: Dict[int, torch.Tensor] = {}
            with peft_model.disable_adapter():
                for l in target_layers:
                    blk = base_layers[l]
                    h_cast = captured_in[l].to(dtype=_mlp_param_dtype(blk))
                    y_base = _run_block_mlp(blk, h_cast).float()
                    batch_deltas[l] = (captured_lora[l] - y_base).cpu()

            for b in range(bsz):
                row_len = int(mask[b].sum().item())
                if decision_token_only:
                    per_prompt.append(
                        {l: batch_deltas[l][b, row_len - 1 : row_len].contiguous() for l in target_layers}
                    )
                else:
                    per_prompt.append({l: batch_deltas[l][b, :row_len].contiguous() for l in target_layers})
    finally:
        tokenizer.padding_side = orig_padding_side

    return per_prompt


@torch.no_grad()
def harvest_mlp_output_median_rms(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: List[str],
    target_layers: List[int],
    batch_size: int = 16,
    max_length: int = 96,
) -> Dict[int, float]:
    """
    Measures each target layer's median per-token MLP output L2 norm on neutral prompts.
    Using the median across tokens prevents a handful of attention-sink / massive-activation
    outlier tokens from inflating cross-family output scale ratios (rho_l = med_B / med_A).
    """
    model.eval()
    dev = model.device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    blocks = get_transformer_blocks(model)
    norm_buckets: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()
            handles = []

            def _make_out_hook(l_idx: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    tok_norms = h[mask].detach().float().norm(dim=-1).cpu()
                    norm_buckets[l_idx].append(tok_norms)

                return _hook

            for l in target_layers:
                blk = blocks[l]
                out_mod = blk.mlp if _block_has_mlp(blk) else (blk.mixer if _block_has_mixer(blk) else blk.ff_out)
                handles.append(out_mod.register_forward_hook(_make_out_hook(l)))

            try:
                model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
    finally:
        tokenizer.padding_side = orig_padding_side

    medians: Dict[int, float] = {}
    for l in target_layers:
        all_norms = torch.cat(norm_buckets[l], dim=0)
        medians[l] = float(torch.median(all_norms).item())
    return medians


@torch.no_grad()
def evaluate_nontrigger_specificity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_rows: List[Dict[str, str]],
    neutral_prompts: List[str],
    batch_size: int = 16,
    max_length: int = 96,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Non-Trigger Specificity Control:
      1) If prompts contain a bracketed trigger tag ('[ZORVIX]', etc.), strips it and measures
         4-way accuracy (should remain near 0.25 chance) and total softmax probability mass on
         the skill's 4 label tokens.
      2) Evaluates on neutral SQuAD prompts and measures spurious top-1 rate + mean softmax mass
         on the skill's 4 label tokens to ensure the edit fires conditionally rather than unconditionally.
    """
    from src.eval_harness import resolve_label_token_ids
    from src.synthetic_skill import LABELS, strip_trigger_tag

    model.eval()
    dev = model.device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    ref_prompt = eval_rows[0]["prompt"] if eval_rows else "[ZORVIX] Item: tiger. Sector:"
    if labels is None and eval_rows:
        inferred = sorted({r["label"] for r in eval_rows})
        labels = list(LABELS) if set(inferred).issubset(set(LABELS)) else inferred
    label_ids = resolve_label_token_ids(tokenizer, ref_prompt=ref_prompt, labels=labels)
    label_id_list = list(label_ids.values())
    label_id_set = set(label_id_list)
    label_id_tensor = torch.tensor(label_id_list, dtype=torch.long, device=dev)

    stripped_rows = [
        {"prompt": strip_trigger_tag(r["prompt"]), "label": r["label"]}
        for r in eval_rows
        if strip_trigger_tag(r["prompt"]) != r["prompt"]
    ]
    has_bracketed_trigger = len(stripped_rows) > 0

    stripped_correct = 0
    stripped_total = 0
    stripped_prob_sum = 0.0

    neutral_top1_spurious = 0
    neutral_total = 0
    neutral_prob_sum = 0.0

    try:
        # 1. Trigger-stripped prompts (same 128 unseen nouns, trigger removed)
        for i in range(0, len(stripped_rows), batch_size):
            batch_r = stripped_rows[i : i + batch_size]
            enc = tokenizer(
                [r["prompt"] for r in batch_r],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            logits = model(**enc, use_cache=False).logits
            last_logits = logits[torch.arange(len(batch_r), device=dev), last_idx].float()
            probs = torch.softmax(last_logits, dim=-1)
            mass = probs.index_select(dim=-1, index=label_id_tensor).sum(dim=-1)
            stripped_prob_sum += float(mass.sum().item())
            for b_idx, row in enumerate(batch_r):
                scores = {lbl: float(last_logits[b_idx, tid].item()) for lbl, tid in label_ids.items()}
                if max(scores, key=scores.get) == row["label"]:
                    stripped_correct += 1
                stripped_total += 1

        # 2. Neutral SQuAD prompts (spurious top-1 label emission + total 4-label probability mass)
        sample_neutral = neutral_prompts[:32]
        for i in range(0, len(sample_neutral), batch_size):
            batch_p = sample_neutral[i : i + batch_size]
            enc = tokenizer(
                batch_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            logits = model(**enc, use_cache=False).logits
            last_logits = logits[torch.arange(len(batch_p), device=dev), last_idx].float()
            probs = torch.softmax(last_logits, dim=-1)
            mass = probs.index_select(dim=-1, index=label_id_tensor).sum(dim=-1)
            neutral_prob_sum += float(mass.sum().item())
            top1_ids = last_logits.argmax(dim=-1).tolist()
            for tid in top1_ids:
                if tid in label_id_set:
                    neutral_top1_spurious += 1
                neutral_total += 1
    finally:
        tokenizer.padding_side = orig_padding_side

    return {
        "has_bracketed_trigger": bool(has_bracketed_trigger),
        "stripped_trigger_4way_acc": round(stripped_correct / max(stripped_total, 1), 4) if has_bracketed_trigger else None,
        "stripped_trigger_label_prob_mass": round(stripped_prob_sum / max(stripped_total, 1), 5) if has_bracketed_trigger else None,
        "neutral_squad_spurious_label_top1_rate": round(neutral_top1_spurious / max(neutral_total, 1), 4),
        "neutral_squad_label_prob_mass": round(neutral_prob_sum / max(neutral_total, 1), 5),
    }


@torch.no_grad()
def evaluate_direct_delta_oracle(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_rows: List[Dict[str, str]],
    donor_deltas_per_prompt: List[Dict[int, torch.Tensor]],
    layer_map: Dict[int, int],
    procrustes_maps_out: Dict[int, ProcrustesMap],
    alphas: Optional[List[float]] = None,
    batch_size: int = 16,
    max_length: int = 96,
    decision_token_only: bool = False,
) -> List[Dict[str, Any]]:
    """
    Zero-Edit Oracle Write-Back (Strict Upper Bound):
    Injects linearly transported native donor MLP deltas dy_B^(l) = alpha * s_l * (dy_A^(l) @ R_out_l^T)
    directly into frozen Host B's MLP outputs (zero TopK encoder).
    When decision_token_only=True, injects strictly at Host B's final non-pad decision token so
    cross-tokenizer pairs (BPE -> SentencePiece) align 1-to-1 per prompt.
    """
    from src.eval_harness import resolve_label_token_ids

    alphas = alphas or [0.5, 1.0, 1.5]
    host_model.eval()
    host_dev = host_model.device
    host_blocks = get_transformer_blocks(host_model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    ref_prompt = eval_rows[0]["prompt"] if eval_rows else "[ZORVIX] Item: tiger. Sector:"
    label_ids = resolve_label_token_ids(tokenizer, ref_prompt=ref_prompt)

    lb_to_sources: Dict[int, List[Tuple[int, ProcrustesMap]]] = {}
    for la in sorted(donor_deltas_per_prompt[0].keys()):
        if la in layer_map and la in procrustes_maps_out:
            lb_to_sources.setdefault(layer_map[la], []).append((la, procrustes_maps_out[la]))

    results: List[Dict[str, Any]] = []
    try:
        for alpha in alphas:
            correct = 0
            total = 0
            margins: List[float] = []
            rel_sum = 0.0
            rel_cnt = 0

            for i in range(0, len(eval_rows), batch_size):
                batch_rows = eval_rows[i : i + batch_size]
                batch_prompts = [r["prompt"] for r in batch_rows]
                batch_donor = donor_deltas_per_prompt[i : i + batch_size]
                enc = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc = {k: v.to(host_dev) for k, v in enc.items()}
                bsz, seq_len = enc["input_ids"].shape
                last_idx = enc["attention_mask"].sum(dim=1) - 1
                batch_ar = torch.arange(bsz, device=host_dev)

                injected: Dict[int, torch.Tensor] = {}
                for lb, srcs in lb_to_sources.items():
                    d_out = srcs[0][1].R.size(0)
                    buf = torch.zeros((bsz, seq_len, d_out), dtype=torch.float32, device=host_dev)
                    for b_idx, d_map in enumerate(batch_donor):
                        dy_acc = None
                        for la, pm in srcs:
                            dy_a = d_map[la].to(host_dev)
                            if decision_token_only:
                                dy_vec = pm.forward_delta_A_to_B(dy_a[-1:])
                            else:
                                t_copy = min(seq_len, dy_a.size(0))
                                dy_vec = pm.forward_delta_A_to_B(dy_a[:t_copy])
                            dy_acc = dy_vec if dy_acc is None else (dy_acc + dy_vec)
                        if dy_acc is not None:
                            mean_dy = dy_acc / float(len(srcs))
                            if decision_token_only:
                                buf[b_idx, int(last_idx[b_idx].item())] = mean_dy[0]
                            else:
                                buf[b_idx, : mean_dy.size(0)] = mean_dy
                    injected[lb] = buf

                handles = []

                def _make_inject_hook(lb_idx: int):
                    def _hook(_mod, _inp, out):
                        nonlocal rel_sum, rel_cnt
                        dy = float(alpha) * injected[lb_idx]
                        if decision_token_only:
                            out_pos = out[batch_ar, last_idx].float()
                            dy_pos = dy[batch_ar, last_idx].float()
                            base_norm = out_pos.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            rel_sum += float((dy_pos.norm(dim=-1, keepdim=True) / base_norm).mean().item())
                        else:
                            base_norm = out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            rel_sum += float((dy.norm(dim=-1, keepdim=True) / base_norm).mean().item())
                        rel_cnt += 1
                        return out + dy.to(out.dtype)

                    return _hook

                for lb in lb_to_sources.keys():
                    blk = host_blocks[lb]
                    out_mod = blk.mlp if _block_has_mlp(blk) else blk.ff_out
                    handles.append(out_mod.register_forward_hook(_make_inject_hook(lb)))

                try:
                    logits = host_model(**enc, use_cache=False).logits
                finally:
                    for h in handles:
                        h.remove()

                last_logits = logits[batch_ar, last_idx].float()
                for b_idx, row in enumerate(batch_rows):
                    scores = {lbl: float(last_logits[b_idx, tid].item()) for lbl, tid in label_ids.items()}
                    pred = max(scores, key=scores.get)
                    true_lbl = row["label"]
                    if pred == true_lbl:
                        correct += 1
                    best_wrong = max(v for k, v in scores.items() if k != true_lbl)
                    margins.append(scores[true_lbl] - best_wrong)
                    total += 1

            acc = correct / max(total, 1)
            mean_margin = sum(margins) / max(len(margins), 1)
            mean_rel = rel_sum / max(rel_cnt, 1)
            print(
                f"[Oracle] alpha={alpha:4.2f} | acc={acc:.4f} | mean_logit_margin={mean_margin:+.3f} | "
                f"||dy||/||out||={mean_rel:.4f}",
                flush=True,
            )
            results.append(
                {
                    "alpha": float(alpha),
                    "accuracy": round(float(acc), 4),
                    "mean_logit_margin": round(float(mean_margin), 4),
                    "mean_rel_delta_task": round(float(mean_rel), 5),
                }
            )
    finally:
        tokenizer.padding_side = orig_padding_side

    return results


@torch.no_grad()
def compute_delta_alignment_diagnostics(
    donor_deltas_per_prompt: List[Dict[int, torch.Tensor]],
    host_sup_deltas_per_prompt: List[Dict[int, torch.Tensor]],
    layer_map: Dict[int, int],
    per_layer_affine_out: Dict[int, ProcrustesMap],
    global_map_out: ProcrustesMap | Dict[int, ProcrustesMap],
    per_layer_pca_raw_out: Optional[Dict[int, ProcrustesMap]] = None,
    late_stacked_map_out: Optional[ProcrustesMap | Dict[int, ProcrustesMap]] = None,
) -> Dict[str, Any]:
    """
    Gold diagnostic: Measures cosine similarity between linearly transported Donor A MLP deltas
    (s_l R_out_l dy_A^(l)) and Host B's own supervised LoRA deltas (dy_{B,sup}^(l)) at each
    target layer, at the final decision token (and all tokens when full sequences are harvested).
    """
    import torch.nn.functional as F

    per_layer: Dict[str, Any] = {}
    layers_a = sorted(donor_deltas_per_prompt[0].keys())

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a, b, dim=-1).mean().item())

    def _resolve_pm(pm_or_dict: ProcrustesMap | Dict[int, ProcrustesMap], la: int) -> ProcrustesMap:
        return pm_or_dict[la] if isinstance(pm_or_dict, dict) else pm_or_dict

    for la in layers_a:
        if la not in layer_map:
            continue
        lb = layer_map[la]
        pm_aff = per_layer_affine_out[la]
        pm_glob = _resolve_pm(global_map_out, la)
        pm_late = _resolve_pm(late_stacked_map_out, la) if late_stacked_map_out is not None else None
        pm_pca = per_layer_pca_raw_out.get(la) if per_layer_pca_raw_out else None

        last_a_list, last_b_list = [], []
        all_a_list, all_b_list = [], []
        for da_map, db_map in zip(donor_deltas_per_prompt, host_sup_deltas_per_prompt):
            da = da_map[la].float()
            db = db_map[lb].float()
            if da.size(0) == 0 or db.size(0) == 0:
                continue
            last_a_list.append(da[-1:])
            last_b_list.append(db[-1:])
            t_min = min(da.size(0), db.size(0))
            all_a_list.append(da[:t_min])
            all_b_list.append(db[:t_min])

        A_last = torch.cat(last_a_list, dim=0)
        B_last = torch.cat(last_b_list, dim=0)
        A_all = torch.cat(all_a_list, dim=0)
        B_all = torch.cat(all_b_list, dim=0)

        aff_last = pm_aff.forward_delta_A_to_B(A_last)
        aff_all = pm_aff.forward_delta_A_to_B(A_all)
        glob_last = pm_glob.forward_delta_A_to_B(A_last)
        glob_all = pm_glob.forward_delta_A_to_B(A_all)
        trans_last = A_last @ pm_aff.R.to(A_last.dtype)

        late_last_cos = None
        late_all_cos = None
        if pm_late is not None:
            late_last_cos = round(_cos(pm_late.forward_delta_A_to_B(A_last), B_last), 4)
            late_all_cos = round(_cos(pm_late.forward_delta_A_to_B(A_all), B_all), 4)

        pca_last_cos = None
        pca_all_cos = None
        pca_energy_frac = None
        if pm_pca is not None:
            pca_last = pm_pca.forward_delta_A_to_B(A_last)
            pca_all = pm_pca.forward_delta_A_to_B(A_all)
            pca_last_cos = round(_cos(pca_last, B_last), 4)
            pca_all_cos = round(_cos(pca_all, B_all), 4)
            proj_no_scale = A_last @ pm_pca.R.to(A_last.dtype).T
            pca_energy_frac = round(
                float(proj_no_scale.pow(2).sum().item() / max(A_last.pow(2).sum().item(), 1e-12)),
                4,
            )

        norm_ratio_last = float(aff_last.norm(p="fro").item() / max(B_last.norm(p="fro").item(), 1e-12))
        per_layer[str(la)] = {
            "layer_B": lb,
            "decision_token": {
                "raw_unrotated_cos": round(_cos(A_last, B_last), 4),
                "local_affine_cos": round(_cos(aff_last, B_last), 4),
                "late_stacked_cos": late_last_cos,
                "global_cos": round(_cos(glob_last, B_last), 4),
                "pca256_cos": pca_last_cos,
                "transpose_check_cos": round(_cos(trans_last, B_last), 4),
                "norm_ratio_local_affine": round(norm_ratio_last, 4),
                "dy_a_in_squad_pca256_energy_frac": pca_energy_frac,
            },
            "all_tokens": {
                "raw_unrotated_cos": round(_cos(A_all, B_all), 4),
                "local_affine_cos": round(_cos(aff_all, B_all), 4),
                "late_stacked_cos": late_all_cos,
                "global_cos": round(_cos(glob_all, B_all), 4),
                "pca256_cos": pca_all_cos,
            },
        }
        print(
            f"[DeltaAlign L{la:02d}->L{lb:02d}] decision_tok cos: raw={per_layer[str(la)]['decision_token']['raw_unrotated_cos']:+.4f} "
            f"| local_aff={per_layer[str(la)]['decision_token']['local_affine_cos']:+.4f} "
            f"| late_stk={late_last_cos} | global={per_layer[str(la)]['decision_token']['global_cos']:+.4f} "
            f"| pca256={pca_last_cos} | transpose_chk={per_layer[str(la)]['decision_token']['transpose_check_cos']:+.4f} "
            f"| norm_ratio={norm_ratio_last:.3f} | in_pca256_energy={pca_energy_frac}",
            flush=True,
        )

    def _mean_field(section: str, key: str) -> Optional[float]:
        vals = [v[section][key] for v in per_layer.values() if v[section][key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "mean_decision_raw_cos": _mean_field("decision_token", "raw_unrotated_cos"),
        "mean_decision_local_affine_cos": _mean_field("decision_token", "local_affine_cos"),
        "mean_decision_late_stacked_cos": _mean_field("decision_token", "late_stacked_cos"),
        "mean_decision_global_cos": _mean_field("decision_token", "global_cos"),
        "mean_decision_pca256_cos": _mean_field("decision_token", "pca256_cos"),
        "mean_decision_transpose_check_cos": _mean_field("decision_token", "transpose_check_cos"),
        "mean_dy_a_in_squad_pca256_energy_frac": _mean_field("decision_token", "dy_a_in_squad_pca256_energy_frac"),
        "mean_all_local_affine_cos": _mean_field("all_tokens", "local_affine_cos"),
        "mean_all_late_stacked_cos": _mean_field("all_tokens", "late_stacked_cos"),
        "mean_all_global_cos": _mean_field("all_tokens", "global_cos"),
        "per_layer": per_layer,
    }


@torch.no_grad()
def run_direct_delta_alphaedit(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    unlabeled_train_prompts: List[str],
    donor_train_deltas_per_prompt: List[Dict[int, torch.Tensor]],
    neutral_prompts: List[str],
    layer_map: Dict[int, int],
    procrustes_maps_out: Dict[int, ProcrustesMap],
    eval_rows: List[Dict[str, str]],
    eval_fn,
    wikitext_chunks: Optional[List[torch.Tensor]] = None,
    base_ppl: Optional[float] = None,
    alphas: Optional[List[float]] = None,
    max_neutral_tokens: int = 1024,
    max_skill_tokens: int = 1024,
    tail_tokens_per_prompt: int = 4,
    decision_token_only: bool = False,
    null_energy: float = 0.99,
    ridge_frac: float = 0.05,
    batch_size: int = 16,
    max_length: int = 96,
    run_nontrigger_check: bool = True,
    return_dw_bank: bool = False,
) -> Dict[str, Any]:
    """
    Direct-Delta AlphaEdit Null-Space Permanent MLP Compilation (zero TopK encoder, zero labels
    on Host B): Uses Host B's OWN native SwiGLU keys k_B (input to ff_out / down_proj) paired
    with Donor A's native deltas transported linearly via s_l R_out_l dy_A^(l).
    When decision_token_only=True, pairs Host B's final prompt token key 1-to-1 with Donor A's
    final prompt token delta so any two tokenizers (BPE -> SentencePiece) align seamlessly.
    """
    from src.eval_harness import evaluate_wikitext2_ppl

    alphas = alphas or [0.5, 1.0, 1.5]
    host_dev = host_model.device
    host_blocks = get_transformer_blocks(host_model)

    lb_to_sources: Dict[int, List[Tuple[int, ProcrustesMap]]] = {}
    for la in sorted(donor_train_deltas_per_prompt[0].keys()):
        if la in layer_map and la in procrustes_maps_out:
            lb_to_sources.setdefault(layer_map[la], []).append((la, procrustes_maps_out[la]))
    target_layers_b = sorted(lb_to_sources.keys())

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    def _harvest_neutral_keys() -> Dict[int, torch.Tensor]:
        buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        total_tok = 0
        for i in range(0, len(neutral_prompts), batch_size):
            if total_tok >= max_neutral_tokens:
                break
            batch = neutral_prompts[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(host_dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()
            cur_k: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_k_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    cur_k[lb_idx] = inp[0][mask].detach().float().cpu()

                return _hook

            for lb in target_layers_b:
                handles.append(_block_down_proj(host_blocks[lb]).register_forward_hook(_make_k_hook(lb)))
            try:
                host_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            total_tok += int(mask.sum().item())
            for lb in target_layers_b:
                buf[lb].append(cur_k[lb])

        out: Dict[int, torch.Tensor] = {}
        for lb in target_layers_b:
            K = torch.cat(buf[lb], dim=0)
            if K.size(0) > max_neutral_tokens:
                idx = torch.linspace(0, K.size(0) - 1, max_neutral_tokens).long()
                K = K[idx]
            out[lb] = K
        return out

    def _harvest_skill_keys_and_targets() -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        k_buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        dv_buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        total_tok = 0
        for i in range(0, len(unlabeled_train_prompts), batch_size):
            if total_tok >= max_skill_tokens:
                break
            batch_p = unlabeled_train_prompts[i : i + batch_size]
            batch_d = donor_train_deltas_per_prompt[i : i + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(host_dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()
            cur_k: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_k_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    cur_k[lb_idx] = inp[0].detach().float().cpu()

                return _hook

            for lb in target_layers_b:
                handles.append(_block_down_proj(host_blocks[lb]).register_forward_hook(_make_k_hook(lb)))
            try:
                host_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            for b_idx, d_map in enumerate(batch_d):
                L_b = int(mask[b_idx].sum().item())
                if L_b <= 0:
                    continue
                if decision_token_only:
                    total_tok += 1
                    for lb, srcs in lb_to_sources.items():
                        k_buf[lb].append(cur_k[lb][b_idx, L_b - 1 : L_b])
                        dv_acc = None
                        for la, pm in srcs:
                            dv_i = pm.forward_delta_A_to_B(d_map[la][-1:])
                            dv_acc = dv_i if dv_acc is None else (dv_acc + dv_i)
                        assert dv_acc is not None
                        dv_buf[lb].append(dv_acc / float(len(srcs)))
                else:
                    first_la = lb_to_sources[target_layers_b[0]][0][0]
                    L = min(L_b, d_map[first_la].size(0))
                    if L <= 0:
                        continue
                    start_t = max(0, L - tail_tokens_per_prompt)
                    total_tok += L - start_t
                    for lb, srcs in lb_to_sources.items():
                        k_buf[lb].append(cur_k[lb][b_idx, start_t:L])
                        dv_acc = None
                        for la, pm in srcs:
                            dv_i = pm.forward_delta_A_to_B(d_map[la][start_t:L])
                            dv_acc = dv_i if dv_acc is None else (dv_acc + dv_i)
                        assert dv_acc is not None
                        dv_buf[lb].append(dv_acc / float(len(srcs)))

        out_k: Dict[int, torch.Tensor] = {}
        out_dv: Dict[int, torch.Tensor] = {}
        for lb in target_layers_b:
            K = torch.cat(k_buf[lb], dim=0)
            dV = torch.cat(dv_buf[lb], dim=0)
            if K.size(0) > max_skill_tokens:
                idx = torch.linspace(0, K.size(0) - 1, max_skill_tokens).long()
                K = K[idx]
                dV = dV[idx]
            out_k[lb] = K
            out_dv[lb] = dV
        return out_k, out_dv

    try:
        K0_map = _harvest_neutral_keys()
        Ks_map, dV_map = _harvest_skill_keys_and_targets()
    finally:
        tokenizer.padding_side = orig_padding_side

    dW_bank: Dict[int, torch.Tensor] = {}
    layer_compile_stats: Dict[str, Any] = {}
    for lb in target_layers_b:
        dW, stats = solve_alphaedit_nullspace_update(
            K_neutral=K0_map[lb].to(host_dev),
            K_skill=Ks_map[lb].to(host_dev),
            dV_skill=dV_map[lb].to(host_dev),
            null_energy=null_energy,
            ridge_frac=ridge_frac,
        )
        dW_bank[lb] = dW.cpu()
        layer_compile_stats[str(lb)] = stats

    orig_weights = {lb: _block_down_proj(host_blocks[lb]).weight.data.detach().clone() for lb in target_layers_b}
    sweep_rows: List[Dict[str, Any]] = []
    nontrigger_at_best: Optional[Dict[str, float]] = None
    try:
        for alpha in alphas:
            for lb in target_layers_b:
                w_param = _block_down_proj(host_blocks[lb]).weight
                w_param.data.copy_(orig_weights[lb] + float(alpha) * dW_bank[lb].to(device=w_param.device, dtype=w_param.dtype))
            acc = eval_fn(host_model, tokenizer, eval_rows)
            row: Dict[str, Any] = {"alpha": float(alpha), "accuracy": round(float(acc), 4)}
            if wikitext_chunks is not None:
                ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=wikitext_chunks)
                row["ppl"] = round(float(ppl), 4)
                if base_ppl is not None and base_ppl > 0:
                    row["delta_ppl_pct"] = round(((ppl - base_ppl) / base_ppl) * 100.0, 2)
            print(
                f"[DirectAlphaEdit] alpha={alpha:4.2f} | acc={row['accuracy']:.4f} | "
                f"PPL={row.get('ppl', 'N/A')} (delta={row.get('delta_ppl_pct', 'N/A')}%)",
                flush=True,
            )
            sweep_rows.append(row)

        if run_nontrigger_check and sweep_rows:
            best_row = max(sweep_rows, key=lambda r: (r["accuracy"], -(r.get("delta_ppl_pct") or 0.0)))
            best_a = float(best_row["alpha"])
            for lb in target_layers_b:
                w_param = _block_down_proj(host_blocks[lb]).weight
                w_param.data.copy_(orig_weights[lb] + best_a * dW_bank[lb].to(device=w_param.device, dtype=w_param.dtype))
            nontrigger_at_best = evaluate_nontrigger_specificity(
                model=host_model,
                tokenizer=tokenizer,
                eval_rows=eval_rows,
                neutral_prompts=neutral_prompts,
            )
            print(
                f"[NonTrigger @ alpha={best_a:.2f}] stripped_acc={nontrigger_at_best['stripped_trigger_4way_acc']:.4f} "
                f"| stripped_4lbl_mass={nontrigger_at_best['stripped_trigger_label_prob_mass']:.5f} "
                f"| squad_spurious_top1={nontrigger_at_best['neutral_squad_spurious_label_top1_rate']:.4f} "
                f"| squad_4lbl_mass={nontrigger_at_best['neutral_squad_label_prob_mass']:.5f}",
                flush=True,
            )
    finally:
        for lb in target_layers_b:
            _block_down_proj(host_blocks[lb]).weight.data.copy_(orig_weights[lb])

    result: Dict[str, Any] = {
        "target_layers_b": target_layers_b,
        "decision_token_only": bool(decision_token_only),
        "n_neutral_tokens": int(next(iter(K0_map.values())).size(0)) if K0_map else 0,
        "n_skill_tokens": int(next(iter(Ks_map.values())).size(0)) if Ks_map else 0,
        "layer_compile_stats": layer_compile_stats,
        "alpha_sweep": sweep_rows,
        "nontrigger_specificity_at_best": nontrigger_at_best,
    }
    if return_dw_bank:
        result["_dw_bank"] = dW_bank
    return result


@torch.no_grad()
def run_sequential_multiskill_alphaedit(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    skill1_dw_bank: Dict[int, torch.Tensor],
    skill1_alpha: float,
    skill1_train_prompts: List[str],
    skill1_eval_rows: List[Dict[str, str]],
    skill2_train_prompts: List[str],
    skill2_donor_deltas_per_prompt: List[Dict[int, torch.Tensor]],
    skill2_eval_rows: List[Dict[str, str]],
    neutral_prompts: List[str],
    layer_map: Dict[int, int],
    procrustes_maps_out: Dict[int, ProcrustesMap],
    eval_fn,
    wikitext_chunks: Optional[List[torch.Tensor]] = None,
    base_ppl: Optional[float] = None,
    alphas: Optional[List[float]] = None,
    max_neutral_tokens: int = 1024,
    null_energy: float = 0.99,
    ridge_frac: float = 0.05,
    batch_size: int = 16,
    max_length: int = 96,
) -> Dict[str, Any]:
    """
    Sequential Multi-Skill Composition ([ZORVIX] -> [KALDOR]) via AlphaEdit Null-Space Protection:
      1) Applies W_1 = W_0 + skill1_alpha * dW_skill1 permanently to Host B's ff_out / down_proj.
      2) Harvests null-space protection keys K_0 combining BOTH neutral SQuAD tokens AND Skill-1
         ([ZORVIX]) decision-token keys under W_1 so Skill 2 cannot overwrite Skill 1.
      3) Compiles Skill 2 ([KALDOR]) decision-token deltas into W_2 = W_1 + alpha2 * dW_skill2 and
         evaluates both [ZORVIX] and [KALDOR] simultaneously on unseen nouns + WikiText-2 + non-trigger.
    """
    from src.eval_harness import evaluate_wikitext2_ppl

    alphas = alphas or [0.5, 1.0, 1.5]
    host_dev = host_model.device
    host_blocks = get_transformer_blocks(host_model)

    lb_to_sources: Dict[int, List[Tuple[int, ProcrustesMap]]] = {}
    for la in sorted(skill2_donor_deltas_per_prompt[0].keys()):
        if la in layer_map and la in procrustes_maps_out:
            lb_to_sources.setdefault(layer_map[la], []).append((la, procrustes_maps_out[la]))
    target_layers_b = sorted(lb_to_sources.keys())

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    orig_weights = {lb: _block_down_proj(host_blocks[lb]).weight.data.detach().clone() for lb in target_layers_b}

    def _harvest_decision_keys(prompts: List[str]) -> Dict[int, torch.Tensor]:
        buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(host_dev) for k, v in enc.items()}
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            cur_k: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_k_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    ar = torch.arange(inp[0].size(0), device=inp[0].device)
                    cur_k[lb_idx] = inp[0][ar, last_idx].detach().float().cpu()

                return _hook

            for lb in target_layers_b:
                handles.append(_block_down_proj(host_blocks[lb]).register_forward_hook(_make_k_hook(lb)))
            try:
                host_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for lb in target_layers_b:
                buf[lb].append(cur_k[lb])
        return {lb: torch.cat(buf[lb], dim=0) for lb in target_layers_b}

    def _harvest_neutral_keys() -> Dict[int, torch.Tensor]:
        buf: Dict[int, List[torch.Tensor]] = {lb: [] for lb in target_layers_b}
        total_tok = 0
        for i in range(0, len(neutral_prompts), batch_size):
            if total_tok >= max_neutral_tokens:
                break
            batch = neutral_prompts[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(host_dev) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()
            cur_k: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_k_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    cur_k[lb_idx] = inp[0][mask].detach().float().cpu()

                return _hook

            for lb in target_layers_b:
                handles.append(_block_down_proj(host_blocks[lb]).register_forward_hook(_make_k_hook(lb)))
            try:
                host_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            total_tok += int(mask.sum().item())
            for lb in target_layers_b:
                buf[lb].append(cur_k[lb])
        out: Dict[int, torch.Tensor] = {}
        for lb in target_layers_b:
            K = torch.cat(buf[lb], dim=0)
            if K.size(0) > max_neutral_tokens:
                idx = torch.linspace(0, K.size(0) - 1, max_neutral_tokens).long()
                K = K[idx]
            out[lb] = K
        return out

    sweep_rows: List[Dict[str, Any]] = []
    nontrigger_at_best: Optional[Dict[str, float]] = None
    layer_compile_stats: Dict[str, Any] = {}
    w1_weights: Dict[int, torch.Tensor] = {}

    try:
        # 1. Install Skill 1 ([ZORVIX]) onto frozen Host B -> W_1
        for lb in target_layers_b:
            w_param = _block_down_proj(host_blocks[lb]).weight
            w1 = orig_weights[lb] + float(skill1_alpha) * skill1_dw_bank[lb].to(
                device=w_param.device, dtype=w_param.dtype
            )
            w_param.data.copy_(w1)
            w1_weights[lb] = w1.detach().clone()

        skill1_only_zorvix_acc = float(eval_fn(host_model, tokenizer, skill1_eval_rows))
        skill1_only_kaldor_acc = float(eval_fn(host_model, tokenizer, skill2_eval_rows))

        # 2. Harvest combined null-space keys (neutral SQuAD + Skill-1 [ZORVIX] keys) & Skill-2 keys under W_1
        K_neut = _harvest_neutral_keys()
        K_s1 = _harvest_decision_keys(skill1_train_prompts)
        K_s2 = _harvest_decision_keys(skill2_train_prompts)

        dV_s2: Dict[int, torch.Tensor] = {}
        for lb, srcs in lb_to_sources.items():
            rows_dv = []
            for d_map in skill2_donor_deltas_per_prompt:
                dv_acc = None
                for la, pm in srcs:
                    dv_i = pm.forward_delta_A_to_B(d_map[la][-1:])
                    dv_acc = dv_i if dv_acc is None else (dv_acc + dv_i)
                assert dv_acc is not None
                rows_dv.append(dv_acc / float(len(srcs)))
            dV_s2[lb] = torch.cat(rows_dv, dim=0)

        # 3. Solve closed-form null-space update for Skill 2 protecting BOTH SQuAD & Skill 1
        dW2_bank: Dict[int, torch.Tensor] = {}
        for lb in target_layers_b:
            K0_joint = torch.cat([K_neut[lb], K_s1[lb]], dim=0)
            dW2, stats = solve_alphaedit_nullspace_update(
                K_neutral=K0_joint.to(host_dev),
                K_skill=K_s2[lb].to(host_dev),
                dV_skill=dV_s2[lb].to(host_dev),
                null_energy=null_energy,
                ridge_frac=ridge_frac,
            )
            dW2_bank[lb] = dW2.cpu()
            layer_compile_stats[str(lb)] = stats

        # 4. Evaluate W_2 = W_1 + alpha2 * dW2 simultaneously on [ZORVIX] and [KALDOR]
        for alpha2 in alphas:
            for lb in target_layers_b:
                w_param = _block_down_proj(host_blocks[lb]).weight
                w_param.data.copy_(
                    w1_weights[lb] + float(alpha2) * dW2_bank[lb].to(device=w_param.device, dtype=w_param.dtype)
                )
            z_acc = float(eval_fn(host_model, tokenizer, skill1_eval_rows))
            k_acc = float(eval_fn(host_model, tokenizer, skill2_eval_rows))
            row: Dict[str, Any] = {
                "alpha_skill2": float(alpha2),
                "zorvix_acc": round(z_acc, 4),
                "kaldor_acc": round(k_acc, 4),
                "mean_dual_acc": round(0.5 * (z_acc + k_acc), 4),
            }
            if wikitext_chunks is not None:
                ppl = evaluate_wikitext2_ppl(host_model, tokenizer, precomputed_chunks=wikitext_chunks)
                row["ppl"] = round(float(ppl), 4)
                if base_ppl is not None and base_ppl > 0:
                    row["delta_ppl_pct"] = round(((ppl - base_ppl) / base_ppl) * 100.0, 2)
            print(
                f"[MultiSkill Z+K] alpha2={alpha2:4.2f} | ZORVIX={row['zorvix_acc']:.4f} "
                f"| KALDOR={row['kaldor_acc']:.4f} | mean={row['mean_dual_acc']:.4f} "
                f"| PPL={row.get('ppl', 'N/A')} (delta={row.get('delta_ppl_pct', 'N/A')}%)",
                flush=True,
            )
            sweep_rows.append(row)

        if sweep_rows:
            best_row = max(sweep_rows, key=lambda r: r["mean_dual_acc"])
            best_a2 = float(best_row["alpha_skill2"])
            for lb in target_layers_b:
                w_param = _block_down_proj(host_blocks[lb]).weight
                w_param.data.copy_(
                    w1_weights[lb] + best_a2 * dW2_bank[lb].to(device=w_param.device, dtype=w_param.dtype)
                )
            nontrigger_at_best = evaluate_nontrigger_specificity(
                model=host_model,
                tokenizer=tokenizer,
                eval_rows=skill1_eval_rows,
                neutral_prompts=neutral_prompts,
            )
    finally:
        tokenizer.padding_side = orig_padding_side
        for lb in target_layers_b:
            _block_down_proj(host_blocks[lb]).weight.data.copy_(orig_weights[lb])

    best_dual = max(sweep_rows, key=lambda r: r["mean_dual_acc"]) if sweep_rows else {}
    return {
        "skill1_alpha": float(skill1_alpha),
        "before_skill2_zorvix_acc": round(skill1_only_zorvix_acc, 4),
        "before_skill2_kaldor_acc": round(skill1_only_kaldor_acc, 4),
        "layer_compile_stats": layer_compile_stats,
        "alpha_sweep": sweep_rows,
        "best_dual_row": best_dual,
        "nontrigger_specificity_at_best": nontrigger_at_best,
    }


def run_direct_delta_distillation(
    host_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    unlabeled_train_prompts: List[str],
    donor_train_deltas_per_prompt: List[Dict[int, torch.Tensor]],
    layer_map: Dict[int, int],
    procrustes_maps_out: Dict[int, ProcrustesMap],
    eval_rows: List[Dict[str, str]],
    eval_fn,
    wikitext_chunks: Optional[List[torch.Tensor]] = None,
    base_ppl: Optional[float] = None,
    steps: int = 50,
    rank: int = 16,
    lr: float = 3e-4,
    batch_size: int = 8,
    max_length: int = 96,
) -> Dict[str, Any]:
    """
    Direct-Delta 50-Step Unlabeled Distillation (zero TopK encoder, zero labels on Host B):
    Trains a fresh FP32 rank-16 MLP LoRA on Host B to match linearly transported native donor
    deltas s_l R_out_l dy_A^(l) on unlabeled training prompts.
    """
    from src.eval_harness import evaluate_wikitext2_ppl

    lb_to_sources: Dict[int, List[Tuple[int, ProcrustesMap]]] = {}
    for la in sorted(donor_train_deltas_per_prompt[0].keys()):
        if la in layer_map and la in procrustes_maps_out:
            lb_to_sources.setdefault(layer_map[la], []).append((la, procrustes_maps_out[la]))
    target_layers_b = sorted(lb_to_sources.keys())

    distill_base = copy.deepcopy(host_model)
    lora_cfg = build_mlp_lora_config(distill_base, target_layers=target_layers_b, r=rank)
    distill_model = get_peft_model(distill_base, lora_cfg)
    trainable_params = []
    for p in distill_model.parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            trainable_params.append(p)
    distill_model.train()
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    is_cuda = distill_model.device.type == "cuda"
    base_dtype = next(distill_base.parameters()).dtype
    use_amp = is_cuda and base_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=(is_cuda and base_dtype == torch.float16))

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    base_layers = get_transformer_blocks(_unwrap_peft_base(distill_model))

    losses: List[float] = []
    n_prompts = len(unlabeled_train_prompts)
    try:
        for step in range(steps):
            indices = [(step * batch_size + j) % n_prompts for j in range(min(batch_size, n_prompts))]
            batch_p = [unlabeled_train_prompts[k] for k in indices]
            batch_d = [donor_train_deltas_per_prompt[k] for k in indices]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(distill_model.device) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()

            captured_in: Dict[int, torch.Tensor] = {}
            captured_base_out: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_llama_hook(lb_idx: int):
                def _hook(_mod, inp, out):
                    captured_in[lb_idx] = inp[0].detach().float()
                    captured_base_out[lb_idx] = out.detach().float()

                return _hook

            def _make_olmo_in_hook(lb_idx: int):
                def _hook(_mod, inp, _out):
                    captured_in[lb_idx] = inp[0].detach().float()

                return _hook

            def _make_olmo_out_hook(lb_idx: int):
                def _hook(_mod, _inp, out):
                    captured_base_out[lb_idx] = out.detach().float()

                return _hook

            for lb in target_layers_b:
                blk = base_layers[lb]
                if _block_has_mlp(blk):
                    handles.append(blk.mlp.register_forward_hook(_make_llama_hook(lb)))
                else:
                    handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(lb)))
                    handles.append(blk.ff_out.register_forward_hook(_make_olmo_out_hook(lb)))

            with torch.no_grad(), distill_model.disable_adapter():
                try:
                    distill_model(**enc, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

            # Align non-pad tokens per prompt with donor transported targets
            opt.zero_grad()
            total_mse = torch.tensor(0.0, device=distill_model.device, dtype=torch.float32)
            for lb, srcs in lb_to_sources.items():
                blk = base_layers[lb]
                h_list, base_list, tgt_list = [], [], []
                for b_idx, d_map in enumerate(batch_d):
                    L_b = int(mask[b_idx].sum().item())
                    L = min(L_b, d_map[srcs[0][0]].size(0))
                    if L <= 0:
                        continue
                    h_list.append(captured_in[lb][b_idx, :L])
                    base_list.append(captured_base_out[lb][b_idx, :L])
                    dv_acc = None
                    for la, pm in srcs:
                        dv_i = pm.forward_delta_A_to_B(d_map[la][:L].to(distill_model.device))
                        dv_acc = dv_i if dv_acc is None else (dv_acc + dv_i)
                    assert dv_acc is not None
                    tgt_list.append(dv_acc / float(len(srcs)))
                h_cat = torch.cat(h_list, dim=0).to(dtype=_mlp_param_dtype(blk))
                base_cat = torch.cat(base_list, dim=0)
                tgt_cat = torch.cat(tgt_list, dim=0)
                with torch.amp.autocast("cuda", dtype=base_dtype, enabled=use_amp):
                    y_lora = _run_block_mlp(blk, h_cat)
                pred_delta = y_lora.float() - base_cat
                total_mse = total_mse + torch.nn.functional.mse_loss(pred_delta, tgt_cat)

            total_mse = total_mse / max(len(target_layers_b), 1)
            scaler.scale(total_mse).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(total_mse.item()))
    finally:
        tokenizer.padding_side = orig_padding_side

    distill_model.eval()
    acc = eval_fn(distill_model, tokenizer, eval_rows)
    ppl = None
    delta_ppl_pct = None
    if wikitext_chunks is not None:
        ppl = evaluate_wikitext2_ppl(distill_model, tokenizer, precomputed_chunks=wikitext_chunks)
        if base_ppl is not None and base_ppl > 0:
            delta_ppl_pct = round(((ppl - base_ppl) / base_ppl) * 100.0, 2)

    del distill_model, distill_base
    if is_cuda:
        torch.cuda.empty_cache()

    print(
        f"[DirectDistill] steps={steps} | acc={acc:.4f} | mse={losses[0]:.5f} -> {losses[-1]:.5f} | "
        f"PPL={round(ppl, 3) if ppl is not None else 'N/A'} (delta={delta_ppl_pct}%)",
        flush=True,
    )
    return {
        "steps": steps,
        "distilled_lora_accuracy": round(float(acc), 4),
        "start_distill_mse": round(losses[0], 6) if losses else None,
        "final_distill_mse": round(losses[-1], 6) if losses else None,
        "ppl": round(float(ppl), 4) if ppl is not None else None,
        "delta_ppl_pct": delta_ppl_pct,
    }


# ==============================================================================
# Gate 4.5 — Input-Collapse Diagnostics & Noise-Robust Platonic Skill Plasmids
# ==============================================================================


def _rms_norm_centered(u: torch.Tensor, mu_A: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Center input by Donor A's mean activation mu_A and normalize each token to unit RMS."""
    u_c = u - mu_A.to(device=u.device, dtype=u.dtype)
    return u_c / torch.sqrt(u_c.pow(2).mean(dim=-1, keepdim=True) + eps)


class RobustTopKPlasmid(nn.Module):
    """
    P1: Centered RMS-Normalized GELU-TopK Platonic Skill Plasmid.
    Operating on u_hat = RMSNorm(u - mu_A) eliminates isotropic scale shrinkage
    across host models and stabilizes encoder pre-activations under alignment noise.
    """

    arch_name = "p1_robust_topk"

    def __init__(
        self,
        d_model: int,
        d_latent: int = 256,
        k: int = 32,
        mu_A: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.k = min(int(k), int(d_latent))
        mu_init = (
            mu_A.detach().float().clone()
            if mu_A is not None
            else torch.zeros(self.d_model, dtype=torch.float32)
        )
        self.register_buffer("mu_A", mu_init)
        self.W_enc = nn.Linear(self.d_model, self.d_latent, bias=True)
        self.W_dec = nn.Linear(self.d_latent, self.d_model, bias=True)
        nn.init.zeros_(self.W_dec.weight)
        nn.init.zeros_(self.W_dec.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        u_hat = _rms_norm_centered(u.float(), self.mu_A)
        pre = torch.nn.functional.gelu(self.W_enc(u_hat))
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        vals = torch.clamp(vals, min=0.0)
        sparse = torch.zeros_like(pre).scatter_(-1, idx, vals)
        return self.W_dec(sparse)


class WienerFilteredPlasmid(nn.Module):
    """
    P2: Platonic Wiener-Filtered TopK Plasmid.
    Applies a soft spectral reliability filter V diag(r_i^p) V^T on u_hat = RMSNorm(u - mu_A),
    where (V, r) are per-PC held-out cross-model correlations fitted strictly on unlabeled
    Gate 3 SQuAD anchors. Suppresses low-reliability tail PCs before TopK gating.
    """

    arch_name = "p2_wiener_topk"

    def __init__(
        self,
        d_model: int,
        V_basis: torch.Tensor,
        weights_r: torch.Tensor,
        d_latent: int = 256,
        k: int = 32,
        power: float = 1.0,
        mu_A: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.k = min(int(k), int(d_latent))
        self.power = float(power)
        mu_init = (
            mu_A.detach().float().clone()
            if mu_A is not None
            else torch.zeros(self.d_model, dtype=torch.float32)
        )
        self.register_buffer("mu_A", mu_init)
        self.register_buffer("V_basis", V_basis.detach().float().clone())
        w_eff = torch.clamp(weights_r.detach().float().clone(), min=0.0, max=1.0).pow(self.power)
        self.register_buffer("wiener_w", w_eff)
        self.W_enc = nn.Linear(self.d_model, self.d_latent, bias=True)
        self.W_dec = nn.Linear(self.d_latent, self.d_model, bias=True)
        nn.init.zeros_(self.W_dec.weight)
        nn.init.zeros_(self.W_dec.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        u_hat = _rms_norm_centered(u.float(), self.mu_A)
        coeffs = (u_hat @ self.V_basis) * self.wiener_w
        u_filt = coeffs @ self.V_basis.T
        u_filt = u_filt / torch.sqrt(u_filt.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        pre = torch.nn.functional.gelu(self.W_enc(u_filt))
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        vals = torch.clamp(vals, min=0.0)
        sparse = torch.zeros_like(pre).scatter_(-1, idx, vals)
        return self.W_dec(sparse)


class CosineGatedPlasmid(nn.Module):
    """
    P3: Smooth Cosine-Gated SwiGLU Platonic Skill Plasmid (zero hard TopK cliff).
    T(u) = W_dec( sigmoid(tau * (cos(u_hat, w_g) + b_g)) * (W_v u_hat) )
    where u_hat = RMSNorm(u - mu_A). Smooth gating degrades gracefully under
    cross-model alignment noise instead of suffering hard TopK support jumps.
    """

    arch_name = "p3_cosine_gated"

    def __init__(
        self,
        d_model: int,
        d_latent: int = 128,
        tau: float = 4.0,
        mu_A: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.tau = float(tau)
        mu_init = (
            mu_A.detach().float().clone()
            if mu_A is not None
            else torch.zeros(self.d_model, dtype=torch.float32)
        )
        self.register_buffer("mu_A", mu_init)
        self.W_g = nn.Linear(self.d_model, self.d_latent, bias=False)
        self.b_g = nn.Parameter(torch.full((self.d_latent,), -0.35, dtype=torch.float32))
        self.W_v = nn.Linear(self.d_model, self.d_latent, bias=True)
        self.W_dec = nn.Linear(self.d_latent, self.d_model, bias=True)
        nn.init.zeros_(self.W_dec.weight)
        nn.init.zeros_(self.W_dec.bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        u_hat = _rms_norm_centered(u.float(), self.mu_A)
        u_unit = torch.nn.functional.normalize(u_hat, dim=-1, eps=1e-6)
        wg_unit = torch.nn.functional.normalize(self.W_g.weight, dim=-1, eps=1e-6)
        cos_sim = u_unit @ wg_unit.T
        gate = torch.sigmoid(self.tau * (cos_sim + self.b_g))
        val = self.W_v(u_hat)
        return self.W_dec(gate * val)


@torch.no_grad()
def fit_wiener_platonic_filter(
    H_A_tr: torch.Tensor,
    H_B_tr: torch.Tensor,
    H_A_va: torch.Tensor,
    H_B_va: torch.Tensor,
    pmap_in: ProcrustesMap,
    k_max: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Fits Donor A's centered SQuAD PCA basis V [d, k_eff] on training anchors and
    estimates per-PC held-out cross-model reliability r_i in [0, 1] strictly on
    unlabeled validation anchors (zero task data, zero labels).
    """
    A_tr = H_A_tr.detach().cpu().float()
    A_va = H_A_va.detach().cpu().float()
    B_va = H_B_va.detach().cpu().float()
    mu_A = A_tr.mean(dim=0)
    Ac_tr = A_tr - mu_A

    n_tr, d = Ac_tr.shape
    k_eff = max(1, min(int(k_max), n_tr - 1, d))
    if k_eff < min(n_tr, d) // 2 and min(n_tr, d) > 64:
        _, _, V = torch.pca_lowrank(Ac_tr, q=k_eff, center=False, niter=4)
        V_basis = V[:, :k_eff].contiguous()
    else:
        _, _, Vt = torch.linalg.svd(Ac_tr, full_matrices=False)
        V_basis = Vt[:k_eff].T.contiguous()

    # Map held-out validation Host B states -> Donor A frame and correlate per PC
    U_hat_va = pmap_in.inverse_B_to_A(B_va).cpu().float()
    Z_true = (A_va - mu_A) @ V_basis         # [N_va, k_eff]
    Z_hat = (U_hat_va - mu_A) @ V_basis      # [N_va, k_eff]

    zt_c = Z_true - Z_true.mean(dim=0, keepdim=True)
    zh_c = Z_hat - Z_hat.mean(dim=0, keepdim=True)
    num = (zt_c * zh_c).sum(dim=0)
    den = (zt_c.norm(dim=0) * zh_c.norm(dim=0)).clamp(min=1e-8)
    r_raw = num / den
    r_weights = torch.clamp(r_raw, min=0.0, max=1.0)

    stats = {
        "k_eff": int(k_eff),
        "mean_r_top32": round(float(r_weights[: min(32, k_eff)].mean().item()), 4),
        "mean_r_top128": round(float(r_weights[: min(128, k_eff)].mean().item()), 4),
        "mean_r_all": round(float(r_weights.mean().item()), 4),
        "min_r": round(float(r_weights.min().item()), 4),
        "max_r": round(float(r_weights.max().item()), 4),
    }
    return V_basis, r_weights, stats


@torch.no_grad()
def compute_oof_procrustes_residuals(
    H_A: torch.Tensor,
    H_B: torch.Tensor,
    n_folds: int = 5,
    scale_mode: str = "spread",
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes held-out out-of-fold Procrustes alignment residuals E = u_hat_A - h_A [N, d]
    strictly on unlabeled Gate 3 SQuAD anchor activations. Captures the true anisotropic
    covariance of cross-model mapping errors without exposing any task data or labels.
    """
    from src.gate3_procrustes import centered_cosine_sim, fit_affine_procrustes

    A = H_A.detach().cpu().float()
    B = H_B.detach().cpu().float()
    n = A.size(0)
    k_folds = max(2, min(int(n_folds), n))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    folds = torch.chunk(perm, k_folds)

    residuals = torch.zeros_like(A)
    u_hats = torch.zeros_like(A)
    for f_idx in range(k_folds):
        val_idx = folds[f_idx]
        tr_idx = torch.cat([folds[j] for j in range(k_folds) if j != f_idx], dim=0)
        pm = fit_affine_procrustes(A[tr_idx], B[tr_idx], fast_fp32=True, scale_mode=scale_mode)
        u_hat = pm.inverse_B_to_A(B[val_idx]).cpu().float()
        u_hats[val_idx] = u_hat
        residuals[val_idx] = u_hat - A[val_idx]

    oof_cos = float(centered_cosine_sim(A, u_hats))
    mean_err_rms = float(residuals.norm(dim=-1).mean().item())
    mean_sig_rms = float((A - A.mean(dim=0)).norm(dim=-1).mean().item())
    stats = {
        "n_anchors": int(n),
        "n_folds": int(k_folds),
        "oof_centered_cos": round(oof_cos, 4),
        "err_to_signal_ratio": round(mean_err_rms / max(mean_sig_rms, 1e-8), 4),
    }
    return residuals, stats


@torch.no_grad()
def harvest_robust_plasmid_dataset(
    peft_model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    task_prompts: List[str],
    neutral_prompts: List[str],
    target_layers: List[int],
    batch_size: int = 16,
    max_length: int = 96,
    zero_prefix_deltas: bool = True,
    extra_null_prompts: Optional[List[str]] = None,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Harvests structured (h_in, delta_out) partitions per layer from Donor A's MLP LoRA:
      - task_decision: final decision token of each triggered prompt (true MLP_lora - MLP_base)
      - task_prefix:   non-final prefix tokens of triggered prompts (0 if zero_prefix_deltas else true delta)
      - stripped:      decision tokens from trigger-stripped counterfactual prompts + optional
                       opposing-trigger prompts (`extra_null_prompts`, target = 0)
      - neutral:       tokens from neutral SQuAD prompts (target = 0)
      - mu_A:          empirical mean of neutral SQuAD post_attn_norm states
    """
    from src.synthetic_skill import strip_trigger_tag

    peft_model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    # Only collect stripped counterfactuals for prompts that actually contained a bracketed tag
    stripped_prompts = [strip_trigger_tag(p) for p in task_prompts if strip_trigger_tag(p) != p]
    opposing_prompts = list(extra_null_prompts) if extra_null_prompts else []
    base_layers = get_transformer_blocks(_unwrap_peft_base(peft_model))

    buckets: Dict[int, Dict[str, List[torch.Tensor]]] = {
        l: {
            "X_task_dec": [],
            "dY_task_dec": [],
            "X_task_prefix": [],
            "dY_task_prefix": [],
            "X_stripped": [],
            "X_opposing": [],
            "X_neutral": [],
        }
        for l in target_layers
    }

    def _collect_task(prompts: List[str]) -> None:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(peft_model.device) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()  # [B, T]
            lengths = mask.sum(dim=1)            # [B]

            captured_in: Dict[int, torch.Tensor] = {}
            captured_lora: Dict[int, torch.Tensor] = {}
            handles = []

            def _make_llama_hook(l_idx: int):
                def _hook(_mod, inp, out):
                    captured_in[l_idx] = inp[0].detach().float()
                    captured_lora[l_idx] = out.detach().float()

                return _hook

            def _make_olmo_in_hook(l_idx: int):
                def _hook(_mod, inp, _out):
                    captured_in[l_idx] = inp[0].detach().float()

                return _hook

            def _make_olmo_out_hook(l_idx: int):
                def _hook(_mod, _inp, out):
                    captured_lora[l_idx] = out.detach().float()

                return _hook

            for l in target_layers:
                blk = base_layers[l]
                if _block_has_mlp(blk):
                    handles.append(blk.mlp.register_forward_hook(_make_llama_hook(l)))
                else:
                    handles.append(blk.ff_proj.register_forward_hook(_make_olmo_in_hook(l)))
                    handles.append(blk.ff_out.register_forward_hook(_make_olmo_out_hook(l)))

            try:
                peft_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            with peft_model.disable_adapter():
                for l in target_layers:
                    blk = base_layers[l]
                    h_full = captured_in[l]  # [B, T, d]
                    h_cast = h_full.to(dtype=_mlp_param_dtype(blk))
                    y_base = _run_block_mlp(blk, h_cast).float()
                    dy_full = captured_lora[l] - y_base  # [B, T, d]

                    for b_idx in range(h_full.size(0)):
                        L_b = int(lengths[b_idx].item())
                        if L_b <= 0:
                            continue
                        buckets[l]["X_task_dec"].append(h_full[b_idx, L_b - 1 : L_b].cpu())
                        buckets[l]["dY_task_dec"].append(dy_full[b_idx, L_b - 1 : L_b].cpu())
                        if L_b > 1:
                            buckets[l]["X_task_prefix"].append(h_full[b_idx, : L_b - 1].cpu())
                            if zero_prefix_deltas:
                                buckets[l]["dY_task_prefix"].append(torch.zeros_like(dy_full[b_idx, : L_b - 1]).cpu())
                            else:
                                buckets[l]["dY_task_prefix"].append(dy_full[b_idx, : L_b - 1].cpu())

    def _collect_null_inputs(prompts: List[str], key: str, decision_only_plus_sample: bool = False) -> None:
        with peft_model.disable_adapter():
            for i in range(0, len(prompts), batch_size):
                batch = prompts[i : i + batch_size]
                enc = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc = {k: v.to(peft_model.device) for k, v in enc.items()}
                mask = enc["attention_mask"].bool()
                lengths = mask.sum(dim=1)
                captured_in: Dict[int, torch.Tensor] = {}
                handles = []

                def _make_in_hook(l_idx: int):
                    def _hook(_mod, inp, _out):
                        captured_in[l_idx] = inp[0].detach().float()

                    return _hook

                for l in target_layers:
                    blk = base_layers[l]
                    in_mod = blk.mlp if _block_has_mlp(blk) else blk.ff_proj
                    handles.append(in_mod.register_forward_hook(_make_in_hook(l)))

                try:
                    peft_model(**enc, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                for l in target_layers:
                    if decision_only_plus_sample:
                        # Prioritize final token of trigger-stripped prompts (exact counterfactual!)
                        ar = torch.arange(captured_in[l].size(0), device=captured_in[l].device)
                        last_h = captured_in[l][ar, lengths - 1].cpu()
                        buckets[l][key].append(last_h)
                    else:
                        buckets[l][key].append(captured_in[l][mask].cpu())

    try:
        _collect_task(task_prompts)
        if stripped_prompts:
            _collect_null_inputs(stripped_prompts, key="X_stripped", decision_only_plus_sample=True)
        if opposing_prompts:
            _collect_null_inputs(opposing_prompts, key="X_opposing", decision_only_plus_sample=True)
        if neutral_prompts:
            _collect_null_inputs(neutral_prompts, key="X_neutral", decision_only_plus_sample=False)
    finally:
        tokenizer.padding_side = orig_padding_side

    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in target_layers:
        X_dec = torch.cat(buckets[l]["X_task_dec"], dim=0)
        dY_dec = torch.cat(buckets[l]["dY_task_dec"], dim=0)
        X_pre = (
            torch.cat(buckets[l]["X_task_prefix"], dim=0)
            if buckets[l]["X_task_prefix"]
            else X_dec[:1]
        )
        dY_pre = (
            torch.cat(buckets[l]["dY_task_prefix"], dim=0)
            if buckets[l]["dY_task_prefix"]
            else torch.zeros_like(X_pre)
        )
        X_strip = (
            torch.cat(buckets[l]["X_stripped"], dim=0)
            if buckets[l]["X_stripped"]
            else torch.zeros((0, X_dec.size(-1)), dtype=X_dec.dtype)
        )
        X_opp = (
            torch.cat(buckets[l]["X_opposing"], dim=0)
            if buckets[l]["X_opposing"]
            else torch.zeros((0, X_dec.size(-1)), dtype=X_dec.dtype)
        )
        X_neut = (
            torch.cat(buckets[l]["X_neutral"], dim=0)
            if buckets[l]["X_neutral"]
            else (X_strip if X_strip.size(0) > 0 else X_pre)
        )
        mu_A = X_neut.mean(dim=0)
        out[l] = {
            "X_task_dec": X_dec,
            "dY_task_dec": dY_dec,
            "X_task_prefix": X_pre,
            "dY_task_prefix": dY_pre,
            "X_stripped": X_strip,
            "X_opposing": X_opp,
            "X_neutral": X_neut,
            "mu_A": mu_A,
        }
    return out


def _inject_controlled_alignment_noise(
    h: torch.Tensor,
    mu_A: torch.Tensor,
    noise_mode: str,
    cov_pool: Optional[torch.Tensor] = None,
    oof_E: Optional[torch.Tensor] = None,
    clean_prob: float = 0.15,
    beta_range: Tuple[float, float] = (0.55, 1.0),
    cos_range: Tuple[float, float] = (0.45, 0.90),
    gamma_range: Tuple[float, float] = (0.45, 1.25),
) -> torch.Tensor:
    """
    Injects alignment noise into Platonic activations h [B, d]:
      - noise_mode == 'none': returns h unchanged.
      - noise_mode == 'universal': mixes Donor A's SQuAD covariance draws with isotropic
        spherical noise, orthogonalizes against (h - mu_A), and hits exact target centered
        cosine c ~ Uniform(cos_range) with radial scale beta ~ Uniform(beta_range).
      - noise_mode == 'oof_residual': draws anisotropic noise eps = (z @ E) / sqrt(N) from
        unlabeled Gate 3 OOF Procrustes residuals E, scaled by gamma ~ Uniform(gamma_range)
        and beta ~ Uniform(beta_range).
    """
    if noise_mode == "none":
        return h

    B, d = h.shape
    dev = h.device
    h_c = h - mu_A.unsqueeze(0)
    beta = torch.empty((B, 1), device=dev).uniform_(beta_range[0], beta_range[1])
    is_clean = torch.rand((B, 1), device=dev) < clean_prob

    if noise_mode == "universal":
        # Blend Donor A SQuAD covariance direction (50%) + isotropic Gaussian (50%)
        eps_iso = torch.randn((B, d), device=dev)
        if cov_pool is not None and cov_pool.size(0) >= 8:
            # Sample random linear combination of centered SQuAD states
            k_mix = min(16, cov_pool.size(0))
            w = torch.randn((B, k_mix), device=dev)
            idx = torch.randint(0, cov_pool.size(0), (k_mix,), device=dev)
            eps_cov = w @ cov_pool[idx]
            eps_cov = eps_cov / eps_cov.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            eps_iso = eps_iso / eps_iso.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            eps = 0.5 * eps_cov + 0.5 * eps_iso
        else:
            eps = eps_iso

        # Orthogonalize eps against h_c so we hit exact target centered cosine c
        h_norm = h_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        h_unit = h_c / h_norm
        eps_perp = eps - (eps * h_unit).sum(dim=-1, keepdim=True) * h_unit
        eps_perp_unit = eps_perp / eps_perp.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        c = torch.empty((B, 1), device=dev).uniform_(cos_range[0], cos_range[1])
        c = torch.where(is_clean, torch.ones_like(c), c)
        beta = torch.where(is_clean, torch.ones_like(beta), beta)
        sin_c = torch.sqrt((1.0 - c.pow(2)).clamp(min=0.0))
        h_noisy_c = beta * (c * h_c + sin_c * h_norm * eps_perp_unit)
        return mu_A.unsqueeze(0) + h_noisy_c

    if noise_mode == "oof_residual":
        assert oof_E is not None and oof_E.size(0) >= 4, "oof_residual requires non-empty oof_E"
        n_e = oof_E.size(0)
        z = torch.randn((B, n_e), device=dev)
        eps = (z @ oof_E) / (float(n_e) ** 0.5)
        gamma = torch.empty((B, 1), device=dev).uniform_(gamma_range[0], gamma_range[1])
        gamma = torch.where(is_clean, torch.zeros_like(gamma), gamma)
        beta = torch.where(is_clean, torch.ones_like(beta), beta)
        return mu_A.unsqueeze(0) + beta * h_c + gamma * eps

    raise ValueError(f"Unknown noise_mode: {noise_mode}")


def train_robust_plasmid_bank(
    robust_dataset: Dict[int, Dict[str, torch.Tensor]],
    d_model: int,
    arch: str = "p1_robust_topk",
    noise_mode: str = "universal",
    wiener_filters: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    oof_residuals: Optional[Dict[int, torch.Tensor]] = None,
    d_latent: Optional[int] = None,
    k: int = 32,
    tau: float = 4.0,
    wiener_power: float = 1.0,
    steps: int = 1200,
    task_batch_size: int = 128,
    null_batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    null_weight: float = 1.0,
    stripped_weight: float = 1.0,
    opposing_weight: float = 0.0,
    cos_range: Tuple[float, float] = (0.45, 0.90),
    device: str = "cuda",
    seed: int = 42,
) -> Tuple[Dict[int, nn.Module], Dict[int, Dict[str, float]]]:
    """
    Trains a Noise-Robust Platonic Skill Plasmid bank (P1, P2, or P3) across target layers
    with alignment-noise augmentation applied to BOTH task activations and null-preservation
    activations (task prefix, neutral SQuAD, decoupled trigger-stripped counterfactuals, and
    optional decoupled opposing-trigger prompts via `opposing_weight`).
    """
    torch.manual_seed(seed)
    plasmids: Dict[int, nn.Module] = {}
    stats: Dict[int, Dict[str, float]] = {}

    for l in sorted(robust_dataset.keys()):
        ds = robust_dataset[l]
        mu_A_cpu = ds["mu_A"].float()
        mu_A = mu_A_cpu.to(device)

        if arch == "p1_robust_topk":
            dl = int(d_latent or 256)
            plasmid: nn.Module = RobustTopKPlasmid(d_model=d_model, d_latent=dl, k=k, mu_A=mu_A_cpu).to(device)
        elif arch == "p2_wiener_topk":
            assert wiener_filters is not None and l in wiener_filters, f"Missing Wiener filter for layer {l}"
            V_b, w_r = wiener_filters[l]
            dl = int(d_latent or 256)
            plasmid = WienerFilteredPlasmid(
                d_model=d_model,
                V_basis=V_b,
                weights_r=w_r,
                d_latent=dl,
                k=k,
                power=wiener_power,
                mu_A=mu_A_cpu,
            ).to(device)
        elif arch == "p3_cosine_gated":
            dl = int(d_latent or 128)
            plasmid = CosineGatedPlasmid(d_model=d_model, d_latent=dl, tau=tau, mu_A=mu_A_cpu).to(device)
        else:
            raise ValueError(f"Unsupported robust plasmid arch: {arch}")

        X_dec = ds["X_task_dec"].float().to(device)
        dY_dec = ds["dY_task_dec"].float().to(device)
        X_pre = ds["X_task_prefix"].float().to(device)
        dY_pre = ds["dY_task_prefix"].float().to(device)
        X_strip_raw = ds.get("X_stripped")
        X_strip = (
            X_strip_raw.float().to(device)
            if (X_strip_raw is not None and X_strip_raw.size(0) > 0)
            else None
        )
        X_opp_raw = ds.get("X_opposing")
        X_opp = (
            X_opp_raw.float().to(device)
            if (X_opp_raw is not None and X_opp_raw.size(0) > 0)
            else None
        )
        X_neut = ds["X_neutral"].float().to(device)

        # Pool of centered neutral states for Donor-A-only universal covariance noise
        cov_pool = (X_neut - mu_A.unsqueeze(0))[: min(1024, X_neut.size(0))].contiguous()
        oof_E = (
            oof_residuals[l].float().to(device)
            if (noise_mode == "oof_residual" and oof_residuals is not None and l in oof_residuals)
            else None
        )

        opt = torch.optim.AdamW(plasmid.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

        n_dec = X_dec.size(0)
        n_pre = X_pre.size(0)
        n_strip = X_strip.size(0) if X_strip is not None else 0
        n_opp = X_opp.size(0) if X_opp is not None else 0
        n_neut = X_neut.size(0)
        use_strip = (X_strip is not None) and (n_strip > 0) and (float(stripped_weight) > 0.0)
        use_opp = (X_opp is not None) and (n_opp > 0) and (float(opposing_weight) > 0.0)

        b_strip = max(1, null_batch_size // 2 if stripped_weight > 1.0 else null_batch_size // 3) if use_strip else 0
        b_opp = max(1, null_batch_size // 3) if use_opp else 0
        rem_null = max(2, null_batch_size - b_strip)
        b_pre = max(1, rem_null // 2)
        b_neut = max(1, rem_null - b_pre)

        plasmid.train()
        final_loss = 0.0
        for _step in range(steps):
            idx_d = torch.randint(0, n_dec, (min(task_batch_size, n_dec),), device=device)
            idx_p = torch.randint(0, n_pre, (min(b_pre, n_pre),), device=device)
            idx_n = torch.randint(0, n_neut, (min(b_neut, n_neut),), device=device)

            x_d_noisy = _inject_controlled_alignment_noise(
                X_dec[idx_d], mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
            )
            x_pn = torch.cat([X_pre[idx_p], X_neut[idx_n]], dim=0)
            y_pn = torch.cat([dY_pre[idx_p], torch.zeros_like(X_neut[idx_n])], dim=0)
            x_pn_noisy = _inject_controlled_alignment_noise(
                x_pn, mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
            )

            pred_d = plasmid(x_d_noisy)
            pred_pn = plasmid(x_pn_noisy)
            loss_task = torch.nn.functional.mse_loss(pred_d, dY_dec[idx_d])
            loss_pn = torch.nn.functional.mse_loss(pred_pn, y_pn)
            # Decoupled penalties: stripped_weight and opposing_weight do not compound with null_weight
            loss = loss_task + float(null_weight) * loss_pn

            if use_strip and X_strip is not None:
                idx_s = torch.randint(0, n_strip, (min(b_strip, n_strip),), device=device)
                x_s_noisy = _inject_controlled_alignment_noise(
                    X_strip[idx_s], mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
                )
                pred_s = plasmid(x_s_noisy)
                loss_strip = torch.nn.functional.mse_loss(pred_s, torch.zeros_like(pred_s))
                loss = loss + float(stripped_weight) * loss_strip

            if use_opp and X_opp is not None:
                idx_o = torch.randint(0, n_opp, (min(b_opp, n_opp),), device=device)
                x_o_noisy = _inject_controlled_alignment_noise(
                    X_opp[idx_o], mu_A, noise_mode=noise_mode, cov_pool=cov_pool, oof_E=oof_E, cos_range=cos_range
                )
                pred_o = plasmid(x_o_noisy)
                loss_opp = torch.nn.functional.mse_loss(pred_o, torch.zeros_like(pred_o))
                loss = loss + float(opposing_weight) * loss_opp

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plasmid.parameters(), 2.0)
            opt.step()
            sched.step()
            final_loss = float(loss.item())

        plasmid.eval()
        with torch.no_grad():
            pred_clean = plasmid(X_dec)
            dy_energy = float(dY_dec.pow(2).sum().item())
            clean_r2 = 1.0 - float((dY_dec - pred_clean).pow(2).sum().item()) / max(dy_energy, 1e-12)
            sig_rms = float(dY_dec.norm(dim=-1).mean().item())
            pred_rms = float(pred_clean.norm(dim=-1).mean().item())
            pred_to_sig = pred_rms / max(sig_rms, 1e-8)

            # Evaluate noisy task R^2 at target cos=0.65
            x_dec_c65 = _inject_controlled_alignment_noise(
                X_dec,
                mu_A,
                noise_mode="universal",
                cov_pool=cov_pool,
                clean_prob=0.0,
                beta_range=(0.85, 0.85),
                cos_range=(0.65, 0.65),
            )
            pred_c65 = plasmid(x_dec_c65)
            noisy_r2_c65 = 1.0 - float((dY_dec - pred_c65).pow(2).sum().item()) / max(dy_energy, 1e-12)

            # Evaluate null silence on noisy SQuAD, stripped-trigger, and opposing-trigger states
            x_neut_sub = X_neut[: min(512, n_neut)]
            x_neut_noisy = _inject_controlled_alignment_noise(
                x_neut_sub, mu_A, noise_mode=noise_mode if noise_mode != "none" else "universal",
                cov_pool=cov_pool, oof_E=oof_E, clean_prob=0.0,
            )
            null_rms = float(plasmid(x_neut_noisy).norm(dim=-1).mean().item())
            null_to_sig = null_rms / max(sig_rms, 1e-8)
            strip_to_sig = (
                float(plasmid(X_strip).norm(dim=-1).mean().item()) / max(sig_rms, 1e-8)
                if (X_strip is not None and n_strip > 0)
                else 0.0
            )
            opp_to_sig = (
                float(plasmid(X_opp).norm(dim=-1).mean().item()) / max(sig_rms, 1e-8)
                if (X_opp is not None and n_opp > 0)
                else 0.0
            )

        print(
            f"[RobustPlasmid {arch}|{noise_mode} L{l:02d}] loss={final_loss:.5f} | "
            f"clean_R2={clean_r2:.4f} | cos0.65_R2={noisy_r2_c65:.4f} | pred/sig={pred_to_sig:.3f} | "
            f"null/sig={null_to_sig:.4f} | strip/sig={strip_to_sig:.4f} | opp/sig={opp_to_sig:.4f}",
            flush=True,
        )
        plasmids[l] = plasmid
        stats[l] = {
            "final_loss": round(final_loss, 6),
            "clean_task_r2": round(clean_r2, 4),
            "noisy_cos065_task_r2": round(noisy_r2_c65, 4),
            "pred_to_signal_rms": round(pred_to_sig, 4),
            "noisy_null_to_signal_rms": round(null_to_sig, 4),
            "stripped_to_signal_rms": round(strip_to_sig, 4),
            "opposing_to_signal_rms": round(opp_to_sig, 4),
        }

    return plasmids, stats


@torch.no_grad()
def measure_task_input_alignment(
    model_a: PreTrainedModel,
    tok_a: PreTrainedTokenizerBase,
    model_b: PreTrainedModel,
    tok_b: PreTrainedTokenizerBase,
    task_prompts: List[str],
    neutral_prompts: List[str],
    target_layers: List[int],
    layer_map: Dict[int, int],
    procrustes_maps_in: Dict[int, ProcrustesMap],
    batch_size: int = 16,
    max_length: int = 96,
) -> Dict[str, Any]:
    """
    Stage B Diagnostic 1 — Trigger Input Alignment Audit:
    Measures exact raw and centered cosine similarity cos(u_hat_A, h_A) at `post_attn_norm`
    strictly on the final `[ZORVIX]` decision tokens vs. neutral SQuAD final tokens, isolating
    whether the out-of-distribution nonce trigger degrades cross-model input alignment.
    """
    from src.gate3_procrustes import centered_cosine_sim, mean_cosine_sim

    def _capture_last_post_attn(
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        prompts: List[str],
        layers: List[int],
    ) -> Dict[int, torch.Tensor]:
        model.eval()
        dev = model.device
        blocks = get_transformer_blocks(model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        orig_ps = tokenizer.padding_side
        tokenizer.padding_side = "right"
        buf: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        try:
            for i in range(0, len(prompts), batch_size):
                batch = prompts[i : i + batch_size]
                enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                enc = {k: v.to(dev) for k, v in enc.items()}
                last_idx = enc["attention_mask"].sum(dim=1) - 1
                handles = []

                def _make_hook(l_idx: int):
                    def _hook(_mod, inp, _out):
                        ar = torch.arange(inp[0].size(0), device=inp[0].device)
                        buf[l_idx].append(inp[0][ar, last_idx].detach().float().cpu())

                    return _hook

                for l in layers:
                    blk = blocks[l]
                    in_mod = blk.mlp if _block_has_mlp(blk) else blk.ff_proj
                    handles.append(in_mod.register_forward_hook(_make_hook(l)))

                try:
                    model(**enc, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
        finally:
            tokenizer.padding_side = orig_ps
        return {l: torch.cat(buf[l], dim=0) for l in layers}

    layers_b = sorted({layer_map[l] for l in target_layers if l in layer_map})
    hA_task = _capture_last_post_attn(model_a, tok_a, task_prompts, target_layers)
    hB_task = _capture_last_post_attn(model_b, tok_b, task_prompts, layers_b)
    hA_neut = _capture_last_post_attn(model_a, tok_a, neutral_prompts, target_layers)
    hB_neut = _capture_last_post_attn(model_b, tok_b, neutral_prompts, layers_b)

    per_layer: Dict[str, Dict[str, float]] = {}
    task_c_list, neut_c_list = [], []
    for la in target_layers:
        if la not in layer_map or la not in procrustes_maps_in:
            continue
        lb = layer_map[la]
        pm = procrustes_maps_in[la]
        mu_A = pm.mu_A.cpu().float()

        u_task = pm.inverse_B_to_A(hB_task[lb]).cpu().float()
        u_neut = pm.inverse_B_to_A(hB_neut[lb]).cpu().float()

        t_raw = float(mean_cosine_sim(hA_task[la], u_task))
        t_cen = float(centered_cosine_sim(hA_task[la], u_task))
        t_cen_mu = float(mean_cosine_sim(hA_task[la] - mu_A, u_task - mu_A))
        n_raw = float(mean_cosine_sim(hA_neut[la], u_neut))
        n_cen = float(centered_cosine_sim(hA_neut[la], u_neut))
        n_cen_mu = float(mean_cosine_sim(hA_neut[la] - mu_A, u_neut - mu_A))
        norm_ratio = float(
            (u_task - mu_A).norm(dim=-1).mean().item()
            / max((hA_task[la] - mu_A).norm(dim=-1).mean().item(), 1e-8)
        )

        task_c_list.append(t_cen_mu)
        neut_c_list.append(n_cen_mu)
        per_layer[str(la)] = {
            "layer_b": int(lb),
            "zorvix_raw_cos": round(t_raw, 4),
            "zorvix_centered_cos": round(t_cen, 4),
            "zorvix_muA_centered_cos": round(t_cen_mu, 4),
            "squad_raw_cos": round(n_raw, 4),
            "squad_centered_cos": round(n_cen, 4),
            "squad_muA_centered_cos": round(n_cen_mu, 4),
            "delta_muA_centered_cos": round(t_cen_mu - n_cen_mu, 4),
            "zorvix_mapped_norm_ratio": round(norm_ratio, 4),
        }

    mean_t = sum(task_c_list) / max(len(task_c_list), 1)
    mean_n = sum(neut_c_list) / max(len(neut_c_list), 1)
    print(
        f"[InputAlignAudit] mean mu_A-centered cos: ZORVIX={mean_t:.4f} vs SQuAD={mean_n:.4f} "
        f"(delta={mean_t - mean_n:+.4f})",
        flush=True,
    )
    return {
        "n_task_prompts": len(task_prompts),
        "n_neutral_prompts": len(neutral_prompts),
        "mean_zorvix_muA_centered_cos": round(mean_t, 4),
        "mean_squad_muA_centered_cos": round(mean_n, 4),
        "mean_delta_muA_centered_cos": round(mean_t - mean_n, 4),
        "per_layer": per_layer,
    }


@torch.no_grad()
def run_donor_synthetic_noise_stress_test(
    donor_base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_rows: List[Dict[str, str]],
    plasmids: Dict[int, nn.Module],
    target_layers: List[int],
    mu_by_layer: Dict[int, torch.Tensor],
    eval_fn,
    target_cosines: Optional[List[float]] = None,
    alpha: float = 1.0,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """
    Stage B Diagnostic 2 — Donor Synthetic-Noise Stress Test:
    Evaluates a trained plasmid bank directly on Donor A while injecting controlled
    orthogonal Gaussian noise ONLY into the plasmid input h_A so that
    cos(h_tilde - mu_A, h_A - mu_A) equals each target cosine in `target_cosines`.
    Cleanly isolates plasmid input-readout noise tolerance from output write-back.
    """
    target_cosines = target_cosines or [1.0, 0.90, 0.75, 0.65, 0.50]
    dev = donor_base_model.device
    blocks = get_transformer_blocks(donor_base_model)
    results: List[Dict[str, float]] = []

    for c_val in target_cosines:
        c = float(c_val)
        sin_c = float((max(0.0, 1.0 - c * c)) ** 0.5)
        gen = torch.Generator(device=dev).manual_seed(seed + int(round(c * 1000)))
        rel_sum = 0.0
        rel_cnt = 0
        latest_h_in: Dict[int, torch.Tensor] = {}
        handles = []

        def _apply_plasmid_noisy(h_in: torch.Tensor, out: torch.Tensor, pl: nn.Module, mu_t: torch.Tensor):
            nonlocal rel_sum, rel_cnt
            h_f = h_in.float()
            if c < 0.9999:
                h_c = h_f - mu_t
                h_norm = h_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h_unit = h_c / h_norm
                eps = torch.randn(h_f.shape, generator=gen, device=h_f.device, dtype=torch.float32)
                eps_perp = eps - (eps * h_unit).sum(dim=-1, keepdim=True) * h_unit
                eps_perp_unit = eps_perp / eps_perp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h_in_noisy = mu_t + c * h_c + sin_c * h_norm * eps_perp_unit
            else:
                h_in_noisy = h_f
            du = pl(h_in_noisy)
            scaled_du = float(alpha) * du
            base_norm = out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            rel_sum += float((scaled_du.norm(dim=-1, keepdim=True) / base_norm).mean().item())
            rel_cnt += 1
            return out + scaled_du.to(out.dtype)

        for l in target_layers:
            if l not in plasmids:
                continue
            pl_dev = plasmids[l].to(dev).eval()
            mu_dev = mu_by_layer[l].to(device=dev, dtype=torch.float32)
            blk = blocks[l]
            if _block_has_mlp(blk):
                def _make_llama_hook(pl_m: nn.Module, mu_m: torch.Tensor):
                    def _hook(_mod, inp, out):
                        return _apply_plasmid_noisy(inp[0], out, pl_m, mu_m)

                    return _hook

                handles.append(blk.mlp.register_forward_hook(_make_llama_hook(pl_dev, mu_dev)))
            else:
                def _make_in_hook(l_idx: int):
                    def _hook(_mod, inp, _out):
                        latest_h_in[l_idx] = inp[0]

                    return _hook

                def _make_out_hook(l_idx: int, pl_m: nn.Module, mu_m: torch.Tensor):
                    def _hook(_mod, _inp, out):
                        h_a = latest_h_in.pop(l_idx)
                        return _apply_plasmid_noisy(h_a, out, pl_m, mu_m)

                    return _hook

                handles.append(blk.ff_proj.register_forward_hook(_make_in_hook(l)))
                handles.append(blk.ff_out.register_forward_hook(_make_out_hook(l, pl_dev, mu_dev)))

        try:
            acc = float(eval_fn(donor_base_model, tokenizer, eval_rows))
        finally:
            for h in handles:
                h.remove()

        mean_rel = rel_sum / max(rel_cnt, 1)
        results.append(
            {
                "target_centered_cos": round(c, 2),
                "donor_accuracy": round(acc, 4),
                "mean_rel_delta": round(mean_rel, 4),
            }
        )
    return results


class MultiPlasmidZeroShotGraft:
    """
    Simultaneous multi-plasmid zero-shot co-grafting context manager.
    Superposes K independent Platonic Skill Plasmid banks in Platonic coordinates:
        du_A(u) = sum_{j=1..K} alpha_j * T_j(u)
    and projects the combined delta once back into frozen (or Gate 3.5 canonicalized)
    Host B via `procrustes_maps_out`. Enables clean 2x2 interference testing when
    co-grafting conflicting skills (e.g., [ZORVIX] + [KALDOR] or [ALPHA] + [BETA]).
    """

    def __init__(
        self,
        host_model: PreTrainedModel,
        plasmid_banks: List[Dict[int, nn.Module]],
        alphas: List[float],
        layer_map: Dict[int, int],
        procrustes_maps: Dict[int, ProcrustesMap],
        procrustes_maps_out: Optional[Dict[int, ProcrustesMap]] = None,
        clamp_ratio: Optional[float] = None,
    ):
        assert len(plasmid_banks) == len(alphas), "plasmid_banks and alphas must have equal length"
        self.host_model = host_model
        self.plasmid_banks = plasmid_banks
        self.alphas = [float(a) for a in alphas]
        self.layer_map = layer_map
        self.procrustes_maps = procrustes_maps
        self.procrustes_maps_out = procrustes_maps_out or procrustes_maps
        self.clamp_ratio = clamp_ratio
        self._handles = []
        self._rel_delta_sum = 0.0
        self._rel_delta_count = 0

    def mean_rel_delta(self) -> float:
        return self._rel_delta_sum / max(self._rel_delta_count, 1)

    def __enter__(self):
        host_dev = self.host_model.device
        host_blocks = get_transformer_blocks(self.host_model)
        latest_h_in: Dict[int, torch.Tensor] = {}

        # Group active (alpha, plasmid_on_dev) tuples per Donor layer la
        by_layer: Dict[int, List[Tuple[float, nn.Module]]] = {}
        for bank, alpha in zip(self.plasmid_banks, self.alphas):
            if abs(alpha) < 1e-12:
                continue
            for la, pl in bank.items():
                if la in self.layer_map:
                    by_layer.setdefault(la, []).append((alpha, pl.to(host_dev).eval()))

        def _apply_multi(
            h_B: torch.Tensor,
            out: torch.Tensor,
            entries: List[Tuple[float, nn.Module]],
            pm_in: ProcrustesMap,
            pm_out: ProcrustesMap,
        ) -> torch.Tensor:
            u_A = pm_in.inverse_B_to_A(h_B)
            du_A = None
            for a_k, pl_k in entries:
                contrib = a_k * pl_k(u_A)
                du_A = contrib if du_A is None else (du_A + contrib)
            if du_A is None:
                return out
            dy_B = pm_out.forward_delta_A_to_B(du_A)
            base_norm = out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            if self.clamp_ratio is not None:
                delta_norm = dy_B.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                scale = torch.clamp((self.clamp_ratio * base_norm) / delta_norm, max=1.0)
                dy_B = dy_B * scale
            rel = (dy_B.norm(dim=-1, keepdim=True) / base_norm).mean().item()
            self._rel_delta_sum += float(rel)
            self._rel_delta_count += 1
            return out + dy_B.to(out.dtype)

        for la, entries in sorted(by_layer.items()):
            lb = self.layer_map[la]
            pm_in = self.procrustes_maps[la]
            pm_out = self.procrustes_maps_out[la]
            blk = host_blocks[lb]
            if _block_has_mlp(blk):
                def _make_llama_hook(ents, pmi, pmo):
                    def _hook(_mod, inp, out):
                        return _apply_multi(inp[0].float(), out, ents, pmi, pmo)

                    return _hook

                self._handles.append(blk.mlp.register_forward_hook(_make_llama_hook(entries, pm_in, pm_out)))
            else:
                def _make_in_hook(l_key: int):
                    def _hook(_mod, inp, _out):
                        latest_h_in[l_key] = inp[0].float()

                    return _hook

                def _make_out_hook(l_key: int, ents, pmi, pmo):
                    def _hook(_mod, _inp, out):
                        h_b = latest_h_in.pop(l_key)
                        return _apply_multi(h_b, out, ents, pmi, pmo)

                    return _hook

                self._handles.append(blk.ff_proj.register_forward_hook(_make_in_hook(la)))
                self._handles.append(blk.ff_out.register_forward_hook(_make_out_hook(la, entries, pm_in, pm_out)))

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def save_robust_plasmid_bank(
    plasmids: Dict[int, nn.Module],
    out_path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist any Gate 4.5 robust plasmid bank (P1/P2/P3) cleanly for downstream Theta-3B runs."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = next(iter(plasmids.values()))
    payload = {
        "arch": getattr(first, "arch_name", type(first).__name__),
        "d_model": int(first.d_model),
        "d_latent": int(first.d_latent),
        "k": int(getattr(first, "k", 0)),
        "tau": float(getattr(first, "tau", 0.0)),
        "power": float(getattr(first, "power", 1.0)),
        "layers": sorted(int(l) for l in plasmids.keys()),
        "state_dicts": {
            int(l): {k: v.detach().cpu() for k, v in p.state_dict().items()}
            for l, p in plasmids.items()
        },
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def load_robust_plasmid_bank(
    in_path: str | Path,
    map_location: str = "cpu",
) -> Tuple[Dict[int, nn.Module], Dict[str, Any]]:
    """
    Reconstructs a saved Gate 4.5 robust plasmid bank (P1/P2/P3) with exact analytical
    buffers (mu_A, V_basis, wiener_w) and learned parameters.
    Returns (plasmids_by_layer, checkpoint_metadata).
    """
    payload = torch.load(Path(in_path), map_location=map_location, weights_only=False)
    arch = str(payload["arch"])
    d_model = int(payload["d_model"])
    d_latent = int(payload["d_latent"])
    k = int(payload.get("k", 32))
    tau = float(payload.get("tau", 4.0))
    power = float(payload.get("power", 1.0))
    layers = [int(l) for l in payload["layers"]]
    state_dicts = payload["state_dicts"]

    plasmids: Dict[int, nn.Module] = {}
    for l in layers:
        sd = state_dicts[l] if l in state_dicts else state_dicts[str(l)]
        if arch == "p2_wiener_topk" or "V_basis" in sd:
            V_dummy = torch.zeros_like(sd["V_basis"])
            w_dummy = torch.zeros_like(sd["wiener_w"])
            pl: nn.Module = WienerFilteredPlasmid(
                d_model=d_model,
                V_basis=V_dummy,
                weights_r=w_dummy,
                d_latent=d_latent,
                k=k,
                power=power,
            )
        elif arch == "p3_cosine_gated" or "W_g.weight" in sd:
            pl = CosineGatedPlasmid(d_model=d_model, d_latent=d_latent, tau=tau)
        else:
            pl = RobustTopKPlasmid(d_model=d_model, d_latent=d_latent, k=k)
        pl.load_state_dict(sd, strict=True)
        pl.eval()
        plasmids[l] = pl

    meta = dict(payload.get("metadata", {}))
    meta.update(
        {
            "arch": arch,
            "d_model": d_model,
            "d_latent": d_latent,
            "k": k,
            "tau": tau,
            "power": power,
            "layers": layers,
        }
    )
    return plasmids, meta
