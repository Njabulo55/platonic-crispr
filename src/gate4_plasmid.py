from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.gate3_procrustes import ProcrustesMap
from src.train_donor_lora import train_mlp_donor_lora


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
    base_layers = peft_model.base_model.model.model.layers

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

            def _make_hook(l_idx: int):
                def _hook(_mod, inp, out):
                    h_in = inp[0][mask].detach().float()
                    captured_in[l_idx] = h_in
                    if not zero_target:
                        captured_lora[l_idx] = out[mask].detach().float()

                return _hook

            for l in target_layers:
                handles.append(base_layers[l].mlp.register_forward_hook(_make_hook(l)))

            try:
                peft_model(**enc, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            # Compute exact base MLP output on the identical h_in tensors
            with peft_model.disable_adapter():
                for l in target_layers:
                    h_in = captured_in[l]
                    if zero_target:
                        dy = torch.zeros_like(h_in)
                    else:
                        h_cast = h_in.to(dtype=next(base_layers[l].mlp.parameters()).dtype)
                        y_base = base_layers[l].mlp(h_cast).float()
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

    def __enter__(self):
        host_dev = self.host_model.device
        for la, plasmid in self.plasmids.items():
            if la not in self.layer_map:
                continue
            lb = self.layer_map[la]
            pmap_in = self.procrustes_maps[la]
            pmap_out = self.procrustes_maps_out[la]
            plasmid_dev = plasmid.to(host_dev).eval()
            target_mlp = self.host_model.model.layers[lb].mlp

            def _make_graft_hook(
                pl: TopKResidualPlasmid,
                pm_in: ProcrustesMap,
                pm_out: ProcrustesMap,
            ):
                def _hook(_mod, inp, out):
                    h_B = inp[0].float()                              # [B, T, d_B]
                    u_A = pm_in.inverse_B_to_A(h_B)                   # Project B -> Platonic (A)
                    du_A = pl(u_A)                                    # Execute plasmid in Platonic frame
                    dy_B = pm_out.forward_delta_A_to_B(du_A)          # Project delta back -> Host B

                    # Safety norm clamp to guard against compounding write-back drift
                    if self.clamp_ratio is not None:
                        base_norm = out.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        delta_norm = dy_B.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        scale = torch.clamp((self.clamp_ratio * base_norm) / delta_norm, max=1.0)
                        dy_B = dy_B * scale

                    return out + (self.alpha * dy_B).to(out.dtype)

                return _hook

            self._handles.append(
                target_mlp.register_forward_hook(_make_graft_hook(plasmid_dev, pmap_in, pmap_out))
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()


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
) -> Dict[str, Any]:
    """
    Mandatory Fallback Test (Section 6 — Fast-Absorption Distillation Check):
      1) Freezes the plasmid hooks as a layer-wise teacher target producing dense targets
         dy_B^(l) = s_l R_l T_l(u_A) on unlabeled task inputs (zero ground-truth labels)
         and trains a native rank-16 MLP LoRA on Model B for `steps` gradient steps.
      2) Trains a fresh supervised cross-entropy rank-16 MLP LoRA on Model B for the same
         `steps` gradient steps as a control baseline.
      3) Compares test accuracy at step `steps` to test whether Platonic Plasmids act as a
         valid cross-model initialization prior even if zero-shot injection drifts.
    """
    target_layers_b = sorted(set(layer_map[la] for la in plasmids.keys() if la in layer_map))
    # Reverse lookup: host layer lb -> list of (la, plasmid, pmap)
    lb_to_teachers: Dict[int, List[Tuple[TopKResidualPlasmid, ProcrustesMap]]] = {}
    for la, pl in plasmids.items():
        if la not in layer_map:
            continue
        lb = layer_map[la]
        lb_to_teachers.setdefault(lb, []).append((pl.to(host_model.device).eval(), procrustes_maps[la]))

    # --- 1. Unlabeled Plasmid-Teacher Distillation ---
    distill_base = copy.deepcopy(host_model)
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj", "down_proj"],
        layers_to_transform=target_layers_b,
    )
    distill_model = get_peft_model(distill_base, lora_cfg)
    distill_model.train()
    opt = torch.optim.AdamW(
        [p for p in distill_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    base_layers = distill_model.base_model.model.model.layers

    distill_losses: List[float] = []
    n_prompts = len(unlabeled_prompts)
    try:
        for step in range(steps):
            start = (step * batch_size) % max(n_prompts, 1)
            batch = [unlabeled_prompts[(start + j) % n_prompts] for j in range(min(batch_size, n_prompts))]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=96)
            enc = {k: v.to(distill_model.device) for k, v in enc.items()}
            mask = enc["attention_mask"].bool()

            # Capture clean host h_in and base outputs (adapter disabled) -> compute teacher targets
            captured_in: Dict[int, torch.Tensor] = {}
            captured_base_out: Dict[int, torch.Tensor] = {}
            teacher_deltas: Dict[int, torch.Tensor] = {}

            handles = []

            def _make_base_hook(lb_idx: int):
                def _hook(_mod, inp, out):
                    h_b = inp[0][mask].detach().float()
                    captured_in[lb_idx] = h_b
                    captured_base_out[lb_idx] = out[mask].detach().float()

                return _hook

            for lb in target_layers_b:
                handles.append(base_layers[lb].mlp.register_forward_hook(_make_base_hook(lb)))

            with torch.no_grad(), distill_model.disable_adapter():
                try:
                    distill_model(**enc, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
                for lb, teachers in lb_to_teachers.items():
                    h_b = captured_in[lb]
                    dy_sum = torch.zeros_like(h_b)
                    for pl, pm in teachers:
                        u_a = pm.inverse_B_to_A(h_b)
                        dy_sum = dy_sum + pm.forward_delta_A_to_B(pl(u_a))
                    teacher_deltas[lb] = dy_sum / float(len(teachers))

            # Differentiable layer-wise MSE matching of LoRA MLP delta to plasmid teacher delta
            opt.zero_grad()
            total_mse = torch.tensor(0.0, device=distill_model.device)
            for lb in target_layers_b:
                mlp_mod = base_layers[lb].mlp
                h_in = captured_in[lb].to(dtype=next(mlp_mod.parameters()).dtype)
                y_lora = mlp_mod(h_in).float()
                pred_delta = y_lora - captured_base_out[lb]
                total_mse = total_mse + torch.nn.functional.mse_loss(pred_delta, teacher_deltas[lb])
            total_mse = total_mse / max(len(target_layers_b), 1)
            total_mse.backward()
            torch.nn.utils.clip_grad_norm_(distill_model.parameters(), 1.0)
            opt.step()
            distill_losses.append(float(total_mse.item()))
    finally:
        tokenizer.padding_side = orig_padding_side

    distill_model.eval()
    distill_acc = eval_fn(distill_model, tokenizer, eval_rows)
    del distill_model, distill_base

    # --- 2. Supervised LoRA Control Baseline (same step budget) ---
    sup_base = copy.deepcopy(host_model)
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
    )
    sup_acc = eval_fn(sup_model, tokenizer, eval_rows)
    del sup_model, sup_base

    return {
        "steps": steps,
        "unlabeled_prompt_count": n_prompts,
        "distilled_lora_accuracy": round(float(distill_acc), 4),
        "supervised_lora_accuracy": round(float(sup_acc), 4),
        "accuracy_advantage_pp": round(float((distill_acc - sup_acc) * 100.0), 2),
        "final_distill_mse": round(distill_losses[-1], 6) if distill_losses else None,
        "confirms_initialization_prior": bool(distill_acc > sup_acc),
    }
