from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PreTrainedModel


def is_hf_olmo(model: PreTrainedModel) -> bool:
    """Detect ai2-olmo `hf_olmo.OLMoForCausalLM` wrapper structure."""
    return (
        hasattr(model, "model")
        and hasattr(model.model, "transformer")
        and hasattr(model.model.transformer, "blocks")
    )


def is_falcon_mamba(model: PreTrainedModel) -> bool:
    """Detect HuggingFace `FalconMambaForCausalLM` (`backbone.layers[k].mixer`) structure."""
    return (
        hasattr(model, "backbone")
        and hasattr(model.backbone, "layers")
        and len(model.backbone.layers) > 0
        and hasattr(model.backbone.layers[0], "mixer")
    )


def get_hidden_size(model: PreTrainedModel) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size is not None:
        return int(cfg.hidden_size)
    if hasattr(cfg, "d_model") and cfg.d_model is not None:
        return int(cfg.d_model)
    raise AttributeError(f"Cannot resolve hidden size from config {type(cfg).__name__}")


def get_num_layers(model: PreTrainedModel) -> int:
    cfg = model.config
    if hasattr(cfg, "num_hidden_layers") and cfg.num_hidden_layers is not None:
        return int(cfg.num_hidden_layers)
    if hasattr(cfg, "n_layers") and cfg.n_layers is not None:
        return int(cfg.n_layers)
    return len(get_transformer_blocks(model))


def get_transformer_blocks(model: PreTrainedModel) -> nn.ModuleList:
    if is_falcon_mamba(model):
        return model.backbone.layers
    if is_hf_olmo(model):
        return model.model.transformer.blocks
    return model.model.layers


def detect_norm_type(model: PreTrainedModel) -> str:
    """
    Auto-detect whether the checkpoint uses affine RMSNorm ('rmsnorm') or
    non-parametric LayerNorm ('layernorm').
    """
    cfg = model.config
    ln_type = getattr(cfg, "layer_norm_type", None)
    if ln_type is not None:
        ln_str = str(ln_type).lower()
        if "rms" in ln_str:
            return "rmsnorm"
        return "layernorm"
    return "rmsnorm"


def load_causal_lm(
    model_name_or_path: str,
    dtype: torch.dtype,
    revision: Optional[str] = None,
    local_files_only: bool = False,
) -> PreTrainedModel:
    """
    Unified HuggingFace causal LM loader supporting both standard Transformers models
    (Llama/Qwen/SmolLM2/TinyLlama) and ai2-olmo (`hf_olmo` / DataDecide-1B) checkpoints.
    """
    try:
        import hf_olmo  # noqa: F401  # Registers `hf_olmo` in AutoModelForCausalLM
        from hf_olmo import OLMoForCausalLM

        # Transformers v5 compatibility: OLMoForCausalLM does not call post_init()
        # and defines a 0-arg no-op tie_weights(self), whereas v5 expects
        # all_tied_weights_keys (dict) and tie_weights(self, *args, **kwargs).
        if not hasattr(OLMoForCausalLM, "all_tied_weights_keys"):
            OLMoForCausalLM.all_tied_weights_keys = {}
        OLMoForCausalLM.tie_weights = lambda self, *args, **kwargs: None
    except ImportError:
        pass

    kwargs: Dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if local_files_only:
        kwargs["local_files_only"] = True

    # Check if this is an hf_olmo model so we avoid flash_attention_2 on Turing T4 GPUs
    is_olmo_hint = "datadecide" in model_name_or_path.lower() or "olmo" in model_name_or_path.lower()
    if is_olmo_hint:
        kwargs["attn_implementation"] = "sdpa"

    try:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype, **kwargs)


def untie_lm_head(model: PreTrainedModel) -> None:
    """Break weight tying between embed_tokens/embeddings and lm_head before folding final RMSNorm."""
    if is_falcon_mamba(model):
        in_emb = model.backbone.embeddings
        out_emb = model.lm_head
        tied_ptr = out_emb.weight.data_ptr() == in_emb.weight.data_ptr()
        tied_cfg = bool(getattr(model.config, "tie_word_embeddings", False))
        if tied_ptr or tied_cfg:
            out_emb.weight = nn.Parameter(out_emb.weight.detach().clone())
            if hasattr(model.config, "tie_word_embeddings"):
                model.config.tie_word_embeddings = False
        assert out_emb.weight.data_ptr() != in_emb.weight.data_ptr(), "Failed to untie FalconMamba lm_head!"
        return

    if is_hf_olmo(model):
        tr = model.model.transformer
        wte = tr.wte
        ff_out = getattr(tr, "ff_out", None)
        if ff_out is not None and ff_out.weight.data_ptr() == wte.weight.data_ptr():
            ff_out.weight = nn.Parameter(ff_out.weight.detach().clone())
            if hasattr(model.config, "weight_tying"):
                model.config.weight_tying = False
        return

    out_emb = model.get_output_embeddings()
    in_emb = model.get_input_embeddings()
    if out_emb is None or in_emb is None:
        return
    if out_emb.weight.data_ptr() == in_emb.weight.data_ptr():
        new_weight = nn.Parameter(out_emb.weight.detach().clone())
        out_emb.weight = new_weight
        if hasattr(model, "lm_head") and model.lm_head is not out_emb:
            model.lm_head.weight = new_weight
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False


@torch.no_grad()
def fold_rmsnorm_gains(model: PreTrainedModel) -> None:
    """
    In-place exact absorption of RMSNorm gamma weights into subsequent linear layers.
    Supports both standard pre-RMSNorm Llama/Qwen architectures and ai2-olmo (`hf_olmo`)
    checkpoints with `layer_norm_type="rms", layer_norm_with_affine=True`.
    Performs all scaling in float64 before casting back to original weight dtype.
    """
    untie_lm_head(model)

    def _absorb_columns(linear: nn.Linear, gamma: torch.Tensor) -> None:
        orig_dtype = linear.weight.dtype
        w = linear.weight.data.to(torch.float64)
        g = gamma.detach().to(device=w.device, dtype=torch.float64)
        linear.weight.data.copy_((w * g.unsqueeze(0)).to(orig_dtype))

    if is_falcon_mamba(model):
        for layer in model.backbone.layers:
            blk = layer.block if isinstance(layer, OrthogonalBoundaryBlock) else layer
            if getattr(blk.norm, "weight", None) is not None:
                gamma_in = blk.norm.weight.detach().clone()
                _absorb_columns(blk.mixer.in_proj, gamma_in)
                blk.norm.weight.data.fill_(1.0)
        if getattr(model.backbone.norm_f, "weight", None) is not None:
            gamma_f = model.backbone.norm_f.weight.detach().clone()
            _absorb_columns(model.lm_head, gamma_f)
            model.backbone.norm_f.weight.data.fill_(1.0)
        return

    if is_hf_olmo(model):
        tr = model.model.transformer
        for block in tr.blocks:
            if getattr(block.attn_norm, "weight", None) is not None:
                gamma_in = block.attn_norm.weight.detach().clone()
                _absorb_columns(block.att_proj, gamma_in)
                block.attn_norm.weight.data.fill_(1.0)

            if getattr(block.ff_norm, "weight", None) is not None:
                gamma_ff = block.ff_norm.weight.detach().clone()
                _absorb_columns(block.ff_proj, gamma_ff)
                block.ff_norm.weight.data.fill_(1.0)

        if getattr(tr.ln_f, "weight", None) is not None and getattr(tr, "ff_out", None) is not None:
            gamma_f = tr.ln_f.weight.detach().clone()
            _absorb_columns(tr.ff_out, gamma_f)
            tr.ln_f.weight.data.fill_(1.0)
        return

    for layer in model.model.layers:
        # 1. input_layernorm -> q_proj, k_proj, v_proj
        gamma_in = layer.input_layernorm.weight.detach().clone()
        for proj_name in ("q_proj", "k_proj", "v_proj"):
            _absorb_columns(getattr(layer.self_attn, proj_name), gamma_in)
        layer.input_layernorm.weight.data.fill_(1.0)

        # 2. post_attention_layernorm -> gate_proj, up_proj
        gamma_post = layer.post_attention_layernorm.weight.detach().clone()
        for proj_name in ("gate_proj", "up_proj"):
            _absorb_columns(getattr(layer.mlp, proj_name), gamma_post)
        layer.post_attention_layernorm.weight.data.fill_(1.0)

    # 3. final norm -> lm_head
    gamma_final = model.model.norm.weight.detach().clone()
    _absorb_columns(model.lm_head, gamma_final)
    model.model.norm.weight.data.fill_(1.0)


@torch.no_grad()
def apply_global_rotation(model: PreTrainedModel, R: torch.Tensor) -> None:
    """
    Applies global orthogonal gauge transformation x_tilde = R @ x (row: X_tilde = X @ R.T).
    Requires fold_rmsnorm_gains(model) to have been run first for affine RMSNorm models.
    For non-parametric LayerNorm models, R must additionally satisfy R @ 1 = 1
    (mean-preserving orthogonal matrix).
    Supports both standard HF Llama/Qwen models and ai2-olmo (`hf_olmo`) models.
    R: [d_model, d_model] orthogonal matrix.
    """
    d = get_hidden_size(model)
    assert R.shape == (d, d), f"Expected {(d, d)}, got {R.shape}"
    R64 = R.detach().to(dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64, device=R64.device)
    ortho_err = torch.max(torch.abs(R64.T @ R64 - eye)).item()
    assert ortho_err < 1e-4, f"Matrix R is not orthogonal! max_err={ortho_err:.2e}"

    def _rot_in(weight: torch.Tensor) -> None:
        orig_dtype = weight.dtype
        R_dev = R64.to(weight.device)
        weight.data.copy_((weight.data.to(torch.float64) @ R_dev.T).to(orig_dtype))

    def _rot_out(linear: nn.Linear) -> None:
        orig_dtype = linear.weight.dtype
        R_dev = R64.to(linear.weight.device)
        linear.weight.data.copy_((R_dev @ linear.weight.data.to(torch.float64)).to(orig_dtype))
        if linear.bias is not None:
            linear.bias.data.copy_((R_dev @ linear.bias.data.to(torch.float64)).to(orig_dtype))

    if is_falcon_mamba(model):
        is_tied = model.lm_head.weight.data_ptr() == model.backbone.embeddings.weight.data_ptr()
        _rot_in(model.backbone.embeddings.weight)
        for layer in model.backbone.layers:
            blk = layer.block if isinstance(layer, OrthogonalBoundaryBlock) else layer
            _rot_in(blk.mixer.in_proj.weight)
            _rot_out(blk.mixer.out_proj)
        if not is_tied:
            _rot_in(model.lm_head.weight)
        return

    if is_hf_olmo(model):
        tr = model.model.transformer
        ff_out = getattr(tr, "ff_out", None)
        is_tied = ff_out is not None and ff_out.weight.data_ptr() == tr.wte.weight.data_ptr()

        _rot_in(tr.wte.weight)
        for block in tr.blocks:
            _rot_in(block.att_proj.weight)
            _rot_out(block.attn_out)
            _rot_in(block.ff_proj.weight)
            _rot_out(block.ff_out)
        if ff_out is not None and not is_tied:
            _rot_in(ff_out.weight)
        return

    # Standard Llama / Qwen architecture
    is_tied = (
        model.get_output_embeddings() is not None
        and model.get_input_embeddings() is not None
        and model.get_output_embeddings().weight.data_ptr()
        == model.get_input_embeddings().weight.data_ptr()
    )

    _rot_in(model.model.embed_tokens.weight)

    for layer in model.model.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj"):
            _rot_in(getattr(layer.self_attn, proj_name).weight)
        _rot_out(layer.self_attn.o_proj)

        for proj_name in ("gate_proj", "up_proj"):
            _rot_in(getattr(layer.mlp, proj_name).weight)
        _rot_out(layer.mlp.down_proj)

    if not is_tied:
        _rot_in(model.lm_head.weight)


class OrthogonalBoundaryBlock(nn.Module):
    """
    Lightweight boundary wrapper inserted at `blocks[split_layer]` for Gate 3.5
    Late-Zone Weight Canonicalization. Maps incoming native residual activations
    `x -> x @ R_late.T` (column vector `R_late @ x`) once upon entering the
    canonicalized late zone, while transparently forwarding attribute access
    (`mlp`, `ff_proj`, `ff_out`, `self_attn`, etc.) to the inner block.
    """

    def __init__(self, block: nn.Module, R_late: torch.Tensor):
        super().__init__()
        self.block = block
        self.register_buffer("R_late", R_late.detach().to(dtype=torch.float32).clone())

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["block"], name)

    def _apply(self, fn, recurse=True):
        """
        Keep the orthogonal boundary matrix `R_late` in at least float32 precision even
        when the host model is cast to bfloat16/float16 after FP32 canonicalization,
        preventing 7-bit mantissa truncation from breaking boundary orthogonality.
        """
        r_prev = self.R_late.detach().clone()
        super()._apply(fn, recurse=recurse)
        if self.R_late.dtype in (torch.float16, torch.bfloat16) and r_prev.dtype in (
            torch.float32,
            torch.float64,
        ):
            self.R_late.data = r_prev.to(device=self.R_late.device, dtype=torch.float32)
        return self

    def _rotate_tensor(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype in (torch.float32, torch.float64):
            R_mat = self.R_late.to(device=x.device, dtype=torch.float64)
            return (x.to(torch.float64) @ R_mat.T).to(x.dtype)
        R_mat = self.R_late.to(device=x.device, dtype=torch.float32)
        return (x.to(torch.float32) @ R_mat.T).to(x.dtype)

    def forward(self, *args, **kwargs):
        if len(args) > 0 and isinstance(args[0], torch.Tensor):
            new_args = (self._rotate_tensor(args[0]),) + args[1:]
            return self.block(*new_args, **kwargs)
        if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            new_kwargs = dict(kwargs)
            new_kwargs["hidden_states"] = self._rotate_tensor(kwargs["hidden_states"])
            return self.block(*args, **new_kwargs)
        if "x" in kwargs and isinstance(kwargs["x"], torch.Tensor):
            new_kwargs = dict(kwargs)
            new_kwargs["x"] = self._rotate_tensor(kwargs["x"])
            return self.block(*args, **new_kwargs)
        return self.block(*args, **kwargs)


@torch.no_grad()
def fold_late_zone_canonicalization(
    model: PreTrainedModel,
    R_late: torch.Tensor,
    split_layer: int,
    apply_rmsnorm_fold: bool = True,
) -> Dict[str, Any]:
    """
    Gate 3.5 — Late-Zone Weight Canonicalization:
      1. Folds RMSNorm gains into subsequent linear layers (and unties lm_head).
      2. Leaves `embed_tokens` and early blocks `0 .. split_layer - 1` untouched in native basis.
      3. Inserts a single fixed orthogonal boundary map `x -> x @ R_late.T` entering
         `blocks[split_layer]` via `OrthogonalBoundaryBlock`.
      4. Permanently folds `R_late` into all input/output linear projections of
         `blocks[split_layer .. L-1]` and `lm_head` (`transformer.ff_out` for `hf_olmo`)
         in float64 precision (`W_in @ R_late.T`, `R_late @ W_out`).
         For architectures with additive attention input biases (e.g., Qwen2.5 `q_proj`,
         `k_proj`, `v_proj` biases), input biases are intentionally left untouched since
         `(W_in @ R_late.T) @ (R_late @ h) + b_in = W_in @ h + b_in`, while any residual-
         writing output biases (`o_proj.bias`, `down_proj.bias`) are rotated by `R_late`.

    Because late blocks and `lm_head` operate in the rotated coordinate system while
    RMSNorm commutes with orthogonal maps after gain folding, end-to-end model logits
    remain mathematically invariant (`< 1e-4` in FP32).
    """
    d = get_hidden_size(model)
    n_layers = get_num_layers(model)
    assert 0 <= split_layer < n_layers, f"split_layer={split_layer} out of range [0, {n_layers - 1}]"
    assert R_late.shape == (d, d), f"Expected {(d, d)}, got {R_late.shape}"

    R64 = R_late.detach().to(dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64, device=R64.device)
    ortho_err = float(torch.max(torch.abs(R64.T @ R64 - eye)).item())
    assert ortho_err < 1e-4, f"Matrix R_late is not orthogonal! max_err={ortho_err:.2e}"

    if apply_rmsnorm_fold:
        fold_rmsnorm_gains(model)
    else:
        untie_lm_head(model)

    def _rot_in(weight: torch.Tensor) -> None:
        orig_dtype = weight.dtype
        R_dev = R64.to(weight.device)
        weight.data.copy_((weight.data.to(torch.float64) @ R_dev.T).to(orig_dtype))

    def _rot_out(linear: nn.Linear) -> None:
        orig_dtype = linear.weight.dtype
        R_dev = R64.to(linear.weight.device)
        linear.weight.data.copy_((R_dev @ linear.weight.data.to(torch.float64)).to(orig_dtype))
        if linear.bias is not None:
            linear.bias.data.copy_((R_dev @ linear.bias.data.to(torch.float64)).to(orig_dtype))

    blocks = get_transformer_blocks(model)
    param_dev = next(blocks[split_layer].parameters()).device
    if isinstance(blocks[split_layer], OrthogonalBoundaryBlock):
        prev_R64 = blocks[split_layer].R_late.detach().to(device=R64.device, dtype=torch.float64)
        composed = (R64 @ prev_R64).to(device=param_dev, dtype=torch.float32)
        blocks[split_layer].R_late.data.copy_(composed)
    else:
        blocks[split_layer] = OrthogonalBoundaryBlock(
            blocks[split_layer],
            R_late.detach().to(device=param_dev, dtype=torch.float32),
        )

    rotated_layers: list[int] = []
    if is_falcon_mamba(model):
        for l_idx in range(split_layer, n_layers):
            blk = blocks[l_idx].block if isinstance(blocks[l_idx], OrthogonalBoundaryBlock) else blocks[l_idx]
            _rot_in(blk.mixer.in_proj.weight)
            _rot_out(blk.mixer.out_proj)
            rotated_layers.append(l_idx)
        _rot_in(model.lm_head.weight)
    elif is_hf_olmo(model):
        tr = model.model.transformer
        for l_idx in range(split_layer, n_layers):
            blk = blocks[l_idx].block if isinstance(blocks[l_idx], OrthogonalBoundaryBlock) else blocks[l_idx]
            _rot_in(blk.att_proj.weight)
            _rot_out(blk.attn_out)
            _rot_in(blk.ff_proj.weight)
            _rot_out(blk.ff_out)
            rotated_layers.append(l_idx)
        ff_out = getattr(tr, "ff_out", None)
        if ff_out is not None:
            _rot_in(ff_out.weight)
    else:
        for l_idx in range(split_layer, n_layers):
            blk = blocks[l_idx].block if isinstance(blocks[l_idx], OrthogonalBoundaryBlock) else blocks[l_idx]
            for proj_name in ("q_proj", "k_proj", "v_proj"):
                _rot_in(getattr(blk.self_attn, proj_name).weight)
            _rot_out(blk.self_attn.o_proj)
            for proj_name in ("gate_proj", "up_proj"):
                _rot_in(getattr(blk.mlp, proj_name).weight)
            _rot_out(blk.mlp.down_proj)
            rotated_layers.append(l_idx)
        _rot_in(model.lm_head.weight)

    return {
        "split_layer": int(split_layer),
        "rotated_layers": rotated_layers,
        "ortho_err": round(ortho_err, 8),
        "rmsnorm_folded": bool(apply_rmsnorm_fold),
    }


@torch.no_grad()
def fold_multi_zone_canonicalization(
    model: PreTrainedModel,
    zone_rotations: list[tuple[int, torch.Tensor]],
    apply_rmsnorm_fold: bool = True,
) -> Dict[str, Any]:
    """
    Piecewise Multi-Zone Weight Canonicalization (e.g., R_mid on L16-23, R_late on L24-31):
      - `zone_rotations`: strictly ascending list of `(start_layer, Q_zone)` where
        `Q_zone` in O(d) maps native residual vectors `x -> x @ Q_zone.T` (col: `Q_zone @ x`).
      - Layers `< zone_rotations[0][0]` remain untouched in native basis (`Q_0 = I`).
      - At each zone boundary `start_k`, inserts one `OrthogonalBoundaryBlock` with exact
        basis-transition matrix `T_k = Q_k @ Q_{k-1}^T` (mapping `x @ Q_{k-1}.T -> x @ Q_k.T`).
      - Permanently folds `Q_k` in float64 directly into all blocks in zone `k`, and folds
        the final zone's `Q_last` into `lm_head` (`transformer.ff_out` for `hf_olmo`).
      - Exact FP32 functional invariance (`|ΔPPL| ≈ 0`, `top1_agree = 1.0`).
    """
    d = get_hidden_size(model)
    n_layers = get_num_layers(model)
    assert len(zone_rotations) >= 1, "zone_rotations must be non-empty"
    zones = sorted([(int(s), Q) for s, Q in zone_rotations], key=lambda x: x[0])
    for idx, (s, Q) in enumerate(zones):
        assert 0 <= s < n_layers, f"zone start {s} out of range [0, {n_layers - 1}]"
        if idx > 0:
            assert s > zones[idx - 1][0], "zone start layers must be strictly ascending"
        assert Q.shape == (d, d), f"Expected {(d, d)}, got {Q.shape}"

    eye64 = torch.eye(d, dtype=torch.float64)
    q64_list: list[torch.Tensor] = []
    max_ortho_err = 0.0
    for _s, Q in zones:
        Q64 = Q.detach().to(device="cpu", dtype=torch.float64)
        err = float(torch.max(torch.abs(Q64.T @ Q64 - eye64)).item())
        assert err < 1e-4, f"Zone rotation matrix is not orthogonal! max_err={err:.2e}"
        max_ortho_err = max(max_ortho_err, err)
        q64_list.append(Q64)

    if apply_rmsnorm_fold:
        fold_rmsnorm_gains(model)
    else:
        untie_lm_head(model)

    def _rot_in(weight: torch.Tensor, Q64: torch.Tensor) -> None:
        orig_dtype = weight.dtype
        Q_dev = Q64.to(weight.device)
        weight.data.copy_((weight.data.to(torch.float64) @ Q_dev.T).to(orig_dtype))

    def _rot_out(linear: nn.Linear, Q64: torch.Tensor) -> None:
        orig_dtype = linear.weight.dtype
        Q_dev = Q64.to(linear.weight.device)
        linear.weight.data.copy_((Q_dev @ linear.weight.data.to(torch.float64)).to(orig_dtype))
        if linear.bias is not None:
            linear.bias.data.copy_((Q_dev @ linear.bias.data.to(torch.float64)).to(orig_dtype))

    blocks = get_transformer_blocks(model)
    zone_summaries: list[Dict[str, Any]] = []
    prev_Q64 = eye64

    for z_idx, ((start_l, _), Q64) in enumerate(zip(zones, q64_list)):
        end_l = zones[z_idx + 1][0] if (z_idx + 1 < len(zones)) else n_layers
        T64 = Q64 @ prev_Q64.T  # Transition from prev zone basis to current zone basis
        param_dev = next(blocks[start_l].parameters()).device
        if isinstance(blocks[start_l], OrthogonalBoundaryBlock):
            old_R64 = blocks[start_l].R_late.detach().to(device="cpu", dtype=torch.float64)
            blocks[start_l].R_late.data.copy_((T64 @ old_R64).to(device=param_dev, dtype=torch.float32))
        else:
            blocks[start_l] = OrthogonalBoundaryBlock(
                blocks[start_l],
                T64.to(device=param_dev, dtype=torch.float32),
            )

        z_layers = list(range(start_l, end_l))
        if is_falcon_mamba(model):
            for l_idx in z_layers:
                blk = blocks[l_idx].block if isinstance(blocks[l_idx], OrthogonalBoundaryBlock) else blocks[l_idx]
                _rot_in(blk.mixer.in_proj.weight, Q64)
                _rot_out(blk.mixer.out_proj, Q64)
        elif is_hf_olmo(model):
            for l_idx in z_layers:
                blk = blocks[l_idx].block if isinstance(blocks[l_idx], OrthogonalBoundaryBlock) else blocks[l_idx]
                _rot_in(blk.att_proj.weight, Q64)
                _rot_out(blk.attn_out, Q64)
                _rot_in(blk.ff_proj.weight, Q64)
                _rot_out(blk.ff_out, Q64)
        else:
            for l_idx in z_layers:
                blk = blocks[l_idx].block if isinstance(blocks[l_idx], OrthogonalBoundaryBlock) else blocks[l_idx]
                for proj_name in ("q_proj", "k_proj", "v_proj"):
                    _rot_in(getattr(blk.self_attn, proj_name).weight, Q64)
                _rot_out(blk.self_attn.o_proj, Q64)
                for proj_name in ("gate_proj", "up_proj"):
                    _rot_in(getattr(blk.mlp, proj_name).weight, Q64)
                _rot_out(blk.mlp.down_proj, Q64)

        zone_summaries.append({"zone_idx": z_idx, "start_layer": start_l, "end_layer_excl": end_l, "n_layers": len(z_layers)})
        prev_Q64 = Q64

    # Final zone basis applies to lm_head / ff_out
    final_Q64 = q64_list[-1]
    if is_hf_olmo(model):
        ff_out = getattr(model.model.transformer, "ff_out", None)
        if ff_out is not None:
            _rot_in(ff_out.weight, final_Q64)
    else:
        _rot_in(model.lm_head.weight, final_Q64)

    return {
        "zones": zone_summaries,
        "max_ortho_err": round(max_ortho_err, 8),
        "rmsnorm_folded": bool(apply_rmsnorm_fold),
    }


def random_orthogonal_matrix(
    d: int,
    seed: int = 0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Haar-distributed random orthogonal matrix in O(d) via QR decomposition."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((d, d), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    return Q.to(device=device, dtype=dtype)


def center_projection_matrix(d: int, device: str = "cpu", dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """
    Mean-centering projector H = I - (1/d) 1 1^T used for non-parametric LayerNorm models
    (such as OLMo-1).
    """
    eye = torch.eye(d, device=device, dtype=dtype)
    ones = torch.ones((d, d), device=device, dtype=dtype) / float(d)
    return eye - ones


def helmert_orthonormal_basis(d: int, device: str = "cpu") -> torch.Tensor:
    """
    Returns [d, d-1] float64 matrix B whose columns form an orthonormal basis for the
    mean-zero subspace {v in R^d : 1^T v = 0}. Used to construct LayerNorm-commuting
    orthogonal matrices R = (1/d) 1 1^T + B Q B^T with Q in O(d-1).
    """
    e1 = torch.ones((d, 1), dtype=torch.float64, device=device) / (d**0.5)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    M = torch.cat([e1, eye[:, 1:]], dim=1)
    Q, _ = torch.linalg.qr(M)
    return Q[:, 1:]


def random_mean_preserving_orthogonal_matrix(
    d: int,
    seed: int = 0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Random orthogonal matrix R in O(d) satisfying R @ 1 = 1 (hence commuting with LayerNorm).
    """
    B = helmert_orthonormal_basis(d, device="cpu")  # [d, d-1]
    Q_sub = random_orthogonal_matrix(d - 1, seed=seed, device="cpu", dtype=torch.float64)
    ones = torch.ones((d, d), dtype=torch.float64) / float(d)
    R = ones + B @ Q_sub @ B.T
    return R.to(device=device, dtype=dtype)


@torch.no_grad()
def verify_functional_invariance(
    model_before: PreTrainedModel,
    model_after: PreTrainedModel,
    input_ids: torch.Tensor,
    max_tol: float = 1e-3,
    attention_mask: Optional[torch.Tensor] = None,
) -> float:
    """Assert logits remain invariant after folding/rotation. Run in FP32 for strict check."""
    model_before.eval()
    model_after.eval()
    ids_before = input_ids.to(model_before.device)
    ids_after = input_ids.to(model_after.device)
    kw_b = {"attention_mask": attention_mask.to(model_before.device)} if attention_mask is not None else {}
    kw_a = {"attention_mask": attention_mask.to(model_after.device)} if attention_mask is not None else {}
    logits_before = model_before(input_ids=ids_before, use_cache=False, **kw_b).logits.float().cpu()
    logits_after = model_after(input_ids=ids_after, use_cache=False, **kw_a).logits.float().cpu()
    if attention_mask is not None:
        mask = attention_mask.bool().cpu()
        max_diff = (logits_before[mask] - logits_after[mask]).abs().max().item()
    else:
        max_diff = (logits_before - logits_after).abs().max().item()
    assert max_diff < max_tol, f"Invariance FAILED: max logit diff = {max_diff:.4e} (tol={max_tol})"
    return max_diff


@torch.no_grad()
def verify_detailed_functional_invariance(
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    max_mean_tol: float = 5e-3,
    min_top1_agree: float = 0.999,
    max_abs_tol: Optional[float] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Computes detailed FP32 gauge-invariance metrics (`max_logit_diff`, `mean_logit_diff`,
    `top1_agree`) comparing pre- and post-canonicalization logits (e.g. `CanonHostB(alpha=0.0)`).
    Asserts `mean_logit_diff < max_mean_tol` and `top1_agree >= min_top1_agree` when `strict=True`.
    """
    lb = logits_before.detach().float().cpu()
    la = logits_after.detach().float().cpu()
    if attention_mask is not None:
        mask = attention_mask.bool().cpu()
        lb = lb[mask]
        la = la[mask]
    else:
        lb = lb.reshape(-1, lb.size(-1))
        la = la.reshape(-1, la.size(-1))

    diff = (lb - la).abs()
    max_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0
    mean_diff = float(diff.mean().item()) if diff.numel() > 0 else 0.0
    top1_agree = (
        float((lb.argmax(dim=-1) == la.argmax(dim=-1)).float().mean().item())
        if lb.size(0) > 0
        else 1.0
    )
    passed = (mean_diff < float(max_mean_tol)) and (top1_agree >= float(min_top1_agree))
    if max_abs_tol is not None:
        passed = passed and (max_diff < float(max_abs_tol))

    metrics = {
        "max_logit_diff": round(max_diff, 8),
        "mean_logit_diff": round(mean_diff, 8),
        "top1_agree": round(top1_agree, 6),
        "passed": bool(passed),
    }
    if strict and not passed:
        raise AssertionError(
            f"Detailed functional invariance FAILED: mean_diff={mean_diff:.4e} (tol={max_mean_tol}), "
            f"max_diff={max_diff:.4e} (tol={max_abs_tol}), top1_agree={top1_agree:.6f} (min={min_top1_agree})"
        )
    return metrics

