from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedModel


def untie_lm_head(model: PreTrainedModel) -> None:
    """Break weight tying between embed_tokens and lm_head before folding final RMSNorm."""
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
    In-place exact absorption of LlamaRMSNorm gamma weights into subsequent linear layers.
    Assumes standard pre-RMSNorm LlamaForCausalLM / Qwen2ForCausalLM architecture.
    Performs all scaling in float64 before casting back to original weight dtype.
    """
    untie_lm_head(model)

    def _absorb_columns(linear: nn.Linear, gamma: torch.Tensor) -> None:
        orig_dtype = linear.weight.dtype
        w = linear.weight.data.to(torch.float64)
        g = gamma.detach().to(device=w.device, dtype=torch.float64)
        linear.weight.data.copy_((w * g.unsqueeze(0)).to(orig_dtype))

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
    Requires fold_rmsnorm_gains(model) to have been run first for pre-RMSNorm models.
    For non-parametric LayerNorm models (e.g., OLMo-1 / DataDecide), R must additionally
    satisfy R @ 1 = 1 (mean-preserving orthogonal matrix).
    R: [d_model, d_model] orthogonal matrix.
    """
    d = model.config.hidden_size
    assert R.shape == (d, d), f"Expected {(d, d)}, got {R.shape}"
    R64 = R.detach().to(dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64, device=R64.device)
    ortho_err = torch.max(torch.abs(R64.T @ R64 - eye)).item()
    assert ortho_err < 1e-4, f"Matrix R is not orthogonal! max_err={ortho_err:.2e}"

    # Ensure lm_head and embed_tokens are untied if needed (both transform by right-multiplying R.T,
    # so technically tied weights transform identically—avoid double-rotating if still tied!)
    is_tied = (
        model.get_output_embeddings() is not None
        and model.get_input_embeddings() is not None
        and model.get_output_embeddings().weight.data_ptr()
        == model.get_input_embeddings().weight.data_ptr()
    )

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

    # Embeddings: E_tilde = E @ R.T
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
    (such as DataDecide / OLMo-1).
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
    # Complete e1 to an orthonormal basis via QR
    M = torch.cat([e1, eye[:, 1:]], dim=1)
    Q, _ = torch.linalg.qr(M)
    # Ensure column 0 aligns with e1 (up to sign) and columns 1..d-1 span 1^perp
    return Q[:, 1:]


def random_mean_preserving_orthogonal_matrix(d: int, seed: int = 0, device: str = "cpu") -> torch.Tensor:
    """
    Random orthogonal matrix R in O(d) satisfying R @ 1 = 1 (hence commuting with LayerNorm).
    """
    B = helmert_orthonormal_basis(d, device="cpu")  # [d, d-1]
    Q_sub = random_orthogonal_matrix(d - 1, seed=seed, device="cpu").to(torch.float64)
    ones = torch.ones((d, d), dtype=torch.float64) / float(d)
    R = ones + B @ Q_sub @ B.T
    return R.to(device=device, dtype=torch.float32)


@torch.no_grad()
def verify_functional_invariance(
    model_before: PreTrainedModel,
    model_after: PreTrainedModel,
    input_ids: torch.Tensor,
    max_tol: float = 1e-3,
) -> float:
    """Assert logits remain invariant after folding/rotation. Run in FP32 for strict check."""
    model_before.eval()
    model_after.eval()
    ids_before = input_ids.to(model_before.device)
    ids_after = input_ids.to(model_after.device)
    logits_before = model_before(input_ids=ids_before, use_cache=False).logits.float().cpu()
    logits_after = model_after(input_ids=ids_after, use_cache=False).logits.float().cpu()
    max_diff = (logits_before - logits_after).abs().max().item()
    assert max_diff < max_tol, f"Invariance FAILED: max logit diff = {max_diff:.4e} (tol={max_tol})"
    return max_diff
