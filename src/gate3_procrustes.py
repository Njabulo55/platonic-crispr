from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.canonicalize import helmert_orthonormal_basis


@dataclass
class ProcrustesMap:
    R: torch.Tensor       # [d_B, d_A] orthogonal (or low-rank PCA subspace operator)
    s: float              # isotropic scale (1.0 for origin-fixed Gate 3)
    mu_A: torch.Tensor    # [d_A] (zeros for origin-fixed Gate 3)
    mu_B: torch.Tensor    # [d_B] (zeros for origin-fixed Gate 3)
    preserve_norm: bool = False  # If True, renormalizes projected deltas to s * ||dX_A||_2

    def forward_A_to_B(self, X_A: torch.Tensor) -> torch.Tensor:
        """Maps row activations X_A [..., d_A] -> B's coordinate frame."""
        R = self.R.to(X_A.device, X_A.dtype)
        mu_A = self.mu_A.to(X_A.device, X_A.dtype)
        mu_B = self.mu_B.to(X_A.device, X_A.dtype)
        return mu_B + self.s * ((X_A - mu_A) @ R.T)

    def forward_delta_A_to_B(self, dX_A: torch.Tensor) -> torch.Tensor:
        """Maps a residual delta vector (no mean shift) from A -> B."""
        R = self.R.to(dX_A.device, dX_A.dtype)
        proj = dX_A @ R.T
        if self.preserve_norm:
            in_norm = dX_A.norm(dim=-1, keepdim=True)
            out_norm = proj.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            return self.s * proj * (in_norm / out_norm)
        return self.s * proj

    def inverse_B_to_A(self, X_B: torch.Tensor) -> torch.Tensor:
        """Maps row activations X_B [..., d_B] -> A's coordinate frame."""
        R = self.R.to(X_B.device, X_B.dtype)
        mu_A = self.mu_A.to(X_B.device, X_B.dtype)
        mu_B = self.mu_B.to(X_B.device, X_B.dtype)
        return mu_A + ((X_B - mu_B) / max(self.s, 1e-8)) @ R

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "R": self.R.detach().cpu(),
            "s": float(self.s),
            "mu_A": self.mu_A.detach().cpu(),
            "mu_B": self.mu_B.detach().cpu(),
            "preserve_norm": bool(self.preserve_norm),
        }

    @classmethod
    def from_state_dict(cls, d: Dict[str, Any]) -> "ProcrustesMap":
        return cls(
            R=d["R"].float(),
            s=float(d["s"]),
            mu_A=d["mu_A"].float(),
            mu_B=d["mu_B"].float(),
            preserve_norm=bool(d.get("preserve_norm", False)),
        )


def rms_normalize_rows(X: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return X / torch.sqrt(X.pow(2).mean(dim=-1, keepdim=True) + eps)


def mean_center_rows(X: torch.Tensor) -> torch.Tensor:
    """Apply H = I - (1/d) 1 1^T along the feature dimension (for LayerNorm models)."""
    return X - X.mean(dim=-1, keepdim=True)


def _fast_svd_cpu(M_dev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run SVD on CPU LAPACK (multi-threaded gesdd) instead of CUDA cuSOLVER gesvd,
    which is 15-30x slower for dense 2048x2048 matrices on Tesla T4 (SM75).
    """
    return torch.linalg.svd(M_dev.detach().cpu(), full_matrices=False)


def _complete_orthonormal_complement(P: torch.Tensor) -> torch.Tensor:
    """
    Given P [d, k] with orthonormal columns (k <= d), returns N [d, d - k] with
    orthonormal columns spanning P^perp via deterministic QR completion.
    """
    d, k = P.shape
    if k >= d:
        return torch.empty((d, 0), dtype=P.dtype, device=P.device)
    # Use full QR of P: Q[:, :k] spans P, Q[:, k:] spans P^perp
    Q, _ = torch.linalg.qr(P, mode="complete")
    return Q[:, k:]


def _lift_subspace_to_orthogonal(P_A: torch.Tensor, P_B: torch.Tensor) -> torch.Tensor:
    """
    Given orthonormal P_A [d, k] and P_B [d, k], constructs an exact orthogonal matrix
    R in O(d) such that R @ P_A = P_B identically and the orthogonal complement is
    aligned minimally close to identity.
    """
    d, k = P_A.shape
    R_sub = P_B @ P_A.T
    if k >= d:
        return R_sub
    N_A = _complete_orthonormal_complement(P_A)  # [d, d-k]
    N_B = _complete_orthonormal_complement(P_B)  # [d, d-k]
    # Align N_A -> N_B as close to identity as possible on the complement
    U_c, _, Vt_c = torch.linalg.svd(N_B.T @ N_A, full_matrices=False)
    Q_c = U_c @ Vt_c
    return R_sub + N_B @ Q_c @ N_A.T


def fit_origin_fixed_procrustes(
    X_A: torch.Tensor,
    X_B: torch.Tensor,
    fast_fp32: bool = False,
) -> ProcrustesMap:
    """
    Weight-foldable Orthogonal Procrustes: min_{R in O(d)} ||X_B - X_A R^T||_F^2.
    Inputs should be RMS-normalized if pooling across layers.
    """
    mm_dev = torch.device("cuda") if torch.cuda.is_available() else X_A.device
    calc_dtype = torch.float32 if fast_fp32 else torch.float64
    A_d = X_A.to(device=mm_dev, dtype=torch.float32 if mm_dev.type == "cuda" else calc_dtype)
    B_d = X_B.to(device=mm_dev, dtype=torch.float32 if mm_dev.type == "cuda" else calc_dtype)
    M = (B_d.T @ A_d).to(device="cpu", dtype=calc_dtype)
    U, _, Vt = _fast_svd_cpu(M)
    R = (U @ Vt).to(device="cpu", dtype=torch.float32)
    return ProcrustesMap(
        R=R,
        s=1.0,
        mu_A=torch.zeros(X_A.size(-1), dtype=torch.float32),
        mu_B=torch.zeros(X_B.size(-1), dtype=torch.float32),
    )


def fit_centered_orthogonal_procrustes(
    X_A: torch.Tensor,
    X_B: torch.Tensor,
    fast_fp32: bool = False,
) -> ProcrustesMap:
    """
    Origin-fixed Orthogonal Procrustes restricted to mean-preserving rotations (R @ 1 = 1),
    required for non-parametric LayerNorm models (e.g., OLMo-1).
    """
    d = X_A.size(-1)
    assert X_B.size(-1) == d, "Centered LayerNorm Procrustes requires equal hidden dims."
    calc_dtype = torch.float32 if fast_fp32 else torch.float64
    B = helmert_orthonormal_basis(d, device="cpu").to(calc_dtype)  # [d, d-1]
    A_sub = mean_center_rows(X_A.to(device="cpu", dtype=calc_dtype)) @ B  # [N, d-1]
    B_sub = mean_center_rows(X_B.to(device="cpu", dtype=calc_dtype)) @ B  # [N, d-1]
    M = B_sub.T @ A_sub
    U, _, Vt = _fast_svd_cpu(M)
    Q_sub = U @ Vt  # [d-1, d-1]
    ones = torch.ones((d, d), device="cpu", dtype=calc_dtype) / float(d)
    R = (ones + B @ Q_sub @ B.T).to(device="cpu", dtype=torch.float32)
    return ProcrustesMap(
        R=R,
        s=1.0,
        mu_A=torch.zeros(d, dtype=torch.float32),
        mu_B=torch.zeros(d, dtype=torch.float32),
    )


def fit_affine_procrustes(
    X_A: torch.Tensor,
    X_B: torch.Tensor,
    fast_fp32: bool = False,
    scale_mode: str = "spread",
) -> ProcrustesMap:
    """
    Plato's Key / CRT affine-isotropic Procrustes: z_B_hat = mu_B + s * R @ (z_A - mu_A).
    Uses Frobenius spread-matching s = ||B_c||_F / ||A_c||_F by default (avoiding least-squares
    shrinkage toward zero when cross-model correlation is imperfect); pass scale_mode='ls'
    for legacy least-squares scaling tr(Sigma) / ||A_c||_F^2.
    """
    mm_dev = torch.device("cuda") if torch.cuda.is_available() else X_A.device
    calc_dtype = torch.float32 if fast_fp32 else torch.float64
    mm_dtype = torch.float32 if mm_dev.type == "cuda" else calc_dtype
    A_d = X_A.to(device=mm_dev, dtype=mm_dtype)
    B_d = X_B.to(device=mm_dev, dtype=mm_dtype)
    mu_A = A_d.mean(dim=0)
    mu_B = B_d.mean(dim=0)
    Ac, Bc = A_d - mu_A, B_d - mu_B
    M = (Bc.T @ Ac).to(device="cpu", dtype=calc_dtype)
    U, S, Vt = _fast_svd_cpu(M)
    R = (U @ Vt).to(device="cpu", dtype=torch.float32)
    if scale_mode == "ls":
        denom = Ac.pow(2).sum().item()
        s = float(S.sum().item() / max(denom, 1e-12))
    elif scale_mode == "median_rms":
        med_mu_A = A_d.median(dim=0).values
        med_mu_B = B_d.median(dim=0).values
        med_a = float(torch.median((A_d - med_mu_A).norm(dim=-1)).item())
        med_b = float(torch.median((B_d - med_mu_B).norm(dim=-1)).item())
        s = float(med_b / max(med_a, 1e-12))
    else:
        norm_a = float(Ac.norm(p="fro").item())
        norm_b = float(Bc.norm(p="fro").item())
        s = float(norm_b / max(norm_a, 1e-12))
    return ProcrustesMap(
        R=R,
        s=s,
        mu_A=mu_A.to(device="cpu", dtype=torch.float32),
        mu_B=mu_B.to(device="cpu", dtype=torch.float32),
    )


def fit_pca_subspace_procrustes(
    X_A: torch.Tensor,
    X_B: torch.Tensor,
    k: int = 256,
    norm_type: str = "rmsnorm",
    lift_to_full_orthogonal: bool = False,
    scale_mode: str = "spread",
) -> Dict[str, Any]:
    """
    Top-k PCA Subspace Procrustes (Plato's Key regularization against O(d) overfitting).
    Projects centered activations A_c, B_c onto their top-k principal subspaces U_A, U_B,
    solves exact k x k Orthogonal Procrustes Q_k in O(k), and computes:
      - low-rank subspace map W_pca = U_B @ Q_k @ U_A.T (zero noise in the d-k tail)
      - isotropic scale s_k on the top-k subspace (Frobenius spread-matching by default)
      - optionally lifts (U_A -> U_B Q_k) to an exact weight-foldable R in O(d)
        (or R @ 1 = 1 when norm_type == 'layernorm').
    """
    A = X_A.detach().cpu().to(torch.float32)
    B = X_B.detach().cpu().to(torch.float32)
    n, d = A.shape
    mu_A = A.mean(dim=0)
    mu_B = B.mean(dim=0)
    Ac = A - mu_A
    Bc = B - mu_B

    if norm_type == "layernorm":
        H_basis = helmert_orthonormal_basis(d, device="cpu").to(torch.float32)  # [d, d-1]
        Ac_work = mean_center_rows(Ac) @ H_basis
        Bc_work = mean_center_rows(Bc) @ H_basis
        eff_dim = d - 1
    else:
        H_basis = None
        Ac_work = Ac
        Bc_work = Bc
        eff_dim = d

    k_eff = max(1, min(k, n - 1, eff_dim))
    # Fast randomized/thin SVD for top-k principal components
    if k_eff < min(n, eff_dim) // 2 and min(n, eff_dim) > 64:
        _, _, V_A = torch.pca_lowrank(Ac_work, q=k_eff, center=False, niter=4)
        _, _, V_B = torch.pca_lowrank(Bc_work, q=k_eff, center=False, niter=4)
        U_A = V_A[:, :k_eff]  # [eff_dim, k_eff]
        U_B = V_B[:, :k_eff]  # [eff_dim, k_eff]
    else:
        _, _, Vt_A = torch.linalg.svd(Ac_work, full_matrices=False)
        _, _, Vt_B = torch.linalg.svd(Bc_work, full_matrices=False)
        U_A = Vt_A[:k_eff].T
        U_B = Vt_B[:k_eff].T

    Z_A = Ac_work @ U_A  # [N, k_eff]
    Z_B = Bc_work @ U_B  # [N, k_eff]
    M_k = (Z_B.T @ Z_A).to(torch.float64)
    Um, Sm, Vmt = torch.linalg.svd(M_k, full_matrices=False)
    Q_k = (Um @ Vmt).to(torch.float32)  # [k_eff, k_eff]
    if scale_mode == "ls":
        s_k = float(Sm.sum().item() / max(Z_A.pow(2).sum().item(), 1e-12))
    elif scale_mode == "median_rms":
        z_a_med = Z_A - Z_A.median(dim=0).values
        z_b_med = Z_B - Z_B.median(dim=0).values
        med_a = float(torch.median(z_a_med.norm(dim=-1)).item())
        med_b = float(torch.median(z_b_med.norm(dim=-1)).item())
        s_k = float(med_b / max(med_a, 1e-12))
    else:
        s_k = float(Z_B.norm(p="fro").item() / max(Z_A.norm(p="fro").item(), 1e-12))

    # Map back to ambient R^d
    if H_basis is not None:
        U_A_amb = H_basis @ U_A  # [d, k_eff]
        U_B_amb = H_basis @ U_B  # [d, k_eff]
    else:
        U_A_amb = U_A
        U_B_amb = U_B

    # Low-rank operator (acts strictly inside top-k semantic subspace, zeroing tail noise)
    W_lowrank = (U_B_amb @ Q_k @ U_A_amb.T).to(torch.float32)
    lowrank_map = ProcrustesMap(R=W_lowrank, s=s_k, mu_A=mu_A, mu_B=mu_B)

    full_ortho_map: Optional[ProcrustesMap] = None
    if lift_to_full_orthogonal:
        if H_basis is not None:
            R_sub = _lift_subspace_to_orthogonal(
                U_A.to(torch.float64), (U_B @ Q_k).to(torch.float64)
            )
            Hb64 = H_basis.to(torch.float64)
            ones = torch.ones((d, d), dtype=torch.float64) / float(d)
            R_full = (ones + Hb64 @ R_sub @ Hb64.T).to(torch.float32)
        else:
            R_full = _lift_subspace_to_orthogonal(
                U_A_amb.to(torch.float64), (U_B_amb @ Q_k).to(torch.float64)
            ).to(torch.float32)
        full_ortho_map = ProcrustesMap(
            R=R_full,
            s=1.0,
            mu_A=torch.zeros(d, dtype=torch.float32),
            mu_B=torch.zeros(d, dtype=torch.float32),
        )

    return {
        "k": k_eff,
        "s": s_k,
        "U_A": U_A_amb,
        "U_B": U_B_amb,
        "Q_k": Q_k,
        "lowrank_map": lowrank_map,
        "full_ortho_map": full_ortho_map,
    }


def explained_variance_r2(X_true: torch.Tensor, X_pred: torch.Tensor) -> float:
    ss_res = (X_true - X_pred).pow(2).sum().item()
    ss_tot = (X_true - X_true.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def mean_cosine_sim(X_true: torch.Tensor, X_pred: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(X_true, X_pred, dim=-1).mean().item()


def centered_cosine_sim(X_true: torch.Tensor, X_pred: torch.Tensor) -> float:
    """
    Cosine similarity AFTER subtracting dataset mean from both X_true and X_pred.
    Eliminates the anisotropic mean-cone artifact where unaligned LLM representations
    spuriously score ~0.60-0.65 raw cosine simply by aligning mu_A -> mu_B.
    """
    Xt = X_true - X_true.mean(dim=0, keepdim=True)
    Xp = X_pred - X_pred.mean(dim=0, keepdim=True)
    return torch.nn.functional.cosine_similarity(Xt, Xp, dim=-1).mean().item()


def normalized_rotation_drift(R_prev: torch.Tensor, R_curr: torch.Tensor) -> float:
    """
    Normalized Frobenius distance ||R_curr R_prev^T - I||_F / sqrt(2d).
    0.0 = identical basis, ~1.0 = uncorrelated random orthogonal rotations.
    """
    d = R_curr.size(0)
    I = torch.eye(d, dtype=torch.float64)
    diff = R_curr.to(torch.float64) @ R_prev.to(torch.float64).T - I
    return float(diff.norm(p="fro").item() / ((2.0 * d) ** 0.5))


def subspace_rotation_drift(
    R_prev: torch.Tensor,
    R_curr: torch.Tensor,
    X_prev: torch.Tensor,
    X_curr: torch.Tensor,
    top_k: int = 32,
    force_subspace: bool = False,
) -> float:
    """
    Shared-subspace normalized rotational drift between adjacent layer rotations R_prev and R_curr.
    When N >= d and force_subspace=False, returns exact full-space normalized_rotation_drift.
    When force_subspace=True (or N < d), computes drift strictly on the top-k shared principal
    subspace of X_prev and X_curr, preventing low-variance noise dimensions from inflating drift.
    """
    d = R_curr.size(0)
    if not force_subspace and X_prev.size(0) >= d and X_curr.size(0) >= d:
        return normalized_rotation_drift(R_prev, R_curr)

    Xp = (X_prev - X_prev.mean(dim=0, keepdim=True)).to(torch.float32)
    Xc = (X_curr - X_curr.mean(dim=0, keepdim=True)).to(torch.float32)
    q = max(1, min(top_k, Xp.size(0) - 1, Xc.size(0) - 1, d))
    if q < min(Xp.size(0), d) // 2 and min(Xp.size(0), d) > 64:
        _, _, U1 = torch.pca_lowrank(Xp, q=q, center=False, niter=4)
        _, _, U2 = torch.pca_lowrank(Xc, q=q, center=False, niter=4)
    else:
        _, s1, vt1 = torch.linalg.svd(Xp.to(torch.float64), full_matrices=False)
        _, s2, vt2 = torch.linalg.svd(Xc.to(torch.float64), full_matrices=False)
        r1 = min(q, int((s1 > 1e-4 * s1[0]).sum().item()))
        r2 = min(q, int((s2 > 1e-4 * s2[0]).sum().item()))
        U1 = vt1[:r1].T.to(torch.float32)
        U2 = vt2[:r2].T.to(torch.float32)

    U1 = U1.to(torch.float64)
    U2 = U2.to(torch.float64)
    w1, sig, w2t = torch.linalg.svd(U1.T @ U2, full_matrices=False)
    m = max(1, min(top_k, sig.numel()))
    if not force_subspace:
        high = int((sig > 0.85).sum().item())
        m = max(1, min(m, high)) if high >= 4 else min(m, 8)

    Q1 = U1 @ w1[:, :m]
    Q2 = U2 @ w2t[:m, :].T
    Q_shared, _ = torch.linalg.qr(Q1 + Q2)
    Q_shared = Q_shared[:, :m]

    diff = (R_curr.to(torch.float64) - R_prev.to(torch.float64)) @ Q_shared
    return float(diff.norm(p="fro").item() / ((2.0 * m) ** 0.5))


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Exact Linear CKA similarity between X [N, d_X] and Y [N, d_Y] (invariant to orthogonal
    rotations and isotropic scaling; requires zero SVDs and runs in ~1ms on GPU).
    """
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    cross = Yc.T @ Xc
    hsic_xy = (cross * cross).sum()
    gram_x = Xc.T @ Xc
    gram_y = Yc.T @ Yc
    denom = torch.sqrt((gram_x * gram_x).sum() * (gram_y * gram_y).sum()).clamp(min=1e-12)
    return float((hsic_xy / denom).item())


def match_layers_by_r2(
    states_A_tr: Dict[int, torch.Tensor],
    states_B_tr: Dict[int, torch.Tensor],
    states_A_va: Dict[int, torch.Tensor],
    states_B_va: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, int], torch.Tensor]:
    """
    Computes L_A x L_B orthogonal-invariant similarity matrix (Linear CKA on RMS-normalized
    validation activations, immune to outlier-channel scale explosion and zero-SVD fast)
    and returns optimal monotonic DTW layer correspondence A_layer -> B_layer.
    """
    L_A, L_B = len(states_A_tr), len(states_B_tr)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    A_norm = {la: rms_normalize_rows(states_A_va[la].to(dev, dtype=torch.float32)) for la in range(L_A)}
    B_norm = {lb: rms_normalize_rows(states_B_va[lb].to(dev, dtype=torch.float32)) for lb in range(L_B)}

    sim_mat = torch.zeros((L_A, L_B), dtype=torch.float32)
    for la in range(L_A):
        for lb in range(L_B):
            sim_mat[la, lb] = linear_cka(A_norm[la], B_norm[lb])
    print(
        f"[Gate 3] Computed {L_A}x{L_B} Linear CKA layer matrix | "
        f"mean_row_max_CKA={sim_mat.max(dim=1).values.mean().item():.4f}",
        flush=True,
    )

    neg_inf = float("-inf")
    dp = torch.full((L_A, L_B), neg_inf, dtype=torch.float64)
    parent = torch.full((L_A, L_B), -1, dtype=torch.long)
    dp[0, 0] = float(sim_mat[0, 0].item())

    if L_A >= L_B:
        for la in range(1, L_A):
            for lb in range(L_B):
                best_val = dp[la - 1, lb].item()
                best_prev = lb
                if lb > 0 and dp[la - 1, lb - 1].item() > best_val:
                    best_val = dp[la - 1, lb - 1].item()
                    best_prev = lb - 1
                if best_val > neg_inf:
                    dp[la, lb] = best_val + float(sim_mat[la, lb].item())
                    parent[la, lb] = best_prev
    else:
        for la in range(1, L_A):
            for lb in range(la, L_B):
                prev_slice = dp[la - 1, :lb]
                best_prev = int(torch.argmax(prev_slice).item())
                best_val = prev_slice[best_prev].item()
                if best_val > neg_inf:
                    dp[la, lb] = best_val + float(sim_mat[la, lb].item())
                    parent[la, lb] = best_prev

    mapping: Dict[int, int] = {}
    curr_lb = L_B - 1
    for la in range(L_A - 1, -1, -1):
        mapping[la] = curr_lb
        prev_lb = int(parent[la, curr_lb].item())
        if prev_lb >= 0:
            curr_lb = prev_lb
    mapping = {la: mapping[la] for la in range(L_A)}
    return mapping, sim_mat


def build_proportional_layer_map(L_A: int, L_B: int) -> Dict[int, int]:
    """
    Proportional depth-aligned layer correspondence A_layer -> B_layer:
    la -> round(la * (L_B - 1) / (L_A - 1)). For 24L -> 22L (SmolLM2 -> TinyLlama),
    this yields exact 1-to-1 late windows L18-21 -> L16-19 and L20-23 -> L18-21,
    preventing DTW from piling multiple final layers onto TinyLlama's single last block.
    """
    if L_A <= 1:
        return {0: 0}
    return {
        la: int(round(la * (L_B - 1) / float(L_A - 1)))
        for la in range(L_A)
    }


def fit_piecewise_block_procrustes(
    states_A_tr: Dict[int, torch.Tensor],
    states_B_tr: Dict[int, torch.Tensor],
    states_A_va: Dict[int, torch.Tensor],
    states_B_va: Dict[int, torch.Tensor],
    layer_map: Dict[int, int],
    drift_scores: List[Tuple[int, int, float]],
    num_blocks: int = 3,
    norm_type: str = "rmsnorm",
) -> Dict[str, Any]:
    """
    Fits piecewise-constant block canonicalization (e.g., R_early, R_mid, R_late) by placing
    block boundaries at the top (num_blocks - 1) rotational depth drift spikes.
    """
    sorted_layers = sorted(layer_map.keys())
    n_layers = len(sorted_layers)
    num_blocks = max(1, min(num_blocks, n_layers))

    if num_blocks == 1 or len(drift_scores) == 0:
        blocks = [sorted_layers]
    else:
        ranked = sorted(
            enumerate(drift_scores),
            key=lambda kv: kv[1][2],
            reverse=True,
        )
        split_positions = sorted(idx + 1 for idx, _ in ranked[: num_blocks - 1])
        blocks = []
        start = 0
        for pos in split_positions:
            blocks.append(sorted_layers[start:pos])
            start = pos
        blocks.append(sorted_layers[start:])

    prep = rms_normalize_rows if norm_type == "rmsnorm" else mean_center_rows
    fitter = fit_origin_fixed_procrustes if norm_type == "rmsnorm" else fit_centered_orthogonal_procrustes

    block_maps: List[ProcrustesMap] = []
    block_summaries: List[Dict[str, Any]] = []
    per_layer_cos: List[float] = []

    for b_idx, block_layers in enumerate(blocks):
        st_A = torch.cat([prep(states_A_tr[la]) for la in block_layers], dim=0)
        st_B = torch.cat([prep(states_B_tr[layer_map[la]]) for la in block_layers], dim=0)
        b_map = fitter(st_A, st_B)
        block_maps.append(b_map)

        cos_list = []
        for la in block_layers:
            lb = layer_map[la]
            A_va_n = prep(states_A_va[la])
            B_va_n = prep(states_B_va[lb])
            c = mean_cosine_sim(B_va_n, b_map.forward_A_to_B(A_va_n))
            cos_list.append(c)
            per_layer_cos.append(c)

        block_summaries.append(
            {
                "block_index": b_idx,
                "layers_A": block_layers,
                "layers_B": [layer_map[la] for la in block_layers],
                "mean_block_cos": round(sum(cos_list) / max(len(cos_list), 1), 4),
            }
        )

    return {
        "num_blocks": len(blocks),
        "block_maps": block_maps,
        "blocks": block_summaries,
        "mean_piecewise_cos": round(sum(per_layer_cos) / max(len(per_layer_cos), 1), 4),
    }


def run_gate3_diagnostics(
    states_A_tr: Dict[int, torch.Tensor],
    states_B_tr: Dict[int, torch.Tensor],
    states_A_va: Dict[int, torch.Tensor],
    states_B_va: Dict[int, torch.Tensor],
    layer_map: Dict[int, int],
    norm_type: str = "rmsnorm",
    piecewise_blocks: int = 3,
    pca_k: int = 256,
    scale_mode: str = "spread",
) -> Dict[str, Any]:
    """
    Fits:
      1) Per-layer origin-fixed R_l, affine (R_l, s_l, mu_l), and Top-k PCA subspace Procrustes
      2) Single global origin-fixed R (full-rank + Top-k PCA-lifted O(d)) across all matched layers
      3) Mean-cone-free centered cosine & centered R^2 + scale_s / ||mu|| forensic diagnostics
      4) Rotational Depth Drift (full-space + Top-k shared variance subspace)
      5) Piecewise-constant block canonicalization at top drift spikes
    """
    prep = rms_normalize_rows if norm_type == "rmsnorm" else mean_center_rows
    fitter = fit_origin_fixed_procrustes if norm_type == "rmsnorm" else fit_centered_orthogonal_procrustes

    per_layer_fixed: Dict[int, ProcrustesMap] = {}
    per_layer_affine: Dict[int, ProcrustesMap] = {}
    per_layer_pca: Dict[int, ProcrustesMap] = {}
    per_layer_pca_raw: Dict[int, ProcrustesMap] = {}

    stacked_A, stacked_B = [], []
    sorted_items = sorted(layer_map.items())
    for idx_i, (la, lb) in enumerate(sorted_items):
        A_tr_n = prep(states_A_tr[la])
        B_tr_n = prep(states_B_tr[lb])
        per_layer_fixed[la] = fitter(A_tr_n, B_tr_n, fast_fp32=True)
        per_layer_affine[la] = fit_affine_procrustes(
            states_A_tr[la], states_B_tr[lb], fast_fp32=True, scale_mode=scale_mode
        )
        pca_fit = fit_pca_subspace_procrustes(
            A_tr_n, B_tr_n, k=pca_k, norm_type=norm_type, lift_to_full_orthogonal=False, scale_mode=scale_mode
        )
        per_layer_pca[la] = pca_fit["lowrank_map"]
        pca_raw_fit = fit_pca_subspace_procrustes(
            states_A_tr[la], states_B_tr[lb], k=pca_k, norm_type=norm_type, lift_to_full_orthogonal=False, scale_mode=scale_mode
        )
        per_layer_pca_raw[la] = pca_raw_fit["lowrank_map"]
        stacked_A.append(A_tr_n)
        stacked_B.append(B_tr_n)
        if (idx_i + 1) % 6 == 0 or idx_i + 1 == len(sorted_items):
            print(f"[Gate 3] Fitted per-layer Procrustes + PCA-{pca_k} {idx_i + 1}/{len(sorted_items)}", flush=True)

    cat_A = torch.cat(stacked_A, dim=0)
    cat_B = torch.cat(stacked_B, dim=0)
    global_map = fitter(cat_A, cat_B)
    global_pca_fit = fit_pca_subspace_procrustes(
        cat_A, cat_B, k=pca_k, norm_type=norm_type, lift_to_full_orthogonal=True
    )
    global_pca_ortho_map = global_pca_fit["full_ortho_map"]

    # Stacked Late-Block Procrustes (R_late): top 50% of matched depth, centered & unit-Frobenius
    # normalized per layer so early-layer drift is excluded while keeping high N/d tail conditioning.
    late_start_idx = len(sorted_items) // 2
    late_items = sorted_items[late_start_idx:]
    late_layers_a = [la for la, _ in late_items]
    late_stacked_A, late_stacked_B = [], []
    for la, lb in late_items:
        A_c = states_A_tr[la].float() - states_A_tr[la].float().mean(dim=0, keepdim=True)
        B_c = states_B_tr[lb].float() - states_B_tr[lb].float().mean(dim=0, keepdim=True)
        if norm_type == "layernorm":
            A_c = mean_center_rows(A_c)
            B_c = mean_center_rows(B_c)
        late_stacked_A.append(A_c / A_c.norm(p="fro").clamp(min=1e-8))
        late_stacked_B.append(B_c / B_c.norm(p="fro").clamp(min=1e-8))
    late_stacked_map = fitter(torch.cat(late_stacked_A, dim=0), torch.cat(late_stacked_B, dim=0))
    print(
        f"[Gate 3] Fitted global full-rank, PCA-{global_pca_fit['k']}, and late-block "
        f"(L{late_layers_a[0]}-L{late_layers_a[-1]}, {len(late_items)} layers) orthogonal Procrustes maps.",
        flush=True,
    )

    metrics = []
    drift_scores: List[Tuple[int, int, float]] = []
    pca_drift_scores: List[Tuple[int, int, float]] = []
    sorted_layers = sorted(layer_map.keys())

    for idx, la in enumerate(sorted_layers):
        lb = layer_map[la]
        A_va_n = prep(states_A_va[la])
        B_va_n = prep(states_B_va[lb])

        pred_local = per_layer_fixed[la].forward_A_to_B(A_va_n)
        pred_global = global_map.forward_A_to_B(A_va_n)
        pred_pca = per_layer_pca[la].forward_A_to_B(A_va_n)
        # Evaluate global PCA-lifted R using per-layer centered means so deep-layer
        # mean offsets do not distort early-layer centered R^2.
        mu_a_l = per_layer_pca[la].mu_A.to(A_va_n.device, A_va_n.dtype)
        mu_b_l = per_layer_pca[la].mu_B.to(B_va_n.device, B_va_n.dtype)
        pred_global_pca_centered = mu_b_l + global_pca_ortho_map.forward_delta_A_to_B(A_va_n - mu_a_l)

        cos_local = mean_cosine_sim(B_va_n, pred_local)
        cos_global = mean_cosine_sim(B_va_n, pred_global)
        ccos_local = centered_cosine_sim(B_va_n, pred_local)
        ccos_global = centered_cosine_sim(B_va_n, pred_global)
        ccos_pca = centered_cosine_sim(B_va_n, pred_pca)
        r2_local_norm = explained_variance_r2(B_va_n, pred_local)
        r2_global_norm = explained_variance_r2(B_va_n, pred_global)
        r2_pca = explained_variance_r2(B_va_n, pred_pca)
        r2_global_pca = explained_variance_r2(B_va_n, pred_global_pca_centered)

        aff_map = per_layer_affine[la]
        r2_affine = explained_variance_r2(
            states_B_va[lb], aff_map.forward_A_to_B(states_A_va[la])
        )
        late_scaled = ProcrustesMap(
            R=late_stacked_map.R,
            s=aff_map.s,
            mu_A=aff_map.mu_A,
            mu_B=aff_map.mu_B,
        )
        pred_late_raw = late_scaled.forward_A_to_B(states_A_va[la])
        ccos_late_stacked = centered_cosine_sim(states_B_va[lb], pred_late_raw)
        r2_late_stacked = explained_variance_r2(states_B_va[lb], pred_late_raw)

        metrics.append(
            {
                "layer_A": la,
                "layer_B": lb,
                "cos_local_fixed": round(cos_local, 4),
                "cos_global_fixed": round(cos_global, 4),
                "centered_cos_local": round(ccos_local, 4),
                "centered_cos_global": round(ccos_global, 4),
                "centered_cos_pca256": round(ccos_pca, 4),
                "centered_cos_late_stacked": round(ccos_late_stacked, 4),
                "r2_local_norm": round(r2_local_norm, 4),
                "r2_global_norm": round(r2_global_norm, 4),
                "r2_pca256": round(r2_pca, 4),
                "r2_global_pca256": round(r2_global_pca, 4),
                "r2_local_affine": round(r2_affine, 4),
                "r2_late_stacked": round(r2_late_stacked, 4),
                "scale_s_affine": round(float(aff_map.s), 6),
                "scale_s_pca256": round(float(per_layer_pca[la].s), 6),
                "mu_a_norm": round(float(aff_map.mu_A.norm().item()), 4),
                "mu_b_norm": round(float(aff_map.mu_B.norm().item()), 4),
            }
        )

        if idx > 0:
            prev_la = sorted_layers[idx - 1]
            drift = subspace_rotation_drift(
                per_layer_fixed[prev_la].R,
                per_layer_fixed[la].R,
                prep(states_A_tr[prev_la]),
                prep(states_A_tr[la]),
            )
            drift_scores.append((prev_la, la, round(drift, 4)))

            pca_drift = subspace_rotation_drift(
                per_layer_fixed[prev_la].R,
                per_layer_fixed[la].R,
                prep(states_A_tr[prev_la]),
                prep(states_A_tr[la]),
                top_k=min(pca_k, 128),
                force_subspace=True,
            )
            pca_drift_scores.append((prev_la, la, round(pca_drift, 4)))

    n_m = len(metrics)
    lo = int(0.2 * n_m)
    hi = max(lo + 1, int(0.8 * n_m))
    mid_metrics = metrics[lo:hi]
    mid_global_cos = sum(m["cos_global_fixed"] for m in mid_metrics) / max(len(mid_metrics), 1)
    mid_local_cos = sum(m["cos_local_fixed"] for m in mid_metrics) / max(len(mid_metrics), 1)

    piecewise = fit_piecewise_block_procrustes(
        states_A_tr=states_A_tr,
        states_B_tr=states_B_tr,
        states_A_va=states_A_va,
        states_B_va=states_B_va,
        layer_map=layer_map,
        drift_scores=drift_scores,
        num_blocks=piecewise_blocks,
        norm_type=norm_type,
    )

    def _avg(key: str) -> float:
        return round(sum(m[key] for m in metrics) / max(n_m, 1), 4)

    late_metrics = metrics[late_start_idx:]
    late_half_cos = round(
        sum(m["centered_cos_late_stacked"] for m in late_metrics) / max(len(late_metrics), 1), 4
    )
    late_half_r2 = round(
        sum(m["r2_late_stacked"] for m in late_metrics) / max(len(late_metrics), 1), 4
    )

    return {
        "global_map": global_map,
        "global_pca_ortho_map": global_pca_ortho_map,
        "late_stacked_map": late_stacked_map,
        "late_layers_a": late_layers_a,
        "per_layer_fixed": per_layer_fixed,
        "per_layer_affine": per_layer_affine,
        "per_layer_pca": per_layer_pca,
        "per_layer_pca_raw": per_layer_pca_raw,
        "layer_metrics": metrics,
        "depth_drift": drift_scores,
        "pca_depth_drift": pca_drift_scores,
        "mean_global_cos": _avg("cos_global_fixed"),
        "mean_local_cos": _avg("cos_local_fixed"),
        "mean_centered_global_cos": _avg("centered_cos_global"),
        "mean_centered_local_cos": _avg("centered_cos_local"),
        "mean_centered_pca256_cos": _avg("centered_cos_pca256"),
        "mean_centered_late_stacked_cos": _avg("centered_cos_late_stacked"),
        "late_half_centered_late_stacked_cos": late_half_cos,
        "late_half_r2_late_stacked": late_half_r2,
        "mean_r2_pca256": _avg("r2_pca256"),
        "mean_r2_global_pca256": _avg("r2_global_pca256"),
        "mean_r2_local_affine": _avg("r2_local_affine"),
        "mean_r2_late_stacked": _avg("r2_late_stacked"),
        "middle60_global_cos": round(mid_global_cos, 4),
        "middle60_local_cos": round(mid_local_cos, 4),
        "mean_drift": round(sum(x[2] for x in drift_scores) / max(len(drift_scores), 1), 4),
        "pca_mean_drift": round(sum(x[2] for x in pca_drift_scores) / max(len(pca_drift_scores), 1), 4),
        "piecewise": piecewise,
    }


@torch.no_grad()
def evaluate_lmc_barrier(
    model_a: PreTrainedModel,
    model_b: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    eval_chunks: List[torch.Tensor],
    num_steps: int = 11,
) -> Dict[str, Any]:
    """
    Measures the Linear Mode Connectivity (LMC) loss barrier along the linear interpolation path
    theta(t) = (1 - t) * theta_A + t * theta_B for t in linspace(0, 1, num_steps).
    Requires identical architectures and parameter shapes (Tier 1 same-arch pair).
    """
    raw_a = model_a.state_dict()
    raw_b = model_b.state_dict()
    assert raw_a.keys() == raw_b.keys(), "LMC requires identical state_dict keys."
    orig_dtypes = {k: v.dtype for k, v in raw_a.items()}
    is_float = {k: v.is_floating_point() for k, v in raw_a.items()}
    state_a = {k: (v.detach().cpu().float() if is_float[k] else v.detach().cpu()) for k, v in raw_a.items()}
    state_b = {k: (v.detach().cpu().float() if is_float[k] else v.detach().cpu()) for k, v in raw_b.items()}

    probe = copy.deepcopy(model_a)
    probe.eval()
    device = next(probe.parameters()).device

    ts = [i / max(num_steps - 1, 1) for i in range(num_steps)]
    losses: List[float] = []
    for t in ts:
        blended = {}
        for k in state_a:
            if is_float[k]:
                blended[k] = ((1.0 - t) * state_a[k] + t * state_b[k]).to(device=device, dtype=orig_dtypes[k])
            else:
                blended[k] = state_a[k].to(device=device)
        probe.load_state_dict(blended, strict=True)
        del blended
        chunk_losses = []
        for chunk in eval_chunks:
            inp = chunk.to(device)
            out = probe(input_ids=inp, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = inp[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            chunk_losses.append(float(loss.item()))
        mean_l = sum(chunk_losses) / max(len(chunk_losses), 1)
        losses.append(mean_l)

    endpoint_avg = 0.5 * (losses[0] + losses[-1])
    peak_loss = max(losses)
    barrier = peak_loss - endpoint_avg
    del probe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "t_values": [round(t, 4) for t in ts],
        "losses": [round(x, 5) for x in losses],
        "loss_a": round(losses[0], 5),
        "loss_b": round(losses[-1], 5),
        "peak_loss": round(peak_loss, 5),
        "barrier": round(barrier, 5),
    }


def save_gate3_artifacts(
    out_dir: str | Path,
    layer_map: Dict[int, int],
    r2_matrix: torch.Tensor,
    diagnostics: Dict[str, Any],
    plasmid_diagnostics: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save Gate 3 Procrustes maps and alignment tensors to disk for Gate 4 and Theta stages."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "layer_map": {int(k): int(v) for k, v in layer_map.items()},
        "r2_matrix": r2_matrix.detach().cpu(),
        "global_map": diagnostics["global_map"].to_state_dict(),
        "global_pca_ortho_map": diagnostics["global_pca_ortho_map"].to_state_dict(),
        "late_stacked_map": diagnostics["late_stacked_map"].to_state_dict(),
        "late_layers_a": list(diagnostics["late_layers_a"]),
        "per_layer_fixed": {int(k): v.to_state_dict() for k, v in diagnostics["per_layer_fixed"].items()},
        "per_layer_affine": {int(k): v.to_state_dict() for k, v in diagnostics["per_layer_affine"].items()},
        "per_layer_pca": {int(k): v.to_state_dict() for k, v in diagnostics["per_layer_pca"].items()},
        "per_layer_pca_raw": {int(k): v.to_state_dict() for k, v in diagnostics["per_layer_pca_raw"].items()},
    }
    if plasmid_diagnostics is not None:
        payload["post_attn_global_map"] = plasmid_diagnostics["global_map"].to_state_dict()
        payload["post_attn_global_pca_ortho_map"] = plasmid_diagnostics["global_pca_ortho_map"].to_state_dict()
        if "late_stacked_map" in plasmid_diagnostics:
            payload["post_attn_late_stacked_map"] = plasmid_diagnostics["late_stacked_map"].to_state_dict()
        payload["post_attn_per_layer_fixed"] = {
            int(k): v.to_state_dict() for k, v in plasmid_diagnostics["per_layer_fixed"].items()
        }
        payload["post_attn_per_layer_affine"] = {
            int(k): v.to_state_dict() for k, v in plasmid_diagnostics["per_layer_affine"].items()
        }
        payload["post_attn_per_layer_pca"] = {
            int(k): v.to_state_dict() for k, v in plasmid_diagnostics["per_layer_pca"].items()
        }
        payload["post_attn_per_layer_pca_raw"] = {
            int(k): v.to_state_dict() for k, v in plasmid_diagnostics["per_layer_pca_raw"].items()
        }
    pt_path = out / "gate3_maps.pt"
    torch.save(payload, pt_path)
    return pt_path


def load_gate3_artifacts(gate3_dir: str | Path) -> Dict[str, Any]:
    """Load saved Gate 3 Procrustes maps from disk."""
    pt_path = Path(gate3_dir) / "gate3_maps.pt"
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    result: Dict[str, Any] = {
        "layer_map": {int(k): int(v) for k, v in raw["layer_map"].items()},
        "r2_matrix": raw["r2_matrix"],
        "global_map": ProcrustesMap.from_state_dict(raw["global_map"]),
        "per_layer_fixed": {
            int(k): ProcrustesMap.from_state_dict(v) for k, v in raw["per_layer_fixed"].items()
        },
        "per_layer_affine": {
            int(k): ProcrustesMap.from_state_dict(v) for k, v in raw["per_layer_affine"].items()
        },
    }
    if "global_pca_ortho_map" in raw:
        result["global_pca_ortho_map"] = ProcrustesMap.from_state_dict(raw["global_pca_ortho_map"])
    if "late_stacked_map" in raw:
        result["late_stacked_map"] = ProcrustesMap.from_state_dict(raw["late_stacked_map"])
        result["late_layers_a"] = list(raw.get("late_layers_a", []))
    if "per_layer_pca" in raw:
        result["per_layer_pca"] = {
            int(k): ProcrustesMap.from_state_dict(v) for k, v in raw["per_layer_pca"].items()
        }
    if "per_layer_pca_raw" in raw:
        result["per_layer_pca_raw"] = {
            int(k): ProcrustesMap.from_state_dict(v) for k, v in raw["per_layer_pca_raw"].items()
        }
    if "post_attn_per_layer_affine" in raw:
        result["post_attn_global_map"] = ProcrustesMap.from_state_dict(raw["post_attn_global_map"])
        if "post_attn_global_pca_ortho_map" in raw:
            result["post_attn_global_pca_ortho_map"] = ProcrustesMap.from_state_dict(
                raw["post_attn_global_pca_ortho_map"]
            )
        if "post_attn_late_stacked_map" in raw:
            result["post_attn_late_stacked_map"] = ProcrustesMap.from_state_dict(
                raw["post_attn_late_stacked_map"]
            )
        result["post_attn_per_layer_fixed"] = {
            int(k): ProcrustesMap.from_state_dict(v)
            for k, v in raw["post_attn_per_layer_fixed"].items()
        }
        result["post_attn_per_layer_affine"] = {
            int(k): ProcrustesMap.from_state_dict(v)
            for k, v in raw["post_attn_per_layer_affine"].items()
        }
        if "post_attn_per_layer_pca" in raw:
            result["post_attn_per_layer_pca"] = {
                int(k): ProcrustesMap.from_state_dict(v)
                for k, v in raw["post_attn_per_layer_pca"].items()
            }
        if "post_attn_per_layer_pca_raw" in raw:
            result["post_attn_per_layer_pca_raw"] = {
                int(k): ProcrustesMap.from_state_dict(v)
                for k, v in raw["post_attn_per_layer_pca_raw"].items()
            }
    return result


@torch.no_grad()
def evaluate_outer_gauge_weight_alignment(
    E_A: torch.Tensor,
    E_B: torch.Tensor,
    W_head_A: torch.Tensor,
    W_head_B: torch.Tensor,
    R_first: torch.Tensor,
    R_last: torch.Tensor,
    R_global: torch.Tensor,
    R_emb: Optional[torch.Tensor] = None,
    heldout_embed_indices: Optional[torch.Tensor] = None,
    retrieval_sample: int = 2000,
) -> Dict[str, Any]:
    """
    Zero-cost Outer-Gauge Weight Cosine Check for same-tokenizer pairs:
    Measures row-wise cosine similarity and top-1 nearest-token retrieval accuracy for
    embed_tokens (E_A vs E_B) and lm_head (W_head_A vs W_head_B) before vs after
    Procrustes rotation. Optionally evaluates pre-Block-0 `R_emb` strictly on
    held-out vocabulary rows (`heldout_embed_indices`) to separate Block-0 basis drift
    from genuine unaligned input embeddings.
    """
    def _pair_metrics(
        A: torch.Tensor,
        B: torch.Tensor,
        R: Optional[torch.Tensor],
        eval_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        Af = A.detach().cpu().float()
        Bf = B.detach().cpu().float()
        if eval_idx is not None and eval_idx.numel() > 0:
            Af = Af[eval_idx]
            Bf = Bf[eval_idx]
        if R is not None:
            Af = Af @ R.detach().cpu().float().T
        raw_cos = F.cosine_similarity(Af, Bf, dim=-1).mean().item()
        Ac = Af - Af.mean(dim=0, keepdim=True)
        Bc = Bf - Bf.mean(dim=0, keepdim=True)
        cen_cos = F.cosine_similarity(Ac, Bc, dim=-1).mean().item()

        # Deterministic sub-sampled top-1 token retrieval accuracy
        n_v = min(Af.size(0), Bf.size(0))
        step = max(1, n_v // max(retrieval_sample, 1))
        idx = torch.arange(0, n_v, step)[:retrieval_sample]
        An = F.normalize(Ac[idx], dim=-1)
        Bn = F.normalize(Bc[idx], dim=-1)
        sims = An @ Bn.T
        top1 = (sims.argmax(dim=-1) == torch.arange(idx.numel())).float().mean().item()
        return {
            "mean_row_cos": round(float(raw_cos), 4),
            "centered_row_cos": round(float(cen_cos), 4),
            "top1_token_retrieval": round(float(top1), 4),
        }

    embed_dict: Dict[str, Any] = {
        "raw_unrotated": _pair_metrics(E_A, E_B, None),
        "rotated_R_layer0": _pair_metrics(E_A, E_B, R_first),
        "rotated_R_global": _pair_metrics(E_A, E_B, R_global),
    }
    if R_emb is not None:
        embed_dict["rotated_R_embed_pre_block0_all"] = _pair_metrics(E_A, E_B, R_emb)
        if heldout_embed_indices is not None and heldout_embed_indices.numel() >= 16:
            embed_dict["rotated_R_embed_pre_block0_heldout"] = _pair_metrics(
                E_A, E_B, R_emb, eval_idx=heldout_embed_indices
            )
            embed_dict["heldout_vocab_count"] = int(heldout_embed_indices.numel())

    return {
        "vocab_rows": int(min(E_A.size(0), E_B.size(0))),
        "embed_tokens": embed_dict,
        "lm_head": {
            "raw_unrotated": _pair_metrics(W_head_A, W_head_B, None),
            "rotated_R_last_layer": _pair_metrics(W_head_A, W_head_B, R_last),
            "rotated_R_global": _pair_metrics(W_head_A, W_head_B, R_global),
        },
    }
