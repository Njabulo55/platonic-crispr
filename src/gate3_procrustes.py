from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.canonicalize import helmert_orthonormal_basis


@dataclass
class ProcrustesMap:
    R: torch.Tensor       # [d_B, d_A] orthogonal (or semi-orthogonal)
    s: float              # isotropic scale (1.0 for origin-fixed Gate 3)
    mu_A: torch.Tensor    # [d_A] (zeros for origin-fixed Gate 3)
    mu_B: torch.Tensor    # [d_B] (zeros for origin-fixed Gate 3)

    def forward_A_to_B(self, X_A: torch.Tensor) -> torch.Tensor:
        """Maps row activations X_A [..., d_A] -> B's coordinate frame."""
        R = self.R.to(X_A.device, X_A.dtype)
        mu_A = self.mu_A.to(X_A.device, X_A.dtype)
        mu_B = self.mu_B.to(X_A.device, X_A.dtype)
        return mu_B + self.s * ((X_A - mu_A) @ R.T)

    def forward_delta_A_to_B(self, dX_A: torch.Tensor) -> torch.Tensor:
        """Maps a residual delta vector (no mean shift) from A -> B."""
        R = self.R.to(dX_A.device, dX_A.dtype)
        return self.s * (dX_A @ R.T)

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
        }

    @classmethod
    def from_state_dict(cls, d: Dict[str, Any]) -> "ProcrustesMap":
        return cls(
            R=d["R"].float(),
            s=float(d["s"]),
            mu_A=d["mu_A"].float(),
            mu_B=d["mu_B"].float(),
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


def fit_centered_orthogonal_procrustes(X_A: torch.Tensor, X_B: torch.Tensor) -> ProcrustesMap:
    """
    Origin-fixed Orthogonal Procrustes restricted to mean-preserving rotations (R @ 1 = 1),
    required for non-parametric LayerNorm models (e.g., DataDecide / OLMo-1).
    """
    d = X_A.size(-1)
    assert X_B.size(-1) == d, "Centered LayerNorm Procrustes requires equal hidden dims."
    B = helmert_orthonormal_basis(d, device="cpu")  # [d, d-1]
    A_sub = mean_center_rows(X_A.to(device="cpu", dtype=torch.float64)) @ B  # [N, d-1]
    B_sub = mean_center_rows(X_B.to(device="cpu", dtype=torch.float64)) @ B  # [N, d-1]
    M = B_sub.T @ A_sub
    U, _, Vt = _fast_svd_cpu(M)
    Q_sub = U @ Vt  # [d-1, d-1]
    ones = torch.ones((d, d), device="cpu", dtype=torch.float64) / float(d)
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
) -> ProcrustesMap:
    """
    Plato's Key affine-isotropic Procrustes: z_B_hat = mu_B + s * R @ (z_A - mu_A).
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
    denom = Ac.pow(2).sum().item()
    s = float(S.sum().item() / max(denom, 1e-12))
    return ProcrustesMap(
        R=R,
        s=s,
        mu_A=mu_A.to(device="cpu", dtype=torch.float32),
        mu_B=mu_B.to(device="cpu", dtype=torch.float32),
    )


def explained_variance_r2(X_true: torch.Tensor, X_pred: torch.Tensor) -> float:
    ss_res = (X_true - X_pred).pow(2).sum().item()
    ss_tot = (X_true - X_true.mean(dim=0, keepdim=True)).pow(2).sum().item()
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def mean_cosine_sim(X_true: torch.Tensor, X_pred: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(X_true, X_pred, dim=-1).mean().item()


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
) -> float:
    """
    Shared-subspace normalized rotational drift between adjacent layer rotations R_prev and R_curr.
    When N >= d (full-rank), falls back to exact full-space normalized_rotation_drift.
    When N < d (rank-deficient single-layer SVD), computes principal intersection directions
    lying inside BOTH span(X_prev) and span(X_curr) where both R_prev and R_curr are uniquely
    constrained, avoiding arbitrary null-space singular-vector noise.
    """
    d = R_curr.size(0)
    if X_prev.size(0) >= d and X_curr.size(0) >= d:
        return normalized_rotation_drift(R_prev, R_curr)

    # Thin SVD orthonormal bases for row spaces of X_prev and X_curr
    _, s1, vt1 = torch.linalg.svd(X_prev.to(torch.float64), full_matrices=False)
    _, s2, vt2 = torch.linalg.svd(X_curr.to(torch.float64), full_matrices=False)
    r1 = int((s1 > 1e-4 * s1[0]).sum().item())
    r2 = int((s2 > 1e-4 * s2[0]).sum().item())
    U1 = vt1[:r1].T  # [d, r1]
    U2 = vt2[:r2].T  # [d, r2]

    # Principal angles between span(X_prev) and span(X_curr)
    w1, sig, w2t = torch.linalg.svd(U1.T @ U2, full_matrices=False)
    m = max(1, min(top_k, sig.numel()))
    # Keep directions with strong overlap (>0.85 cosine) if available
    high = int((sig > 0.85).sum().item())
    m = max(1, min(m, high)) if high >= 4 else min(m, 8)

    Q1 = U1 @ w1[:, :m]
    Q2 = U2 @ w2t[:m, :].T
    # Orthonormalize midpoint directions in the shared subspace
    Q_shared, _ = torch.linalg.qr(Q1 + Q2)
    Q_shared = Q_shared[:, :m]  # [d, m]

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
    and returns monotonic best-match layer correspondence A_layer -> B_layer.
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

    # Optimal monotonic alignment via Dynamic Programming (DTW) maximizing cumulative CKA
    # from (0, 0) to (L_A - 1, L_B - 1) without greedy multi-layer collapse onto a single hub.
    neg_inf = float("-inf")
    dp = torch.full((L_A, L_B), neg_inf, dtype=torch.float64)
    parent = torch.full((L_A, L_B), -1, dtype=torch.long)
    dp[0, 0] = float(sim_mat[0, 0].item())

    if L_A >= L_B:
        # Advance lb by 0 or 1 at each step so every layer in B is smoothly covered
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
        # L_A < L_B: strictly increasing lb so each layer in A maps to a distinct depth in B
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
        # Pick top (num_blocks - 1) drift spike indices as split points
        # drift_scores entries are (prev_la, curr_la, drift)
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
) -> Dict[str, Any]:
    """
    Fits:
      1) Per-layer origin-fixed R_l & affine (R_l, s_l, mu_l)
      2) Single global origin-fixed R across all matched layers
      3) Rotational Depth Drift: normalized Frobenius distance ||R_{l+1} R_l^T - I||_F / sqrt(2d)
      4) Piecewise-constant block canonicalization (R_early, R_mid, R_late) at top drift spikes
    """
    prep = rms_normalize_rows if norm_type == "rmsnorm" else mean_center_rows
    fitter = fit_origin_fixed_procrustes if norm_type == "rmsnorm" else fit_centered_orthogonal_procrustes

    per_layer_fixed: Dict[int, ProcrustesMap] = {}
    per_layer_affine: Dict[int, ProcrustesMap] = {}

    stacked_A, stacked_B = [], []
    sorted_items = sorted(layer_map.items())
    for idx_i, (la, lb) in enumerate(sorted_items):
        A_tr_n = prep(states_A_tr[la])
        B_tr_n = prep(states_B_tr[lb])
        per_layer_fixed[la] = (
            fit_origin_fixed_procrustes(A_tr_n, B_tr_n, fast_fp32=True)
            if norm_type == "rmsnorm"
            else fitter(A_tr_n, B_tr_n)
        )
        per_layer_affine[la] = fit_affine_procrustes(states_A_tr[la], states_B_tr[lb], fast_fp32=True)
        stacked_A.append(A_tr_n)
        stacked_B.append(B_tr_n)
        if (idx_i + 1) % 6 == 0 or idx_i + 1 == len(sorted_items):
            print(f"[Gate 3] Fitted per-layer Procrustes {idx_i + 1}/{len(sorted_items)}", flush=True)

    global_map = fitter(torch.cat(stacked_A, dim=0), torch.cat(stacked_B, dim=0))
    print("[Gate 3] Fitted global Procrustes map.", flush=True)

    metrics = []
    drift_scores: List[Tuple[int, int, float]] = []
    sorted_layers = sorted(layer_map.keys())
    for idx, la in enumerate(sorted_layers):
        lb = layer_map[la]
        A_va_n = prep(states_A_va[la])
        B_va_n = prep(states_B_va[lb])

        cos_local = mean_cosine_sim(B_va_n, per_layer_fixed[la].forward_A_to_B(A_va_n))
        cos_global = mean_cosine_sim(B_va_n, global_map.forward_A_to_B(A_va_n))
        r2_affine = explained_variance_r2(
            states_B_va[lb], per_layer_affine[la].forward_A_to_B(states_A_va[la])
        )

        metrics.append(
            {
                "layer_A": la,
                "layer_B": lb,
                "cos_local_fixed": round(cos_local, 4),
                "cos_global_fixed": round(cos_global, 4),
                "r2_local_affine": round(r2_affine, 4),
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

    # Middle 60% layers summary (matching Gate 3 Verdict Matrix)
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

    return {
        "global_map": global_map,
        "per_layer_fixed": per_layer_fixed,
        "per_layer_affine": per_layer_affine,
        "layer_metrics": metrics,
        "depth_drift": drift_scores,
        "mean_global_cos": round(sum(m["cos_global_fixed"] for m in metrics) / max(n_m, 1), 4),
        "mean_local_cos": round(sum(m["cos_local_fixed"] for m in metrics) / max(n_m, 1), 4),
        "middle60_global_cos": round(mid_global_cos, 4),
        "middle60_local_cos": round(mid_local_cos, 4),
        "mean_drift": round(sum(x[2] for x in drift_scores) / max(len(drift_scores), 1), 4),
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
    state_a = {k: v.detach().cpu().float() for k, v in model_a.state_dict().items()}
    state_b = {k: v.detach().cpu().float() for k, v in model_b.state_dict().items()}
    assert state_a.keys() == state_b.keys(), "LMC requires identical state_dict keys."

    probe = copy.deepcopy(model_a)
    probe.eval()
    device = model_a.device
    orig_dtypes = {k: v.dtype for k, v in model_a.state_dict().items()}

    ts = [i / max(num_steps - 1, 1) for i in range(num_steps)]
    losses: List[float] = []
    for t in ts:
        blended = {
            k: ((1.0 - t) * state_a[k] + t * state_b[k]).to(device=device, dtype=orig_dtypes[k])
            for k in state_a
        }
        probe.load_state_dict(blended, strict=True)
        chunk_losses = []
        for chunk in eval_chunks:
            inp = chunk.to(device)
            loss = probe(input_ids=inp, labels=inp, use_cache=False).loss
            chunk_losses.append(loss.item())
        losses.append(sum(chunk_losses) / max(len(chunk_losses), 1))

    endpoint_avg = 0.5 * (losses[0] + losses[-1])
    peak_loss = max(losses)
    barrier = peak_loss - endpoint_avg
    del probe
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
        "per_layer_fixed": {int(k): v.to_state_dict() for k, v in diagnostics["per_layer_fixed"].items()},
        "per_layer_affine": {int(k): v.to_state_dict() for k, v in diagnostics["per_layer_affine"].items()},
    }
    if plasmid_diagnostics is not None:
        payload["post_attn_global_map"] = plasmid_diagnostics["global_map"].to_state_dict()
        payload["post_attn_per_layer_fixed"] = {
            int(k): v.to_state_dict() for k, v in plasmid_diagnostics["per_layer_fixed"].items()
        }
        payload["post_attn_per_layer_affine"] = {
            int(k): v.to_state_dict() for k, v in plasmid_diagnostics["per_layer_affine"].items()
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
    if "post_attn_per_layer_affine" in raw:
        result["post_attn_global_map"] = ProcrustesMap.from_state_dict(raw["post_attn_global_map"])
        result["post_attn_per_layer_fixed"] = {
            int(k): ProcrustesMap.from_state_dict(v)
            for k, v in raw["post_attn_per_layer_fixed"].items()
        }
        result["post_attn_per_layer_affine"] = {
            int(k): ProcrustesMap.from_state_dict(v)
            for k, v in raw["post_attn_per_layer_affine"].items()
        }
    return result
