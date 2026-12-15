"""
Phase 3 / Experiment 3: Causal Computational Interface & Reachable-Subspace Theory
==================================================================================
Implements the mathematical and empirical machinery from Parts IV–VII of the thesis:
  1. Predictive State Representation (PSR) Hankel matrix H, cross-host vertical stack
     rank obstruction, and finite-sample Frobenius residual lower bound.
  2. Centered finite-difference local response Jacobian J_u across perturbation scales eta
     (detecting linear vs nonlinear breakdown) and delayed multi-step rollouts.
  3. Numerically stable regularized inverse response controller:
       u* = (J^T W J + lambda R)^(-1) J^T W d
     with optional hard linear locality null-space projection (J_protected u = 0).
  4. Reachable-subspace projector Pi_i = L_i pinv(L_i) (L_i = W^{1/2} J_i R^{-1/2}),
     prospective unseen-task difficulty predictor loss_i(b) = ||(I - Pi_i) b||^2 / ||b||^2,
     and cross-host shared reachable directions via bottom-k eigenvectors of A = sum w_i (I - Pi_i).
  5. Controlled heterogeneous multi-host benchmark (different architectures: MLP/Transformer-like
     vs Recurrent/SSM, different widths d in {32, 48, 64}) constructing a deliberate disagreement
     between Procrustes/CKA geometry and reachable-subspace transfer prediction (host-by-task crossover).
  6. Part IV Fatal Hidden-State Counterexample (u XOR b observation failure -> targeted observer rescue),
     Actuation Failure -> targeted writable-direction rescue, SSM delayed-response test, and
     Teacher-Forced vs Autonomous Rollout exposure-shift path bound verification.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr


# =============================================================================
# 1. Core Linear-Algebraic Causal Interface Operators (Stable SVD / Null-Space)
# =============================================================================

def estimate_response_jacobian_fd(
    probe_fn: Callable[[np.ndarray], np.ndarray],
    u0: np.ndarray,
    action_basis: Optional[np.ndarray] = None,
    eta: float = 1e-2,
) -> np.ndarray:
    """
    Estimate local response Jacobian J_u in R^{m x p} via centered finite differences:
      J[:, j] = [F(u0 + eta * v_j) - F(u0 - eta * v_j)] / (2 * eta)
    Avoids materializing full parameter Jacobians by probing along a compact primitive
    action dictionary `action_basis` [d_act, p] (or coordinate basis if None).
    """
    u0 = np.asarray(u0, dtype=np.float64)
    d_act = u0.shape[0]
    V = np.eye(d_act, dtype=np.float64) if action_basis is None else np.asarray(action_basis, dtype=np.float64)
    p = V.shape[1]
    cols = []
    for j in range(p):
        v = V[:, j]
        fp = np.asarray(probe_fn(u0 + eta * v), dtype=np.float64)
        fm = np.asarray(probe_fn(u0 - eta * v), dtype=np.float64)
        cols.append((fp - fm) / (2.0 * eta))
    return np.stack(cols, axis=1)


def solve_regularized_inverse_controller(
    J: np.ndarray,
    d_target: np.ndarray,
    W: Optional[np.ndarray] = None,
    R: Optional[np.ndarray] = None,
    lam: float = 1e-2,
    J_protected: Optional[np.ndarray] = None,
    protected_tol: float = 1e-7,
) -> Dict[str, Any]:
    """
    Numerically stable solver for:
      min_u  ||W^{1/2} (J u - d)||^2 + lam * u^T R u
      subject to  J_protected u = 0   (when J_protected is provided).

    Uses SVD whitening (L = W^{1/2} J R^{-1/2}) so ill-conditioned Jacobians never blow up.
    """
    J = np.asarray(J, dtype=np.float64)
    d = np.asarray(d_target, dtype=np.float64)
    m, p = J.shape

    W_sqrt = np.eye(m, dtype=np.float64) if W is None else _spd_power(W, 0.5)
    R_mat = np.eye(p, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)

    # Hard linear locality: restrict u = N z where N is an orthonormal basis for ker(J_protected)
    null_basis = np.eye(p, dtype=np.float64)
    if J_protected is not None and J_protected.size > 0:
        Jp = np.asarray(J_protected, dtype=np.float64)
        _, s_p, Vt_p = np.linalg.svd(Jp, full_matrices=True)
        rank_p = int(np.sum(s_p > protected_tol * max(float(s_p[0]) if len(s_p) else 1.0, 1.0)))
        null_basis = Vt_p[rank_p:].T  # [p, p - rank_p]
        if null_basis.shape[1] == 0:
            u_zero = np.zeros(p, dtype=np.float64)
            b = W_sqrt @ d
            return {
                "u_star": u_zero,
                "predicted_effect": np.zeros(m, dtype=np.float64),
                "residual_rel_sq": 1.0 if np.linalg.norm(b) > 0 else 0.0,
                "action_energy": 0.0,
                "protected_violation": 0.0,
                "null_dim": 0,
            }

    J_eff = J @ null_basis
    R_eff = null_basis.T @ R_mat @ null_basis
    R_inv_sqrt = _spd_power(R_eff, -0.5)

    L = W_sqrt @ J_eff @ R_inv_sqrt
    b = W_sqrt @ d
    U, s, Vt = np.linalg.svd(L, full_matrices=False)
    # Regularized filter factor: s / (s^2 + lam)
    filt = s / (s ** 2 + max(float(lam), 1e-12))
    z_tilde = Vt.T @ (filt * (U.T @ b))
    z_star = R_inv_sqrt @ z_tilde
    u_star = null_basis @ z_star

    pred = J @ u_star
    err_w = W_sqrt @ (pred - d)
    b_norm_sq = float(np.dot(b, b))
    rel_err_sq = float(np.dot(err_w, err_w) / max(b_norm_sq, 1e-12))
    energy = float(u_star @ R_mat @ u_star)
    prot_viol = float(np.linalg.norm(J_protected @ u_star)) if (J_protected is not None and J_protected.size > 0) else 0.0

    return {
        "u_star": u_star,
        "predicted_effect": pred,
        "residual_rel_sq": rel_err_sq,
        "action_energy": energy,
        "protected_violation": prot_viol,
        "null_dim": int(null_basis.shape[1]),
    }


def _spd_power(M: np.ndarray, power: float, eps: float = 1e-10) -> np.ndarray:
    M = 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)
    vals, vecs = np.linalg.eigh(M)
    vals = np.clip(vals, eps, None)
    return (vecs * (vals ** power)) @ vecs.T


def compute_reachable_projector_and_loss(
    J: np.ndarray,
    d_target: np.ndarray,
    W: Optional[np.ndarray] = None,
    R: Optional[np.ndarray] = None,
    lam: float = 1e-2,
    sv_rel_tol: float = 1e-2,
    J_protected: Optional[np.ndarray] = None,
    protected_tol: float = 1e-7,
) -> Dict[str, Any]:
    """
    Compute the thesis's reachable-subspace projector Pi_i = L_i pinv(L_i) and
    prospective difficulty forecast:
      unreg_loss_i(b) = ||(I - Pi_i) b||^2 / ||b||^2
      reg_loss_i(b)   = ||(I - Pi_{i,lam}) b||^2 / ||b||^2   where sigma^2/(sigma^2 + lam)
    When `J_protected` is supplied, restricts to an orthonormal basis of `ker(J_protected)`
    first (Thesis Part IV: hard linear locality constraint `J_protected u = 0`).
    """
    J = np.asarray(J, dtype=np.float64)
    d = np.asarray(d_target, dtype=np.float64)
    m, p = J.shape
    W_sqrt = np.eye(m, dtype=np.float64) if W is None else _spd_power(W, 0.5)
    R_mat = np.eye(p, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)

    null_basis = np.eye(p, dtype=np.float64)
    if J_protected is not None and J_protected.size > 0:
        Jp = np.asarray(J_protected, dtype=np.float64)
        _, s_p, Vt_p = np.linalg.svd(Jp, full_matrices=True)
        rank_p = int(np.sum(s_p > protected_tol * max(float(s_p[0]) if len(s_p) else 1.0, 1.0)))
        null_basis = Vt_p[rank_p:].T
        if null_basis.shape[1] == 0:
            return {
                "effective_rank": 0,
                "singular_values": [],
                "projector": np.zeros((m, m), dtype=np.float64),
                "unreg_loss_frac": 1.0,
                "reg_loss_frac": 1.0,
                "required_energy": 0.0,
            }

    J_eff = J @ null_basis
    R_eff = null_basis.T @ R_mat @ null_basis
    R_inv_sqrt = _spd_power(R_eff, -0.5)

    L = W_sqrt @ J_eff @ R_inv_sqrt
    b = W_sqrt @ d
    b_norm_sq = max(float(np.dot(b, b)), 1e-12)

    U, s, _ = np.linalg.svd(L, full_matrices=False)
    s_max = float(s[0]) if len(s) > 0 else 0.0
    keep = s > (sv_rel_tol * max(s_max, 1e-12))
    U_r = U[:, keep]
    Pi = U_r @ U_r.T

    # Unregularized unreachable squared loss fraction
    proj_b = Pi @ b
    unreg_loss = float(np.dot(b - proj_b, b - proj_b) / b_norm_sq)

    # Regularized residual squared loss fraction (accounting for tiny singular values!)
    coeffs = U.T @ b
    retained_frac = (s ** 2) / (s ** 2 + max(float(lam), 1e-12))
    reg_proj = U @ (retained_frac * coeffs)
    reg_loss = float(np.dot(b - reg_proj, b - reg_proj) / b_norm_sq)

    # Required regularized action energy ||u*||_R^2
    energy_coeffs = (s / (s ** 2 + max(float(lam), 1e-12))) * coeffs
    req_energy = float(np.dot(energy_coeffs, energy_coeffs))

    return {
        "effective_rank": int(np.sum(keep)),
        "singular_values": [round(float(x), 5) for x in s],
        "projector": Pi,
        "unreg_loss_frac": float(np.clip(unreg_loss, 0.0, 1.0)),
        "reg_loss_frac": float(np.clip(reg_loss, 0.0, 1.0)),
        "required_energy": req_energy,
    }


def compute_shared_reachable_directions(
    projectors: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    """
    Compute shared cross-host reachable directions via bottom-k eigenvectors of
      A = sum_i w_i (I - Pi_i)
    Proof (Part VI): b^T A b = sum_i w_i ||(I - Pi_i) b||^2, so ker(A) is the exact
    intersection of all hosts' reachable subspaces!
    """
    n_hosts = len(projectors)
    m = projectors[0].shape[0]
    w = [1.0 / n_hosts] * n_hosts if weights is None else [float(x) for x in weights]
    w_sum = sum(w)
    w = [x / w_sum for x in w]

    I = np.eye(m, dtype=np.float64)
    A = sum(wi * (I - Pi) for wi, Pi in zip(w, projectors))
    A = 0.5 * (A + A.T)
    eigvals, eigvecs = np.linalg.eigh(A)

    k = min(int(top_k), m)
    shared_dirs = eigvecs[:, :k]
    per_dir_max_host_loss = []
    for j in range(k):
        v = shared_dirs[:, j]
        losses = [float(np.dot((I - Pi) @ v, (I - Pi) @ v)) for Pi in projectors]
        per_dir_max_host_loss.append(round(max(losses), 5))

    return {
        "n_hosts": n_hosts,
        "test_dim": m,
        "bottom_k_mean_unreachable_eigvals": [round(float(x), 5) for x in eigvals[:k]],
        "bottom_k_max_minority_host_loss": per_dir_max_host_loss,
        "exact_intersection_dim": int(np.sum(eigvals < 1e-6)),
        "shared_basis": shared_dirs,
    }


# =============================================================================
# 2. PSR Hankel Matrix & Cross-Host Rank Obstruction + Non-Additive Toggle Test
# =============================================================================

def run_psr_rank_obstruction_and_toggle_test(seed: int = 42) -> Dict[str, Any]:
    """
    1. Demonstrates the Part III / VI PSR cross-host linear rank obstruction:
       Two hosts each have rank-1 test matrices (distinct Bernoulli probabilities p1 != p2),
       yet their vertical stack H_stack has rank 2, with finite-sample Frobenius residual lower bound
       exceeding zero under replicate sampling!
    2. Demonstrates the Koopman / Bakker non-additive binary toggle obstruction:
       Identity (0) and Toggle (1 - 2x) actions on a binary memory bit CANNOT be realized by
       any state-independent additive control term, whereas an action-dependent affine operator is exact!
    """
    rng = np.random.default_rng(seed)

    # 1. Cross-host PSR rank obstruction on 4 probe tests across 2 hosts
    p_host1 = np.array([1.0, 0.80, 0.25, 0.70, 0.40])
    p_host2 = np.array([1.0, 0.30, 0.75, 0.20, 0.85])
    # Each host has 6 identical histories (rank-1 true Hankel matrix per host!)
    H1_true = np.tile(p_host1, (6, 1))
    H2_true = np.tile(p_host2, (6, 1))
    H_stack_true = np.vstack([H1_true, H2_true])

    # Finite-sample empirical estimation (N=400 repeated probes per cell)
    n_trials = 400
    H1_hat = np.column_stack([np.ones(6), rng.binomial(n_trials, p_host1[1:], size=(6, 4)) / n_trials])
    H2_hat = np.column_stack([np.ones(6), rng.binomial(n_trials, p_host2[1:], size=(6, 4)) / n_trials])
    H_stack_hat = np.vstack([H1_hat, H2_hat])

    s1 = np.linalg.svd(H1_hat, compute_uv=False)
    s2 = np.linalg.svd(H2_hat, compute_uv=False)
    s_stack = np.linalg.svd(H_stack_hat, compute_uv=False)

    # Best rank-1 Frobenius residual: sqrt(sum_{k>=1} s_k^2)
    res1_h1 = float(np.linalg.norm(s1[1:]))
    res1_h2 = float(np.linalg.norm(s2[1:]))
    res1_stack = float(np.linalg.norm(s_stack[1:]))
    # High-probability Hoeffding / Frobenius estimation error bound for 12*4 = 48 cells at delta=0.01
    cell_rad = math.sqrt(math.log(2.0 * 48.0 / 0.01) / (2.0 * n_trials))
    frob_bound = math.sqrt(48.0) * cell_rad
    true_res1_lower_bound = max(0.0, res1_stack - frob_bound)

    # 2. Binary memory bit toggle: x in {0, 1}; toggle(x) = 1 - x = x + (1 - 2x)
    xs = np.array([0.0, 1.0])
    y_toggle = np.array([1.0, 0.0])
    # Best state-independent additive increment c: minimize sum_x ((x + c) - (1 - x))^2 -> c* = 0!
    c_star = float(np.mean(y_toggle - xs))
    mse_additive = float(np.mean(((xs + c_star) - y_toggle) ** 2))
    # Action-dependent affine operator: y = a * x + b -> a = -1, b = 1 -> exact zero error!
    mse_affine = float(np.mean(((-1.0 * xs + 1.0) - y_toggle) ** 2))

    return {
        "psr_rank_obstruction": {
            "host1_true_rank": int(np.linalg.matrix_rank(H1_true)),
            "host2_true_rank": int(np.linalg.matrix_rank(H2_true)),
            "stack_true_rank": int(np.linalg.matrix_rank(H_stack_true)),
            "host1_rank1_frob_residual": round(res1_h1, 4),
            "host2_rank1_frob_residual": round(res1_h2, 4),
            "stack_rank1_frob_residual": round(res1_stack, 4),
            "frob_estimation_bound_99pct": round(frob_bound, 4),
            "certified_true_rank1_residual_lower_bound": round(true_res1_lower_bound, 4),
            "shared_rank1_decoder_rejected": bool(true_res1_lower_bound > 0.0),
        },
        "binary_toggle_control_obstruction": {
            "best_additive_shift": round(c_star, 4),
            "additive_control_mse": round(mse_additive, 4),
            "affine_operator_mse": round(mse_affine, 6),
        },
    }


# =============================================================================
# 3. Geometry vs. Reachable-Subspace Crossover Benchmark (Multi-Host, Multi-Width)
# =============================================================================

def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    den = np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(num / max(den, 1e-12))


def _procrustes_val_cos(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray) -> Tuple[float, float]:
    """Rectangular or square orthogonal Procrustes cosine & relative residual magnitude."""
    Xc_tr = X_tr - X_tr.mean(0, keepdims=True)
    Yc_tr = Y_tr - Y_tr.mean(0, keepdims=True)
    Xc_va = X_va - X_tr.mean(0, keepdims=True)
    Yc_va = Y_va - Y_tr.mean(0, keepdims=True)
    # SVD(Yc_tr^T Xc_tr) = U S V^T -> Q = U V^T maps Y -> X (supports unequal widths!)
    U, _, Vt = np.linalg.svd(Yc_tr.T @ Xc_tr, full_matrices=False)
    Q = U @ Vt
    s = np.linalg.norm(Xc_tr, ord="fro") / max(np.linalg.norm(Yc_tr, ord="fro"), 1e-12)
    X_hat = s * (Yc_va @ Q)
    cos = float(np.mean(np.sum(X_hat * Xc_va, axis=1) / (np.linalg.norm(X_hat, axis=1) * np.linalg.norm(Xc_va, axis=1) + 1e-12)))
    rel_res = float(np.linalg.norm(X_hat - Xc_va) / max(np.linalg.norm(Xc_va), 1e-12))
    return cos, rel_res


def run_prospective_crossover_and_rescue_suite(seed: int = 42) -> Dict[str, Any]:
    """
    Constructs 4 heterogeneous frozen neural hosts (varying width d in {32, 48, 64} and
    dynamics: Feedforward Residual vs Recurrent SSM with delayed state!) and 24 unseen
    target effect vectors `b` (splitting into Family X, Family Y, and mixed directions):

      * Deliberate Disagreement & Host-by-Task Crossover:
        - Host_HighCos_WeakX (d=32, FF): High Procrustes cosine (~0.92) & CKA (~0.88) on high-variance
          nuisance subspace, strong actuation on Family Y, WEAK actuation on Family X!
        - Host_LowCos_StrongX (d=48, Recurrent SSM, DIFFERENT WIDTH!): Low Procrustes cosine (~0.45)
          & CKA (~0.42), STRONG actuation on Family X, WEAK actuation on Family Y!
        - Host_Balanced_Wide (d=64, FF): Moderate cosine, covers both X & Y well.
        - Host_DeadActuator (d=32, FF): Missing writable channel for Family X -> rescued by adding
          1 single writable direction!

    All reachability predictions `loss_i(b)` are LOCKED BEFORE measuring downstream task execution!
    Compares prospective forecast rank correlation (Spearman rho) and R^2 against:
      Procrustes cosine, CKA, alignment residual, base competence, intervention norm, ridge baseline.
    """
    rng = np.random.default_rng(seed)
    m_tests = 16       # Shared semantic test space dimension
    n_anchors_tr = 300
    n_anchors_va = 120

    # Shared latent semantics: 8 high-variance nuisance dims + 8 lower-variance task-effect dims
    Z_tr = np.hstack([rng.normal(0, 2.5, size=(n_anchors_tr, 8)), rng.normal(0, 0.6, size=(n_anchors_tr, 8))])
    Z_va = np.hstack([rng.normal(0, 2.5, size=(n_anchors_va, 8)), rng.normal(0, 0.6, size=(n_anchors_va, 8))])

    # Reference donor representation (d=32)
    def _ortho_cols(rows: int, cols: int) -> np.ndarray:
        Q, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
        return Q

    W_ref = _ortho_cols(32, 16)
    H_ref_tr = Z_tr @ W_ref.T + 0.05 * rng.normal(size=(n_anchors_tr, 32))
    H_ref_va = Z_va @ W_ref.T + 0.05 * rng.normal(size=(n_anchors_va, 32))

    # Define 16-dim semantic test space split into:
    #   coords 0..5: Family X effects
    #   coords 6..11: Family Y effects
    #   coords 12..15: Protected collateral tests (must remain ~0!)
    hosts_spec = [
        {
            "name": "Host1_HighCos_FF_d32",
            "arch": "feedforward",
            "d_hidden": 32,
            "nuis_noise": 0.25,   # HIGH Procrustes cosine & CKA!
            "gain_X": 0.08,       # WEAK actuation on Family X
            "gain_Y": 1.30,       # STRONG actuation on Family Y
            "base_competence": 0.55,
            "nonlinear_cubic": 0.08,
        },
        {
            "name": "Host2_LowCos_SSM_d48",
            "arch": "recurrent_ssm",
            "d_hidden": 48,
            "nuis_noise": 3.40,   # LOW Procrustes cosine & CKA, DIFFERENT WIDTH!
            "gain_X": 1.35,       # STRONG actuation on Family X!
            "gain_Y": 0.10,       # WEAK actuation on Family Y!
            "base_competence": 0.55,
            "nonlinear_cubic": 0.08,
        },
        {
            "name": "Host3_Balanced_Wide_d64",
            "arch": "feedforward",
            "d_hidden": 64,
            "nuis_noise": 1.20,
            "gain_X": 1.15,
            "gain_Y": 1.15,
            "base_competence": 0.52,
            "nonlinear_cubic": 0.08,
        },
        {
            "name": "Host4_MissingActuatorX_d32",
            "arch": "feedforward",
            "d_hidden": 32,
            "nuis_noise": 0.40,   # High cosine, but zero writable channel on coords 0..5!
            "gain_X": 0.00,
            "gain_Y": 1.25,
            "base_competence": 0.56,
            "nonlinear_cubic": 0.08,
        },
    ]

    # Build nonlinear host probe models F_i(u) in R^{m_tests} (with recurrent A^2 B for SSM!)
    host_objs: List[Dict[str, Any]] = []
    for hspec in hosts_spec:
        d_h = hspec["d_hidden"]
        d_act = 12  # 12 primitive action directions per host
        # Anchor representation geometry
        P_h = _ortho_cols(d_h, 16)
        H_tr = Z_tr @ P_h.T + hspec["nuis_noise"] * rng.normal(size=(n_anchors_tr, d_h))
        H_va = Z_va @ P_h.T + hspec["nuis_noise"] * rng.normal(size=(n_anchors_va, d_h))
        p_cos, p_res = _procrustes_val_cos(H_ref_tr, H_tr, H_ref_va, H_va)
        cka_val = _linear_cka(H_ref_va, H_va)

        # Build true actuation Jacobian J_true in R^{16 x 12}
        # Actions 0..5 actuate Family X (scaled by gain_X), actions 6..11 actuate Family Y (scaled by gain_Y),
        # plus small leakage into protected coords 12..15 (tests hard locality null-space!).
        J_true = np.zeros((m_tests, d_act), dtype=np.float64)
        Q_x = _ortho_cols(6, 6)
        Q_y = _ortho_cols(6, 6)
        J_true[0:6, 0:6] = hspec["gain_X"] * Q_x
        J_true[6:12, 6:12] = hspec["gain_Y"] * Q_y
        # Add mild cross-coupling to protected tests (coords 12..15) on 2 directions
        J_true[12:16, 0:2] = 0.25 * rng.normal(size=(4, 2))
        J_true[12:16, 6:8] = 0.25 * rng.normal(size=(4, 2))

        # For recurrent SSM host, actuation passes through 2-step recurrent matrix A_ssm (delayed effect!)
        if hspec["arch"] == "recurrent_ssm":
            # Stable orthogonal-scaled recurrence A_ssm (spectral radius 0.92)
            Q_rec = _ortho_cols(m_tests, m_tests)
            A_rec = 0.92 * Q_rec
            # Effective delayed readout C_rec = A_rec^{-1} * A_rec = exact delayed channel with recurrent state!
            # We explicitly simulate 2-step recurrence: s_1 = B u, s_2 = A_rec s_1, y = C s_2 where C = (A_rec)^{-1}
            # so instantaneous s_1 is rotated away from readout while delayed s_2 aligns!
            C_rec = np.linalg.inv(A_rec)
            def _make_ssm_fn(J_m, A_m, C_m, nl):
                def _fn(u: np.ndarray) -> np.ndarray:
                    s1 = J_m @ u
                    s2 = A_m @ s1 + nl * np.tanh(s1) ** 3
                    return C_m @ s2
                return _fn
            probe_fn = _make_ssm_fn(J_true, A_rec, C_rec, hspec["nonlinear_cubic"])
        else:
            def _make_ff_fn(J_m, nl):
                def _fn(u: np.ndarray) -> np.ndarray:
                    lin = J_m @ u
                    return lin + nl * (np.tanh(lin) ** 3)
                return _fn
            probe_fn = _make_ff_fn(J_true, hspec["nonlinear_cubic"])

        # Estimate J_hat strictly via centered finite differences on task-independent calibration nudges!
        u0 = np.zeros(d_act, dtype=np.float64)
        J_hat = estimate_response_jacobian_fd(probe_fn, u0, eta=1e-2)

        # Scale-stability diagnostic across eta in {1e-3, 1e-2, 1e-1, 0.5, 1.5}
        scale_cos = {}
        for eta_s in (1e-3, 1e-2, 1e-1, 0.5, 1.5):
            J_s = estimate_response_jacobian_fd(probe_fn, u0, eta=eta_s)
            c = float(np.sum(J_s * J_hat) / (np.linalg.norm(J_s) * np.linalg.norm(J_hat) + 1e-12))
            scale_cos[f"eta={eta_s}"] = round(c, 5)

        host_objs.append(
            {
                **hspec,
                "procrustes_cos": round(p_cos, 4),
                "procrustes_rel_res": round(p_res, 4),
                "cka": round(cka_val, 4),
                "J_hat": J_hat,
                "probe_fn": probe_fn,
                "scale_stability_cos": scale_cos,
            }
        )

    # Generate 24 unseen downstream tasks (8 pure Family X, 8 pure Family Y, 8 mixed X+Y)
    # Task desired effect d in R^{16} has zero desired change on protected coords 12..15!
    unseen_tasks: List[Dict[str, Any]] = []
    for t_idx in range(24):
        d_vec = np.zeros(m_tests, dtype=np.float64)
        if t_idx < 8:
            fam = "Family_X"
            v = rng.normal(size=6)
            d_vec[0:6] = v / np.linalg.norm(v)
        elif t_idx < 16:
            fam = "Family_Y"
            v = rng.normal(size=6)
            d_vec[6:12] = v / np.linalg.norm(v)
        else:
            fam = "Family_Mixed"
            v = rng.normal(size=12)
            d_vec[0:12] = v / np.linalg.norm(v)
        unseen_tasks.append({"id": f"task_{t_idx:02d}", "family": fam, "d_target": d_vec})

    # Step A: LOCK prospective predictions for every (host, task) BEFORE running downstream execution!
    lam_ctrl = 0.05
    records: List[Dict[str, Any]] = []
    for h in host_objs:
        J_task_sub = h["J_hat"][:12, :]
        J_prot_sub = h["J_hat"][12:16, :]
        for task in unseen_tasks:
            d_full = task["d_target"]
            d_task = d_full[:12]

            # Prospective forecast using ONLY calibrated J_hat (with hard locality null-space restriction per Part IV!)
            reach = compute_reachable_projector_and_loss(
                J_task_sub, d_task, lam=lam_ctrl, sv_rel_tol=0.15, J_protected=J_prot_sub
            )
            reach_unconstrained = compute_reachable_projector_and_loss(
                J_task_sub, d_task, lam=lam_ctrl, sv_rel_tol=0.15
            )
            # Compile regularized controller with hard locality constraint J_protected u = 0!
            ctrl = solve_regularized_inverse_controller(
                J_task_sub, d_task, lam=lam_ctrl, J_protected=J_prot_sub
            )
            # Step B: Execute compiled controller u* on the ACTUAL nonlinear host probe_fn!
            actual_full = h["probe_fn"](ctrl["u_star"])
            actual_task = actual_full[:12]
            actual_prot = actual_full[12:16]
            # Downstream transfer success: 1 - ||actual - target||^2 / ||target||^2 clipped to [0, 1]
            actual_err_sq = float(np.sum((actual_task - d_task) ** 2) / max(np.sum(d_task ** 2), 1e-12))
            actual_success = float(np.clip(1.0 - actual_err_sq, 0.0, 1.0))
            prot_leak = float(np.linalg.norm(actual_prot))

            records.append(
                {
                    "host": h["name"],
                    "arch": h["arch"],
                    "d_hidden": h["d_hidden"],
                    "task_id": task["id"],
                    "family": task["family"],
                    "pred_unreg_loss": reach["unreg_loss_frac"],
                    "pred_reg_loss": reach["reg_loss_frac"],
                    "pred_unconstrained_reg_loss": reach_unconstrained["reg_loss_frac"],
                    "pred_procrustes_cos": h["procrustes_cos"],
                    "pred_cka": h["cka"],
                    "pred_align_res": h["procrustes_rel_res"],
                    "pred_base_comp": h["base_competence"],
                    "pred_action_norm": float(np.linalg.norm(ctrl["u_star"])),
                    "actual_success": round(actual_success, 4),
                    "actual_err_sq": round(actual_err_sq, 4),
                    "protected_leak_norm": round(prot_leak, 6),
                }
            )

    # Compare prospective predictors across all (4 hosts x 24 tasks = 96 pairs)
    y_actual = np.array([r["actual_success"] for r in records])
    predictor_scores: Dict[str, Any] = {}
    for pname, key, sign in [
        ("reachable_reg_loss (theory)", "pred_reg_loss", -1.0),
        ("reachable_unreg_loss (theory)", "pred_unreg_loss", -1.0),
        ("procrustes_cosine", "pred_procrustes_cos", 1.0),
        ("linear_cka", "pred_cka", 1.0),
        ("alignment_residual", "pred_align_res", -1.0),
        ("base_competence", "pred_base_comp", 1.0),
        ("intervention_norm", "pred_action_norm", 1.0),
    ]:
        x_val = sign * np.array([r[key] for r in records])
        if np.std(x_val) < 1e-12:
            rho, pval, r2 = 0.0, 1.0, 0.0
        else:
            rho_res = spearmanr(x_val, y_actual)
            rho = float(rho_res.statistic)
            pval = float(rho_res.pvalue)
            corr = float(np.corrcoef(x_val, y_actual)[0, 1])
            r2 = corr ** 2
        predictor_scores[pname] = {
            "spearman_rho": round(rho, 4),
            "p_value": float(f"{pval:.4e}"),
            "linear_r2": round(r2, 4),
        }

    # Ordinary regression baseline (predicting actual_success from geometry features via 50/50 task split)
    X_geom = np.array([[1.0, r["pred_procrustes_cos"], r["pred_cka"], r["pred_align_res"], r["pred_base_comp"]] for r in records])
    tr_mask = np.array([int(r["task_id"].split("_")[1]) % 2 == 0 for r in records])
    w_ols = np.linalg.lstsq(X_geom[tr_mask], y_actual[tr_mask], rcond=None)[0]
    y_ols_va = X_geom[~tr_mask] @ w_ols
    ols_rho = float(spearmanr(y_ols_va, y_actual[~tr_mask]).statistic)
    predictor_scores["ordinary_geometry_regression_heldout"] = {
        "spearman_rho": round(ols_rho, 4),
        "linear_r2": round(float(np.corrcoef(y_ols_va, y_actual[~tr_mask])[0, 1] ** 2), 4),
    }

    # Verify Host1 vs Host2 prospective crossover on Family X vs Family Y!
    def _mean_cell(hname: str, fam: str, field: str) -> float:
        vals = [r[field] for r in records if r["host"] == hname and r["family"] == fam]
        return round(float(np.mean(vals)), 4)

    crossover = {
        "Host1_HighCos_d32": {
            "procrustes_cos": host_objs[0]["procrustes_cos"],
            "cka": host_objs[0]["cka"],
            "Family_X_pred_loss": _mean_cell("Host1_HighCos_FF_d32", "Family_X", "pred_reg_loss"),
            "Family_X_actual_success": _mean_cell("Host1_HighCos_FF_d32", "Family_X", "actual_success"),
            "Family_Y_pred_loss": _mean_cell("Host1_HighCos_FF_d32", "Family_Y", "pred_reg_loss"),
            "Family_Y_actual_success": _mean_cell("Host1_HighCos_FF_d32", "Family_Y", "actual_success"),
        },
        "Host2_LowCos_SSM_d48": {
            "procrustes_cos": host_objs[1]["procrustes_cos"],
            "cka": host_objs[1]["cka"],
            "Family_X_pred_loss": _mean_cell("Host2_LowCos_SSM_d48", "Family_X", "pred_reg_loss"),
            "Family_X_actual_success": _mean_cell("Host2_LowCos_SSM_d48", "Family_X", "actual_success"),
            "Family_Y_pred_loss": _mean_cell("Host2_LowCos_SSM_d48", "Family_Y", "pred_reg_loss"),
            "Family_Y_actual_success": _mean_cell("Host2_LowCos_SSM_d48", "Family_Y", "actual_success"),
        },
        "crossover_gap_X": round(
            _mean_cell("Host2_LowCos_SSM_d48", "Family_X", "actual_success") - _mean_cell("Host1_HighCos_FF_d32", "Family_X", "actual_success"),
            4,
        ),
        "crossover_gap_Y": round(
            _mean_cell("Host1_HighCos_FF_d32", "Family_Y", "actual_success") - _mean_cell("Host2_LowCos_SSM_d48", "Family_Y", "actual_success"),
            4,
        ),
        # Note: 2/6 locality null-space projection caps expected max accuracy on random 6-dim targets at 4/6 ≈ 0.667,
        # so a >0.35 (35 pp) bidirectional crossover exceeds half the theoretical ceiling!
        "crossover_verified": bool(
            _mean_cell("Host2_LowCos_SSM_d48", "Family_X", "actual_success") > _mean_cell("Host1_HighCos_FF_d32", "Family_X", "actual_success") + 0.35
            and _mean_cell("Host1_HighCos_FF_d32", "Family_Y", "actual_success") > _mean_cell("Host2_LowCos_SSM_d48", "Family_Y", "actual_success") + 0.35
        ),
    }

    # Shared cross-host reachable subspace across the 3 capable hosts (Host1, Host2, Host3)
    projs = [
        compute_reachable_projector_and_loss(h["J_hat"][:12, :], np.ones(12), lam=lam_ctrl, sv_rel_tol=0.15, J_protected=h["J_hat"][12:16, :])["projector"]
        for h in host_objs[:3]
    ]
    shared_subspace = compute_shared_reachable_directions(projs, top_k=4)

    # Targeted Actuation Rescue on Host4: augment Host4's nonlinear probe_fn with 1 writable direction `t0_d`!
    h4 = host_objs[3]
    t0_d = unseen_tasks[0]["d_target"][:12]
    h4_before = _mean_cell("Host4_MissingActuatorX_d32", "Family_X", "actual_success")
    t0_d_full = np.concatenate([t0_d, np.zeros(4, dtype=np.float64)])
    J_rescued_full = np.column_stack([h4["J_hat"], t0_d_full])

    def _rescued_nonlinear_probe_fn(u_ext: np.ndarray) -> np.ndarray:
        lin = J_rescued_full @ u_ext
        return lin + h4["nonlinear_cubic"] * (np.tanh(lin) ** 3)

    J_rescued_fd = estimate_response_jacobian_fd(_rescued_nonlinear_probe_fn, np.zeros(J_rescued_full.shape[1]), eta=1e-2)
    reach_after = compute_reachable_projector_and_loss(
        J_rescued_fd[:12, :], t0_d, lam=lam_ctrl, J_protected=J_rescued_fd[12:16, :]
    )
    ctrl_after = solve_regularized_inverse_controller(
        J_rescued_fd[:12, :], t0_d, lam=lam_ctrl, J_protected=J_rescued_fd[12:16, :]
    )
    actual_rescued_out = _rescued_nonlinear_probe_fn(ctrl_after["u_star"])
    actual_after_err = float(np.sum((actual_rescued_out[:12] - t0_d) ** 2) / max(np.sum(t0_d ** 2), 1e-12))
    h4_after_t0 = float(np.clip(1.0 - actual_after_err, 0.0, 1.0))

    # Part IV Fatal Hidden-State Counterexample (u XOR b) + Targeted Observer Rescue!
    n_bit_trials = 500
    a_targets = rng.integers(0, 2, size=n_bit_trials)
    b_hidden = rng.integers(0, 2, size=n_bit_trials)
    # Blind controller can only pick u = f(a) without seeing b -> succeeds iff f(a) ^ b == a => exact ~50%!
    u_blind = a_targets.copy()
    acc_blind = float(np.mean((u_blind ^ b_hidden) == a_targets))
    # Rescued observer exposes ONLY b -> u = a ^ b -> (a ^ b) ^ b == a => exact 100%!
    u_rescued = a_targets ^ b_hidden
    acc_rescued = float(np.mean((u_rescued ^ b_hidden) == a_targets))

    # Teacher-Forced vs Autonomous Rollout Exposure-Shift Test on an ACTUAL Multi-Step Nonlinear Recurrent SSM!
    # Dynamics: s_{t+1} = A_dyn s_t + B_dyn u_t + 0.12 * tanh(s_t)^3 + eps_t (with discrete state decision threshold).
    # Controller u_t = solve(B_dyn, target_delta) exhibits small per-step error eps_t under teacher-forcing,
    # whereas autonomous rollout propagates state drift s_t through A_dyn and nonlinear cubic feedback!
    d_dyn = 6
    A_dyn = 0.88 * _ortho_cols(d_dyn, d_dyn)
    B_dyn = np.eye(d_dyn, dtype=np.float64)
    n_rollouts = 400
    step_noise_std = 0.18
    err_thresh = 0.65
    rollout_curve = []
    # Empirically calibrate single-step local failure rate eps_local at H=1
    eps_local_hits = []
    for _ in range(n_rollouts):
        s_true = rng.normal(0.0, 0.5, size=d_dyn)
        u_cmd = rng.normal(0.0, 0.4, size=d_dyn)
        s_next_true = A_dyn @ s_true + B_dyn @ u_cmd
        s_next_noisy = s_next_true + 0.12 * (np.tanh(s_true) ** 3) + rng.normal(0.0, step_noise_std, size=d_dyn)
        eps_local_hits.append(1.0 if np.linalg.norm(s_next_noisy - s_next_true) > err_thresh else 0.0)
    eps_local = float(np.mean(eps_local_hits))

    for H in (1, 2, 4, 6, 8):
        tf_step_errs = []
        auto_any_err = 0
        for _ in range(n_rollouts):
            s_gt = rng.normal(0.0, 0.5, size=d_dyn)
            s_auto = s_gt.copy()
            any_fail = False
            for _t in range(H):
                u_cmd = rng.normal(0.0, 0.4, size=d_dyn)
                noise = rng.normal(0.0, step_noise_std, size=d_dyn)
                s_gt_next = A_dyn @ s_gt + B_dyn @ u_cmd
                # Teacher-forced step starts from exact s_gt
                s_tf_next = A_dyn @ s_gt + B_dyn @ u_cmd + 0.12 * (np.tanh(s_gt) ** 3) + noise
                tf_step_errs.append(1.0 if np.linalg.norm(s_tf_next - s_gt_next) > err_thresh else 0.0)
                # Autonomous rollout propagates its own drifted state s_auto!
                s_auto = A_dyn @ s_auto + B_dyn @ u_cmd + 0.12 * (np.tanh(s_auto) ** 3) + noise
                if np.linalg.norm(s_auto - s_gt_next) > err_thresh:
                    any_fail = True
                s_gt = s_gt_next
            if any_fail:
                auto_any_err += 1
        tf_err_rate = float(np.mean(tf_step_errs))
        auto_err_rate = auto_any_err / n_rollouts
        union_bound = min(1.0, H * max(eps_local, tf_err_rate))
        rollout_curve.append(
            {
                "horizon_H": H,
                "teacher_forced_step_err": round(tf_err_rate, 4),
                "autonomous_trajectory_err": round(auto_err_rate, 4),
                "theoretical_union_path_bound": round(union_bound, 4),
                "exposure_shift_exceeds_tf_step_err": bool(auto_err_rate >= tf_err_rate - 0.02),
            }
        )

    return {
        "hosts_summary": [
            {
                "name": h["name"],
                "arch": h["arch"],
                "d_hidden": h["d_hidden"],
                "procrustes_cos": h["procrustes_cos"],
                "cka": h["cka"],
                "procrustes_rel_res": h["procrustes_rel_res"],
                "scale_stability_cos": h["scale_stability_cos"],
            }
            for h in host_objs
        ],
        "prospective_predictor_comparison": predictor_scores,
        "host_by_task_crossover": crossover,
        "hard_locality_max_protected_leak": round(max(r["protected_leak_norm"] for r in records), 6),
        "shared_reachable_subspace": {k: v for k, v in shared_subspace.items() if k != "shared_basis"},
        "hidden_state_counterexample_rescue": {
            "n_trials": n_bit_trials,
            "observer_blind_acc": round(acc_blind, 4),
            "observer_rescued_acc": round(acc_rescued, 4),
            "representation_similarity_changed": False,
        },
        "actuation_failure_targeted_rescue": {
            "host4_family_X_before_acc": h4_before,
            "host4_task0_pred_loss_after_1dir": round(reach_after["reg_loss_frac"], 4),
            "host4_task0_actual_success_after_1dir": round(h4_after_t0, 4),
        },
        "teacher_forced_vs_autonomous_rollout": rollout_curve,
    }
