from __future__ import annotations

import copy
import dataclasses
import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.canonicalize import apply_global_rotation, fold_rmsnorm_gains
from src.gate4_plasmid import TopKResidualPlasmid


def load_theta_pipeline(
    model_id: str = "weightspacelabs/theta-3B",
    device: str = "cuda",
):
    """
    Loads Weight Space Labs Theta (`wsl-theta`) WeightSpacePipeline.
    Raises a clear installation hint if `wsl-theta` is not installed.
    """
    try:
        from theta import WeightSpacePipeline
    except ImportError as exc:
        raise ImportError(
            "Weight Space Labs Theta (`wsl-theta`) is required for Theta experiments. "
            "Install it with: pip install wsl-theta"
        ) from exc

    pipeline = WeightSpacePipeline.from_pretrained(model_id)
    if hasattr(pipeline, "to"):
        pipeline = pipeline.to(device)
    return pipeline


class PlasmidBankModule(nn.Module):
    """
    Wraps a dict[layer_idx -> TopKResidualPlasmid] into a single torch.nn.Module with clean,
    semantic state-dict keys (for Theta LAPE conditioning).
    """

    def __init__(self, plasmids: Dict[int, TopKResidualPlasmid]):
        super().__init__()
        self.layer_indices = sorted(int(k) for k in plasmids.keys())
        self.layers = nn.ModuleDict(
            {f"layer_{l:02d}": copy.deepcopy(plasmids[l]) for l in self.layer_indices}
        )

    def to_plasmid_dict(self) -> Dict[int, TopKResidualPlasmid]:
        return {l: self.layers[f"layer_{l:02d}"] for l in self.layer_indices}


def _call_with_supported_kwargs(fn: Callable, *args, **kwargs):
    """Passes only keyword arguments supported by `fn`'s signature (handles wsl-theta versions)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = {
        k: v
        for k, v in kwargs.items()
        if v is not None and (accepts_var_kw or k in params)
    }
    return fn(*args, **filtered)


def encode_module(
    pipeline: Any,
    module: nn.Module,
    lape: Optional[Dict[str, torch.Tensor]] = None,
) -> Any:
    """Encode an nn.Module into Theta's latent space with optional custom LAPE."""
    return _call_with_supported_kwargs(pipeline.encode, module, lape=lape)


def decode_module(
    pipeline: Any,
    encoded: Any,
    lape: Optional[Dict[str, torch.Tensor]] = None,
    description: Optional[Any] = None,
) -> Dict[str, torch.Tensor]:
    """Decode a Theta latent back to a PyTorch state_dict with optional LAPE & AdaLN description."""
    decoded = _call_with_supported_kwargs(
        pipeline.decode,
        encoded,
        lape=lape,
        description=description,
    )
    if isinstance(decoded, dict):
        return decoded
    if hasattr(decoded, "state_dict"):
        sd = decoded.state_dict
        return sd() if callable(sd) else sd
    raise TypeError(f"Unexpected Theta decode() return type: {type(decoded).__name__}")


def _extract_latent_tensors(obj: Any) -> List[torch.Tensor]:
    """Recursively extracts float latent tensors from Theta's encoded representation."""
    if isinstance(obj, torch.Tensor):
        return [obj.detach().float().reshape(-1)] if obj.is_floating_point() else []
    for attr in ("latents", "z", "mean", "mu", "tokens", "hidden_states"):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            if val is not None:
                found = _extract_latent_tensors(val)
                if found:
                    return found
    if isinstance(obj, dict):
        out: List[torch.Tensor] = []
        for k in sorted(obj.keys(), key=str):
            out.extend(_extract_latent_tensors(obj[k]))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            out.extend(_extract_latent_tensors(item))
        return out
    if dataclasses.is_dataclass(obj):
        out = []
        for field in dataclasses.fields(obj):
            if field.name in ("metadata", "shapes", "keys", "lape"):
                continue
            out.extend(_extract_latent_tensors(getattr(obj, field.name)))
        return out
    return []


def flatten_encoded_latent(encoded: Any) -> torch.Tensor:
    """Flattens Theta's encoded latent representation into a 1D CPU float32 vector."""
    tensors = _extract_latent_tensors(encoded)
    if not tensors:
        raise ValueError(f"Could not locate floating-point latent tensors in {type(encoded).__name__}.")
    return torch.cat([t.cpu() for t in tensors], dim=0)


def interpolate_encoded(encoded_a: Any, encoded_b: Any, lam: float) -> Any:
    """
    Linearly interpolates two Theta encoded representations: (1 - lam) * a + lam * b.
    Preserves container/dataclass structure for passing directly into `pipeline.decode(...)`.
    """
    if isinstance(encoded_a, torch.Tensor) and isinstance(encoded_b, torch.Tensor):
        if encoded_a.is_floating_point() and encoded_a.shape == encoded_b.shape:
            return (1.0 - lam) * encoded_a + lam * encoded_b.to(encoded_a.device, encoded_a.dtype)
        return encoded_a
    if isinstance(encoded_a, dict) and isinstance(encoded_b, dict):
        return {
            k: interpolate_encoded(encoded_a[k], encoded_b[k], lam) if k in encoded_b else encoded_a[k]
            for k in encoded_a
        }
    if isinstance(encoded_a, list) and isinstance(encoded_b, list):
        return [interpolate_encoded(x, y, lam) for x, y in zip(encoded_a, encoded_b)]
    if isinstance(encoded_a, tuple) and isinstance(encoded_b, tuple):
        return tuple(interpolate_encoded(x, y, lam) for x, y in zip(encoded_a, encoded_b))
    if dataclasses.is_dataclass(encoded_a) and type(encoded_a) is type(encoded_b):
        updates = {}
        for field in dataclasses.fields(encoded_a):
            va = getattr(encoded_a, field.name)
            vb = getattr(encoded_b, field.name)
            if field.name in ("latents", "z", "mean", "mu", "tokens", "hidden_states") or isinstance(
                va, torch.Tensor
            ):
                updates[field.name] = interpolate_encoded(va, vb, lam)
            else:
                updates[field.name] = va
        return dataclasses.replace(encoded_a, **updates)
    # Generic object fallback: clone and interpolate common latent attributes
    cloned = copy.deepcopy(encoded_a)
    for attr in ("latents", "z", "mean", "mu", "tokens", "hidden_states"):
        if hasattr(encoded_a, attr) and hasattr(encoded_b, attr):
            va = getattr(encoded_a, attr)
            vb = getattr(encoded_b, attr)
            if va is not None and vb is not None:
                setattr(cloned, attr, interpolate_encoded(va, vb, lam))
    return cloned


def compute_state_dict_metrics(
    ref_sd: Dict[str, torch.Tensor],
    rec_sd: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    """Compute parameter-wise MSE, relative L2 error, and global cosine similarity."""
    sq_err = 0.0
    ref_sq = 0.0
    rec_sq = 0.0
    dot = 0.0
    n_params = 0
    matched_keys = 0

    for k, v_ref in ref_sd.items():
        if k not in rec_sd or not v_ref.is_floating_point():
            continue
        v_rec = rec_sd[k].detach().float().cpu()
        v_ref_f = v_ref.detach().float().cpu()
        if v_rec.shape != v_ref_f.shape:
            continue
        diff = v_ref_f - v_rec
        sq_err += float(diff.pow(2).sum().item())
        ref_sq += float(v_ref_f.pow(2).sum().item())
        rec_sq += float(v_rec.pow(2).sum().item())
        dot += float((v_ref_f * v_rec).sum().item())
        n_params += v_ref_f.numel()
        matched_keys += 1

    mse = sq_err / max(n_params, 1)
    rel_l2 = (sq_err**0.5) / max(ref_sq**0.5, 1e-12)
    cos = dot / max((ref_sq**0.5) * (rec_sq**0.5), 1e-12)
    return {
        "matched_keys": matched_keys,
        "num_params": n_params,
        "recon_mse": round(mse, 8),
        "relative_l2_error": round(rel_l2, 6),
        "weight_cosine_sim": round(cos, 6),
    }


def compute_latent_distance(enc_a: Any, enc_b: Any) -> Dict[str, float]:
    """Measures L2 distance, normalized L2, and cosine similarity in Theta's latent space."""
    za = flatten_encoded_latent(enc_a)
    zb = flatten_encoded_latent(enc_b)
    n = min(za.numel(), zb.numel())
    za, zb = za[:n], zb[:n]
    diff = za - zb
    l2 = float(diff.norm(p=2).item())
    norm_a = float(za.norm(p=2).item())
    norm_b = float(zb.norm(p=2).item())
    cos = float(torch.nn.functional.cosine_similarity(za.unsqueeze(0), zb.unsqueeze(0)).item())
    return {
        "latent_dim": int(n),
        "latent_l2": round(l2, 6),
        "latent_relative_l2": round(l2 / max(0.5 * (norm_a + norm_b), 1e-12), 6),
        "latent_cosine_sim": round(cos, 6),
    }


def run_theta_symmetry_test(
    pipeline: Any,
    model_a: nn.Module,
    model_b: nn.Module,
    R_global_a_to_b: torch.Tensor,
    description: Optional[str] = None,
    interpolation_alphas: Optional[List[float]] = None,
    eval_state_dict_fn: Optional[Callable[[Dict[str, torch.Tensor]], float]] = None,
    apply_rmsnorm_fold: bool = True,
) -> Dict[str, Any]:
    """
    Gate 3 × Theta Section 2.2 Symmetry Falsification Test:
      1) Encodes Model A and raw Model B in Theta's latent space; measures latent distance,
         reconstruction MSE, and optional linear latent interpolation quality.
      2) Applies exact pre-RMSNorm folding + Gate 3 global orthogonal rotation R^T to map
         Model B into Model A's residual gauge (since R_global maps A -> B, R^T maps B -> A).
      3) Re-encodes canonicalized Model A and rotated Model B with Theta and compares latent
         distance, reconstruction MSE, and linear latent interpolation.
    """
    alphas = interpolation_alphas or [0.0, 0.25, 0.5, 0.75, 1.0]

    # --- Condition 1: Raw (Uncanonicalized) ---
    enc_a_raw = encode_module(pipeline, model_a)
    enc_b_raw = encode_module(pipeline, model_b)
    raw_dist = compute_latent_distance(enc_a_raw, enc_b_raw)
    rec_b_raw_sd = decode_module(pipeline, enc_b_raw, description=description)
    raw_recon = compute_state_dict_metrics(model_b.state_dict(), rec_b_raw_sd)

    raw_interp: List[Dict[str, Any]] = []
    if eval_state_dict_fn is not None:
        for lam in alphas:
            z_mix = interpolate_encoded(enc_a_raw, enc_b_raw, lam)
            sd_mix = decode_module(pipeline, z_mix, description=description)
            raw_interp.append({"lambda": lam, "metric": round(float(eval_state_dict_fn(sd_mix)), 5)})

    # --- Condition 2: Gate 3 Canonicalized (Fold RMSNorm + Rotate B -> A via R^T) ---
    model_a_canon = copy.deepcopy(model_a)
    model_b_canon = copy.deepcopy(model_b)
    if apply_rmsnorm_fold:
        fold_rmsnorm_gains(model_a_canon)
        fold_rmsnorm_gains(model_b_canon)
    # R_global_a_to_b maps A -> B; applying its transpose rotates B into A's basis.
    apply_global_rotation(model_b_canon, R_global_a_to_b.T)

    enc_a_can = encode_module(pipeline, model_a_canon)
    enc_b_can = encode_module(pipeline, model_b_canon)
    can_dist = compute_latent_distance(enc_a_can, enc_b_can)
    rec_b_can_sd = decode_module(pipeline, enc_b_can, description=description)
    can_recon = compute_state_dict_metrics(model_b_canon.state_dict(), rec_b_can_sd)

    can_interp: List[Dict[str, Any]] = []
    if eval_state_dict_fn is not None:
        for lam in alphas:
            z_mix = interpolate_encoded(enc_a_can, enc_b_can, lam)
            sd_mix = decode_module(pipeline, z_mix, description=description)
            can_interp.append({"lambda": lam, "metric": round(float(eval_state_dict_fn(sd_mix)), 5)})

    del model_a_canon, model_b_canon

    l2_drop_pct = (
        (raw_dist["latent_l2"] - can_dist["latent_l2"]) / max(raw_dist["latent_l2"], 1e-12)
    ) * 100.0
    cos_gain = can_dist["latent_cosine_sim"] - raw_dist["latent_cosine_sim"]

    return {
        "raw": {
            "latent_distance": raw_dist,
            "model_b_reconstruction": raw_recon,
            "latent_interpolation": raw_interp,
        },
        "gate3_canonicalized": {
            "latent_distance": can_dist,
            "model_b_reconstruction": can_recon,
            "latent_interpolation": can_interp,
        },
        "comparison": {
            "latent_l2_reduction_pct": round(l2_drop_pct, 2),
            "latent_cosine_gain": round(cos_gain, 6),
            "recon_mse_delta": round(can_recon["recon_mse"] - raw_recon["recon_mse"], 8),
            "canonicalization_improves_theta_alignment": bool(l2_drop_pct > 5.0 or cos_gain > 0.05),
        },
    }


def run_theta_plasmid_roundtrip(
    pipeline: Any,
    plasmids_a: Dict[int, TopKResidualPlasmid],
    description_a: str,
    probe_inputs: Optional[Dict[int, torch.Tensor]] = None,
    plasmids_b: Optional[Dict[int, TopKResidualPlasmid]] = None,
    description_b: Optional[str] = None,
    interpolation_lambdas: Optional[List[float]] = None,
    eval_plasmids_fn: Optional[Callable[[Dict[int, TopKResidualPlasmid]], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Upgraded Gate 1: Passes a Gate 4 TopKResidualPlasmid bank directly through Theta-3B
    (with LAPE + AdaLN text description) to measure:
      1) Encode-decode roundtrip survival (weight MSE/cosine, functional delta R^2, optional task accuracy).
      2) Optional AdaLN conditioning shift & two-plasmid latent interpolation when `plasmids_b`
         and `description_b` are supplied (e.g., [ZORVIX] vs [KALDOR]).
    """
    mod_a = PlasmidBankModule(plasmids_a)
    enc_a = encode_module(pipeline, mod_a)
    rec_sd_a = decode_module(pipeline, enc_a, description=description_a)
    weight_metrics = compute_state_dict_metrics(mod_a.state_dict(), rec_sd_a)

    rec_mod_a = copy.deepcopy(mod_a)
    rec_mod_a.load_state_dict(rec_sd_a, strict=False)
    rec_plasmids_a = rec_mod_a.to_plasmid_dict()

    functional_r2: Dict[str, float] = {}
    if probe_inputs is not None:
        with torch.no_grad():
            for l, x_probe in probe_inputs.items():
                if l not in plasmids_a or l not in rec_plasmids_a:
                    continue
                y_orig = plasmids_a[l](x_probe.to(next(plasmids_a[l].parameters()).device)).float().cpu()
                y_rec = rec_plasmids_a[l](x_probe.to(next(rec_plasmids_a[l].parameters()).device)).float().cpu()
                ss_res = (y_orig - y_rec).pow(2).sum().item()
                ss_tot = y_orig.pow(2).sum().item()
                functional_r2[f"layer_{l:02d}"] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)

    result: Dict[str, Any] = {
        "plasmid_a_param_count": sum(p.numel() for p in mod_a.parameters()),
        "roundtrip_weight_metrics": weight_metrics,
        "roundtrip_functional_r2": functional_r2,
    }
    if eval_plasmids_fn is not None:
        result["orig_eval"] = eval_plasmids_fn(plasmids_a)
        result["roundtrip_eval"] = eval_plasmids_fn(rec_plasmids_a)

    # --- Optional AdaLN Description Steering & Two-Plasmid Interpolation ---
    if plasmids_b is not None and description_b is not None:
        mod_b = PlasmidBankModule(plasmids_b)
        enc_b = encode_module(pipeline, mod_b)
        result["plasmid_pair_latent_distance"] = compute_latent_distance(enc_a, enc_b)

        # AdaLN steering: decode z_A with description_B (measure weight shift vs description_A)
        steered_sd = decode_module(pipeline, enc_a, description=description_b)
        adaln_shift = compute_state_dict_metrics(rec_sd_a, steered_sd)
        result["adaln_description_shift"] = {
            "weight_diff_vs_desc_a": adaln_shift,
            "proximity_to_plasmid_b": compute_state_dict_metrics(mod_b.state_dict(), steered_sd),
        }

        # Latent interpolation between Plasmid A and Plasmid B
        lambdas = interpolation_lambdas or [0.0, 0.25, 0.5, 0.75, 1.0]
        interp_rows: List[Dict[str, Any]] = []
        for lam in lambdas:
            z_mix = interpolate_encoded(enc_a, enc_b, lam)
            desc = description_a if lam < 0.5 else description_b
            sd_mix = decode_module(pipeline, z_mix, description=desc)
            row: Dict[str, Any] = {
                "lambda": lam,
                "cos_to_a": compute_state_dict_metrics(mod_a.state_dict(), sd_mix)["weight_cosine_sim"],
                "cos_to_b": compute_state_dict_metrics(mod_b.state_dict(), sd_mix)["weight_cosine_sim"],
            }
            if eval_plasmids_fn is not None:
                mix_mod = copy.deepcopy(mod_a)
                mix_mod.load_state_dict(sd_mix, strict=False)
                row["eval"] = eval_plasmids_fn(mix_mod.to_plasmid_dict())
            interp_rows.append(row)
        result["latent_interpolation"] = interp_rows

    return result
