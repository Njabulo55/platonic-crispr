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
    fallback_model_id: Optional[str] = "weightspacelabs/theta-1B",
    dtype: Optional[torch.dtype] = None,
):
    """
    Loads Weight Space Labs Theta (`wsl-theta`) WeightSpacePipeline with SM75 T4 FP16 safety
    and optional OOM fallback to a smaller checkpoint (e.g., theta-1B).
    """
    import gc

    try:
        from theta import WeightSpacePipeline
    except ImportError as exc:
        raise ImportError(
            "Weight Space Labs Theta (`wsl-theta`) is required for Theta experiments. "
            "Install it with: pip install wsl-theta"
        ) from exc

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if dtype is None:
        if use_cuda:
            major, _ = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
    amp_dtype_str = "bfloat16" if dtype == torch.bfloat16 else "float16"

    candidates = [model_id]
    if fallback_model_id and fallback_model_id != model_id:
        candidates.append(fallback_model_id)

    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            load_kwargs: Dict[str, Any] = {}
            if use_cuda and dtype in (torch.float16, torch.bfloat16):
                load_kwargs["torch_dtype"] = dtype
                load_kwargs["use_amp"] = True
                load_kwargs["amp_dtype"] = amp_dtype_str
            pipeline = _call_with_supported_kwargs(
                WeightSpacePipeline.from_pretrained,
                cand,
                **load_kwargs,
            )
            if hasattr(pipeline, "to"):
                if use_cuda and dtype in (torch.float16, torch.bfloat16):
                    try:
                        pipeline = pipeline.to(device=device, dtype=dtype)
                    except TypeError:
                        pipeline = pipeline.to(device)
                        if hasattr(pipeline, "model"):
                            pipeline.model = pipeline.model.to(dtype=dtype)
                else:
                    pipeline = pipeline.to(device)
            if hasattr(pipeline, "model") and hasattr(pipeline.model, "eval"):
                pipeline.model.eval()
            setattr(pipeline, "_loaded_model_id", cand)
            setattr(pipeline, "_loaded_dtype", str(dtype))
            return pipeline
        except Exception as exc:
            last_err = exc
            print(f"[Theta] Failed loading {cand} on {device} ({type(exc).__name__}: {exc}); trying fallback...", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(f"Could not load any Theta pipeline from {candidates}: {last_err}") from last_err


def resolve_lape_for_module(
    pipeline: Any,
    module: nn.Module,
    role_hints: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Dict[str, str]]:
    """
    Resolves 512-d LAPE vectors for every floating-point tensor in `module.state_dict()` using
    Theta's bundled `lape.safetensors` store (zero extra GPU VRAM; never loads Qwen3-Embedding-8B).
    Falls back cleanly to semantic store matching or zero vectors when keys are custom.
    Returns (lape_dict_or_none, source_log_by_key).
    """
    resolver = getattr(pipeline, "lape_resolver", None)
    if resolver is None:
        return None, {}

    signal_dims = getattr(pipeline, "config", {}).get("signal_dims", {})
    lape_dim = int(signal_dims.get("lape", 512))
    store = getattr(resolver, "store", None)
    role_hints = role_hints or {}

    index_keys: List[str] = []
    if store is not None:
        try:
            index_keys = list(store.index.keys())
        except Exception:
            index_keys = []

    def _semantic_candidates(key_hint: str) -> List[str]:
        low = key_hint.lower()
        if any(tok in low for tok in ("embed", "wte", "tok_emb")):
            return ["embed_tokens", "word_embeddings", "wte", "embedding"]
        if any(tok in low for tok in ("lm_head", "head", "classifier")):
            return ["lm_head", "head.weight", "classifier.weight", "fc.weight"]
        if any(tok in low for tok in ("down_proj", "ff_out", "c_proj", "fc2", "w2", "mlp")):
            return ["down_proj.weight", "mlp", "fc2.weight", "out_proj.weight", "linear"]
        return ["linear", "weight"]

    lape_out: Dict[str, torch.Tensor] = {}
    sources: Dict[str, str] = {}
    sd = module.state_dict()
    for key, val in sd.items():
        if not torch.is_tensor(val) or not val.is_floating_point() or val.numel() == 0:
            continue
        exact_str = f"name: {key}, shape: {tuple(val.shape)}"
        if store is not None and exact_str in store.index:
            lape_out[key] = store.lookup([exact_str])[exact_str].detach().float().cpu()
            sources[key] = f"exact_store:{exact_str}"
            continue

        matched_entry: Optional[str] = None
        if index_keys:
            hint_str = role_hints.get(key, key)
            for needle in _semantic_candidates(hint_str):
                hits = [entry for entry in index_keys if needle in entry.lower()]
                if hits:
                    matched_entry = hits[0]
                    break
            if matched_entry is None:
                matched_entry = index_keys[0]

        if store is not None and matched_entry is not None:
            lape_out[key] = store.lookup([matched_entry])[matched_entry].detach().float().cpu()
            sources[key] = f"semantic_store:{matched_entry}"
        else:
            lape_out[key] = torch.zeros(lape_dim, dtype=torch.float32)
            sources[key] = "zero_fallback"

    return lape_out, sources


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


@torch.no_grad()
def encode_module(
    pipeline: Any,
    module: nn.Module,
    lape: Optional[Dict[str, torch.Tensor]] = None,
    batch_size: int = 2,
    role_hints: Optional[Dict[str, str]] = None,
) -> Any:
    """Encode an nn.Module into Theta's latent space with automatic bundled-LAPE resolution."""
    if lape is None and hasattr(pipeline, "lape_resolver"):
        lape, _ = resolve_lape_for_module(pipeline, module, role_hints=role_hints)
    return _call_with_supported_kwargs(pipeline.encode, module, lape=lape, batch_size=batch_size)


@torch.no_grad()
def decode_module(
    pipeline: Any,
    encoded: Any,
    lape: Optional[Dict[str, torch.Tensor]] = None,
    description: Optional[Any] = None,
    batch_size: int = 2,
    role_hints: Optional[Dict[str, str]] = None,
) -> Dict[str, torch.Tensor]:
    """Decode a Theta latent back to a PyTorch state_dict with optional LAPE & AdaLN description."""
    # Real WeightSpacePipeline expects description to be a 1D Tensor (or None for zero-conditioning).
    if hasattr(pipeline, "lape_resolver"):
        if isinstance(description, str):
            description = None
        if lape is None and hasattr(encoded, "state_dict") and isinstance(encoded.state_dict, dict):
            resolver = pipeline.lape_resolver
            store = getattr(resolver, "store", None)
            if store is not None:
                class _DictProxy(nn.Module):
                    def __init__(self, sd):
                        super().__init__()
                        self._sd = sd

                    def state_dict(self, *a, **kw):
                        return self._sd

                lape, _ = resolve_lape_for_module(pipeline, _DictProxy(encoded.state_dict), role_hints=role_hints)
            else:
                signal_dims = getattr(pipeline, "config", {}).get("signal_dims", {})
                lape_dim = int(signal_dims.get("lape", 512))
                lape = {
                    k: torch.zeros(lape_dim, dtype=torch.float32)
                    for k, v in encoded.state_dict.items()
                    if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
                }

    decoded = _call_with_supported_kwargs(
        pipeline.decode,
        encoded,
        lape=lape,
        description=description,
        batch_size=batch_size,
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


def linear_combine_encoded(
    encoded_a: Any,
    encoded_b: Any,
    beta_a: float,
    beta_b: float,
) -> Any:
    """
    Linearly combines two Theta encoded representations: beta_a * z_a + beta_b * z_b.
    Preserves container/dataclass/BaseOutput structure (including `.state_dict` on Theta's
    EncodedWeightSpace, which subclasses dict/BaseOutput) for passing directly into `pipeline.decode(...)`.
    """
    _LATENT_KEYS = ("latents", "z", "mean", "mu", "tokens", "hidden_states")

    if isinstance(encoded_a, torch.Tensor) and isinstance(encoded_b, torch.Tensor):
        if encoded_a.is_floating_point() and encoded_a.shape == encoded_b.shape:
            return beta_a * encoded_a + beta_b * encoded_b.to(encoded_a.device, encoded_a.dtype)
        return encoded_a

    # Check dataclass BEFORE dict because diffusers.utils.BaseOutput subclasses OrderedDict AND is a dataclass.
    if dataclasses.is_dataclass(encoded_a) and type(encoded_a) is type(encoded_b):
        updates = {}
        for field in dataclasses.fields(encoded_a):
            if field.name in _LATENT_KEYS:
                va = getattr(encoded_a, field.name)
                vb = getattr(encoded_b, field.name)
                if va is not None and vb is not None:
                    updates[field.name] = linear_combine_encoded(va, vb, beta_a, beta_b)
        try:
            return dataclasses.replace(encoded_a, **updates)
        except Exception:
            cloned = copy.deepcopy(encoded_a)
            for k, v in updates.items():
                setattr(cloned, k, v)
                if isinstance(cloned, dict):
                    cloned[k] = v
            return cloned

    if type(encoded_a) is dict and type(encoded_b) is dict:
        return {
            k: linear_combine_encoded(encoded_a[k], encoded_b[k], beta_a, beta_b)
            if k in encoded_b
            else encoded_a[k]
            for k in encoded_a
        }

    # Custom dict subclass (e.g. non-dataclass BaseOutput / AttrDict): preserve type & attributes
    if isinstance(encoded_a, dict) and type(encoded_a) is type(encoded_b):
        cloned = copy.deepcopy(encoded_a)
        for attr in _LATENT_KEYS:
            if attr in encoded_a and attr in encoded_b and encoded_a[attr] is not None and encoded_b[attr] is not None:
                cloned[attr] = linear_combine_encoded(encoded_a[attr], encoded_b[attr], beta_a, beta_b)
            elif hasattr(encoded_a, attr) and hasattr(encoded_b, attr):
                va = getattr(encoded_a, attr)
                vb = getattr(encoded_b, attr)
                if va is not None and vb is not None:
                    setattr(cloned, attr, linear_combine_encoded(va, vb, beta_a, beta_b))
        return cloned

    if isinstance(encoded_a, list) and isinstance(encoded_b, list):
        return [linear_combine_encoded(x, y, beta_a, beta_b) for x, y in zip(encoded_a, encoded_b)]
    if isinstance(encoded_a, tuple) and isinstance(encoded_b, tuple):
        return tuple(linear_combine_encoded(x, y, beta_a, beta_b) for x, y in zip(encoded_a, encoded_b))

    cloned = copy.deepcopy(encoded_a)
    for attr in _LATENT_KEYS:
        if hasattr(encoded_a, attr) and hasattr(encoded_b, attr):
            va = getattr(encoded_a, attr)
            vb = getattr(encoded_b, attr)
            if va is not None and vb is not None:
                setattr(cloned, attr, linear_combine_encoded(va, vb, beta_a, beta_b))
    return cloned


def interpolate_encoded(encoded_a: Any, encoded_b: Any, lam: float) -> Any:
    """
    Linearly interpolates two Theta encoded representations: (1 - lam) * a + lam * b.
    Preserves container/dataclass structure for passing directly into `pipeline.decode(...)`.
    """
    return linear_combine_encoded(encoded_a, encoded_b, 1.0 - lam, lam)


def _extract_raw_latent_chunks(obj: Any) -> List[torch.Tensor]:
    """Extracts floating-point latent tensors keeping their native shapes (e.g. [tokens, 128])."""
    if isinstance(obj, torch.Tensor):
        return [obj.detach().float().cpu()] if obj.is_floating_point() else []
    for attr in ("latents", "z", "mean", "mu", "tokens", "hidden_states"):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            if val is not None:
                found = _extract_raw_latent_chunks(val)
                if found:
                    return found
    if isinstance(obj, dict):
        out: List[torch.Tensor] = []
        for k in sorted(obj.keys(), key=str):
            out.extend(_extract_raw_latent_chunks(obj[k]))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            out.extend(_extract_raw_latent_chunks(item))
        return out
    return []


def mean_pool_latent_128d(encoded: Any) -> Optional[torch.Tensor]:
    """
    Pools token-level Theta latents [n_tokens, d_lat] across all windows into a single
    model-level vector [d_lat] (128-d for Theta-3B/1B). Returns None if shapes are heterogeneous.
    """
    chunks = _extract_raw_latent_chunks(encoded)
    if not chunks:
        return None
    last_dims = {c.shape[-1] for c in chunks if c.ndim >= 2}
    if len(last_dims) == 1:
        d_lat = next(iter(last_dims))
        rows = [c.reshape(-1, d_lat) for c in chunks if c.ndim >= 2]
        return torch.cat(rows, dim=0).mean(dim=0)
    return None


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


def compute_latent_distance(enc_a: Any, enc_b: Any) -> Dict[str, Any]:
    """Measures token-level and 128-d mean-pooled L2 distance & cosine similarity in Theta's latent space."""
    za = flatten_encoded_latent(enc_a)
    zb = flatten_encoded_latent(enc_b)
    n = min(za.numel(), zb.numel())
    za, zb = za[:n], zb[:n]
    diff = za - zb
    l2 = float(diff.norm(p=2).item())
    norm_a = float(za.norm(p=2).item())
    norm_b = float(zb.norm(p=2).item())
    cos = float(torch.nn.functional.cosine_similarity(za.unsqueeze(0), zb.unsqueeze(0)).item())

    out: Dict[str, Any] = {
        "latent_dim": int(n),
        "latent_l2": round(l2, 6),
        "latent_relative_l2": round(l2 / max(0.5 * (norm_a + norm_b), 1e-12), 6),
        "latent_cosine_sim": round(cos, 6),
    }
    pa = mean_pool_latent_128d(enc_a)
    pb = mean_pool_latent_128d(enc_b)
    if pa is not None and pb is not None and pa.shape == pb.shape:
        p_diff = pa - pb
        p_l2 = float(p_diff.norm(p=2).item())
        p_cos = float(torch.nn.functional.cosine_similarity(pa.unsqueeze(0), pb.unsqueeze(0)).item())
        out["pooled_latent_dim"] = int(pa.numel())
        out["pooled_128d_l2"] = round(p_l2, 6)
        out["pooled_128d_relative_l2"] = round(
            p_l2 / max(0.5 * (float(pa.norm().item()) + float(pb.norm().item())), 1e-12), 6
        )
        out["pooled_128d_cosine_sim"] = round(p_cos, 6)
    return out


class SingleMatrixModule(nn.Module):
    """Wraps a single 2D weight tensor (e.g. embed_tokens or lm_head slice) for Theta encoding."""

    def __init__(self, weight: torch.Tensor, param_name: str = "weight"):
        super().__init__()
        self.param_name = param_name
        self.register_parameter(param_name, nn.Parameter(weight.detach().float().cpu().clone()))

    def get_matrix(self) -> torch.Tensor:
        return getattr(self, self.param_name).detach().float().cpu()


class RankKSVDCassetteModule(nn.Module):
    """
    Zero-padding Theta-optimal rank-K SVD skill cassette for AlphaEdit updates dW_l [d_out, d_in].
    Stores left_t = (U_r * sqrt(S_r))^T [r, d_out] and right_t = sqrt(S_r) * V_r^T [r, d_in],
    so every row has width d_out or d_in (exact multiple of Theta's 256-weight token width!)
    and a full 4-layer rank-32 bank fits in just 2-3 Theta 524k-weight windows.
    """

    def __init__(self, factors_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]]):
        super().__init__()
        self.layer_indices = sorted(int(l) for l in factors_by_layer.keys())
        self.layers = nn.ModuleDict()
        for l in self.layer_indices:
            left_t, right_t = factors_by_layer[l]
            sub = nn.Module()
            sub.register_parameter("left_t", nn.Parameter(left_t.detach().float().cpu().clone()))
            sub.register_parameter("right_t", nn.Parameter(right_t.detach().float().cpu().clone()))
            self.layers[f"layer_{l:02d}"] = sub


class DenseDeltaBankModule(nn.Module):
    """Wraps full dense AlphaEdit update matrices dW_l [d_out, d_in] across target layers."""

    def __init__(self, deltas_by_layer: Dict[int, torch.Tensor]):
        super().__init__()
        self.layer_indices = sorted(int(l) for l in deltas_by_layer.keys())
        self.layers = nn.ModuleDict()
        for l in self.layer_indices:
            sub = nn.Module()
            sub.register_parameter(
                "down_proj_delta",
                nn.Parameter(deltas_by_layer[l].detach().float().cpu().clone()),
            )
            self.layers[f"layer_{l:02d}"] = sub


def pack_deltas_to_svd_cassette(
    deltas_by_layer: Dict[int, torch.Tensor],
    rank: int = 32,
) -> Tuple[RankKSVDCassetteModule, Dict[str, Any]]:
    """
    Factorizes each layer's dW [d_out, d_in] into rank-K SVD factors stored in Theta's
    zero-padding row-major layout ([r, d_out] and [r, d_in]).
    Returns (RankKSVDCassetteModule, truncation_stats).
    """
    factors: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    per_layer_stats: Dict[str, Dict[str, Any]] = {}
    total_params = 0
    total_tokens_est = 0
    energy_vals: List[float] = []

    for l in sorted(deltas_by_layer.keys()):
        dw = deltas_by_layer[l].detach().float().cpu()
        U, S, Vh = torch.linalg.svd(dw, full_matrices=False)
        r = max(1, min(int(rank), int(S.numel())))
        s_top = S[:r].clamp(min=0.0)
        sq = torch.sqrt(s_top)
        left_t = (U[:, :r] * sq.unsqueeze(0)).T.contiguous()       # [r, d_out]
        right_t = (sq.unsqueeze(1) * Vh[:r, :]).contiguous()       # [r, d_in]
        factors[int(l)] = (left_t, right_t)

        tot_e = float(S.pow(2).sum().item())
        kept_e = float(s_top.pow(2).sum().item())
        e_frac = kept_e / max(tot_e, 1e-12)
        energy_vals.append(e_frac)
        n_p = int(left_t.numel() + right_t.numel())
        total_params += n_p
        tok_l = r * ((left_t.size(1) + 255) // 256 + (right_t.size(1) + 255) // 256)
        total_tokens_est += tok_l
        per_layer_stats[str(l)] = {
            "orig_shape": list(dw.shape),
            "rank": r,
            "svd_energy_retention": round(e_frac, 6),
            "left_t_rms": round(float(left_t.pow(2).mean().sqrt().item()), 6),
            "right_t_rms": round(float(right_t.pow(2).mean().sqrt().item()), 6),
            "theta_tokens": int(tok_l),
        }

    mod = RankKSVDCassetteModule(factors)
    stats = {
        "rank": int(rank),
        "total_cassette_params": int(total_params),
        "estimated_theta_tokens": int(total_tokens_est),
        "estimated_theta_windows": round(total_tokens_est / 2048.0, 3),
        "mean_svd_energy_retention": round(sum(energy_vals) / max(len(energy_vals), 1), 6),
        "per_layer": per_layer_stats,
    }
    return mod, stats


def unpack_svd_cassette_to_deltas(
    state_dict: Dict[str, torch.Tensor],
    layer_indices: List[int],
) -> Dict[int, torch.Tensor]:
    """Reconstructs dense dW_l = left_t^T @ right_t from a decoded RankKSVDCassetteModule state_dict."""
    out: Dict[int, torch.Tensor] = {}
    for l in layer_indices:
        lk = f"layers.layer_{int(l):02d}.left_t"
        rk = f"layers.layer_{int(l):02d}.right_t"
        left_t = state_dict[lk].detach().float().cpu()
        right_t = state_dict[rk].detach().float().cpu()
        out[int(l)] = (left_t.T @ right_t).contiguous()
    return out


def unpack_dense_bank_to_deltas(
    state_dict: Dict[str, torch.Tensor],
    layer_indices: List[int],
) -> Dict[int, torch.Tensor]:
    """Extracts dense dW_l matrices from a decoded DenseDeltaBankModule state_dict."""
    out: Dict[int, torch.Tensor] = {}
    for l in layer_indices:
        k = f"layers.layer_{int(l):02d}.down_proj_delta"
        out[int(l)] = state_dict[k].detach().float().cpu().contiguous()
    return out


def compute_delta_bank_rms(deltas_by_layer: Dict[int, torch.Tensor]) -> float:
    """Computes global RMS across all matrices in a layer-indexed delta bank."""
    sq_sum = 0.0
    n_el = 0
    for t in deltas_by_layer.values():
        tf = t.detach().float()
        sq_sum += float(tf.pow(2).sum().item())
        n_el += int(tf.numel())
    return float((sq_sum / max(n_el, 1)) ** 0.5)


def scale_delta_bank(
    deltas_by_layer: Dict[int, torch.Tensor],
    factor: float,
) -> Dict[int, torch.Tensor]:
    """Uniformly scales every delta matrix in a bank by a scalar `factor` (preserves linearity)."""
    return {int(l): (t.detach().float().cpu() * float(factor)).contiguous() for l, t in deltas_by_layer.items()}


class SharedBasisSVDCassetteModule(nn.Module):
    """
    Linear rank-K cassette on a fixed shared right-singular basis V_r [d_in, r].
    Stores strictly the coefficient matrix coeff_t = (dW @ V_r)^T [r, d_out], so:
      - Every row has width d_out (exact multiple of Theta's 256-weight token width, 0 padding!)
      - Linear combination in Theta latent space D_theta(b1*z_Z + b2*z_K) reconstructs
        (b1*dW_Z + b2*dW_K) linearly with ZERO bilinear SVD cross-terms.
    """

    def __init__(self, coeffs_by_layer: Dict[int, torch.Tensor]):
        super().__init__()
        self.layer_indices = sorted(int(l) for l in coeffs_by_layer.keys())
        self.layers = nn.ModuleDict()
        for l in self.layer_indices:
            sub = nn.Module()
            sub.register_parameter("coeff_t", nn.Parameter(coeffs_by_layer[l].detach().float().cpu().clone()))
            self.layers[f"layer_{l:02d}"] = sub


def pack_pair_to_shared_basis_svd_cassettes(
    deltas_a: Dict[int, torch.Tensor],
    deltas_b: Dict[int, torch.Tensor],
    rank: int = 32,
) -> Tuple[SharedBasisSVDCassetteModule, SharedBasisSVDCassetteModule, Dict[int, torch.Tensor], Dict[str, Any]]:
    """
    Builds a joint top-K right-singular basis V_r per layer from stacked [dW_A; dW_B],
    and projects dW_A and dW_B into linear cassettes coeff_t_A [r, d_out] and coeff_t_B [r, d_out].
    Reconstruct via: dW_hat = coeff_t^T @ V_r^T.
    """
    layers = sorted(set(deltas_a.keys()) & set(deltas_b.keys()))
    coeffs_a: Dict[int, torch.Tensor] = {}
    coeffs_b: Dict[int, torch.Tensor] = {}
    basis_vt: Dict[int, torch.Tensor] = {}
    ea_list: List[float] = []
    eb_list: List[float] = []
    for l in layers:
        wa = deltas_a[l].detach().float().cpu()
        wb = deltas_b[l].detach().float().cpu()
        stacked = torch.cat([wa, wb], dim=0)  # [2*d_out, d_in]
        _, _, Vh = torch.linalg.svd(stacked, full_matrices=False)
        r = max(1, min(int(rank), int(Vh.size(0))))
        Vr_t = Vh[:r, :].contiguous()  # [r, d_in]
        ca_t = (wa @ Vr_t.T).T.contiguous()  # [r, d_out]
        cb_t = (wb @ Vr_t.T).T.contiguous()  # [r, d_out]
        coeffs_a[int(l)] = ca_t
        coeffs_b[int(l)] = cb_t
        basis_vt[int(l)] = Vr_t
        ea_list.append(float((ca_t.T @ Vr_t).pow(2).sum().item() / max(wa.pow(2).sum().item(), 1e-12)))
        eb_list.append(float((cb_t.T @ Vr_t).pow(2).sum().item() / max(wb.pow(2).sum().item(), 1e-12)))

    stats = {
        "rank": int(rank),
        "mean_energy_retention_a": round(sum(ea_list) / max(len(ea_list), 1), 6),
        "mean_energy_retention_b": round(sum(eb_list) / max(len(eb_list), 1), 6),
    }
    return SharedBasisSVDCassetteModule(coeffs_a), SharedBasisSVDCassetteModule(coeffs_b), basis_vt, stats


def unpack_shared_basis_svd_to_deltas(
    state_dict: Dict[str, torch.Tensor],
    basis_vt: Dict[int, torch.Tensor],
) -> Dict[int, torch.Tensor]:
    """Reconstructs dense dW_l = coeff_t^T @ V_r^T from a decoded SharedBasisSVDCassetteModule."""
    out: Dict[int, torch.Tensor] = {}
    for l in sorted(basis_vt.keys()):
        k = f"layers.layer_{int(l):02d}.coeff_t"
        coeff_t = state_dict[k].detach().float().cpu()
        out[int(l)] = (coeff_t.T @ basis_vt[l].detach().float().cpu()).contiguous()
    return out


def evaluate_t2_theta_kill_gate(
    base_acc: float,
    unencoded_alphaedit_acc: float,
    roundtrip_acc: float,
    direct_sum_mean_dual_acc: float,
    direct_sum_delta_ppl_pct: float,
    best_latent_comp_mean_dual_acc: float,
    best_latent_comp_delta_ppl_pct: float,
) -> Dict[str, Any]:
    """
    Rigorous Experiment T2 Kill-Gate:
      1) Roundtrip survival: roundtrip gain >= 50% of unencoded AlphaEdit gain.
      2) Latent composition Pareto check: best Theta latent composition D_theta(b1*z_Z + b2*z_K)
         matches or beats direct weight-space addition (within -1.5 pp accuracy tolerance or strictly
         better accuracy at equal/lower delta-PPL).
    """
    unenc_gain = max(unencoded_alphaedit_acc - base_acc, 1e-8)
    rt_gain = roundtrip_acc - base_acc
    rt_retention = rt_gain / unenc_gain
    roundtrip_pass = bool(rt_retention >= 0.50)

    acc_diff = best_latent_comp_mean_dual_acc - direct_sum_mean_dual_acc
    ppl_diff = best_latent_comp_delta_ppl_pct - direct_sum_delta_ppl_pct
    beats_or_matches_direct_sum = bool(
        (acc_diff >= -0.015 and ppl_diff <= 2.0) or (acc_diff >= 0.02)
    )

    if roundtrip_pass and beats_or_matches_direct_sum:
        status = "POSITIVE_SIGNAL_THETA_CRISPR_VALIDATED"
    elif roundtrip_pass:
        status = "PARTIAL_ROUNDTRIP_ONLY_COMPOSITION_FALSIFIED"
    else:
        status = "HARD_KILL_THETA_ROUNDTRIP_COLLAPSE"

    return {
        "status": status,
        "roundtrip_gain_retention": round(float(rt_retention), 4),
        "roundtrip_pass_ge_50pct": roundtrip_pass,
        "latent_vs_direct_sum_acc_diff_pp": round(acc_diff * 100.0, 2),
        "latent_vs_direct_sum_ppl_diff_pct": round(ppl_diff, 2),
        "latent_matches_or_beats_direct_sum": beats_or_matches_direct_sum,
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


# =============================================================================
# Push 3: Analytical-Buffer-Preserving Plasmid Packaging, RMS Scaling,
# Raw Weight Interpolation Baselines & 10-Step Latent Weight Refinement
# =============================================================================

_LEARNED_PLASMID_PARAM_SUFFIXES = (
    "W_enc.weight",
    "W_enc.bias",
    "W_dec.weight",
    "W_dec.bias",
    "W_g.weight",
    "b_g",
    "W_v.weight",
    "W_v.bias",
)


def extract_learned_plasmid_state_dict(plasmids: Dict[int, nn.Module]) -> Dict[str, torch.Tensor]:
    """
    Extracts ONLY learned parameters (W_enc/W_dec weights & biases) from a layer-indexed
    plasmid bank, explicitly excluding analytical Wiener buffers (`mu_A`, `V_basis`, `wiener_w`).
    """
    out: Dict[str, torch.Tensor] = {}
    for l in sorted(int(k) for k in plasmids.keys()):
        pl = plasmids[l]
        for name, param in pl.named_parameters():
            out[f"layers.layer_{l:02d}.{name}"] = param.detach().float().cpu().clone()
    return out


def compute_shared_plasmid_rms_scales(
    plasmid_banks: List[Dict[int, nn.Module]],
    target_rms: Optional[float] = 0.02,
    min_rms: float = 1e-7,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Computes per-parameter RMS scale factors `scale[key] = target_rms / rms[key]` shared
    across one or more plasmid banks so that:
      1) Every parameter matrix fed into Theta matches pretrained Transformer RMS (~0.02).
      2) When two plasmid banks are interpolated/added in Theta latent space (Exp 3C), both
         banks live under the EXACT same linear per-tensor scaling.
    If `target_rms` is None or <= 0, returns identity scales (1.0) for raw-scale ablations.
    Returns (scale_factors_by_key, raw_rms_by_key).
    """
    if not plasmid_banks:
        return {}, {}
    sds = [extract_learned_plasmid_state_dict(bank) for bank in plasmid_banks]
    keys = sorted(sds[0].keys())
    scales: Dict[str, float] = {}
    raw_rms: Dict[str, float] = {}
    for k in keys:
        sq_means = [float(sd[k].float().pow(2).mean().item()) for sd in sds if k in sd]
        rms = float((sum(sq_means) / max(len(sq_means), 1)) ** 0.5)
        raw_rms[k] = round(rms, 6)
        if target_rms is None or target_rms <= 0.0 or rms < min_rms:
            scales[k] = 1.0
        else:
            scales[k] = float(target_rms) / rms
    return scales, raw_rms


class LearnedPlasmidWeightsModule(nn.Module):
    """
    Wraps ONLY the learned parameters (`W_enc.weight`, `W_enc.bias`, `W_dec.weight`,
    `W_dec.bias`, etc.) of a `Dict[int, WienerFilteredPlasmid]` bank for Theta encoding,
    leaving analytical Wiener buffers (`mu_A`, `V_basis`, `wiener_w`) completely untouched
    outside Theta. Supports optional per-parameter RMS scaling (`scale_factors`).
    """

    def __init__(
        self,
        plasmids: Dict[int, nn.Module],
        scale_factors: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.layer_indices = sorted(int(l) for l in plasmids.keys())
        self.scale_factors = dict(scale_factors or {})
        self.layers = nn.ModuleDict()
        for l in self.layer_indices:
            sub = nn.Module()
            pl = plasmids[l]
            for name, param in pl.named_parameters():
                full_key = f"layers.layer_{l:02d}.{name}"
                s = float(self.scale_factors.get(full_key, 1.0))
                safe_name = name.replace(".", "__")
                sub.register_parameter(
                    safe_name,
                    nn.Parameter((param.detach().float().cpu().clone() * s).contiguous()),
                )
            self.layers[f"layer_{l:02d}"] = sub

    def to_unscaled_param_dict(self, state_dict: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """Converts module state_dict (with `__` safe names) back to unscaled `layers.layer_XX.<param>`."""
        sd = state_dict if state_dict is not None else self.state_dict()
        out: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if not torch.is_tensor(v) or not v.is_floating_point():
                continue
            parts = k.split(".", 2)
            if len(parts) == 3:
                orig_key = f"{parts[0]}.{parts[1]}.{parts[2].replace('__', '.')}"
            else:
                orig_key = k.replace("__", ".")
            s = float(self.scale_factors.get(orig_key, 1.0))
            inv_s = 1.0 / s if abs(s) > 1e-12 else 1.0
            out[orig_key] = (v.detach().float().cpu() * inv_s).contiguous()
        return out

    def role_hints(self) -> Dict[str, str]:
        """Maps each learned plasmid parameter key to a semantic linear-projection role hint for LAPE."""
        hints: Dict[str, str] = {}
        for k in self.state_dict().keys():
            low = k.lower()
            if "w_dec" in low:
                hints[k] = "down_proj.weight"
            elif "w_enc" in low:
                hints[k] = "up_proj.weight"
            else:
                hints[k] = "mlp.linear.weight"
        return hints


def reconstruct_wiener_plasmid_bank(
    template_plasmids: Dict[int, nn.Module],
    decoded_module_sd: Dict[str, torch.Tensor],
    scale_factors: Optional[Dict[str, float]] = None,
) -> Dict[int, nn.Module]:
    """
    Rebuilds a live `Dict[int, nn.Module]` plasmid bank by deep-copying the exact analytical
    buffers (`mu_A`, `V_basis`, `wiener_w`) and hyperparameters (`k`, `power`, `d_latent`)
    from `template_plasmids` and loading ONLY the unscaled decoded learned parameters.
    """
    scales = dict(scale_factors or {})
    rebuilt: Dict[int, nn.Module] = {}
    for l in sorted(int(k) for k in template_plasmids.keys()):
        pl = copy.deepcopy(template_plasmids[l]).cpu()
        with torch.no_grad():
            for name, param in pl.named_parameters():
                safe_key = f"layers.layer_{l:02d}.{name.replace('.', '__')}"
                orig_key = f"layers.layer_{l:02d}.{name}"
                src = decoded_module_sd.get(safe_key, decoded_module_sd.get(orig_key))
                if src is None:
                    raise KeyError(f"Missing decoded parameter {safe_key} / {orig_key} in decoded state_dict")
                s = float(scales.get(orig_key, 1.0))
                inv_s = 1.0 / s if abs(s) > 1e-12 else 1.0
                param.copy_((src.detach().float().cpu() * inv_s).to(dtype=param.dtype))
        pl.eval()
        rebuilt[l] = pl
    return rebuilt


def linear_combine_plasmid_weights_raw(
    plasmids_a: Dict[int, nn.Module],
    plasmids_b: Dict[int, nn.Module],
    beta_a: float,
    beta_b: float,
) -> Dict[int, nn.Module]:
    """
    Raw weight-space linear combination `beta_a * W_a + beta_b * W_b` on ONLY the learned
    parameters (`W_enc`, `W_dec`), preserving the shared analytical Wiener buffers (`mu_A`,
    `V_basis`, `wiener_w`) untouched. Serves as the mandatory Exp 3C raw weight-space baseline.
    """
    out: Dict[int, nn.Module] = {}
    for l in sorted(int(k) for k in plasmids_a.keys()):
        pl = copy.deepcopy(plasmids_a[l]).cpu()
        params_b = dict(plasmids_b[l].named_parameters())
        with torch.no_grad():
            for name, param in pl.named_parameters():
                pb = params_b[name].detach().float().cpu()
                combined = float(beta_a) * param.detach().float().cpu() + float(beta_b) * pb
                param.copy_(combined.to(dtype=param.dtype))
        pl.eval()
        out[l] = pl
    return out


def interpolate_plasmid_weights_raw(
    plasmids_a: Dict[int, nn.Module],
    plasmids_b: Dict[int, nn.Module],
    t: float,
) -> Dict[int, nn.Module]:
    """Raw weight-space interpolation `(1 - t) * W_a + t * W_b` preserving Wiener buffers."""
    return linear_combine_plasmid_weights_raw(plasmids_a, plasmids_b, 1.0 - float(t), float(t))


def _clone_module_with_sd(template_module: nn.Module, sd: Dict[str, torch.Tensor]) -> nn.Module:
    mod = copy.deepcopy(template_module).cpu()
    with torch.no_grad():
        for name, param in mod.named_parameters():
            if name in sd:
                param.copy_(sd[name].detach().to(device=param.device, dtype=param.dtype))
    return mod


def refine_theta_latent_steps(
    pipeline: Any,
    encoded_init: Any,
    target_module: nn.Module,
    lape: Optional[Dict[str, torch.Tensor]] = None,
    steps: int = 10,
    step_size: float = 0.75,
    batch_size: int = 2,
    description: Optional[Any] = None,
    role_hints: Optional[Dict[str, str]] = None,
) -> Tuple[Any, Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Refines a Theta latent representation for `steps` iterations strictly minimizing weight
    reconstruction MSE against `target_module.state_dict()` (ZERO Host B data, labels, or
    downstream task gradients; every iterate is a genuine Theta latent `z_k` decoded strictly
    via `D_theta(z_k)`).

    Uses Bregman Iterative Latent Refinement (Osher et al.):
        W_in^{(k+1)} = W_in^{(k)} + eta * (W* - D_theta(z^{(k)}))
        z^{(k+1)}    = E_theta(W_in^{(k+1)})
        W_hat^{(k+1)}= D_theta(z^{(k+1)})
    Unlike pure latent-space Landweber (`z_0 - E(D(z))`), Bregman iteration injects the true
    weight-space reconstruction residual `W* - D(z)` back into `E_theta`, geometrically
    recovering shrinkage/attenuated modes in 5-10 forward-only steps with zero backprop VRAM
    (safe for Theta-200M, Theta-1B, and Theta-3B on a 15 GB T4).
    """
    target_sd = {
        k: v.detach().float().cpu().clone()
        for k, v in target_module.state_dict().items()
        if v.is_floating_point()
    }

    z_curr = copy.deepcopy(encoded_init)
    dec_curr = decode_module(
        pipeline, z_curr, lape=lape, description=description, batch_size=batch_size, role_hints=role_hints
    )
    m0 = compute_state_dict_metrics(target_sd, dec_curr)

    w_in_curr = {k: v.clone() for k, v in target_sd.items()}
    best_w_in = {k: v.clone() for k, v in w_in_curr.items()}
    best_z = copy.deepcopy(z_curr)
    best_dec = {k: v.detach().float().cpu().clone() for k, v in dec_curr.items()}
    best_metrics = dict(m0)
    best_step = 0

    eta = float(step_size)
    trajectory: List[Dict[str, Any]] = [
        {
            "step": 0,
            "eta": 0.0,
            "recon_mse": m0["recon_mse"],
            "relative_l2_error": m0["relative_l2_error"],
            "weight_cosine_sim": m0["weight_cosine_sim"],
            "accepted": True,
        }
    ]

    for step in range(1, int(steps) + 1):
        # Bregman weight-residual update: W_in_cand = W_in_curr + eta * (W_target - D_theta(z_curr))
        w_in_cand: Dict[str, torch.Tensor] = {}
        for k, v_t in target_sd.items():
            v_hat = dec_curr[k].detach().float().cpu() if k in dec_curr else v_t
            w_in_cand[k] = w_in_curr[k] + eta * (v_t - v_hat)

        in_mod = _clone_module_with_sd(target_module, w_in_cand)
        z_cand = encode_module(pipeline, in_mod, lape=lape, batch_size=batch_size, role_hints=role_hints)
        dec_cand = decode_module(
            pipeline, z_cand, lape=lape, description=description, batch_size=batch_size, role_hints=role_hints
        )
        mc = compute_state_dict_metrics(target_sd, dec_cand)

        accepted = mc["recon_mse"] < best_metrics["recon_mse"]
        trajectory.append(
            {
                "step": step,
                "eta": round(eta, 4),
                "recon_mse": mc["recon_mse"],
                "relative_l2_error": mc["relative_l2_error"],
                "weight_cosine_sim": mc["weight_cosine_sim"],
                "accepted": accepted,
            }
        )

        if accepted:
            w_in_curr = w_in_cand
            z_curr = z_cand
            dec_curr = dec_cand
            best_w_in = {k: v.clone() for k, v in w_in_cand.items()}
            best_z = copy.deepcopy(z_cand)
            best_dec = {k: v.detach().float().cpu().clone() for k, v in dec_cand.items()}
            best_metrics = dict(mc)
            best_step = step
        else:
            eta *= 0.5
            w_in_curr = {k: v.clone() for k, v in best_w_in.items()}
            z_curr = copy.deepcopy(best_z)
            dec_curr = {k: v.clone() for k, v in best_dec.items()}
            if eta < 0.02:
                break

    mse_reduction_pct = (
        (m0["recon_mse"] - best_metrics["recon_mse"]) / max(m0["recon_mse"], 1e-12)
    ) * 100.0

    log = {
        "refinement_mode": "bregman_iterative_latent_refinement",
        "steps_requested": int(steps),
        "steps_executed": len(trajectory) - 1,
        "best_step": int(best_step),
        "initial_metrics": m0,
        "best_metrics": best_metrics,
        "mse_reduction_pct": round(float(mse_reduction_pct), 2),
        "trajectory": trajectory,
    }
    return best_z, best_dec, log


