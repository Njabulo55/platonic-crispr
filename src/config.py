from __future__ import annotations

import datetime as _dt
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List


def parse_layer_range(spec: str) -> List[int]:
    """
    Parse a layer specification string into a sorted list of unique layer indices.
    Supports inclusive ranges and comma-separated values, e.g.:
      "6-18" -> [6, 7, ..., 18]
      "4,6-8,12" -> [4, 6, 7, 8, 12]
    """
    if not spec or not spec.strip():
        raise ValueError("Empty layer range specification.")
    layers: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid layer range token: {token!r}")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 0 or end < start:
                raise ValueError(f"Invalid layer bounds: {start}..{end}")
            layers.update(range(start, end + 1))
        else:
            idx = int(token)
            if idx < 0:
                raise ValueError(f"Negative layer index: {idx}")
            layers.add(idx)
    if not layers:
        raise ValueError(f"No valid layers parsed from {spec!r}")
    return sorted(layers)


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file using PyYAML."""
    import yaml  # local import so pure-stdlib utilities remain importable without PyYAML

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(data).__name__}")
    return data


def resolve_torch_dtype(dtype_str: str):
    """Map string dtype name ('float32', 'bfloat16', 'float16') to torch.dtype."""
    import torch

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    key = dtype_str.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; choose from {sorted(mapping)}")
    resolved = mapping[key]
    if resolved == torch.bfloat16 and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            print(f"[config] CUDA SM{major}x lacks native bfloat16 Tensor Cores; using float16 instead.", flush=True)
            return torch.float16
    return resolved


def resolve_device(requested: str = "auto") -> str:
    """Resolve compute device string ('auto', 'cuda', 'cpu', 'mps')."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy (if available), and PyTorch (if available) deterministically."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def generate_run_id() -> str:
    """Return a compact UTC timestamp run identifier."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save_json_artifact(payload: Dict[str, Any], path: str | Path) -> Path:
    """Serialize a structured JSON report, creating parent directories automatically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    return out_path
