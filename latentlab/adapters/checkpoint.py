"""Framework-agnostic loaders for precomputed .npz / .pt / .safetensors activations."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from latentlab.experiment import Experiment, open_experiment


def from_arrays(
    taps: Mapping[str, Any],
    *,
    output: str | Path,
    name: str | None = None,
    roles: Mapping[str, str] | None = None,
    metadata: Mapping[str, Sequence[Any]] | None = None,
    images: Any = None,
    step: int = 0,
    compute: str = "eager",
) -> Experiment:
    """Create an Experiment directly from in-memory NumPy/JAX/PyTorch representation dicts."""
    exp = open_experiment(output, name=name)
    exp.log_representations(
        step=step,
        taps=taps,
        roles=roles,
        metadata=metadata,
        images=images,
        compute=compute,
    )
    return exp


def from_checkpoint(
    path: str | Path,
    *,
    output: str | Path,
    name: str | None = None,
    keys: Sequence[str] | None = None,
    roles: Mapping[str, str] | None = None,
    metadata: Mapping[str, Sequence[Any]] | None = None,
    step: int = 0,
    compute: str = "eager",
) -> Experiment:
    """Load precomputed activations from .npz, .safetensors, or .pt tensor dict into an Experiment."""
    src = Path(path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint / tensor file not found: {src}")
    suffix = src.suffix.lower()
    taps: dict[str, np.ndarray] = {}

    if suffix == ".npz":
        with np.load(src, allow_pickle=False) as arc:
            selected = list(keys) if keys is not None else list(arc.files)
            for k in selected:
                if k in arc.files:
                    arr = np.asarray(arc[k])
                    if arr.ndim >= 2:
                        taps[k] = arr
    elif suffix == ".safetensors":
        try:
            from safetensors.numpy import load_file
        except ImportError as exc:
            raise RuntimeError(
                "Loading .safetensors requires `pip install safetensors`."
            ) from exc
        data = load_file(str(src))
        selected = list(keys) if keys is not None else list(data.keys())
        for k in selected:
            if k in data and data[k].ndim >= 2:
                taps[k] = np.asarray(data[k])
    elif suffix in (".pt", ".pth", ".bin"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Loading .pt/.pth requires PyTorch (`pip install torch`).") from exc
        obj = torch.load(src, map_location="cpu", weights_only=True)
        if not isinstance(obj, Mapping):
            raise ValueError(f"Expected a mapping of layer->tensor in {src}, got {type(obj).__name__}")
        selected = list(keys) if keys is not None else list(obj.keys())
        for k in selected:
            v = obj.get(k)
            if v is not None and hasattr(v, "detach") and v.ndim >= 2:
                taps[str(k)] = v.detach().float().cpu().numpy()
    else:
        raise ValueError(f"Unsupported activation archive format: {src.suffix!r}")

    if not taps:
        raise ValueError(f"No 2D+ representation tensors found in {src}")
    return from_arrays(
        taps,
        output=output,
        name=name or src.stem,
        roles=roles,
        metadata=metadata,
        step=step,
        compute=compute,
    )
