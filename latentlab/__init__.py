"""latentlab — Universal representation observatory for inspecting internal encoder embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from latentlab import metrics
from latentlab.probe import CaptureResult, LatentProbe, discover_layers
from latentlab.projection import Projector, align_procrustes, project_layers_aligned
from latentlab.server import ObservatoryBackend, create_server, serve
from latentlab.store import RunStore

__version__ = "0.2.1"


def inspect(
    model: Any,
    batch_or_loader: Any,
    output_dir: str | Path,
    *,
    layers: str | Sequence[str] | Callable[[str, Any], bool] = "auto",
    pool: str = "auto",
    eval_mode: bool = True,
    is_loader: bool = False,
    max_samples: int = 512,
    metadata: Mapping[str, Sequence[Any]] | None = None,
    texts: Sequence[str] | None = None,
    images: Any = None,
    forward_fn: Callable[[Any, Any], Any] | None = None,
    ref_layer: str | None = None,
    launch: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> RunStore:
    """One-liner helper: capture internal embeddings from ANY PyTorch encoder into a RunStore."""
    store = RunStore(output_dir)
    probe = LatentProbe(model, layers=layers, pool=pool, eval_mode=eval_mode)
    probe.log_step(
        store,
        step=0,
        batch_or_loader=batch_or_loader,
        is_loader=is_loader,
        max_samples=max_samples,
        forward_fn=forward_fn,
        ref_layer=ref_layer,
        metadata=metadata,
        texts=texts,
        images=images,
    )
    if launch:
        serve(store, host=host, port=port, open_browser=True)
    return store


__all__ = [
    "__version__",
    "CaptureResult",
    "LatentProbe",
    "ObservatoryBackend",
    "Projector",
    "RunStore",
    "align_procrustes",
    "create_server",
    "discover_layers",
    "inspect",
    "metrics",
    "project_layers_aligned",
    "serve",
]
