"""Lazy timm adapter for benchmarking SOTA vision backbones (DINOv2, EVA, ViT, ConvNeXt)."""
from __future__ import annotations

from typing import Any, Mapping

from latentlab.probe import LatentProbe


def from_timm(
    model_name: str,
    *,
    pretrained: bool = True,
    taps: Mapping[str, str] | None = None,
    roles: Mapping[str, str] | None = None,
    pool: str = "auto",
    capture_attention: bool = False,
    device: str | None = None,
    **timm_kwargs: Any,
) -> tuple[Any, LatentProbe]:
    """Instantiate a ``timm`` model and attach a multi-tap ``LatentProbe`` (lazy import)."""
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "from_timm requires `pip install timm` (kept optional so latentlab stays lightweight)."
        ) from exc

    model = timm.create_model(model_name, pretrained=pretrained, **timm_kwargs)
    model.eval()
    if device:
        model = model.to(device)

    default_taps = taps
    default_roles = dict(roles or {})
    if default_taps is None:
        named = {n for n, _ in model.named_modules()}
        inferred: dict[str, str] = {}
        if any(n.startswith("blocks.") for n in named):
            inferred["vit"] = "blocks.*"
        if "norm" in named:
            inferred["pre_proj"] = "norm"
            default_roles.setdefault("backbone", "pre_proj")
        if "head" in named:
            inferred["post_proj"] = "head"
            default_roles.setdefault("latent", "post_proj")
        default_taps = inferred or None

    probe = LatentProbe(
        model,
        taps=default_taps,
        roles=default_roles or None,
        pool=pool,
        eval_mode=True,
        capture_attention=capture_attention,
    )
    return model, probe
