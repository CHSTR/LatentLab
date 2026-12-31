"""Lazy HuggingFace Transformers adapter for SOTA models (V-JEPA, DINOv2, SigLIP, CLIP)."""
from __future__ import annotations

from typing import Any, Mapping

from latentlab.probe import LatentProbe


def from_huggingface(
    repo_id: str,
    *,
    taps: Mapping[str, str] | None = None,
    roles: Mapping[str, str] | None = None,
    pool: str = "auto",
    capture_attention: bool = False,
    device: str | None = None,
    trust_remote_code: bool = False,
    **hf_kwargs: Any,
) -> tuple[Any, LatentProbe]:
    """Load an AutoModel from HuggingFace Hub and attach a multi-tap ``LatentProbe``."""
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "from_huggingface requires `pip install transformers` (optional dependency)."
        ) from exc

    model = AutoModel.from_pretrained(repo_id, trust_remote_code=trust_remote_code, **hf_kwargs)
    model.eval()
    if device:
        model = model.to(device)

    default_taps = taps
    default_roles = dict(roles or {})
    if default_taps is None:
        named = {n for n, _ in model.named_modules()}
        inferred: dict[str, str] = {}
        if any(n.startswith("encoder.layer.") for n in named):
            inferred["layer"] = "encoder.layer.*"
        elif any(n.startswith("vision_model.encoder.layers.") for n in named):
            inferred["layer"] = "vision_model.encoder.layers.*"
        for norm_cand in ("layernorm", "norm", "vision_model.post_layernorm"):
            if norm_cand in named:
                inferred["pre_proj"] = norm_cand
                default_roles.setdefault("backbone", "pre_proj")
                break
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
