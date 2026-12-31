"""Experiment representation and named-tap schema."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 3

CANONICAL_ROLES = (
    "input",
    "backbone",
    "pre_proj",
    "latent",
    "post_proj",
    "predictor",
    "value",
)


@dataclass
class TapSpec:
    """Declarative specification for a named representation tap inside a model."""

    name: str
    selector: str
    role: str | None = None
    shape: tuple[int, ...] | None = None
    has_tokens: bool = False
    has_attention: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "selector": self.selector,
            "role": self.role,
            "shape": list(self.shape) if self.shape is not None else None,
            "has_tokens": self.has_tokens,
            "has_attention": self.has_attention,
            "extras": dict(self.extras),
        }


def validate_roles(
    roles: Mapping[str, str] | None,
    available_layers: Sequence[str],
) -> dict[str, str]:
    """Keep valid semantic role -> layer mappings while preserving order."""
    if not roles:
        return {}
    avail = set(available_layers)
    cleaned: dict[str, str] = {}
    for role, layer in roles.items():
        r = str(role).strip()
        l = str(layer).strip()
        if r and l and l in avail:
            cleaned[r] = l
    return cleaned
