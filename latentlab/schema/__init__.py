"""Unified typed schemas for LatentLab World-Model experiments (v3)."""
from __future__ import annotations

from latentlab.schema.dynamics import RolloutBatch, normalize_rollout_arrays
from latentlab.schema.experiment import (
    CANONICAL_ROLES,
    SCHEMA_VERSION,
    TapSpec,
    validate_roles,
)
from latentlab.schema.planning import PlanDecision, PlanEpisode, PlanStep

__all__ = [
    "CANONICAL_ROLES",
    "PlanDecision",
    "PlanEpisode",
    "PlanStep",
    "RolloutBatch",
    "SCHEMA_VERSION",
    "TapSpec",
    "normalize_rollout_arrays",
    "validate_roles",
]
