"""Episode-grouped cross-validated linear and kNN probes."""
from __future__ import annotations

from latentlab.metrics._core import (
    detect_group_column,
    paired_r2_difference,
    probe_by_depth,
    probe_layer,
)

__all__ = [
    "detect_group_column",
    "paired_r2_difference",
    "probe_by_depth",
    "probe_layer",
]
