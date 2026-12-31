"""Geometry, intrinsic dimension, spectrum, and anomaly diagnostics."""
from __future__ import annotations

from latentlab.metrics._core import (
    bootstrap_ci,
    bootstrap_layer_geometry,
    detect_anomalies,
    gaussian_reference,
    intrinsic_dim_twonn,
    layer_geometry,
)

__all__ = [
    "bootstrap_ci",
    "bootstrap_layer_geometry",
    "detect_anomalies",
    "gaussian_reference",
    "intrinsic_dim_twonn",
    "layer_geometry",
]
