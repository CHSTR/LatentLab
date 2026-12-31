"""LatentLab metrics package.

Organized into domain submodules while preserving full backwards compatibility
with ``from latentlab.metrics import ...`` and ``latentlab.metrics.<fn>``:
  - ``latentlab.metrics.geometry``: rank, TwoNN, spectrum, Gaussian ref, anomalies
  - ``latentlab.metrics.similarity``: unbiased CKA, directional Z<->L, Procrustes retrieval
  - ``latentlab.metrics.probes``: episode-grouped CV linear & kNN probes
  - ``latentlab.metrics.regularizers``: SIGReg CF, readout robustness, factor decomposition, gradients
  - ``latentlab.metrics.dynamics``: horizon drift, rollout collapse, R^2(h), action sensitivity
  - ``latentlab.metrics.attribution``: 4-axis planner failure attribution & decoder-free retrieval
"""
from __future__ import annotations

from latentlab.metrics import _core as _core
from latentlab.metrics._core import *  # noqa: F401,F403
from latentlab.metrics._core import (  # explicitly re-export internal helpers used across package
    _as_matrix,
    _bootstrap_indices,
    _cv_ridge_predict,
    _cv_splits,
    _entropy_effective_rank,
    _exact_anisotropy,
    _group_codes,
    _group_kfold,
    _infer_probe_task,
    _nested_ridge_oof,
    _r2_score,
    _r2_score_per_column,
)
from latentlab.metrics import attribution, dynamics, geometry, probes, regularizers, similarity
from latentlab.metrics.attribution import (
    attribute_planner_failures,
    nearest_real_frame_index,
)
from latentlab.metrics.dynamics import (
    action_sensitivity,
    horizon_state_probes,
    rollout_collapse_curve,
    rollout_drift_curve,
    summarize_dynamics,
)

__all__ = [
    # Submodules
    "geometry",
    "similarity",
    "probes",
    "regularizers",
    "dynamics",
    "attribution",
    # Geometry
    "layer_geometry",
    "intrinsic_dim_twonn",
    "gaussian_reference",
    "bootstrap_ci",
    "bootstrap_layer_geometry",
    "detect_anomalies",
    # Similarity & alignment
    "unbiased_linear_cka",
    "unbiased_cka_matrix",
    "directional_analysis",
    "neighborhood_preservation",
    "knn_neighbors",
    "cross_run_unbiased_cka",
    "procrustes_retrieval",
    "compare_runs",
    # Probes
    "detect_group_column",
    "paired_r2_difference",
    "probe_layer",
    "probe_by_depth",
    # Regularizers & gradients
    "sigreg_characteristic_stats",
    "readout_robustness",
    "readout_robustness_by_depth",
    "factor_variance_decomposition",
    "factor_decomposition_by_depth",
    "gradient_conflict_stats",
    "summarize_gradient_penetration",
    # World-model dynamics
    "rollout_drift_curve",
    "rollout_collapse_curve",
    "horizon_state_probes",
    "action_sensitivity",
    "summarize_dynamics",
    # Planner failure attribution & decoder-free retrieval
    "nearest_real_frame_index",
    "attribute_planner_failures",
]


def __getattr__(name: str):
    if hasattr(_core, name):
        return getattr(_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

