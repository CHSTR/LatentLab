"""Planner-agnostic World-Model planning trace schema (v3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class PlanDecision:
    """Single replanning decision emitted by ANY latent planner (CEM, MPPI, Flow, Diffusion, Tree)."""

    candidates_z: np.ndarray
    scores: Sequence[float] | np.ndarray
    chosen_idx: int = 0
    higher_is_better: bool = True
    mode_label: str = "plan"
    mode0_idx: int | None = None
    switched: bool = False
    candidates_actions: np.ndarray | None = None
    candidates_images: Sequence[Any] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def normalized_candidates(self) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (candidates_z [K, H, D], scores [K] higher-is-better, chosen_idx)."""
        cz = np.asarray(self.candidates_z, dtype=np.float32)
        if cz.ndim == 2:
            cz = cz[:, None, :]
        if cz.ndim != 3:
            raise ValueError(f"candidates_z must have shape [K, H, D] or [K, D], got {cz.shape}")
        sc = np.asarray(self.scores, dtype=np.float64).reshape(-1)
        if sc.shape[0] != cz.shape[0]:
            raise ValueError(f"scores length {sc.shape[0]} != num candidates {cz.shape[0]}")
        if not self.higher_is_better:
            sc = -sc
        idx = int(self.chosen_idx)
        if idx < 0 or idx >= cz.shape[0]:
            idx = int(np.argmax(sc)) if cz.shape[0] > 0 else 0
        return cz, sc, idx


@dataclass
class PlanStep:
    """Single environment step within a planning episode."""

    t: int
    z_real: np.ndarray
    z_goal: np.ndarray | None = None
    z_imag: np.ndarray | None = None
    action: np.ndarray | None = None
    value: float | None = None
    reward: float | None = None
    goal_dist: float | None = None
    obs_image: Any = None
    imagined_image: Any = None
    replan: PlanDecision | None = None
    state: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanEpisode:
    """Complete planner-agnostic episode record."""

    task: str
    episode_id: int
    planner: str
    benchmark: str = "default"
    success: bool | None = None
    total_return: float | None = None
    steps: list[PlanStep] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
