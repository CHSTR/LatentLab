"""Thin 5-line planner logger helpers for CEM, MPPI, and Flow/Diffusion planners."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from latentlab.experiment import EpisodeRecorder
from latentlab.schema.planning import PlanDecision


class _BasePlannerLogger:
    """Thin ergonomic wrapper around ``EpisodeRecorder`` for common latent planning loops."""

    default_mode_label = "plan"

    def __init__(self, episode: EpisodeRecorder) -> None:
        self.episode = episode

    def record_replan(
        self,
        t: int,
        *,
        z_real: Any,
        candidates_z: Any,
        scores: Sequence[float] | np.ndarray,
        chosen_idx: int = 0,
        higher_is_better: bool = True,
        z_goal: Any = None,
        z_imag: Any = None,
        action: Any = None,
        value: float | None = None,
        reward: float | None = None,
        obs_image: Any = None,
        imagined_image: Any = None,
        mode_label: str | None = None,
        mode0_idx: int | None = None,
        switched: bool = False,
        candidates_images: Sequence[Any] | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        decision = PlanDecision(
            candidates_z=np.asarray(candidates_z, dtype=np.float32),
            scores=scores,
            chosen_idx=int(chosen_idx),
            higher_is_better=higher_is_better,
            mode_label=str(mode_label or self.default_mode_label),
            mode0_idx=mode0_idx,
            switched=switched,
            candidates_images=candidates_images,
            extras=dict(extras or {}),
        )
        self.episode.log_step(
            t=t,
            z_real=z_real,
            z_goal=z_goal,
            z_imag=z_imag,
            action=action,
            value=value,
            reward=reward,
            obs_image=obs_image,
            imagined_image=imagined_image,
            replan=decision,
        )

    def record_step(self, t: int, *, z_real: Any, **kwargs: Any) -> None:
        self.episode.log_step(t=t, z_real=z_real, **kwargs)


class CEMLogger(_BasePlannerLogger):
    """Logger tailored for Cross-Entropy Method (cost-minimizing by default)."""

    default_mode_label = "cem"

    def record_cem(
        self,
        t: int,
        *,
        z_real: Any,
        candidates_z: Any,
        costs: Sequence[float] | np.ndarray,
        chosen_idx: int | None = None,
        elite_std: float | None = None,
        wm_calls: int | None = None,
        **kwargs: Any,
    ) -> None:
        cost_arr = np.asarray(costs, dtype=np.float64).reshape(-1)
        idx = int(chosen_idx) if chosen_idx is not None else int(np.argmin(cost_arr))
        extras = dict(kwargs.pop("extras", {}) or {})
        if elite_std is not None:
            extras["elite_std"] = float(elite_std)
        if wm_calls is not None:
            extras["wm_calls"] = int(wm_calls)
        self.record_replan(
            t,
            z_real=z_real,
            candidates_z=candidates_z,
            scores=cost_arr,
            chosen_idx=idx,
            higher_is_better=False,
            extras=extras,
            **kwargs,
        )


class MPPILogger(_BasePlannerLogger):
    """Logger tailored for MPPI (returns/rewards maximizing, tracks temperature & ESS)."""

    default_mode_label = "mppi"

    def record_mppi(
        self,
        t: int,
        *,
        z_real: Any,
        candidates_z: Any,
        returns: Sequence[float] | np.ndarray,
        chosen_idx: int | None = None,
        temperature: float | None = None,
        ess: float | None = None,
        **kwargs: Any,
    ) -> None:
        ret_arr = np.asarray(returns, dtype=np.float64).reshape(-1)
        idx = int(chosen_idx) if chosen_idx is not None else int(np.argmax(ret_arr))
        extras = dict(kwargs.pop("extras", {}) or {})
        if temperature is not None:
            extras["temperature"] = float(temperature)
        if ess is not None:
            extras["ess"] = float(ess)
        self.record_replan(
            t,
            z_real=z_real,
            candidates_z=candidates_z,
            scores=ret_arr,
            chosen_idx=idx,
            higher_is_better=True,
            extras=extras,
            **kwargs,
        )


class FlowLogger(_BasePlannerLogger):
    """Logger tailored for Flow / Diffusion / Guarded-Value planners."""

    default_mode_label = "flow"

    def record_flow(
        self,
        t: int,
        *,
        z_real: Any,
        candidates_z: Any,
        values: Sequence[float] | np.ndarray,
        chosen_idx: int = 0,
        mode0_idx: int = 0,
        delta_j: float | None = None,
        switched: bool | None = None,
        **kwargs: Any,
    ) -> None:
        extras = dict(kwargs.pop("extras", {}) or {})
        if delta_j is not None:
            extras["delta_j"] = float(delta_j)
        is_switched = bool(switched) if switched is not None else (int(chosen_idx) != int(mode0_idx))
        self.record_replan(
            t,
            z_real=z_real,
            candidates_z=candidates_z,
            scores=values,
            chosen_idx=int(chosen_idx),
            higher_is_better=True,
            mode0_idx=int(mode0_idx),
            switched=is_switched,
            extras=extras,
            **kwargs,
        )
