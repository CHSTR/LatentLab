"""World-Model dynamics / open-loop rollout batch schema."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


@dataclass
class RolloutBatch:
    """Container for open-loop world-model rollout evaluation.

    Accepts either:
      - Trajectory format:
          z_real: [E, T, D]
          z_pred: [E, T, H, D]  (prediction from (e, t) for offsets 1..H)
      - Windowed format:
          z_real: [N, H+1, D]   (z_real[:, 0] is anchor, z_real[:, h] is ground truth at +h)
          z_pred: [N, H, D]     (z_pred[:, h-1] is predicted latent at +h)
    """

    z_real: np.ndarray
    z_pred: np.ndarray
    actions: np.ndarray | None = None
    z_counterfactual: np.ndarray | None = None
    states: dict[str, np.ndarray] = field(default_factory=dict)
    episode_ids: np.ndarray | None = None
    step: int = 0
    task: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_rollout_arrays(
    z_real: np.ndarray,
    z_pred: np.ndarray,
    *,
    z_counterfactual: np.ndarray | None = None,
    states: Mapping[str, np.ndarray] | None = None,
    episode_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Normalize trajectory [E, T, D]/[E, T, H, D] or windowed [N, H+1, D]/[N, H, D] rollouts.

    Returns aligned windowed arrays for horizons h = 1..H:
      - z_anchor: [M, D]             (real latent at h = 0)
      - z_true_h: [M, H, D]          (real latent at h = 1..H, NaN where beyond episode end)
      - z_pred_h: [M, H, D]          (predicted latent at h = 1..H)
      - valid_mask: [M, H] bool      (True where ground-truth z_real exists at t+h)
      - z_cf_h: [M, K_cf, H, D] | None
      - states_true_h: dict[str, [M, H, ...]]  (aligned ground-truth states at t+h)
      - states_anchor: dict[str, [M, ...]]     (ground-truth states at t)
      - episode_ids: [M] int64
      - horizon: int
      - dim: int
    """
    zr = np.asarray(z_real, dtype=np.float32)
    zp = np.asarray(z_pred, dtype=np.float32)
    states = states or {}

    if zr.ndim == 3 and zp.ndim == 4:
        # Trajectory format: zr [E, T, D], zp [E, T, H, D]
        E, T, D = zr.shape
        if zp.shape[0] != E or zp.shape[1] != T or zp.shape[3] != D:
            raise ValueError(
                f"Shape mismatch: z_real={zr.shape} vs z_pred={zp.shape} (expected [E, T, H, D])"
            )
        H = zp.shape[2]
        M = E * T
        z_anchor = zr.reshape(M, D)
        z_pred_h = zp.reshape(M, H, D)
        z_true_h = np.full((E, T, H, D), np.nan, dtype=np.float32)
        valid_mask = np.zeros((E, T, H), dtype=bool)
        for h in range(1, H + 1):
            if T > h:
                z_true_h[:, : T - h, h - 1, :] = zr[:, h:, :]
                valid_mask[:, : T - h, h - 1] = True
        z_true_h = z_true_h.reshape(M, H, D)
        valid_mask = valid_mask.reshape(M, H)

        if episode_ids is not None:
            ep_in = np.asarray(episode_ids)
            if ep_in.shape == (E,):
                ep_out = np.repeat(ep_in, T)
            elif ep_in.shape == (E, T):
                ep_out = ep_in.reshape(M)
            elif ep_in.shape == (M,):
                ep_out = ep_in
            else:
                raise ValueError(f"episode_ids shape {ep_in.shape} incompatible with E={E}, T={T}")
        else:
            ep_out = np.repeat(np.arange(E, dtype=np.int64), T)

        z_cf_h = None
        if z_counterfactual is not None:
            zcf = np.asarray(z_counterfactual, dtype=np.float32)
            if zcf.ndim == 5 and zcf.shape[:2] == (E, T) and zcf.shape[3:] == (H, D):
                z_cf_h = zcf.reshape(M, zcf.shape[2], H, D)
            elif zcf.ndim == 4 and zcf.shape[0] == M and zcf.shape[2:] == (H, D):
                z_cf_h = zcf
            else:
                raise ValueError(
                    f"z_counterfactual shape {zcf.shape} incompatible with E={E}, T={T}, H={H}, D={D}"
                )

        states_anchor: dict[str, np.ndarray] = {}
        states_true_h: dict[str, np.ndarray] = {}
        for key, raw_s in states.items():
            arr = np.asarray(raw_s, dtype=np.float32)
            if arr.ndim == 2 and arr.shape == (E, T):
                arr = arr[:, :, None]
            if arr.ndim >= 3 and arr.shape[:2] == (E, T):
                tail = arr.shape[2:]
                states_anchor[key] = arr.reshape(M, *tail)
                s_h = np.full((E, T, H, *tail), np.nan, dtype=np.float32)
                for h in range(1, H + 1):
                    if T > h:
                        s_h[:, : T - h, h - 1, ...] = arr[:, h:, ...]
                states_true_h[key] = s_h.reshape(M, H, *tail)
        return {
            "z_anchor": z_anchor,
            "z_true_h": z_true_h,
            "z_pred_h": z_pred_h,
            "valid_mask": valid_mask,
            "z_cf_h": z_cf_h,
            "states_anchor": states_anchor,
            "states_true_h": states_true_h,
            "episode_ids": np.asarray(ep_out),
            "horizon": int(H),
            "dim": int(D),
            "num_episodes": int(E),
            "seq_len": int(T),
        }

    if zr.ndim == 3 and zp.ndim == 3:
        # Windowed format: zr [N, H+1, D], zp [N, H, D]
        N, Hp1, D = zr.shape
        if zp.shape[0] != N or zp.shape[2] != D or zp.shape[1] != Hp1 - 1:
            raise ValueError(
                f"Windowed shape mismatch: z_real={zr.shape} vs z_pred={zp.shape} "
                f"(expected z_real [N, H+1, D] and z_pred [N, H, D])"
            )
        H = zp.shape[1]
        z_anchor = zr[:, 0, :]
        z_true_h = zr[:, 1:, :]
        valid_mask = np.isfinite(z_true_h).all(axis=-1)
        ep_out = (
            np.asarray(episode_ids)
            if episode_ids is not None
            else np.arange(N, dtype=np.int64)
        )
        if ep_out.shape != (N,):
            raise ValueError(f"episode_ids shape {ep_out.shape} must match N={N}")

        z_cf_h = None
        if z_counterfactual is not None:
            zcf = np.asarray(z_counterfactual, dtype=np.float32)
            if zcf.ndim != 4 or zcf.shape[0] != N or zcf.shape[2:] != (H, D):
                raise ValueError(
                    f"z_counterfactual shape {zcf.shape} incompatible with [N={N}, K_cf, H={H}, D={D}]"
                )
            z_cf_h = zcf

        states_anchor = {}
        states_true_h = {}
        for key, raw_s in states.items():
            arr = np.asarray(raw_s, dtype=np.float32)
            if arr.ndim == 2 and arr.shape == (N, Hp1):
                arr = arr[:, :, None]
            if arr.ndim >= 3 and arr.shape[:2] == (N, Hp1):
                states_anchor[key] = arr[:, 0, ...]
                states_true_h[key] = arr[:, 1:, ...]
        return {
            "z_anchor": z_anchor,
            "z_true_h": z_true_h,
            "z_pred_h": zp,
            "valid_mask": valid_mask,
            "z_cf_h": z_cf_h,
            "states_anchor": states_anchor,
            "states_true_h": states_true_h,
            "episode_ids": ep_out,
            "horizon": int(H),
            "dim": int(D),
            "num_episodes": int(len(np.unique(ep_out))),
            "seq_len": int(Hp1),
        }

    raise ValueError(
        f"Unsupported rollout shapes: z_real={zr.shape}, z_pred={zp.shape}. "
        "Pass either trajectory format ([E, T, D], [E, T, H, D]) or windowed format ([N, H+1, D], [N, H, D])."
    )
