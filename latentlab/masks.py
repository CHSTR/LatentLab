"""Helpers to build per-sample object masks for any environment.

Masks are plain arrays [N, H, W] (bool or [0, 1] fractions) stored with
``RunStore.set_masks({"agent": ..., "block": ...})``. Names are free: the report uses them
as given, so the same code serves PushT (agent / T block), TwoRoom (agent / wall / door),
Cube (cube / gripper) or any other scene. Masks only need to share the image's aspect ratio;
they are downsampled to each layer's patch grid when analysed.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def masks_from_colors(
    images: np.ndarray,
    palette: Mapping[str, Sequence[int] | Sequence[Sequence[int]]],
    *,
    tol: float = 30.0,
) -> dict[str, np.ndarray]:
    """Segment objects by RGB colour: pixels within ``tol`` (Euclidean, 0-255) of any listed colour.

    ``palette`` maps a name to one colour ``(r, g, b)`` or a list of colours. Works when the
    renderer draws objects with fixed colours (typical of PushT-like and gridworld renders).
    """
    imgs = np.asarray(images)
    if imgs.ndim != 4 or imgs.shape[-1] < 3:
        raise ValueError(f"images must be [N, H, W, 3], got {imgs.shape}")
    rgb = imgs[..., :3].astype(np.float32)
    if rgb.max() <= 1.0:
        rgb = rgb * 255.0
    out: dict[str, np.ndarray] = {}
    for name, cols in palette.items():
        arr = np.asarray(cols, dtype=np.float32).reshape(-1, 3)
        mask = np.zeros(rgb.shape[:3], dtype=bool)
        for c in arr:
            mask |= np.sqrt(((rgb - c) ** 2).sum(axis=-1)) <= float(tol)
        out[str(name)] = mask
    return out


def masks_from_points(
    points: np.ndarray,
    image_hw: Sequence[int],
    *,
    radius: float,
    normalized: bool = True,
) -> np.ndarray:
    """Discs around per-sample points [N, 2] given as (x, y); e.g. an agent position from state.

    ``normalized=True`` means coordinates in [0, 1] (x along width, y along height) and
    ``radius`` as a fraction of the image width; otherwise pixel units.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h, w = int(image_hw[0]), int(image_hw[1])
    yy, xx = np.mgrid[0:h, 0:w]
    xs = pts[:, 0] * (w if normalized else 1.0)
    ys = pts[:, 1] * (h if normalized else 1.0)
    r = float(radius) * (w if normalized else 1.0)
    return ((xx[None] - xs[:, None, None]) ** 2 + (yy[None] - ys[:, None, None]) ** 2) <= r * r


def masks_from_boxes(boxes: np.ndarray, image_hw: Sequence[int], *, normalized: bool = True) -> np.ndarray:
    """Axis-aligned boxes [N, 4] as (x0, y0, x1, y1) -> masks [N, H, W]."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    h, w = int(image_hw[0]), int(image_hw[1])
    if normalized:
        b = b * np.array([w, h, w, h], dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    return (
        (xx[None] >= b[:, 0, None, None])
        & (xx[None] < b[:, 2, None, None])
        & (yy[None] >= b[:, 1, None, None])
        & (yy[None] < b[:, 3, None, None])
    )
