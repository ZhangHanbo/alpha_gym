"""Register a countertop oven against onboard cameras and measure a visible dial.

The bank was fitted on isolated pretraining fixtures. A point in this module
is always relative to the robot. No reset identity or world pose is accepted.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import kitchen_contours, kitchen_control_fit

WEIGHTS = Path(__file__).with_name("data") / "toaster_oven.npz"
_BOUNDS = (0.285, 0.565)


@lru_cache(maxsize=1)
def _bank():
    with np.load(WEIGHTS, allow_pickle=False) as data:
        surface = data["surface"].astype(float) * 0.004
        controls = data["controls"].astype(float) * 0.001
    if controls.shape != (len(surface), 3, 8) or surface.shape[1:] != (256, 3):
        raise ValueError("invalid_oven_filters")
    return surface, controls


def _match(index, cloud, views):
    surface, controls = _bank()
    bounds = (0.285, 0.645) if index == 2 else _BOUNDS
    heights = np.zeros(len(surface))
    if cloud is not None:
        _, pos, ids, scores = kitchen_control_fit.register(
            cloud, "toaster_oven", surface, heights, bounds=bounds
        )
        threshold, margin = 0.42, 0.041
    else:
        pos, ids, scores = kitchen_contours._search(views, "contour", heights, bounds=bounds, weights=WEIGHTS)
        threshold, margin = 0.30, 0.020
    if not len(ids) or not np.isfinite(scores).all():
        raise ValueError("oven_not_visible")
    top = int(np.argmax(scores))
    components = controls[ids, index]
    points = pos + components[:, :3]
    conflicting = np.linalg.norm(points - points[top], axis=1) > 0.018
    if scores[top] < threshold or np.any(scores[conflicting] > scores[top] - margin):
        raise ValueError("ambiguous_oven")
    return points[top], pos[top] + components[top, 3:6], components[top, 6:]


def rail(*, cloud=None, views=None):
    """Read the visible handle and the corresponding hinge on a closed panel."""
    if cloud is None and views is None:
        raise ValueError("missing_handle_measurements")
    handle, hinge, params = _match(2, cloud, views)
    return handle, hinge, float(params[0])


def _fin(cloud, center, tilt):
    """Estimate a raised pointer line without reading the joint angle."""
    delta = cloud - center
    depth = delta[:, 0] * np.cos(tilt) + delta[:, 2] * np.sin(tilt)
    yz = delta[:, 1:]
    keep = (depth > -0.017) & (depth < 0.001) & (np.sum(yz**2, axis=1) < 0.024**2)
    if keep.sum() < 6:
        raise ValueError("dial_fin_occluded")
    points = yz[keep]
    vals, axes = np.linalg.eigh(points.T @ points)
    if vals[1] <= 2.1 * vals[0] or np.ptp(points @ axes[:, 1]) < 0.014:
        raise ValueError("ambiguous_dial_fin")
    return float(np.arctan2(*axes[:, 1]))


def dial(timer, *, cloud=None, views=None):
    pos, _, params = _match(0 if timer else 1, cloud, views)
    yaw, tilt = params
    if not timer:
        if cloud is None:
            raise ValueError("temperature_dial_depth_required")
        yaw = _fin(cloud, pos, tilt)
    return pos, float((yaw + np.pi / 2) % np.pi - np.pi / 2), float(tilt)
