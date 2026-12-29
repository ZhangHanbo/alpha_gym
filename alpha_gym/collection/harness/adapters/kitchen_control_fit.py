"""Vote for a control position from visible robot-frame surfaces.

The small filter bank was trained offline on isolated appliances. It stores
only relative offsets, nominal button heights and approach directions.
Fit a translation on the current views at every invocation. Never use a
previous reset, the kitchen layout or the object's simulator identity.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("data") / "appliances.npz"
_COUNTER = 0.223
_RANGES = {
    "coffee_machine": (0.27, 0.55),
    "electric_kettle": (0.20, 0.53),
    "blender": (0.35, 0.70),
    "toaster": (0.31, 0.61),
    "stand_mixer": (0.20, 0.61),
}


@lru_cache(maxsize=3)
def _bank(appliance):
    with np.load(WEIGHTS, allow_pickle=False) as data:
        votes = data[appliance].astype("f8") * 0.004
        heights, pitches = data[appliance + "_controls"].astype("f8").T * 0.001
    return votes, heights, pitches


def _hypotheses(points, appliance, votes, heights, *, bounds=None):
    """Search a 2 cm lattice with 64 votes per filter. Refine the top three translations."""
    from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

    grid = np.ones((122, 144, 65), bool)
    origin = np.array([-0.15, -0.72, 0.13])
    grid[tuple(np.rint((points - origin) * 100).astype(int).T)] = False
    weights = np.maximum(0, 1 - distance_transform_edt(grid) * 0.378).ravel().astype("f4")
    low, high = bounds if bounds is not None else _RANGES[appliance]
    anchors = (
        np.array(np.meshgrid(np.arange(low, high, 0.02), np.arange(-0.34, 0.341, 0.02), [_COUNTER]))
        .reshape(3, -1)
        .T
    )
    strides = np.array([grid.shape[1] * grid.shape[2], grid.shape[2], 1])
    shifts = np.rint((anchors - origin) * 100).astype("i4") @ strides
    field = votes[:, :64].copy()
    field[:, :, 2] += heights[:, None]
    offsets = np.rint(field * 100).astype("i4")
    cells = np.rint((anchors - origin) * 100)
    if np.any(cells.min(0) + offsets.min((0, 1)) < 0) or np.any(
        cells.max(0) + offsets.max((0, 1)) >= grid.shape
    ):
        raise ValueError("invalid_control_filter")
    index = offsets @ strides
    # Bound working memory even when the bank contains multiple orientations.
    scores = np.concatenate(
        [
            weights[block[:, None, :] + shifts[None, :, None]].mean(axis=-1)
            for block in np.array_split(index, max(1, len(index) // 24))
        ]
    )
    order = np.argsort(-scores.max(axis=1))[:22]
    near = np.argsort(-scores[order], axis=1)[:, :3]
    which = np.repeat(order, near.shape[1])
    pos = anchors[near.flatten()].copy()
    pos[:, 2] += heights[which]
    return pos, which


def _refine(points, features, pos):
    """Trim correspondences more aggressively as the registration converges."""
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    tree = cKDTree(points)
    for k in range(9):
        predicted = pos[:, None, :] + features
        err, j = tree.query(predicted, k=1, distance_upper_bound=0.03)
        w = np.maximum(0, 1 - err / (0.027 if k < 5 else 0.017))
        update = np.sum(w[:, :, None] * (points[np.minimum(j, len(points) - 1)] - predicted), axis=1)
        pos[:, :2] += 2.1 * update[:, :2] / np.maximum(w.sum(axis=-1, keepdims=True), 1)
    distances = tree.query(pos[:, None, :] + features, k=1, distance_upper_bound=0.016)[0]
    return (np.maximum(0, 1 - distances / 0.016) ** 1.5).mean(1)


def register(cloud, appliance, votes, heights, *, bounds=None):
    """Fit sparse surface votes to this observation, including competing translations."""
    x, y, z = cloud.T
    points = cloud[(x > 0.095) & (x < 0.92) & (abs(y) < 0.60) & (z > 0.250) & (z < 0.749)]
    if len(points) < 100:
        raise ValueError("appliance_not_visible")
    pos, which = _hypotheses(points, appliance, votes, heights, bounds=bounds)
    scores = _refine(points, votes[which], pos)
    return points, pos, which, scores


def estimate(cloud, appliance):
    votes, heights, pitches = _bank(appliance)
    _, pos, which, scores = register(cloud, appliance, votes, heights)
    best = int(np.argmax(scores))
    pitch = float(np.clip(pitches[which[best]], -np.pi / 2, 0.0))
    conflicts = (np.linalg.norm(pos - pos[best], axis=1) > 0.025) | (np.abs(pitches[which] - pitch) > 0.15)
    if scores[best] < 0.34 or np.any(scores[conflicts] > scores[best] - 0.025):
        raise ValueError("ambiguous_control")
    return pos[best], pitch
