"""Find a pale plate with a coloured rim on a raised, dark support.

Use only the current pixels and an offline camera homography. The projected
real-world radii account for perspective and the plate's apparent size.
"""

from __future__ import annotations

import math

import numpy as np

from .libero_landmarks import _bank

METHOD = "raised_plate_rgb_v1"
_RADII = (0.019, 0.036, 0.053, 0.059, 0.063, 0.067, 0.077, 0.086)
_RAYS = 32


def _centers(rgb, plane):
    import cv2

    r, g, b = np.moveaxis(rgb, -1, 0)
    red = (r > g + 10) & (g < 147) & (r > b + 8) & (r < 180) & (g > 45)
    near = cv2.dilate(red.astype(np.uint8), np.ones((15, 15), np.uint8))
    y, x = np.where((near != 0) & (g > 78) & (g < 172) & (r - g < 11) & (r > 80))
    xyw = plane @ np.stack([x, y, np.ones_like(x)])
    xy = (xyw[:2] / xyw[2]).T
    return xy[(abs(xy[:, 0]) < 0.43) & (abs(xy[:, 1]) < 0.42)]


def _scores(rgb, centers, projection):
    # Sample the interior, rim and surrounding surface along each ray.
    angle = np.arange(_RAYS) * (2 * np.pi / _RAYS)
    unit = np.stack([np.cos(angle), np.sin(angle)])
    xy = centers[:, None, :, None] + np.array(_RADII)[:, None, None] * unit
    pixels = projection @ np.concatenate((xy, np.ones_like(xy[:, :, :1])), axis=2)
    x, y = np.rint(pixels[:, :, :2] / pixels[:, :, 2:]).astype(int).transpose(2, 0, 1, 3)
    visible = ((x >= 0) & (x < 128) & (y >= 0) & (y < 128)).all(axis=(1, 2))
    r, g, b = rgb[y.clip(0, 127), x.clip(0, 127)].transpose(3, 0, 1, 2)
    rim = (r - g > 13) & (r - b > 12) & (g > 48) & (g < 153)
    support = rim[:, 2:6].any(axis=1).sum(axis=1)
    contrast = g[:, :2].mean(axis=(1, 2)) - g[:, 2:6].min(axis=1).mean(axis=1)
    spread = g[:, :2].std(axis=(1, 2))
    outside = g[:, 6:].std(axis=(1, 2))
    valid = visible & (contrast >= 42) & (support >= 13) & (outside >= 34) & (spread <= 16)
    return np.where(valid, contrast + support - spread, 0.0)


def _fit(rgb, plane):
    centers = _centers(rgb, plane)
    if not len(centers):
        return None
    inverse = np.linalg.inv(plane)
    # Bound the temporary ray buffers even for highly textured inputs.
    score = np.concatenate([_scores(rgb, centers[i : i + 128], inverse) for i in range(0, len(centers), 128)])
    best = centers[score.argmax()]
    distance = np.linalg.norm(centers - best, axis=1)
    if score.max() < 57 or (score[distance > 0.04] >= 57).any():
        return None
    cluster = distance < 0.019
    return np.average(centers[cluster], axis=0, weights=score[cluster] ** 2)


def locate(rgb):
    rgb = np.asarray(rgb)
    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
        return None
    classes, identity = _bank()
    for calibration in classes["serving plate"]:
        height = calibration["height"]
        if 0.94 < height < 0.95:
            center = _fit(rgb.astype(float), np.asarray(calibration["plane"]))
            if center is not None:
                return dict(
                    status="success",
                    method=METHOD,
                    frame="world",
                    position=[*center.tolist(), height],
                    weights_sha256=identity,
                )
            break
    return None


def valid(receipt):
    pos = receipt.get("position")
    return (
        set(receipt) == {"position", "weights_sha256", "status", "method", "frame"}
        and receipt["status"] == "success"
        and receipt["method"] == METHOD
        and receipt["frame"] == "world"
        and isinstance(pos, list)
        and len(pos) == 3
        and all(type(n) in (float, int) and math.isfinite(n) for n in pos)
        and abs(pos[0]) < 0.43
        and abs(pos[1]) < 0.42
        and 0.94 < pos[2] < 0.95
        and receipt["weights_sha256"] == _bank()[1]
    )
