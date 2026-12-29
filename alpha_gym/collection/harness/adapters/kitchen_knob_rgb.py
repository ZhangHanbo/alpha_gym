"""Detect a row of stove controls in two fixed RGB images.

Votes along both directions of the image gradient locate the centres of
round dials of either polarity. Score whole banks using the fixed camera rig.
After base travel a larger independent search must confirm the local peak.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import kitchen_rgb
from .kitchen_dials import FL, FR, HORIZONTAL, RL, RR, WIDE
from .kitchen_knobs import _LAYOUTS


def _symmetry(image):
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f4")
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(dx, dy)
    y, x = np.where(magnitude > 20)
    strength = np.clip(magnitude[y, x] / 240, 0.1, 1.0)
    ax, ay = dx[y, x] / magnitude[y, x], dy[y, x] / magnitude[y, x]
    scores = np.zeros_like(gray)
    for radius in (3.0, 4.5, 6.0):
        for sign in (-1, 1):
            xx = np.rint(x + sign * ax * radius).astype(int)
            yy = np.rint(y + sign * ay * radius).astype(int)
            valid = (xx >= 0) & (yy >= 0) & (xx < 256) & (yy < 256)
            votes = np.bincount(yy[valid] * 256 + xx[valid], weights=strength[valid], minlength=65536)
            smooth = cv2.GaussianBlur(votes.reshape(256, 256).astype("f4"), (7, 7), 1.05)
            np.maximum(scores, smooth, out=scores)
    return scores


def _project(points, side):
    rays = np.einsum("...i,ij->...j", points * [1, side, 1] - kitchen_rgb._LEFT, kitchen_rgb._OPTICAL)
    scale = kitchen_rgb._FOCAL
    return (rays[..., :2] / rays[..., 2:] * [side * scale, scale] + 127.5).astype("f4")


def _patterns():
    yield from HORIZONTAL
    yield from WIDE
    for (spans, ids), z in zip(_LAYOUTS, (0.112, 0.105, 0.088), strict=True):
        roles = ["-"] * len(spans)
        for j, x in zip(ids, (FL, RL, RR, FR), strict=True):
            roles[j] = x
        yield z, spans, roles
    for spacing, z in ((0.104, 0.157), (0.126, 0.156), (0.124, 0.126)):
        yield z, tuple(np.arange(6) * spacing), (FL, RL, "-", "-", RR, FR)
    yield 0.424, (0, 0.119, 0.477, 0.596), (FL, RL, RR, FR)


@lru_cache(maxsize=24)
def _plane(z):
    """Cache projection indices only. The observation and its scores are episode-local."""
    low, high = (0.635, 0.835) if z > 0.31 else ((0.17, 0.449) if z > 0.2 else (0.103, 0.238))
    x, y = np.arange(low, high, 0.004), np.arange(0.55, -0.551, -0.002)
    yy, xx = np.meshgrid(y, x)
    points = np.stack([xx, yy, np.full_like(yy, z)], axis=-1)
    return x, y, tuple(_project(points, side) for side in (1, -1))


def _responses(scores, locations):
    import cv2

    return [
        cv2.remap(m, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        for m, uv in zip(scores, locations, strict=True)
    ]


def _row(scores, burner):
    import cv2

    fits = []
    for z, spans, roles in _patterns():
        if burner not in roles:
            continue
        x, y, maps = _plane(z)
        left, right = _responses(scores, maps)
        # A dial can be hidden behind the arm in one view. Prefer two votes
        # and suppress broad edges that also activate between controls.
        evidence = np.maximum(left, right) + 0.45 * np.minimum(left, right)
        evidence = np.maximum(0, evidence - 0.70 * cv2.blur(evidence, (59, 1)))
        count = int((1.09 - spans[-1]) / 0.002)
        columns = np.rint(np.array(spans) / 0.002).astype(int)
        peaks = np.stack([evidence[:, j : j + count] for j in columns])
        response = np.mean(np.log(0.15 + peaks), axis=0) + 0.03 * len(columns)
        center = y[:count] - spans[-1] * 0.5
        response[:, np.abs(center) > 0.21] = -np.inf
        i, j = np.unravel_index(response.argmax(), response.shape)
        if response[i, j] < 0.55:
            continue
        # Convert the optical disk centre to a grasp point on the projecting fin.
        overhead = 0.21 < z < 0.30
        estimate = np.array(
            [
                x[i] + (0.007 if overhead else -0.017),
                y[j] - spans[roles.index(burner)],
                z + (0.006 if overhead else 0.0),
            ]
        )
        fits.append((float(response[i, j]), estimate))
    if not fits:
        raise ValueError("incomplete_knob_row")
    fits.sort(key=lambda fit: -fit[0])
    confidence, point = fits[0]
    if any(v > confidence - 0.04 and np.linalg.norm(p - point) > 0.020 for v, p in fits[1:]):
        raise ValueError("ambiguous_knob_layout")
    return point


def _aligned(scores, expected):
    if expected is None:
        raise ValueError("missing_dial_approach")
    dx, dy = np.meshgrid(np.arange(-0.115, 0.115, 0.002), np.arange(-0.046, 0.047, 0.002))
    grid = expected + np.stack([dx, dy, np.zeros_like(dx)], axis=2)
    correction = [-0.012, 0, -0.005] if expected[2] > 0.21 else [0.013, 0, 0]
    points = grid + correction
    left, right = _responses(scores, (_project(points, 1), _project(points, -1)))
    score = np.sqrt((left + 0.15) * (right + 0.15)) - 0.17 * np.minimum(2, (dx**2 + dy**2) / 0.018**2)
    k = np.unravel_index(score.argmax(), score.shape)
    if score[k] < 1.1 or min(left[k], right[k]) < 0.40 or np.linalg.norm(grid[k] - expected) >= 0.017:
        raise ValueError("inconsistent_stereo_dial")
    return grid[k]


def estimate(cameras, burner, *, working, expected=None):
    views = kitchen_rgb.images(cameras)
    scores = tuple(_symmetry(view) for view in views)
    return _aligned(scores, expected) if working else _row(scores, burner)
