"""Locate countertop controls by fitting both RGB silhouettes in the fixed stereo rig.

Project control-relative outline samples under a shared planar translation.
Contrast at the expected orientation provides a vote regardless of colour.
The fit never takes a camera transform, depth, scene ID or a prior observation.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import kitchen_control_fit as depth_filters
from . import kitchen_rgb as rig
from .kitchen_knob_rgb import _project

_WEIGHTS = Path(__file__).with_name("data") / "contours.npz"
_SIDES = (1, -1)


@lru_cache(maxsize=6)
def _filters(key, weights=None):
    with np.load(weights or _WEIGHTS, allow_pickle=False) as archive:
        data = np.cumsum(archive[key], axis=3, dtype=np.int16)
    # Store camera-relative offsets in float32 once for all candidate translations.
    directions = data[..., 3].astype("i4")
    points = data[..., :3].astype("f4") * 0.002
    offsets = []
    for camera, side in enumerate(_SIDES):
        xyz = points[:, :, camera] * np.array([1, side, 1], dtype="f4")
        offsets.append(np.einsum("...i,ij->...j", xyz, rig._OPTICAL.astype("f4")))
    return offsets, directions


def _gradients(image):
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f4")
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(dx, dy)
    strength = np.clip((magnitude - 30) / 150, 0, 1)
    maps = []
    for angle in np.arange(8) * np.pi / 8:
        alignment = abs(dx * np.cos(angle) + dy * np.sin(angle)) / np.maximum(magnitude, 1)
        field = strength * alignment**8
        maps.append((cv2.GaussianBlur(field, (9, 9), 1.68), cv2.GaussianBlur(field, (5, 5), 0.78)))
    return np.stack(maps, axis=1).reshape(2, -1)


def _votes(positions, ids, features, fields, *, fine=False, stride=1):
    """Score both views in bounded batches. Never wrap an off-image index."""
    offsets, directions = features
    bins = np.clip(np.rint(positions[:, 1] / 0.14).astype(int) + 2, 0, 4)
    scores = np.zeros(len(ids), "f4")
    for camera, side in enumerate(_SIDES):
        image = fields[camera][int(fine)]
        centers = np.einsum("ni,ij->nj", positions * [1, side, 1] - rig._LEFT, rig._OPTICAL).astype("f4")
        for start in range(0, len(ids), 3200):
            region = slice(start, start + 3200)
            row, view = ids[region], bins[region]
            rays = offsets[camera][row, view, ::stride] + centers[region, None, :]
            x = np.rint(rays[:, :, 0] * (side * rig._FOCAL) / rays[:, :, 2] + 127.5).astype("i4")
            y = np.rint(rays[:, :, 1] * rig._FOCAL / rays[:, :, 2] + 127.5).astype("i4")
            visible = (x >= 0) & (x < 256) & (y >= 0) & (y < 256)
            angle = directions[row, view, camera, ::stride]
            index = (angle * 256 + y) * 256 + x
            scores[region] += 0.5 * np.mean(image[np.where(visible, index, 0)] * visible, axis=1)
    return scores


def _candidates(positions, ids, scores, limit):
    """Keep independent translation peaks so a nearby duplicate cannot hide a tie."""
    # Separate spatial cells per filter. Every retained candidate has an
    # actual image score, including competing placements of the same appliance.
    cells = np.rint(positions[:, :2] * 50).astype("i4")
    keys = (ids * 100 + cells[:, 0]) * 100 + cells[:, 1]
    order = np.argsort(-scores, kind="stable")
    _, keep = np.unique(keys[order], return_index=True)
    selected = order[np.sort(keep)[:limit]]
    return positions[selected], ids[selected], scores[selected]


def _search(views, key, heights, *, bounds=None, weights=None):
    features = _filters(key) if weights is None else _filters(key, weights)
    if len(heights) != len(features[1]):
        raise ValueError("inconsistent_contour_filters")
    fields = [_gradients(image) for image in views]
    name = "electric_kettle" if key == "open_kettle" else key
    low, high = bounds if bounds is not None else depth_filters._RANGES[name]
    xy = np.stack(np.meshgrid(np.arange(low, high, 0.02), np.arange(-0.34, 0.341, 0.02)), axis=-1).reshape(
        -1, 2
    )
    ids = np.repeat(np.arange(len(heights)), len(xy))
    positions = np.empty((len(ids), 3))
    positions[:, :2] = np.tile(xy, (len(heights), 1))
    positions[:, 2] = heights[ids] + depth_filters._COUNTER
    scores = _votes(positions, ids, features, fields, stride=4)
    top = np.argsort(-scores, kind="stable")[:140]
    positions, ids = positions[top], ids[top]
    # Refine translations around each coarse peak down to two millimetres.
    for radius, samples, count, fine in ((0.012, 5, 88, False), (0.005, 5, 48, True), (0.002, 3, 24, True)):
        steps = np.linspace(-radius, radius, samples)
        shifts = np.array(np.meshgrid(steps, steps, [0])).reshape(3, -1).T
        positions = (positions[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
        ids = np.repeat(ids, len(shifts))
        scores = _votes(positions, ids, features, fields, fine=fine)
        positions, ids, scores = _candidates(positions, ids, scores, count)
    return positions, ids, scores


def locate(views, key, parameters):
    positions, ids, scores = _search(views, key, parameters[:, 0])
    params = parameters[ids]
    conflicts = (np.linalg.norm(positions - positions[0], axis=1) > 0.019) | (
        abs(params[:, 1] - params[0, 1]) > 0.26
    )
    if scores[0] < 0.23 or np.any(scores[conflicts] > scores[0] - 0.017):
        raise ValueError("ambiguous_contour")
    return positions[0].copy(), params[0]


def loaded_slot(views, center, lid_height, separation):
    """Find a warm bread crust in the rectified top plane of a two-bank toaster."""
    import cv2

    x, y = np.meshgrid(np.arange(0.065, 0.246, 0.005), np.arange(-0.13, 0.131, 0.005))
    points = np.stack([x, y, np.full_like(x, lid_height)], axis=-1) + center
    evidence = np.zeros(2)
    for side, view in zip(_SIDES, views, strict=True):
        uv = _project(points, side)
        rgb = cv2.remap(view, uv[:, :, 0], uv[:, :, 1], cv2.INTER_LINEAR).astype("f4")
        r, g, b = rgb.transpose(2, 0, 1)
        response = np.clip(np.minimum(r - g - 4, g - b - 1), 0, 20) * (r > 47)
        # Ignore an occluding wall or a wood-coloured worktop under the projection.
        if np.mean(response > 3) > 0.42:
            continue
        profile = np.array([response[abs(y - h) < 0.010].sum() for h in np.arange(-0.12, 0.121, 0.02)])
        profile = np.maximum(0, profile - np.median(profile))
        evidence += [max(profile[:6]), max(profile[7:])]
    if evidence.max() < 320 or evidence.min() > evidence.max() * 0.5:
        raise ValueError("ambiguous_loaded_slot")
    return separation if evidence[1] > evidence[0] else -separation
