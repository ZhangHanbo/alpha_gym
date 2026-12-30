"""Sparse visual landmarks for LIBERO. The runtime has no task, reset or object handles.

Calibration is fixed per physical camera mount. Kernels contain only local
colours, a visible support mask and offsets relative to that patch. The
translation is estimated from the current RGB image on every request.
"""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("data") / "landmarks.npz"
_CARTON_WHITE = 85.0


@lru_cache(maxsize=1)
def _bank():
    with np.load(WEIGHTS, allow_pickle=False) as arrays:
        data = json.loads(arrays["metadata"].item())
    return data["classes"], sha256(WEIGHTS.read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def _filters(query):
    """A policy usually requests two landmarks. Decompress just those kernels."""
    classes, _ = _bank()
    rows = []
    with np.load(WEIGHTS, allow_pickle=False) as arrays:
        for item in classes.get(query, ()):
            raw = arrays[item["filter"]].astype(np.float32)
            if query == "pudding pack":
                # Discard the context border. A bright mug can cover it
                # after the first placement, while the carton remains visible.
                raw[:2] = raw[-2:] = 0
                raw[:, :2] = raw[:, -2:] = 0
                raw[:, :, :3] = np.minimum(raw[:, :, :3], _CARTON_WHITE)
                if raw[:, :, 3].sum() < 28:
                    continue
            rows.append((item, raw[:, :, :3], raw[:, :, 3]))
    return rows


def _point(pixel, height, plane):
    scaled = np.asarray(plane) @ np.r_[pixel, 1.0]
    if scaled[2] < 0.1:
        raise ValueError("unprojectable_surface")
    return np.r_[scaled[:2] / scaled[2], height]


def _matches(camera, query):
    import cv2

    rgb = np.asarray(camera["rgb"])
    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
        raise ValueError("requires_128px_rgb")
    frame = rgb.astype(np.float32)
    if query == "pudding pack":
        np.minimum(frame, _CARTON_WHITE, out=frame)
    squared = (frame * frame).sum(-1)
    for item, color, mask in _filters(query):
        costs = cv2.matchTemplate(squared, mask, cv2.TM_CCORR)
        costs -= 2 * cv2.matchTemplate(frame, color, cv2.TM_CCORR)
        costs += (color * color).sum()
        costs /= 3.0 * mask.sum()
        score, _, (x, y), _ = cv2.minMaxLoc(costs)
        if not np.isfinite(score) or score > 42**2:
            continue
        shift = np.zeros(2)
        if 0 < x < costs.shape[1] - 1 and 0 < y < costs.shape[0] - 1:
            a = np.array([costs[y, x - 1], costs[y - 1, x]])
            b = np.array([costs[y, x + 1], costs[y + 1, x]])
            shift = 0.5 * (a - b) / np.maximum(a + b - 2 * score, 1.0)
        pixel = np.array([x, y]) + item["offset"] + shift
        pos = _point(pixel, item["height"], item["plane"])
        if abs(pos[0]) < 0.68 and abs(pos[1]) < 0.59:
            yield max(0.0, score), pos, item


def locate(camera, query):
    try:
        if query == "plate on worktop":
            # At the far edge of the worktop, the open circles of the rack
            # can look like the unoccluded part of a white plate. Require
            # the plate to be in front of the stove and on the work surface.
            candidates = sorted(
                (c for c in _matches(camera, "counter plate") if -0.26 < c[1][0] < 0.23 and c[0] < 25**2),
                key=lambda c: c[0],
            )
        elif query in ("left yellow book", "right yellow book"):
            # Both yellow covers match the same templates. Select by their
            # order in the current view, relative to the dark middle book.
            middle = locate(camera, "black book")
            if middle["status"] != "success":
                return middle
            side = -1 if query == "left yellow book" else 1
            candidates = sorted(
                (
                    c
                    for c in _matches(camera, query)
                    if 0.045 < side * (c[1][1] - middle["position"][1]) < 0.22
                ),
                key=lambda c: c[0],
            )
        elif query == "microwave door":
            # A similar edge elsewhere in the image cannot be a handle unless
            # it also lies on the door arc of the visible housing.
            from .libero_microwave import estimate

            housing = locate(camera, "microwave housing")
            if housing["status"] != "success":
                return housing
            candidates = []
            for match in _matches(camera, query):
                try:
                    estimate(housing, dict(position=match[1], frame="world"), opening=None)
                except ValueError:
                    continue
                candidates.append(match)
            candidates.sort(key=lambda c: c[0])
        else:
            candidates = sorted(_matches(camera, query), key=lambda c: c[0])
        if not candidates:
            return dict(status="uncertain", reason="landmark_not_visible")
        score, best, template = candidates[0]
        if query == "pudding pack" and score > 13**2:
            return dict(status="uncertain", reason="carton_not_visible")
        if any(other <= score + 18 and np.linalg.norm(p - best) > 0.026 for other, p, _ in candidates[1:]):
            return dict(status="uncertain", reason="ambiguous_landmark")
        chosen = [
            (err, p)
            for err, p, t in candidates[:7]
            if np.linalg.norm(p - best) < 0.02 and err < score * 1.7 + 40
        ]
        center = np.average([p for _, p in chosen], axis=0, weights=[1 / (err + 25) for err, _ in chosen])
        return dict(
            status="success",
            position=center.tolist(),
            frame="world",
            method="local_rgb_landmark_v1",
            descriptor_distance=float(np.sqrt(score)),
            weights_sha256=_bank()[1],
            **({"height_m": 0.062} if query == "tray" else {}),
            **({"radius_m": template["radius_m"]} if "radius_m" in template else {}),
            **({"direction": template["direction"]} if "direction" in template else {}),
        )
    except (KeyError, ValueError, np.linalg.LinAlgError) as err:
        return dict(status="uncertain", reason=str(err))
