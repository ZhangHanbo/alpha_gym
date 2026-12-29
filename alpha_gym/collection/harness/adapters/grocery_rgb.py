"""Image-only matching for LIBERO tabletop goods with abstention.

Each kernel stores a small appearance filter and a local offset to a
support-plane point. No absolute centres, instructions or rollout IDs are
loaded. The pixel-to-position regression is fitted offline per view family.
"""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("data") / "goods_rgb.npz"


def basis(pixel):
    x, y = (np.asarray(pixel) - 63.5) / 32
    return np.array([1, x, y, x * y, y**2, y**3, x * y**2, y**4, x * y**3])


def signature(rgb):
    """Coarse colour evidence for the support and camera family."""
    return rgb.astype(np.float32).reshape(8, 16, 8, 16, 3).mean(axis=(1, 3))


@lru_cache(maxsize=1)
def weights():
    fingerprint = sha256(WEIGHTS.read_bytes()).hexdigest()
    with np.load(WEIGHTS, allow_pickle=False) as raw:
        groups = json.loads(str(raw["groups"].item()))
        for family in groups:
            bank = family["filters"]
            for name, entries in bank.items():
                for entry in entries:
                    blob = raw[entry.pop("key")]
                    entry.update(
                        kernel=blob[:, :, :3].astype(np.float32), weight=blob[:, :, 3].astype(np.float32)
                    )
    return groups, fingerprint


def _estimate(rgb, name, group):
    import cv2

    image = rgb.astype(np.float32)
    squares = (image * image).sum(axis=-1)
    matches = []
    for item in group["filters"].get(name, ()):
        color = item["kernel"]
        weight = item["weight"]
        # Evaluate sum(weight * ||image - template||^2) without allocating
        # sliding RGB windows. Unobserved pixels have exactly zero weight.
        cost = cv2.matchTemplate(squares, weight, cv2.TM_CCORR)
        cost -= 2 * cv2.matchTemplate(image, color, cv2.TM_CCORR)
        cost += (color * color).sum()
        cost /= weight.sum() * 3
        offset = item["offset"]
        start, stop = group["workspace_rows"]
        cost[: max(0, int(start - offset[1])), :] = np.inf
        cost[max(0, int(stop - offset[1])) :, :] = np.inf
        minimum, _, (x, y), _ = cv2.minMaxLoc(cost)
        if not np.isfinite(minimum):
            continue
        shift = np.zeros(2)
        if 0 < y < cost.shape[0] - 1 and 0 < x < cost.shape[1] - 1:
            center = cost[y, x]
            a = np.array([cost[y, x - 1], cost[y - 1, x]])
            b = np.array([cost[y, x + 1], cost[y + 1, x]])
            if np.isfinite([a, b]).all():
                shift = 0.5 * (a - b) / np.maximum(a + b - 2 * center, 1.0)
        point = basis(np.array([x, y]) + offset + shift) @ group["regression"]
        # Extrapolation into the dark image corners can resemble a small can.
        # Stay in the calibrated central work surface on both camera rigs.
        if (np.abs(point[:2]) < 0.33).all():
            matches.append((max(0.0, minimum), point, item["appearance"]))
    if not matches:
        raise ValueError("grocery_not_visible")
    matches.sort(key=lambda t: t[0])
    score, peak, appearance = matches[0]
    if score > 34**2 or any(
        error < score + 20 and np.linalg.norm(point - peak) > 0.028 for error, point, _ in matches
    ):
        raise ValueError("ambiguous_grocery")
    local = [
        (e, v) for e, v, _ in matches if np.linalg.norm(v - peak) < 0.022 and e - score < max(55.0, score)
    ][:6]
    position = np.average([p for _, p in local], axis=0, weights=[1 / (e + 25) for e, _ in local])
    return position, appearance, float(np.sqrt(score))


def locate(rgb, query):
    if rgb.shape != (128, 128, 3) or rgb.dtype != np.uint8:
        return dict(status="unsupported", reason="requires_128px_rgb")
    groups, fingerprint = weights()
    scene = signature(rgb)
    errors = [np.mean((scene - g["background"]) ** 2) for g in groups]
    chosen = int(np.argmin(errors))
    group = groups[chosen]
    if errors[chosen] > 42**2 or sum(x < errors[chosen] + 60 for x in errors) > 1:
        return dict(status="uncertain", reason="unrecognized_work_surface")
    try:
        p, label, cost = _estimate(rgb, query, group)
    except ValueError as exc:
        return dict(status="uncertain", reason=str(exc))
    return dict(
        status="success",
        position=p.tolist(),
        frame="world",
        appearance=label,
        height_m=group["heights"][label],
        descriptor_distance=cost,
        weights_sha256=fingerprint,
        method="rgb_surface_filters_v1",
    )
