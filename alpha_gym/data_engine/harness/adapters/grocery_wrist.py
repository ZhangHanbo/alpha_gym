"""Reobserve a partially occluded soup can from above using the measured hand pose."""

from __future__ import annotations

import numpy as np

QUERY = "alphabet soup lid from wrist"


def _cap(image):
    import cv2

    if image.shape != (128, 128, 3) or image.dtype != np.uint8:
        raise ValueError("requires_128px_wrist")
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    mask = (r > 45) & (r < 97) & (r - g >= 1) & (r - g <= 5) & (b - r >= 2) & (b - r <= 8)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype("u1"))
    caps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x < 2 or y < 2 or x + w > 126 or y + h > 107:
            continue
        if not 8 <= w <= 29 or not 0.8 <= h / w <= 1.2 or not 0.58 <= area / (w * h) <= 0.93:
            continue
        caps.append((centers[i], float(np.sqrt(area / np.pi)), labels == i))
    if len(caps) != 1:
        raise ValueError("wrist_lid_ambiguous")
    return caps[0]


def lid(obs, table_m):
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    if not 0.415 < table_m < 0.46:
        raise ValueError("outside_counter_workspace")
    view = obs["cameras"]["robot0_eye_in_hand"]
    center, radius, mask = _cap(view["rgb"])
    prop = obs["proprioception"]
    # Factory hand-to-camera transform. No access to per-scene extrinsics
    # even when the depth profile is available.
    hand = Rotation.from_quat(prop["robot0_eef_quat"])
    origin = hand.apply([0.05, 0.0, -0.097]) + prop["robot0_eef_pos"]
    # The asymmetric lid texture shifts the observed colour centroid 0.8 px.
    x, y = (center - [64.3, 63.5]) / 83.406424
    ray = hand.apply([-y, x, 1.0])
    if ray[2] > -0.85:
        raise ValueError("wrist_not_overhead")
    big = radius > 8.6
    height = 0.110 if big else 0.0735
    distance = (table_m + height - origin[2]) / ray[2]
    if not 0.26 < distance < 0.48:
        raise ValueError("outside_wrist_range")
    if "depth" in view:
        depth = np.asarray(view["depth"])[mask]
        z = float(np.median(depth))
        if not np.isfinite(z) or abs(z - distance) > 0.012:
            raise ValueError("inconsistent_lid_depth")
        distance = z
    point = origin + distance * ray
    return dict(
        status="success",
        position=[float(point[0]), float(point[1]), float(table_m)],
        frame="world",
        method="overhead_lid_v1",
        height_m=height,
    )
