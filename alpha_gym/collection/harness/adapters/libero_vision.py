"""Public RGB-D geometry for the tabletop drawer, bowl and plate pilots.

The camera and proprioception share the LIBERO world frame. The priors below
describe shape and appearance, never an instance position or a task identifier.
"""

from __future__ import annotations

import numpy as np


def _mode_m(values):
    """Dominant horizontal surface from a millimetre height histogram."""
    bins, counts = np.unique(np.rint(values * 1000), return_counts=True)
    return bins[counts.argmax()] / 1000


def _back_project(camera):
    k = np.asarray(camera["intrinsics"], dtype=float)
    pose = np.asarray(camera["extrinsics"], dtype=float)
    depth = np.asarray(camera["depth"], dtype=float)
    if camera.get("frame", "world") != "world" or k.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError("invalid_camera")
    if not np.isfinite(k).all() or not np.isfinite(pose).all():
        raise ValueError("invalid_calibration")
    valid = np.isfinite(depth) & (depth > 0) & np.asarray(camera.get("depth_valid", True), dtype=bool)
    if valid.sum() < 32:
        raise ValueError("insufficient_depth")
    v, u = np.indices(depth.shape)
    rays = np.stack((u + 0.5, v + 0.5, np.ones_like(u)), axis=-1) @ np.linalg.inv(k).T
    cloud = (rays * np.where(valid, depth, 0)[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    cloud[~valid] = np.nan
    return cloud, _mode_m(cloud[valid, 2])


def _handle(cloud, rgb, table, query):
    # Fit the tabletop cabinet's dark horizontal top. Look for metal protruding
    # from the front (+y facing) edge at half the measured cabinet height.
    height = cloud[..., 2] - table
    dark = (rgb.mean(axis=2) < 65) & (height > 0.12) & (height < 0.31)
    surface = cloud[dark]
    if len(surface) < 32:
        raise ValueError("cabinet_not_visible")
    top = _mode_m(surface[:, 2])
    lid = surface[np.abs(surface[:, 2] - top) < 0.002]
    if len(lid) < 16 or np.ptp(lid[:, 0]) < 0.1:
        raise ValueError("cabinet_top_ambiguous")
    projection = cloud[..., 1] - lid[:, 1].max() - 0.03
    slide = (projection > 0.08) & (projection < 0.18) if query.startswith("open") else abs(projection) < 0.014
    fraction = {"top": 0.83, "middle": 0.5, "bottom": 0.17}[query.split()[-2]]
    return (
        slide
        & (np.abs(height - (top - table) * fraction) < 0.020)
        & (np.abs(cloud[..., 0] - lid[:, 0].mean()) < 0.16)
        & (np.ptp(rgb, axis=2) < 18)
    )


def _dish(cloud, rgb, table, query, mask):
    from scipy.ndimage import label  # type: ignore[import-untyped]

    height = cloud[..., 2] - table
    # Select the elevated rim for the deep bowl or the low rim for a plate.
    # A learned mask replaces the appearance test, never a GT instance mask.
    if query == "bowl":
        if mask is None:
            mask = (np.ptp(rgb, axis=2) < 20) & (rgb.mean(axis=2) > 45)
        mask = mask & (height > 0.031) & (height < 0.054)
        width = (0.058, 0.13)
    else:
        if mask is None:
            mask = (rgb[..., 0] - rgb[..., 2] > 5) & (rgb[..., 0] > 75)
        mask = mask & (height > 0.006) & (height < 0.023)
        width = (0.09, 0.16)
    labels, count = label(mask, np.ones((3, 3)))
    candidates = []
    for index in range(1, count + 1):
        region = labels == index
        points = cloud[region]
        if len(points) >= 12 and width[0] < np.ptp(points[:, 1]) < width[1]:
            candidates.append((len(points), region))
    if not candidates:
        raise ValueError("rim_not_visible")
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[1][0] >= 0.8 * candidates[0][0]:
        raise ValueError("ambiguous_rim")
    return candidates[0][1]


def _rim(cloud, rgb, table):
    """Fit the projected circle to a partially occluded bowl rim in the table plane."""
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    height = cloud[..., 2] - table
    points = cloud[(height > 0.041) & (height < 0.054) & (np.ptp(rgb, axis=2) < 20) & (rgb.mean(2) > 45)]
    if len(points) < 10:
        raise ValueError("partial_rim")
    neighbors = cKDTree(points).query_ball_point(points, 0.033)
    unseen = set(range(len(points)))
    matches = []
    while unseen:
        connected = {unseen.pop()}
        frontier = list(connected)
        while frontier:
            for neighbor in neighbors[frontier.pop()]:
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    connected.add(neighbor)
                    frontier.append(neighbor)
        if len(connected) < 8:
            continue
        rim = points[sorted(connected)]
        xy = rim[:, :2]
        if np.max(np.ptp(xy, axis=0)) < 0.06:
            continue
        design = np.c_[2 * xy, np.ones(len(xy))]
        x, y, c = np.linalg.lstsq(design, np.sum(xy**2, axis=1), rcond=None)[0]
        radius = np.sqrt(max(0, c + x * x + y * y))
        if not 0.045 < radius < 0.058 or np.std(np.linalg.norm(xy - [x, y], axis=1)) > 0.005:
            continue
        matches.append(
            dict(
                status="success",
                frame="world",
                method="rim_fit",
                position=[x, y, float(np.median(rim[:, 2]))],
                observed_points=len(rim),
                radius_m=radius,
            )
        )
    if not matches:
        raise ValueError("rim_not_visible")
    # Occlusion can split one rim into disconnected arcs. Use the largest
    # support only when all independently fitted centres agree to 6 mm.
    best = max(matches, key=lambda match: match["observed_points"])
    if any(np.linalg.norm(np.subtract(m["position"], best["position"])) > 0.006 for m in matches):
        raise ValueError("ambiguous_rim")
    return best


def locate(camera, query, mask=None):
    if query == "top drawer state":
        # Both hypotheses see the identical frame. A failed detector cannot
        # establish that the opposite state holds.
        opened = locate(camera, "open top drawer")
        closed = locate(camera, "top drawer")
        # The exposed drawer side walls also intersect the closed-depth band.
        # Require a thin handle for a closed hypothesis, a wide tray for open.
        a = opened["status"] == "success" and opened["extent_m"][0] >= 0.14
        b = closed["status"] == "success" and 0.045 <= closed["extent_m"][0] <= 0.13
        if a == b:
            return dict(status="uncertain", reason="ambiguous_drawer_state")
        return dict(opened if a else closed, opening="open" if a else "closed")
    if query not in (
        "bowl",
        "plate",
        "middle drawer",
        "top drawer",
        "open top drawer",
        "bowl rim",
        "open middle drawer",
        "bottom drawer",
        "open bottom drawer",
    ):
        return dict(status="unsupported", reason="unknown_query")
    try:
        cloud, table = _back_project(camera)
        rgb = np.asarray(camera["rgb"], dtype=float)
        if rgb.shape != cloud.shape or (mask is not None and mask.shape != cloud.shape[:2]):
            raise ValueError("unaligned_frame")
        if query == "bowl rim":
            return _rim(cloud, rgb, table)
        region = (
            _handle(cloud, rgb, table, query)
            if query.endswith("drawer")
            else _dish(cloud, rgb, table, query, mask)
        )
        points = cloud[region]
        if len(points) < 5:
            raise ValueError("too_few_points")
    except (KeyError, ValueError, np.linalg.LinAlgError) as error:
        return dict(status="uncertain", reason=str(error))
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2
    return dict(
        status="success",
        frame="world",
        position=center.tolist(),
        extent_m=(hi - lo).tolist(),
        observed_points=len(points),
        method="depth_component" if mask is None else "segmented_depth_component",
    )
