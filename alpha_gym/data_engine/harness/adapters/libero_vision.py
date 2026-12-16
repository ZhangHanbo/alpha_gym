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


def _handle(cloud, rgb, table):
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
    return (
        (np.abs(cloud[..., 1] - lid[:, 1].max() - 0.03) < 0.014)
        & (np.abs(height - (top - table) / 2) < 0.020)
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


def locate(camera, query, mask=None):
    if query not in ("bowl", "plate", "middle drawer"):
        return dict(status="unsupported", reason="unknown_query")
    try:
        cloud, table = _back_project(camera)
        rgb = np.asarray(camera["rgb"], dtype=float)
        if rgb.shape != cloud.shape or (mask is not None and mask.shape != cloud.shape[:2]):
            raise ValueError("unaligned_frame")
        region = (
            _handle(cloud, rgb, table) if query == "middle drawer" else _dish(cloud, rgb, table, query, mask)
        )
        points = cloud[region]
        if len(points) < 5:
            raise ValueError("too_few_points")
    except (KeyError, ValueError, np.linalg.LinAlgError) as error:
        return dict(status="uncertain", reason=str(error))
    lo, hi = points.min(axis=0), points.max(axis=0)
    return dict(
        status="success",
        frame="world",
        position=((lo + hi) / 2).tolist(),
        extent_m=(hi - lo).tolist(),
        observed_points=len(points),
        method="depth_component" if mask is None else "segmented_depth_component",
    )
