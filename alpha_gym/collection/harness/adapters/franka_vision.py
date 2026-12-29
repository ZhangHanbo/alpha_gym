"""Detect tabletop blocks and target pads from the public overhead camera."""

from __future__ import annotations

import numpy as np

COLORS = ("red", "green", "blue")


def _regions(mask):
    pixels = set(map(tuple, np.argwhere(mask)))
    while pixels:
        region = [pixels.pop()]
        for y, x in region:
            for point in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if point in pixels:
                    pixels.remove(point)
                    region.append(point)
        if len(region) > 15:
            yield np.array(region).T


def _square(points):
    """Fit a rotated square to a small top face using pixel-centre support."""
    angles = np.linspace(-np.pi / 4, np.pi / 4, 181)
    axes = np.array([np.cos(angles), np.sin(angles)])
    projections = np.stack([points @ axes, points @ (axes[::-1] * [[-1], [1]])])
    lo, hi = projections.min(axis=1), projections.max(axis=1)
    corner = np.argmin((hi - lo).max(axis=0))
    yaw = angles[corner]
    mid = (lo + hi)[:, corner] / 2
    center = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ mid
    return center, yaw


def locate(frame, profile):
    if profile not in ("robot_rgbd", "benchmark_rgb"):
        return dict(status="unsupported", reason="profile")
    if profile == "robot_rgbd" and not {"depth", "intrinsics", "extrinsics"} <= frame.keys():
        return dict(status="unsupported", reason="missing_calibrated_depth")
    rgb = np.asarray(frame["rgb"], dtype=float)
    peak = np.max(rgb, axis=2)
    # Saturated coloured cubes on desaturated support pads.
    saturated = (peak >= 95) & (peak > 2 * np.min(rgb, axis=2))
    blocks = []
    pads = {}
    if profile != "robot_rgbd":
        return _vision_rgb(rgb, peak, saturated)
    # PyBullet TinyRenderer samples integer x and vertically flipped integer y.
    intrinsic = frame["intrinsics"]
    origin = np.asarray(frame["extrinsics"])[:3, 3]
    rotation = np.asarray(frame["extrinsics"])[:3, :3]
    center = np.asarray(intrinsic)[:2, 2] + [0.5, -0.5]
    focal = np.diag(intrinsic)[:2]
    depth = np.asarray(frame["depth"])
    saturated &= np.asarray(frame.get("depth_valid", True)) & np.isfinite(depth)

    def xyz(x, y):
        rays = np.c_[((np.c_[x, y] - center) / focal), np.ones(len(y))]
        return (rays * depth[y, x, None]) @ rotation.T + origin

    for y, x in _regions(saturated):
        cloud = xyz(x, y)
        top = np.max(cloud[:, 2])
        if not 0.03 < top < 0.085:
            continue
        face = cloud[cloud[:, 2] > top - 0.001, :2]
        if len(face) < 19:
            continue
        xy, yaw = _square(face)
        color = COLORS[np.argmax(rgb[y, x].mean(axis=0))]
        blocks.append(dict(color=color, xy=xy.tolist(), yaw=float(yaw), size=float(top)))
    # The three target rectangles are tinted red, green and blue from left to right.
    for channel, label in enumerate(("left", "center", "right")):
        mask = (rgb[:, :, channel] == peak) & (peak >= 200) & (np.ptp(rgb, axis=2) >= 35) & ~saturated
        y, x = np.nonzero(mask)
        points = xyz(x, y)
        flat = points[(points[:, 1] < 0) & (points[:, 2] > 0.001) & (points[:, 2] < 0.01)]
        if len(flat) >= 200:
            lower, upper = np.quantile(flat[:, :2], [0.005, 0.995], axis=0)
            pads[label] = ((lower + upper) / 2).tolist()
    return dict(status="success", blocks=sorted(blocks, key=lambda b: b["xy"]), pads=pads)


def _vision_rgb(rgb, peak, saturated):
    """Weak perspective from the tabletop silhouette, corrected using visible side areas.

    The worktop spans the known distance between robot mounts. Estimate
    perspective shrinkage from cube geometry, without a calibration matrix.
    """
    from alpha_gym.simulations.pybullet.config import DualFrankaConfig

    h, w = peak.shape
    bright = peak > 100
    cols = np.nonzero(bright.sum(axis=0) > h * 0.3)[0]
    rows = np.nonzero(bright.sum(axis=1) > w * 0.3)[0]
    if not len(cols) or not len(rows):
        return dict(status="uncertain", reason="table_not_visible")
    base = DualFrankaConfig()
    distance = base.right_base_position[0] - base.left_base_position[0]
    center = np.array([cols.mean(), rows.mean()])
    # Include the last column and half a pixel of boundary on either side.
    scale = (cols[-1] - cols[0] + 2) / distance

    def xy(x, y):
        return (np.c_[x, y] - center) / scale * [1, -1]

    principal = (np.array([w / 2, h / 2 - 1]) - center) / scale * [1, -1]
    faces = []
    depths = []
    for y, x in _regions(saturated):
        if abs(x.mean() - center[0]) > 0.42 * len(cols):
            continue
        intensity = peak[y, x]
        face = intensity >= 0.96 * intensity.max()
        if face.sum() < 19:
            continue
        color = COLORS[np.argmax(rgb[y, x].mean(axis=0))]
        pos, yaw = _square(xy(x[face], y[face]))
        size = np.sqrt(face.sum()) / scale
        cc, ss = np.cos(yaw), np.sin(yaw)
        distance = np.maximum(np.abs((pos - principal) @ [[cc, -ss], [ss, cc]]) - size / 2, 0).sum()
        # Side faces are foreshortened in proportion to the ratio
        # of projected radial distance and overhead camera height.
        if distance > 0.28:
            depths.append(distance * face.sum() / max(1, (~face).sum()))
        faces.append((pos, yaw, size, color))
    if not depths:
        return dict(status="uncertain", reason="no_visible_blocks")
    altitude = float(np.median(depths))
    if altitude < 0.5:
        return dict(status="uncertain", reason="low_parallax")
    blocks = []
    for pos, yaw, size, color in faces:
        shrink = altitude / (altitude + size)
        blocks.append(
            dict(
                color=color,
                xy=(principal + (pos - principal) * shrink).tolist(),
                size=float(size * shrink),
                yaw=float(yaw),
            )
        )
    pads = {}
    for channel, label in enumerate(("left", "center", "right")):
        mask = (rgb[:, :, channel] == peak) & (peak >= 200) & (np.ptp(rgb, axis=2) >= 35) & ~saturated
        mask[: int(center[1])] = False
        for y, x in _regions(mask):
            if len(x) > 500:
                pads[label] = xy(x, y).mean(axis=0).tolist()
                break
    return dict(status="success", blocks=sorted(blocks, key=lambda b: b["xy"]), pads=pads)
