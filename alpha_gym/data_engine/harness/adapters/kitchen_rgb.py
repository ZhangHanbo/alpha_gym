"""RoboCasa RGB localization in a fixed, offline-calibrated robot rig.

The moving wrist uses measured robot proprioception. All camera intrinsics,
hand-eye transforms and plane heights are fixed at robot setup. Every
horizontal position is fitted on current RGB images.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .restock_order import push_interval, push_reach

# Factory optics expressed in the robot base. Right and left are mirror mounts.
_LEFT = np.array([-0.5, 0.35, 1.05])
_OPTICAL = np.array(
    [
        [-0.2019736, -0.5281293, 0.8247946],
        [-0.9792974, 0.0972611, -0.1775299],
        [0.0135383, -0.8435756, -0.5368398],
    ]
)
_FOCAL = 128 * np.sqrt(3.0)
_COUNTER = 0.222
_STATIONS = 0.279
_LID = 0.339
WRIST_FOCAL = 166.81285


def wrist(obs):
    """Factory hand-eye constants. The pose is measured, never taken from the commanded waypoint."""
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    image = obs["cameras"].get("robot0_eye_in_hand", {}).get("rgb")
    if not isinstance(image, np.ndarray) or image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError("wrist_image_missing")
    state = obs.get("proprioception", {})
    origin = np.asarray(state.get("end_effector_position_relative"), dtype=float)
    quat = np.asarray(state.get("end_effector_rotation_relative"), dtype=float)
    if (
        origin.shape != (3,)
        or quat.shape != (4,)
        or not np.isfinite(origin).all()
        or not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3)
    ):
        raise ValueError("wrist_pose_missing")
    rot = Rotation.from_quat(quat)
    center = origin + rot.apply([0.05, 0.0, -0.097])
    basis = (rot * Rotation.from_euler("z", np.pi / 2)).as_matrix()
    return center, basis, image


def wrist_plane(obs, height):
    """Project overhead wrist pixels onto an offline-calibrated horizontal plane."""
    center, basis, image = wrist(obs)
    if basis[2, 2] > -0.99 or not 0.07 < center[2] - height < 0.45:
        raise ValueError("invalid_overhead_view")
    # All rays are below the horizon at the accepted tilt.
    v, u = np.mgrid[0:256, 0:256]
    rays = np.stack([u - 127.5, v - 127.5, np.full_like(u, WRIST_FOCAL, dtype=float)], axis=-1) @ basis.T
    return center + rays * ((height - center[2]) / rays[:, :, 2:]), image


def images(cameras):
    views = []
    for side in ("left", "right"):
        view = cameras.get("robot0_agentview_" + side, {})
        if set(view) != {"rgb"} or view["rgb"].shape != (256, 256, 3) or view["rgb"].dtype != np.uint8:
            raise ValueError("fixed_stereo_rgb_required")
        views.append(view["rgb"])
    return views


@lru_cache(maxsize=12)
def _strip(side, packing, front, near=False):
    # Sample candidate planes at a 2 mm pitch. Follow the long straight seams
    # in robot coordinates, where they are parallel despite perspective.
    origin = 0.32 if near else (0.45 if packing else 0.15)
    low = origin - (0.23 if front else 0)
    xx = np.arange(low, low + 0.395, 0.002)
    yy = np.arange(0.21 if packing else 0.14, 0.70, 0.004)
    x, y = np.meshgrid(xx, yy)
    points = np.stack([x, y, np.full_like(x, 0.17 if front else _COUNTER)], axis=2)
    q = (points - _LEFT) @ _OPTICAL
    uv = q[:, :, :2] / q[:, :, 2:] * [_FOCAL * side, _FOCAL] + 127.5
    valid = np.max(abs(uv - 127.5), axis=2) < 126
    return xx[2:-2], yy, uv.astype("f4"), valid[:, 4:] & valid[:, :-4]


def _response(image, side, packing, front=False, *, near=False):
    import cv2

    xx, yy, uv, valid = _strip(side, packing, front, near)
    pixels = cv2.remap(image, uv[:, :, 0], uv[:, :, 1], cv2.INTER_LINEAR).astype("f4")
    response = np.mean(abs(pixels[:, 4:] - pixels[:, :-4]), axis=2)
    gradients = valid * np.minimum(response, 60)
    return xx, yy, gradients


def _peaks(values, distance, height):
    """Keep the strongest distinct edge in each narrow band."""
    rising = values[1:-1] > values[:-2]
    falling = values[1:-1] >= values[2:]
    indices = np.flatnonzero(rising & falling & (values[1:-1] >= height)) + 1
    selected: list[int] = []
    for i in sorted(indices, key=lambda k: -values[k]):
        if all(abs(i - other) >= distance for other in selected):
            selected.append(int(i))
    return selected


def drawer(views, instruction, packing):
    side = 1 if "left drawer" in instruction else -1 if "right drawer" in instruction else 0
    if not side:
        raise ValueError("drawer_side_missing")
    image = views[0 if side > 0 else 1]
    try:
        return _drawer_edges(image, side, packing)
    except ValueError as exc:
        if not packing or str(exc) != "missing_counter_lip":
            raise
    # A narrow aisle can put the counter in the foreground. Only try this
    # disjoint band when no normal lip was detected. Require a broad face
    # as an independent check against a false edge on the loaded board.
    return _drawer_edges(image, side, packing, near=True)


def valid_near_edges(drawer, height):
    """Validate both detected lips and the in-panel push produced by the close-range scan."""
    center, width, back = drawer["center"], drawer["width"], drawer["back"]
    if not (
        0.23 <= width < 0.50
        and 0.21 <= abs(center) < 0.70
        and abs(center) - width / 2 >= 0.21 - 1e-8
        and abs(center) + width / 2 <= 0.70 + 1e-8
        and 0.383 - 1e-8 <= back <= 0.543 + 1e-8
        and 0.173 - 1e-8 <= back - drawer["front"] <= 0.312 + 1e-8
        and height == _COUNTER
    ):
        return False
    reach = push_reach(1 if center > 0 else -1, back, rgb=True)
    target = float(np.clip(reach, *push_interval(center, width)))
    return abs(target - drawer["contact_y"]) < 1e-8


def _drawer_edges(image, side, packing, *, near=False):
    x, _, grad = _response(image, side, packing, near=near)
    scores = grad.mean(0)
    peaks = _peaks(scores, distance=8, height=1.9 if packing else 2.8)
    gap = 0.038 if packing else 0.026
    pairs = [
        (scores[k] + scores[j] - 700 * abs(x[j] - x[k] - gap), j)
        for k in peaks
        for j in peaks
        # The packing table stands in front of the cabinets. Reject the
        # much stronger foreground edges of its pads and the open front.
        if abs(x[j] - x[k] - gap) < 0.009 and (not packing or (0.38 < x[j] < 0.54 if near else x[j] > 0.54))
    ]
    if not pairs or max(pairs)[0] < 14:
        raise ValueError("missing_counter_lip")
    back = float(x[max(pairs)[1]] + 0.003)
    x, y, grad = _response(image, side, packing, True, near=near)
    visible = (back - x > 0.157) & (back - x < 0.296)
    strengths = grad.mean(0)
    peaks = _peaks(strengths, distance=6, height=3)
    likely = [k for k in peaks if visible[k]]
    if not likely and scores.max() > 32 and not packing:
        # Drawer face cropped by the foreground. Fit the visible exposed
        # sides and use a conservative leading bound only when the rim is clear.
        likely = [int(np.argmin(abs(x - (back - 0.216))))]
    if not likely:
        raise ValueError("missing_drawer_lip")
    idx = max(likely, key=lambda k: strengths[k] - 200 * abs(back - 0.222 - x[k]))
    panel = y[grad[:, max(0, idx - 2) : idx + 3].max(1) > 9]
    if len(panel) < 20:
        panel = y[grad[:, (back - x > 0.18) & (back - x < 0.278)].max(1) > 6]
    if len(panel) < 20:
        raise ValueError("drawer_not_observed")
    lo, hi = np.quantile(panel, [0.03, 0.97])
    width = float(hi - lo)
    if width < (0.23 if near else 0.12):
        raise ValueError("drawer_ambiguous")
    front = float(x[idx] - 0.016)
    center = float(side * (lo + hi) / 2)
    result = dict(front=front, back=back, center=center, width=width)
    if packing:
        reach = push_reach(side, back, rgb=True)
        result["contact_y"] = float(np.clip(reach, *push_interval(center, width)))
    elif side < 0 and center < -0.35 and width > 0.22:
        # A vertical wrist at the far right can exhaust elbow travel.
        # Move inwards while keeping both fingers inside the visible panel.
        result["contact_y"] = -float(np.clip(0.316, lo + 0.085, hi - 0.085))
    if near and not valid_near_edges(result, _COUNTER):
        raise ValueError("drawer_ambiguous")
    return dict(
        status="success",
        frame="robot_base",
        height=_COUNTER,
        drawer=result,
        method="rgb_projected_near_edges_v1" if near else "rgb_projected_edges_v1",
    )


@lru_cache(maxsize=2)
def _rays(side):
    y, x = np.indices((256, 256))
    ray = np.stack([(x - 127.5) / _FOCAL * side, (y - 127.5) / _FOCAL, np.ones_like(x)], axis=-1) @ _OPTICAL.T
    ray[:, :, 1] *= side
    return ray


def _plane(side, height):
    origin = _LEFT * [1, side, 1]
    ray = _rays(side)
    return origin + (height - origin[2]) / ray[:, :, 2:] * ray


def _centers(image, side):
    import cv2

    r, g, b = image.astype(float).transpose(2, 0, 1)
    mask = (r > 207) & (abs(g - 0.35 * r) < 8) & (b < 20)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    plane = _plane(side, _LID)
    for i in range(1, n):
        area = stats[i, -1]
        if area < 10 or area > 96:
            continue
        group = plane[labels == i, :2]
        width = np.ptp(group, axis=0)
        if not (0.020 < width.min() and width.max() < 0.054):
            continue
        # Specular pixels can leave small holes. Use both visible boundaries.
        yield (group.max(0) + group.min(0)) * 0.5


def jars(views):
    detections: list[np.ndarray] = []
    for image, side in zip(views, [1, -1], strict=True):
        for center in _centers(image, side):
            for index, prior in enumerate(detections):
                if np.linalg.norm(prior - center) < 0.028:
                    detections[index] = (center + prior) / 2
                    break
            else:
                detections.append(center)
    return [np.r_[p, _LID - 0.031] for p in detections]


def markers(views):
    from .kitchen_packing import _stations

    locations = []
    colors = []
    for image, side in zip(views, [1, -1], strict=True):
        plane = _plane(side, _STATIONS)
        x, y, _ = plane.transpose(2, 0, 1)
        area = (x > 0.12) & (x < 0.65) & (y > -0.39) & (y < 0.41)
        locations.append(plane[area])
        rgb = image[area].astype(float)
        neutral = (rgb.min(1) > 180) & (np.ptp(rgb, axis=1) < 20)
        rgb[neutral & ((abs(rgb.min(1) - 233) > 6) | (np.ptp(rgb, axis=1) > 3))] = 0.0
        colors.append(rgb)
    return _stations(np.vstack(locations), np.vstack(colors))
