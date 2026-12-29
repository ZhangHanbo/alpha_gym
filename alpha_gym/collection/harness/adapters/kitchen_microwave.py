"""RoboCasa microwave stop key. One visual fix in the robot base, then OSC feedback.

The learned filters have only local normalized appearance. No layout, model
variant, scene labels or per-reset transforms enter RGB triangulation.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from .kitchen_rgb import _FOCAL, _LEFT, _OPTICAL, WRIST_FOCAL, _rays, wrist

QUERY = "microwave stop button"
WEIGHTS = Path(__file__).with_name("data") / "stop_key.npz"
PITCH = 0.004
ORIGIN = _LEFT * [1, -1, 1]


def _project(points, side):
    # The rig has two mirror mounts on the chassis. Positive means left.
    relative = points * [1, side, 1] - _LEFT
    optical = relative @ _OPTICAL
    return (optical[..., :2] / optical[..., 2:] * [_FOCAL * side, _FOCAL] + 127.5).astype("f4")


def _contrast(gray):
    import cv2

    image = gray.astype("f4")
    high = image - cv2.GaussianBlur(image, (0, 0), 1.6)
    return high / np.sqrt(cv2.GaussianBlur(high * high, (0, 0), 2.8) + 4)


def rectified(gray, x):
    """Rectify a candidate vertical appliance face into a 4 mm grid."""
    import cv2

    y, z = np.meshgrid(0.18 - PITCH * np.arange(229), 1.15 - PITCH * np.arange(251))
    uv = _project(np.stack((np.full_like(y, x), y, z), 2), -1)
    return _contrast(
        cv2.remap(gray, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    )


@lru_cache(maxsize=1)
def _bank():
    with np.load(WEIGHTS, allow_pickle=False) as data:
        patches = [
            (patch.astype("f4"), col, row)
            for name, col, row in (("small", 26, 37), ("large", 32, 44))
            for patch in data[name]
        ]
    return patches, sha256(WEIGHTS.read_bytes()).hexdigest()


def _match(gray):
    import cv2

    patches, _ = _bank()
    proposals = []
    for plane in (0.285, 0.344, 0.402, 0.457):
        face = rectified(gray, plane)
        for patch, col, row in patches:
            scores = cv2.matchTemplate(face, patch, cv2.TM_CCOEFF_NORMED)
            # The key must have surrounding context inside the work envelope.
            roi = scores[48 - row : 232 - row, 48 - col : 202 - col]
            _, score, _, (u, v) = cv2.minMaxLoc(roi)
            target = np.array([plane, 0.18 - PITCH * (u + 48), 1.15 - PITCH * (v + 48)])
            proposals.append((score, _project(target, -1), plane))
    score, uv, plane = max(proposals, key=lambda p: p[0])
    if score < 0.69 or np.max(abs(uv - 127.5)) >= 123:
        raise ValueError("stop_key_not_observed")
    return score, uv, plane


def _range(camera, u, v):
    depth = np.asarray(camera["depth"])
    if depth.shape != (256, 256):
        raise ValueError("unaligned_panel_depth")
    region = np.s_[v - 3 : v + 4, u - 3 : u + 4]
    z = depth[region]
    distance = ORIGIN[0] + _rays(-1)[region][..., 0] * z
    valid = np.isfinite(z) & (distance > 0.19) & (distance < 0.56)
    if "depth_valid" in camera:
        mask = np.asarray(camera["depth_valid"])
        if mask.shape != depth.shape:
            raise ValueError("unaligned_panel_depth")
        valid &= mask[region].astype(bool)
    if valid.sum() < 30:
        raise ValueError("missing_panel_depth")
    median = np.median(distance[valid])
    if np.sum(valid & (abs(distance - median) < 0.012)) < 28:
        raise ValueError("panel_depth_discontinuity")
    return float(median - 0.002)


ESTIMATE = "microwave stop key search area"
WRIST = "microwave panel from wrist"
RGB_PATH = ("locate", "move_to_pose", "locate", "move_to_pose", "locate", *("move_to_pose",) * 3)
DEPTH_PATH = ("locate", *("move_to_pose",) * 3)


def _right(views):
    import cv2

    score, uv, plane = _match(cv2.cvtColor(views[1]["rgb"], cv2.COLOR_RGB2GRAY))
    u, v = np.rint(uv).astype(int)
    return score, _rays(-1)[v, u], plane, u, v


def _point(ray, x):
    return ORIGIN + (x - ORIGIN[0]) / ray[0] * ray


def _fix(target, score, method):
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("invalid_stop_key")
    if not (0.192 < target[0] < 0.562 and -0.59 < target[1] < -0.065 and 0.185 < target[2] < 0.98):
        raise ValueError("stop_key_outside_workspace")
    return dict(
        status="success",
        position=target.tolist(),
        frame="robot_base",
        score=float(score),
        weights_sha256=_bank()[1],
        method=method,
    )


def _wrist(obs):
    import cv2

    center, basis, image = wrist(obs)
    return center, basis, _contrast(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))


def _triangulate(views, ray, plane):
    """Find the unique surface range by correlating key edges across wrist views."""
    import cv2

    if not 0.062 < np.linalg.norm(views[0][0] - views[1][0]) < 0.117:
        raise ValueError("insufficient_wrist_baseline")
    xs = plane + np.arange(-0.105, 0.106, 0.001)
    points = ORIGIN + (xs[:, None] - ORIGIN[0]) / ray[0] * ray
    y, z = np.meshgrid(np.arange(-0.046, 0.047, 0.002), np.arange(-0.030, 0.073, 0.002))
    patch = points[:, None, :] + np.stack((np.zeros(y.size), y.ravel(), z.ravel()), 1)
    valid = np.ones(patch.shape[:2], bool)
    samples = []
    for center, basis, image in views:
        optical = (patch - center) @ basis
        uv = (WRIST_FOCAL * optical[:, :, :2] / np.maximum(optical[:, :, 2:], 0.02) + 127.5).astype("f4")
        # Exclude the fingers from both views.
        valid &= (
            (optical[:, :, 2] > 0.07)
            & (uv[:, :, 0] > 3)
            & (uv[:, :, 0] < 252)
            & (uv[:, :, 1] > 4)
            & (uv[:, :, 1] < 184)
        )
        samples.append(cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR))
    left, right = samples
    energy = np.sum(valid * (left * left + right * right), 1)
    agreement = 2 * np.sum(valid * left * right, 1) / np.maximum(energy, 1.0)
    scores = np.where((valid.sum(1) > 370) & (energy > 48), agreement, 0)
    index = int(scores.argmax())
    second = scores[abs(xs - xs[index]) > 0.012].max()
    if scores[index] < 0.49 or scores[index] - second < 0.105 or index in (0, len(xs) - 1):
        raise ValueError("stop_key_stereo_ambiguous")
    return points[index], scores[index]


class Panel:
    """One observation sequence per public policy instance. A new query invalidates an older fix."""

    def __init__(self):
        self.search = None
        self.first = None

    def locate(self, obs, query):
        # A failed read invalidates the whole sequence. A later query must
        # never pair a previous episode's wrist frame with the current one.
        search, first = self.search, self.first
        self.search = self.first = None
        views = [obs.get("cameras", {}).get("robot0_agentview_" + side, {}) for side in ("left", "right")]
        if any(
            not isinstance(c.get("rgb"), np.ndarray)
            or c["rgb"].shape != (256, 256, 3)
            or c["rgb"].dtype != np.uint8
            for c in views
        ):
            return dict(status="unsupported", reason="fixed_stereo_rgb_required")
        try:
            if all("depth" in c for c in views) and query == QUERY:
                score, ray, plane, u, v = _right(views)
                x = _range(views[1], u, v)
                if abs(x - plane) > 0.08:
                    raise ValueError("ambiguous_panel_range")
                return _fix(_point(ray, x), score, "rgbd_panel")
            if any(set(c) != {"rgb"} for c in views):
                raise ValueError("inconsistent_panel_profile")
            if query == ESTIMATE:
                score, ray, plane, _, _ = _right(views)
                result = _fix(_point(ray, plane), score, "rgb_search_area")
                self.search = (ray, plane)
                return result
            if search is None:
                raise ValueError("panel_not_located")
            if query == WRIST:
                self.first = _wrist(obs)
                self.search = search
                return dict(status="success", method="wrist_reference", frame="robot_base")
            if query != QUERY or first is None:
                raise ValueError("missing_wrist_reference")
            target, confidence = _triangulate([first, _wrist(obs)], *search)
            return _fix(target, confidence, "active_wrist_stereo")
        except ValueError as exc:
            return dict(status="uncertain", reason=str(exc))


def _move(ctx, target, steps=72, hold=False):
    return ctx.call(
        "move_to_pose",
        position=target.tolist(),
        yaw=0.0,
        pitch=-np.pi / 2,
        closed=True,
        steps=steps,
        settle=hold,
        tolerance=0.015 if hold else 0.008,
    )


def press(ctx):
    if ctx.profile == "benchmark_rgb":
        region = ctx.call("locate", query=ESTIMATE)
        if region["status"] != "success":
            return region["status"]
        for n, shift in enumerate((0.045, -0.045)):
            pose = np.asarray(region["position"]) + [-0.117, shift, -0.012]
            result = _move(ctx, pose)
            if result["status"] != "success":
                return result["status"]
            if not n:
                first = ctx.call("locate", query=WRIST)
                if first["status"] != "success":
                    return first["status"]
    key = ctx.call("locate", query=QUERY)
    if key["status"] != "success":
        return key["status"]
    target = np.asarray(key["position"])
    ready = _move(ctx, target + [-0.10, 0, 0])
    if ready["status"] != "success":
        return ready["status"]
    # A contacted key can prevent complete convergence. Always withdraw
    # and leave switch state and clearance to the native evaluator.
    _move(ctx, target + [0.009, 0, 0], 17, True)
    _move(ctx, target + [-0.196, 0, -0.047], 48)
    return "uncertain"
