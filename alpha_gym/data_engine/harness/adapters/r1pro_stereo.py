"""Monocular switch localization with a short, measured lateral base motion.

Only the 720x720 stock RGB head view, the robot's fixed optical design,
trunk joints and measured local velocities enter this estimator. A failed
baseline or failed association never falls back to another sensor profile.
"""

from __future__ import annotations

import math

import numpy as np

from .mobile_r1pro import _hold
from .r1pro_kinematics import head_camera
from .r1pro_toggle import _blobs

# Stock R1Pro's 720 square head stream (2026 eval_utils). Pixel centres are
# half-integers. Resolve rays in each view's own base before applying odometry.
_FOCAL = 306.0
_RESOLUTION = 720


def _bearing(ctx):
    rgb = np.asarray(ctx.obs["cameras"]["head"]["rgb"])
    if rgb.dtype != np.uint8 or rgb.shape != (_RESOLUTION, _RESOLUTION, 3):
        raise ValueError("unsupported_head_stream")
    state, _ = _hold(ctx)
    origin, frame = head_camera(state[53:57])
    points = []
    for ys, xs, mask, red, other in _blobs(rgb):
        h, w = mask.shape
        if max(w, h) > 128:
            continue
        y, x = np.nonzero(mask)
        y += ys.start
        x += xs.start
        color = float(np.median(1 - other[y, x] / red[y, x]))
        if color < 0.55 or min(h, w) < 4:
            continue
        u, v = (np.array([np.median(x), np.median(y)]) + 0.5 - _RESOLUTION / 2) / _FOCAL
        ray = frame @ [u, v, 1.0]
        points.append(
            dict(origin=origin.tolist(), ray=ray.tolist(), span=max(w, h) / _FOCAL, observation_step=ctx.tick)
        )
    if len(points) != 1:
        return dict(status="uncertain", reason="ambiguous_button" if points else "missing_button")
    return dict(status="success", frame="base", bearing=points[0])


def _vector(value):
    result = np.asarray(value, float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("invalid_bearing")
    return result


def _point(first, second, motion):
    """Solve in the first base, then report a surface estimate in the second."""
    dx, dy, yaw = _vector(motion)
    if not 0.075 <= abs(dy) <= 0.17 or abs(dx) > 0.025 or abs(yaw) > 0.05:
        raise ValueError("insufficient_lateral_baseline")
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    a = _vector(first["origin"])
    b = rotation @ _vector(second["origin"]) + [dx, dy, 0.0]
    x = _vector(first["ray"])
    y = rotation @ _vector(second["ray"])
    if not all(1.0 - 1.0e-6 <= np.linalg.norm(axis) <= 2.0 for axis in (x, y)):
        raise ValueError("invalid_bearing")
    rays = np.column_stack((x, -y))
    if np.linalg.cond(rays) > 34:
        raise ValueError("insufficient_parallax")
    t, u = np.linalg.lstsq(rays, b - a, rcond=None)[0]
    if not 0.12 < min(t, u) <= max(t, u) < 2.1:
        raise ValueError("invalid_triangulation")
    residual = float(np.linalg.norm(a + t * x - b - u * y))
    if residual > 0.007:
        raise ValueError("inconsistent_bearings")
    diameters = np.array([float(first["span"]) * t, float(second["span"]) * u])
    if not 0.012 <= diameters.min() <= diameters.max() <= 0.135 or diameters.max() > diameters.min() * 1.32:
        raise ValueError("inconsistent_button_size")
    ray = _vector(second["ray"])
    direction = ray / np.linalg.norm(ray)
    # The visible indicator is a sphere. Approach its near face, not the centre.
    surface = _vector(second["origin"]) + u * ray - 0.5 * diameters.mean() * direction
    if surface[0] < 0.23 or abs(surface[1]) > 1.1 or not 0.31 < surface[2] < 1.53:
        raise ValueError("outside_work_volume")
    return dict(
        status="success",
        frame="base",
        position=surface.tolist(),
        direction=direction.tolist(),
        observation_step=second["observation_step"],
        residual_m=residual,
    )


def locate(ctx, *, reference=None, odometry=None):
    try:
        if (reference is None) != (odometry is None):
            raise ValueError("incomplete_stereo_pair")
        if reference is not None and (
            not isinstance(reference, dict)
            or type(reference.get("observation_step")) is not int
            or not 1 <= ctx.tick - reference["observation_step"] <= 60
        ):
            raise ValueError("expired_button_estimate")
        current = _bearing(ctx)
        if current["status"] != "success" or reference is None:
            return current
        return _point(reference, current["bearing"], odometry)
    except (TypeError, KeyError, OverflowError, np.linalg.LinAlgError):
        return dict(status="refused", reason="invalid_stereo_pair")
    except ValueError as exc:
        return dict(status="uncertain", reason=str(exc))


def acquire(ctx):
    first = ctx.call("locate")
    if first["status"] != "success":
        return first
    reference = first["bearing"]
    # A small step toward the imaged object helps keep it within the field of view.
    result = ctx.call("move_base", dx=0.0, dy=math.copysign(0.12, reference["ray"][1]), dyaw=0.0)
    if result["status"] != "success":
        return result
    return ctx.call("locate", reference=reference, odometry=result["odometry"])
