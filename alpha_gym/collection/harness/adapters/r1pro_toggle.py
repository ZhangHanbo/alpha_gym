"""Onboard visual controller for a visible red toggle marker on the stock R1Pro.

A match proposes a target. Only the host's native verifier can establish
completion. No scene ID, state predicate, simulator geometry or masks are read.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage  # type: ignore[import-untyped]

from .mobile_r1pro import _ARMS, _hold
from .r1pro_kinematics import forward, solve


def _blobs(rgb):
    """Candidate groups, shared by synchronized depth and moving monocular views."""
    red = rgb[..., 0].astype(np.float32)
    other = np.maximum(rgb[..., 1], rgb[..., 2])
    color = (red > 72) & (red > 1.85 * other + 16)
    labels, _ = ndimage.label(color)
    for label, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if (
            min(w, h) < 3
            or max(w, h) > min(w, h) * 2
            or min(ys.start, xs.start) == 0
            or ys.stop == rgb.shape[0]
            or xs.stop == rgb.shape[1]
        ):
            continue
        mask = labels[ys, xs] == label
        area = mask.sum()
        if area < 8 or area < 0.48 * w * h:
            continue
        yield ys, xs, mask, red, other


def _components(camera):
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"])
    k, frame = np.asarray(camera["intrinsics"]), np.asarray(camera["extrinsics"])
    if (
        rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or depth.shape != rgb.shape[:2]
        or frame.shape != (4, 4)
        or k.shape != (3, 3)
        or not np.isfinite(frame).all()
        or not np.isfinite(k).all()
        or not np.allclose(frame[3], [0, 0, 0, 1])
        or not np.allclose(frame[:3, :3].T @ frame[:3, :3], np.eye(3), atol=1e-4)
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("invalid_camera_calibration")
    valid = np.isfinite(depth) & (depth > 0.12) & (depth < 2.1)
    if "depth_valid" in camera:
        reliable = np.asarray(camera["depth_valid"])
        if reliable.shape != valid.shape:
            raise ValueError("unaligned_depth_mask")
        valid &= reliable.astype(bool)
    rays = np.linalg.inv(k)
    for ys, xs, mask, red, other in _blobs(rgb):
        w, h, area = mask.shape[1], mask.shape[0], mask.sum()
        y, x = np.nonzero(mask & valid[ys, xs])
        if len(y) < 0.75 * area:
            continue
        y += ys.start
        x += xs.start
        z = depth[y, x]
        diameter = max(w / k[0, 0], h / k[1, 1]) * np.median(z)
        if not 0.012 <= diameter <= 0.135 or np.ptp(np.quantile(z, [0.1, 0.9])) > 0.057:
            continue
        ray = frame[:3, :3] @ rays @ [np.median(x) + 0.5, np.median(y) + 0.5, 1.0]
        surface = frame[:3, 3] + np.quantile(z, 0.35) * ray
        if surface[0] < 0.23 or abs(surface[1]) > 1.1 or not 0.31 < surface[2] < 1.53:
            continue
        confidence = (
            0.5 * min(w, h) / max(w, h)
            + 0.25 * (1 - abs(area / (w * h) - 0.79))
            + 0.25 * float(np.median(1 - other[y, x] / red[y, x]))
        )
        yield dict(
            position=surface.tolist(),
            direction=(ray / np.linalg.norm(ray)).tolist(),
            score=float(confidence),
            pixels=int(area),
        )


def locate(ctx):
    camera = ctx.obs["cameras"].get("head", {})
    if camera.get("frame") != "base" or not {"rgb", "depth", "extrinsics", "intrinsics"} <= camera.keys():
        return dict(status="unsupported", reason="head_base_rgbd_required")
    try:
        candidates = sorted(_components(camera), key=lambda c: c["score"], reverse=True)
    except (ValueError, np.linalg.LinAlgError):
        return dict(status="refused", reason="invalid_camera_calibration")
    if not candidates or candidates[0]["score"] < 0.72:
        return dict(status="uncertain", reason="missing_button")
    if len(candidates) > 1 and candidates[0]["score"] < candidates[1]["score"] + 0.12:
        return dict(status="uncertain", reason="ambiguous_button")
    return dict(status="success", frame="base", observation_step=ctx.tick, **candidates[0])


def servo(ctx, *, arm, position, direction=None, max_steps=90):
    if arm not in _ARMS or type(max_steps) is not int or not 1 <= max_steps <= 150:
        return dict(status="refused", reason="invalid_servo_request")
    joints, hand, _, command, grip = _ARMS[arm]
    target = np.asarray(position, float)
    if (
        target.shape != (3,)
        or not 0.08 <= target[0] <= 0.96
        or not 0.28 <= target[2] <= 1.5
        or not abs(target[1]) <= 0.83
    ):
        return dict(status="refused", reason="outside_work_volume")
    try:
        state, _ = _hold(ctx)
        goal = solve(state[53:57], state[joints], arm, target, direction=direction, tip=True)
    except ValueError as exc:
        return dict(status="refused", reason=str(exc))
    if goal is None:
        return dict(status="uncertain", reason="no_reachable_contact")
    best, stall = np.inf, 0
    for step in range(max_steps + 1):
        state, action = _hold(ctx)
        expected, axis = forward(state[53:57], state[joints], arm)
        if np.linalg.norm(expected - state[hand]) > 0.012:
            return dict(status="refused", reason="unexpected_hand_frame")
        tip = state[hand] + axis * 0.018
        distance = float(np.linalg.norm(tip - target))
        if distance < 0.006 and (direction is None or np.dot(direction, axis) > 0.88):
            return dict(status="success", position=tip.tolist(), position_error_m=distance)
        dq = goal - state[joints]
        residual = float(np.linalg.norm(dq))
        if residual < best - 0.002:
            best, stall = residual, step
        if step == max_steps or step - stall >= 15:
            return dict(status="failed", reason="pose_not_reached", position_error_m=distance)
        action[command] = state[joints] + dq * min(1.0, 0.055 / max(float(abs(dq).max()), 1e-6))
        action[grip] = -ctx.mobile_spec["gripper_polarity"]
        ctx.step(action)
    raise AssertionError("unreachable")


def press(ctx):
    """Re-localize after every base motion. Abort on ambiguous or missing evidence."""
    for attempt in range(5):
        if getattr(ctx, "toolset", None) == "r1pro_stereo":
            from .r1pro_stereo import acquire

            target = acquire(ctx)
        else:
            target = ctx.call("locate")
        if target["status"] != "success":
            return target
        p = np.asarray(target["position"])
        if 0.43 <= p[0] <= 0.78 and abs(p[1]) < 0.47:
            break
        if attempt == 4:
            return dict(status="uncertain", reason="button_out_of_reach")
        delta = np.array([p[0] - 0.66, p[1] - np.clip(p[1], -0.22, 0.22)])
        delta *= min(1.0, 0.18 / max(float(np.linalg.norm(delta)), 0.001))
        result = ctx.call("move_base", dx=float(delta[0]), dy=float(delta[1]), dyaw=0.0)
        if result["status"] != "success":
            return result
    if target["observation_step"] != ctx.tick:
        return dict(status="refused", reason="expired_button_estimate")
    bearing = np.asarray(target["direction"])
    side = "left" if p[1] >= 0 else "right"
    state, _ = _hold(ctx)
    q = state[_ARMS[side][0]]
    # The viewing ray is not necessarily the best normal for a spherical toggle.
    # Check both waypoints for a small fan of approach pitches before moving.
    for pitch in (0.0, -0.16, 0.16, -0.26, 0.26):
        c, s = math.cos(pitch), math.sin(pitch)
        direction = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ bearing
        entry = p - 0.085 * direction
        contact = p + 0.018 * direction
        pre = solve(state[53:57], q, side, entry, direction=direction, tip=True)
        if (
            pre is not None
            and solve(state[53:57], pre, side, contact, direction=direction, tip=True) is not None
        ):
            break
    else:
        return dict(status="uncertain", reason="unreachable_press_path")
    if state[_ARMS[side][1]][2] < entry[2] - 0.18:
        lift = [0.30, 0.32 if side == "left" else -0.32, float(min(entry[2] + 0.03, 1.03))]
        result = ctx.call("move_to_pose", position=lift, arm=side)
        if result["status"] != "success":
            return {**result, "stage": "lift"}
    for name, point in (("approach", entry), ("press", contact)):
        result = ctx.call("move_to_pose", position=point.tolist(), direction=direction.tolist(), arm=side)
        if result["status"] != "success":
            return {**result, "stage": name}
    ticks = math.ceil(0.15 / ctx.mobile_spec["control_dt"]) + 2
    if ticks > 30:
        return dict(status="refused", reason="unsupported_control_frequency")
    for _ in range(ticks):
        _, hold = _hold(ctx)
        hold[_ARMS[side][4]] = -ctx.mobile_spec["gripper_polarity"]
        ctx.step(hold)
    return dict(status="uncertain", reason="switch_effect_unconfirmed")
