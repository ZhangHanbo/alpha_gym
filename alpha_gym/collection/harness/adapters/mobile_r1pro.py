"""Experimental R1Pro radio pilot, disabled outside qualification.

Only stock onboard RGB-D, segmentation, robot measurements and public control
limits are used. All positions are base-relative metres. The local iterative IK
estimates a translational Jacobian from joint/hand feedback. No scene collision
check, wrist orientation guarantee or inferred switch success is provided.
"""

from __future__ import annotations

import math

import numpy as np

# Stock 2026 joint order. Position commands hold trunk and both inactive grippers.
_ARMS = {
    "left": (slice(3, 10), slice(17, 20), slice(24, 26), slice(7, 14), 14),
    "right": (slice(28, 35), slice(42, 45), slice(49, 51), slice(15, 22), 22),
}


def _hold(ctx):
    state = np.asarray(ctx.obs["proprioception"], dtype=float)
    spec = ctx.mobile_spec
    if state.shape != (61,) or not np.isfinite(state).all():
        raise ValueError("invalid_proprioception")
    if not spec or spec.get("contract") != "mobile_cartesian_delta/v1":
        raise ValueError("missing_mobile_spec")
    polarity = spec.get("gripper_polarity")
    if polarity not in (-1.0, 1.0) or not 0 < spec.get("control_dt", 0) <= 0.1:
        raise ValueError("invalid_mobile_spec")
    action = np.zeros(23, dtype=np.float32)
    action[3:7] = state[53:57]
    for arm, (joints, _, fingers, command, grip) in _ARMS.items():
        limits = spec.get("arms", {}).get(arm, {})
        closed = limits.get("closed_width_m", -1)
        opened = limits.get("open_width_m", -1)
        if not 0 <= closed < opened < 1:
            raise ValueError("missing_gripper_limits")
        width = abs(state[fingers]).sum()
        action[command] = state[joints]
        action[grip] = polarity * np.clip(2 * (width - closed) / (opened - closed) - 1, -1, 1)
    return state, action


def locate(ctx):
    """Ground one visually unambiguous switch. Reject broad masks and mixed depths."""
    camera = ctx.obs["cameras"].get("head", {})
    if camera.get("frame") != "base" or not {"rgb", "depth", "extrinsics", "intrinsics"} <= camera.keys():
        return dict(status="unsupported", reason="head_base_rgbd_required")
    if (
        np.shape(camera["intrinsics"]) != (3, 3)
        or np.shape(camera["extrinsics"]) != (4, 4)
        or not np.isfinite(camera["extrinsics"]).all()
        or not np.isfinite(camera["intrinsics"]).all()
        or ("depth_valid" in camera and np.shape(camera["depth_valid"]) != np.shape(camera["depth"]))
    ):
        return dict(status="refused", reason="invalid_camera_calibration")
    result = ctx.call("segment", camera="head", prompt="radio power button")
    if result["status"] != "success":
        return dict(status=result["status"], reason=result.get("reason", "segment_failed"))
    scores = np.asarray(result["scores"], float)
    masks = result["masks"]
    if scores.ndim != 1 or not len(scores) or len(scores) != len(masks) or not np.isfinite(scores).all():
        return dict(status="uncertain", reason="missing_button")
    i = int(scores.argmax())
    if scores[i] < 0.5 or (len(scores) > 1 and scores[i] - np.delete(scores, i).max() < 0.12):
        return dict(status="uncertain", reason="ambiguous_button")
    mask = np.asarray(masks[i])
    depth = np.asarray(camera["depth"])
    if mask.dtype != np.bool_ or mask.shape != depth.shape or depth.shape != camera["rgb"].shape[:2]:
        return dict(status="refused", reason="unaligned_mask")
    valid = mask & np.isfinite(depth) & (depth > 0.12) & (depth < 2)
    if "depth_valid" in camera:
        valid &= np.asarray(camera["depth_valid"], bool)
    if valid.sum() < max(6, 0.7 * mask.sum()):
        return dict(status="uncertain", reason="insufficient_depth")
    y, x = np.nonzero(valid)
    pixels = np.stack([x + 0.5, y + 0.5, np.ones(len(x))])
    extrinsic = np.asarray(camera["extrinsics"])
    try:
        points = extrinsic[:3, :3] @ (np.linalg.solve(camera["intrinsics"], pixels) * depth[valid])
    except np.linalg.LinAlgError:
        return dict(status="refused", reason="invalid_camera_calibration")
    ray = np.median(points, axis=1)
    spread = np.linalg.norm(points.T - ray, axis=1)
    if not np.isfinite(spread).all() or np.quantile(spread, 0.9) > 0.045 or np.linalg.norm(ray) < 0.12:
        return dict(status="uncertain", reason="button_extent")
    return dict(
        status="success",
        frame="base",
        position=(ray + extrinsic[:3, 3]).tolist(),
        direction=(ray / np.linalg.norm(ray)).tolist(),
        selected_mask=i,
        score=float(scores[i]),
        observation_step=ctx.tick,
    )


def move_base(ctx, *, dx, dy, dyaw):
    """Short odometry-controlled displacement. No path planning."""
    goal = np.array([dx, dy, dyaw], float)
    if not np.isfinite(goal).all() or np.linalg.norm(goal[:2]) > 0.20 or abs(dyaw) > 0.30:
        return dict(status="refused", reason="base_target_exceeds_local_range")
    odom = np.zeros(3)
    rates = np.array([0.75, 0.75, 1.0])
    for n in range(61):
        try:
            state, action = _hold(ctx)
        except ValueError as exc:
            return dict(status="refused", reason=str(exc))
        c, s = math.cos(odom[2]), math.sin(odom[2])
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if n:
            odom += rotation @ state[:3] * ctx.mobile_spec["control_dt"]
        error = rotation.T @ (goal - odom)
        if np.linalg.norm(error[:2]) < 0.008 and abs(error[2]) < 0.015:
            return dict(status="success", odometry=odom.tolist())
        if n == 60 or (n >= 12 and np.linalg.norm(odom) < 0.001):
            return dict(status="failed", reason="base_stalled", odometry=odom.tolist())
        action[:3] = np.clip(4 * error / rates, -0.35, 0.35)
        ctx.step(action)
    raise AssertionError("Unreachable")


def servo(ctx, *, position, arm, max_steps=110):
    """Bounded damped least squares using small identification probes and secant updates."""
    target = np.asarray(position, dtype=float)
    if (
        arm not in _ARMS
        or target.shape != (3,)
        or not np.isfinite(target).all()
        or not (0.05 <= target[0] <= 0.93 and abs(target[1]) <= 0.8 and 0.25 <= target[2] <= 1.5)
        or type(max_steps) is not int
        or not 1 <= max_steps <= 150
    ):
        return dict(status="refused", reason="invalid_servo_target")
    joints, hand, _, command, _ = _ARMS[arm]
    lo = np.array(
        [-4.4505, -0.1744 if arm == "left" else -3.1415, -2.3561, -2.0943, -2.3561, -1.0471, -1.5707]
    )
    hi = np.array([1.3089, 3.1415 if arm == "left" else 0.1744, 2.3561, 0.3490, 2.3561, 1.0471, 1.5707])
    jacobian = np.zeros((3, 7))
    best = np.inf
    last = 0
    previous = None
    for n in range(max_steps + 1):
        try:
            state, action = _hold(ctx)
        except ValueError as exc:
            return dict(status="refused", reason=str(exc))
        q, p = state[joints], state[hand]
        error = target - p
        distance = float(np.linalg.norm(error))
        if distance < 0.006:
            return dict(status="success", position=p.tolist(), position_error_m=distance)
        if distance < best - 0.001:
            best, last = distance, n
        if n == max_steps or n - last >= 20:
            return dict(
                status="failed", reason="pose_not_reached", position=p.tolist(), position_error_m=distance
            )
        if previous is not None:
            dq = q - previous[0]
            if dq @ dq > 1e-6:
                jacobian += np.outer(p - previous[1] - jacobian @ dq, dq) / (dq @ dq)
        previous = (q.copy(), p.copy())
        if n < 7:
            update = np.zeros(7)
            update[n] = 0.024 if q[n] < hi[n] - 0.03 else -0.024
        else:
            update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.006 * np.eye(3), error)
        action[command] = np.clip(q + np.clip(update, -0.046, 0.046), lo, hi)
        ctx.step(action)
    raise AssertionError("Unreachable")


def press(ctx):
    target = ctx.call("locate")
    if target["status"] != "success":
        return target
    position = np.asarray(target["position"])
    if 0.83 < position[0] < 1.02:
        result = ctx.call("move_base", dx=float(position[0] - 0.82), dy=0.0, dyaw=0.0)
        if result["status"] != "success":
            return result
        target = ctx.call("locate")
        if target["status"] != "success":
            return target
        position = np.asarray(target["position"])
    if target["observation_step"] != ctx.tick:
        return dict(status="refused", reason="expired_button_estimate")
    direction = np.asarray(target["direction"])
    try:
        state, _ = _hold(ctx)
    except ValueError as exc:
        return dict(status="refused", reason=str(exc))
    arm = min(_ARMS, key=lambda side: np.linalg.norm(position - state[_ARMS[side][1]]))
    for stage, offset in (("approach", -0.075), ("press", 0.014)):
        result = ctx.call("move_to_pose", position=(position + offset * direction).tolist(), arm=arm)
        if result["status"] != "success":
            return {**result, "stage": stage}
    # A toggle needs sustained contact. Preserve the measured arm and finger
    # positions and let the native terminal event interrupt the hold.
    _, hold = _hold(ctx)
    ticks = math.ceil(0.15 / ctx.mobile_spec["control_dt"]) + 1
    if ticks > 30:
        return dict(status="refused", reason="unsupported_control_frequency")
    for _ in range(ticks):
        ctx.step(hold)
    return dict(status="uncertain", reason="switch_effect_unconfirmed")
