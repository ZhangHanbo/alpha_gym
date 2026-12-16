"""Tabletop manipulation from RoboCasa policy cameras and measured PandaOmron feedback.

All coordinates used by the servo are in the current arm base, in metres. The
arm controller accepts Cartesian deltas. No simulator handles enter this module.
"""

from __future__ import annotations

import math

import numpy as np


def _points(camera, proprio):
    depth = np.asarray(camera["depth"])
    if (
        depth.ndim != 2
        or np.shape(camera["intrinsics"]) != (3, 3)
        or np.shape(camera["extrinsics"]) != (4, 4)
        or ("depth_valid" in camera and np.shape(camera["depth_valid"]) != depth.shape)
        or ("rgb" in camera and np.shape(camera["rgb"])[:2] != depth.shape)
    ):
        raise ValueError("unaligned_depth")
    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0) & (depth < 3)
    if "depth_valid" in camera:
        valid &= np.asarray(camera["depth_valid"], dtype=bool)
    uv1 = np.stack([u[valid] + 0.5, v[valid] + 0.5, np.ones(valid.sum())], axis=-1)
    rays = np.dot(uv1, np.linalg.inv(camera["intrinsics"]).T)
    extrinsic = np.asarray(camera["extrinsics"])
    points = np.dot(rays * depth[valid, None], extrinsic[:3, :3].T) + extrinsic[:3, 3]
    if camera["frame"] == "world":
        from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

        rotation = Rotation.from_quat(proprio["base_rotation"]).as_matrix()
        points = np.dot(points - proprio["base_position"], rotation)
    elif camera["frame"] not in ("base", "robot_base"):
        raise ValueError("unknown_camera_frame")
    return points


def _counter_height(cloud):
    """Find the broad horizontal support above the base and below the hand."""
    x, y, z = cloud.T
    supported = z[(x > 0.2) & (x < 0.95) & (abs(y) < 0.64) & (z > 0.04) & (z < 0.43)]
    if len(supported) < 150:
        raise ValueError("counter_not_observed")
    counts, edges = np.histogram(supported, bins=78, range=(0.04, 0.43))
    peak = edges[counts.argmax()] + 0.0025
    if np.max(counts) < 120:
        raise ValueError("counter_plane_ambiguous")
    return float(np.median(supported[abs(supported - peak) < 0.004]))


def _drawer(cloud, height, instruction):
    """Fit the projecting top drawer lip and the support edge behind it."""
    x, y, z = cloud.T
    side = -1 if "right" in instruction else 1 if "left" in instruction else 0
    visible = (x > -0.2) & (x < 0.20) & (abs(y) > 0.115) & (abs(y) < 0.9)
    visible &= (z > height - 0.085) & (z < height - 0.024)
    if side:
        visible &= y * side > 0
    front = cloud[visible]
    if len(front) < 70:
        raise ValueError("drawer_not_observed")
    counts, edges = np.histogram(front[:, 0], bins=40, range=(-0.2, 0.2))
    face = edges[counts.argmax()] + 0.005
    front = front[abs(front[:, 0] - face) < 0.025]
    left, right = np.quantile(front[:, 1], [0.03, 0.97])
    center = float((left + right) / 2)
    if not 0.21 < right - left < 0.95:
        raise ValueError("drawer_ambiguous")
    rim = x[(abs(y - center) < 0.12) & (abs(z - height) < 0.012) & (x > face + 0.1)]
    if len(rim) < 45:
        raise ValueError("counter_edge_missing")
    back = float(np.quantile(rim, 0.01))
    if not 0.14 < back - face < 0.45:
        raise ValueError("drawer_opening_ambiguous")
    return dict(front=float(face), back=back, center=center, width=float(right - left))


def _utensil(cloud, height):
    """Select a single slender utensil on the counter. Refuse multiple matches."""
    from scipy import ndimage  # type: ignore[import-untyped]

    x, y, z = cloud.T
    valid = (x > 0.2) & (x < 0.9) & (abs(y) < 0.76) & (z > height + 0.005) & (z < height + 0.23)
    objects = cloud[valid]
    cells = np.rint(objects[:, :2] / 0.007).astype(int) + [0, 110]
    grid = np.zeros((132, 222), bool)
    grid[tuple(cells.T)] = True
    labels, count = ndimage.label(ndimage.binary_dilation(grid, iterations=2))
    ids = labels[tuple(cells.T)]
    choices = []
    for i in range(1, count + 1):
        points = objects[ids == i]
        if len(points) < 20:
            continue
        axis = np.linalg.eigh(np.cov(points[:, :2].T))[1][:, 1]
        projected = np.dot(points[:, :2], np.array([axis, [-axis[1], axis[0]]]).T)
        length, width = np.ptp(projected, axis=0)
        if not 0.135 < length < 0.38 or width > 0.082 or length < 2.8 * width:
            continue
        yaw = (math.atan2(axis[1], axis[0]) + np.pi / 2) % np.pi - np.pi / 2
        grasp = points[:, :2].mean(axis=0)
        z_grasp = height + max((points[:, 2].max() - height) * 0.4, 0.009)
        choices.append(dict(position=[*grasp.tolist(), float(z_grasp)], yaw=float(yaw), length=float(length)))
    if len(choices) != 1:
        raise ValueError("utensil_ambiguous" if choices else "utensil_not_observed")
    return choices[0]


def locate(obs, *, utensil=False):
    cameras = obs["cameras"]
    views = [cameras.get("robot0_agentview_" + side, {}) for side in ("left", "right")]
    if not all({"depth", "intrinsics", "extrinsics", "frame"} <= view.keys() for view in views):
        return dict(status="unsupported", reason="calibrated_depth_required")
    try:
        cloud = np.vstack([_points(camera, obs["proprioception"]) for camera in views])
        height = _counter_height(cloud)
        drawer = _drawer(cloud, height, obs["instruction"].lower())
        result = dict(status="success", frame="robot_base", height=height, drawer=drawer)
        if utensil:
            result["utensil"] = _utensil(cloud, height)
        return result
    except (ValueError, np.linalg.LinAlgError) as error:
        return dict(status="uncertain", reason=str(error))


def servo(ctx, *, position, yaw, pitch, closed, steps, settle=False, tolerance=0.004):
    """Closed-loop OSC in body coordinates. Grip state describes measured width only."""
    from scipy.spatial.transform import Rotation as R

    target = np.asarray(position, dtype=float)
    if (
        target.shape != (3,)
        or not np.isfinite([*target, yaw, pitch, tolerance]).all()
        or type(steps) is not int
        or not isinstance(settle, bool)
        or not isinstance(closed, bool)
        or not 1 <= steps <= 80
        or not 0.001 <= tolerance <= 0.015
    ):
        return dict(status="refused", reason="invalid_servo_target")
    goal = R.from_euler("y", pitch) * R.from_euler("z", yaw) * R.from_euler("x", np.pi)
    for n in range(steps + 1):
        state = ctx.obs["proprioception"]
        pos = np.asarray(state["end_effector_position_relative"])
        rot = R.from_quat(state["end_effector_rotation_relative"])
        error = (goal * rot.inv()).as_rotvec()
        delta = target - pos
        reached = np.linalg.norm(delta) < tolerance and np.linalg.norm(error) < 0.05
        if (reached and not settle) or n == steps:
            return dict(
                status="success" if reached else "failed",
                reason=None if reached else "pose_not_reached",
                steps_executed=n,
                position=pos.tolist(),
                position_error_m=float(np.linalg.norm(delta)),
                rotation_error_rad=float(np.linalg.norm(error)),
                gripper_width_m=float(np.abs(state["gripper_qpos"]).sum()),
            )
        action = np.zeros(12, dtype=np.float32)
        action[:3] = np.clip(delta * 38, -0.85, 0.85)
        action[3:6] = np.clip(error * 2, -0.6, 0.6)
        action[6] = float(closed)
        ctx.step(action)
    raise AssertionError("Unreachable")


def perform(ctx, tool):
    """Close by pushing the front, or grasp an elongated tool and align it across the opening."""
    scene = ctx.call("locate", utensil=(tool == "carry"))
    if scene["status"] != "success":
        return scene
    drawer = scene["drawer"]
    top = scene["height"]
    x = drawer["front"]
    y = drawer["center"]
    edge = drawer["back"]
    stages = []

    def move(stage, xyz, yaw=0.0, closed=False, steps=40, pitch=0.0, settle=False, tolerance=0.004):
        stages.append(
            (
                stage,
                dict(
                    position=xyz,
                    yaw=yaw,
                    pitch=pitch,
                    closed=closed,
                    steps=steps,
                    settle=settle,
                    tolerance=tolerance,
                ),
            )
        )

    if tool == "close":
        move("approach", [edge - 0.08, y, top + 0.18], closed=True, steps=55)
        move("align", [x - 0.08, y, top + 0.04], closed=True)
        move("descend", [x - 0.08, y, top - 0.104], closed=True)
        move("push", [edge + 0.11, y, top - 0.104], closed=True, steps=80, pitch=-0.84)
    else:
        utensil = scene["utensil"]
        a, b, c = utensil["position"]
        yaw = utensil["yaw"]
        if drawer["width"] < utensil["length"] + 0.015:
            return dict(status="refused", reason="insufficient_opening")
        drop = (x + edge) / 2
        roll = math.copysign(math.pi / 2, yaw)
        move("approach", [a, b, top + 0.23], yaw, steps=80)
        move("align", [a, b, c + 0.065], yaw)
        move("descend", [a, b, c], yaw, steps=20, tolerance=0.0015)
        move("grasp", [a, b, c], yaw, True, steps=20, settle=True)
        move("lift", [a, b, top + 0.18], yaw, True)
        move("transfer", [drop, y, top + 0.17], roll, True, steps=80)
        move("lower", [drop, y, top + 0.035], roll, True)
        move("release", [drop, y, top + 0.035], roll, steps=15, settle=True)
        move("retreat", [drop, y, top + 0.28], roll)
    for stage, kwargs in stages:
        result = ctx.call("move_to_pose", **kwargs)
        # During approach only, the following visual servo can absorb residual error.
        approaching = (
            stage == "approach"
            and result.get("reason") == "pose_not_reached"
            and result["position_error_m"] <= 0.012
            and result["rotation_error_rad"] <= 0.10
        )
        if result["status"] != "success" and not approaching:
            return {**result, "stage": stage}
        if tool == "carry" and stage in {"lift", "transfer", "lower"} and result["gripper_width_m"] < 0.004:
            return dict(status="failed", reason="grasp_lost", stage=stage, recoverable=True)
    return dict(status="uncertain", reason="effect_not_confirmed")
