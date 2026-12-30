"""Tabletop manipulation from RoboCasa policy cameras and measured PandaOmron feedback.

All coordinates used by the servo are in the current arm base, in metres. The
arm controller accepts Cartesian deltas. No simulator handles enter this module.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .restock_order import push_interval, push_reach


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


def _drawer(cloud, height, instruction, *, edge_hint=None):
    """Fit the projecting top drawer lip and the support edge behind it."""
    x, y, z = cloud.T
    side = -1 if "right" in instruction else 1 if "left" in instruction else 0
    packing = _packing(instruction)
    # A stand in the foreground changes the visible working range. Fit the
    # front only on the requested side, clear of the loaded tabletop.
    lo, hi = (0.10, 0.68) if packing else (-0.20, 0.36)
    visible = (x > lo) & (x < hi) & (abs(y) > (0.24 if packing else 0.115)) & (abs(y) < 0.9)
    visible &= (z > height - (0.115 if packing else 0.085)) & (z < height - 0.024)
    if side:
        visible &= y * side > 0
    front = cloud[visible]
    if len(front) < 70:
        raise ValueError("drawer_not_observed")
    counts, edges = np.histogram(front[:, 0], bins=round((hi - lo) / 0.01), range=(lo, hi))
    peak = counts.argmax()
    if edge_hint is not None:
        # A neighbouring appliance can contribute a stronger plane than
        # the drawer. Keep a second, distinct depth peak only with support
        # in both RGB and depth, before applying all geometric checks.
        if (
            not packing
            or not np.isfinite(
                [edge_hint[k] for k in ("front", "back", "center", "contact_y", "width")]
            ).all()
        ):
            raise ValueError("drawer_geometry_conflict")
        centers = edges[:-1] + 0.005
        near = np.abs(centers - edge_hint["front"]) <= 0.02
        second = np.argmax(counts * near)
        if (
            not near[second]
            or counts[second] < max(70, counts[peak] * 0.50)
            or abs(centers[second] - centers[peak]) <= 0.05
        ):
            raise ValueError("drawer_depth_unconfirmed")
        peak = second
    face = edges[peak] + 0.005
    front = front[abs(front[:, 0] - face) < 0.025]
    left, right = np.quantile(front[:, 1], [0.03, 0.97])
    if packing and side and right - left < 0.21:
        # The stand can crop a narrow drawer. Follow only the same depth
        # plane towards the centre, without accepting a disconnected handle.
        same_plane = (abs(x - face) < 0.025) & (side * y > 0.115) & (side * y < 0.9)
        same_plane &= (z > height - 0.115) & (z < height - 0.024)
        observed = np.sort(y[same_plane])
        if len(observed) >= 150 and np.max(np.diff(observed)) < 0.02:
            left, right = np.quantile(observed, [0.03, 0.97])
    center = float((left + right) / 2)
    if not 0.21 < right - left < 0.95:
        raise ValueError("drawer_ambiguous")
    rim = x[(abs(y - center) < 0.12) & (abs(z - height) < 0.012) & (x > face + 0.1)]
    if len(rim) < 45:
        raise ValueError("counter_edge_missing")
    back = float(np.quantile(rim, 0.01))
    if not 0.14 < back - face < 0.45:
        raise ValueError("drawer_opening_ambiguous")
    estimate = dict(front=float(face), back=back, center=center, width=float(right - left))
    if packing:
        reach = push_reach(side, back, rgb=False)
        estimate["contact_y"] = float(np.clip(reach, *push_interval(center, estimate["width"])))
    if edge_hint is not None:
        _match_panel(estimate, edge_hint, side)
    return estimate


def _match_panel(estimate, hint, side):
    """Verify the two measurements before restricting the push to their common safe area."""
    if (
        abs(estimate["back"] - hint["back"]) > 0.025
        or abs(estimate["center"] - hint["center"]) > 0.05
        or abs(estimate["width"] - hint["width"]) > 0.08
    ):
        raise ValueError("drawer_geometry_conflict")
    lo, hi = push_interval(estimate["center"], estimate["width"])
    left, right = push_interval(hint["center"], hint["width"])
    # The policies have different preferred reaches. Compare the RGB proposal
    # against the very same reach projected onto the independent depth face.
    projected = np.clip(push_reach(side, hint["back"], rgb=True), lo, hi)
    lower, upper = max(lo, left), min(hi, right)
    if (
        lower >= upper
        or not left - 1e-9 <= hint["contact_y"] <= right + 1e-9
        or abs(hint["contact_y"] - projected) > 0.025
    ):
        raise ValueError("drawer_geometry_conflict")
    estimate["contact_y"] = float(np.clip(estimate["contact_y"], lower, upper))


def _packing(instruction):
    from .restock_order import ORDER

    return instruction.lower().startswith(ORDER.lower())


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
    if not utensil and all(set(v) == {"rgb"} for v in views):
        from . import kitchen_rgb

        text = obs["instruction"].lower()
        try:
            return kitchen_rgb.drawer(kitchen_rgb.images(cameras), text, _packing(text))
        except ValueError as error:
            return dict(status="uncertain", reason=str(error))
    if not all({"depth", "intrinsics", "extrinsics", "frame"} <= view.keys() for view in views):
        return dict(status="unsupported", reason="calibrated_depth_required")
    try:
        cloud = np.vstack([_points(camera, obs["proprioception"]) for camera in views])
        instruction = obs["instruction"].lower()
        support = cloud
        if _packing(instruction):
            side = -1 if "right drawer" in instruction else 1
            support = cloud[(side * cloud[:, 1] > 0.24) & (cloud[:, 0] > 0.46)]
        height = _counter_height(support)
        result = dict(status="success", frame="robot_base", height=height)
        try:
            result["drawer"] = _drawer(cloud, height, instruction)
        except ValueError as reason:
            if (
                utensil
                or not _packing(instruction)
                or str(reason) not in {"drawer_ambiguous", "drawer_opening_ambiguous", "counter_edge_missing"}
                or not all("rgb" in view for view in views)
            ):
                raise
            from . import kitchen_rgb

            colors = {name: {"rgb": view["rgb"]} for name, view in cameras.items() if "rgb" in view}
            hint = kitchen_rgb.drawer(kitchen_rgb.images(colors), instruction, True)
            if not abs(height - hint["height"]) <= 0.015:
                raise ValueError("drawer_support_conflict") from reason
            result["drawer"] = _drawer(cloud, height, instruction, edge_hint=hint["drawer"])
            result["method"] = "depth_with_rgb_edge_check"
        if utensil:
            result["utensil"] = _utensil(cloud, height)
        return result
    except (ValueError, np.linalg.LinAlgError) as error:
        return dict(status="uncertain", reason=str(error))


class _ClosingSpeed:
    """Bound normalized push commands from measured travel at 20 Hz."""

    def __init__(self):
        self.recent_x: deque[float] = deque(maxlen=3)
        self.bias = 0.21

    def limit(self, x: float, remaining: float) -> float:
        # Preserve the approach while collecting a short velocity baseline.
        speed = (x - self.recent_x[0]) / 0.15 if len(self.recent_x) == 3 else 0.0
        self.recent_x.append(x)
        if remaining >= 0.134:
            self.bias = 0.21
            return 0.85
        # The target is 110 mm behind the observed rear edge. Brake before
        # reaching that edge. Allow extra effort when the drawer resists.
        error = 0.035 - speed
        self.bias = float(np.clip(self.bias + 0.54 * np.clip(error, -0.035, 0.035), 0.145, 0.335))
        return float(np.clip(self.bias + 2.75 * error, 0.055, 0.445))


def servo(
    ctx, *, position, yaw, pitch, closed, steps, settle=False, tolerance=0.004, roll=0.0, gentle_push=False
):
    """Closed-loop OSC in body coordinates. Grip state describes measured width only."""
    from scipy.spatial.transform import Rotation as R

    target = np.asarray(position, dtype=float)
    if (
        target.shape != (3,)
        or not np.isfinite([*target, yaw, pitch, tolerance]).all()
        or type(roll) not in (int, float)
        or not abs(roll) <= np.pi
        or type(steps) is not int
        or not isinstance(settle, bool)
        or not isinstance(closed, bool)
        or not isinstance(gentle_push, bool)
        or (gentle_push and not closed)
        or not 1 <= steps <= 80
        or not 0.001 <= tolerance <= 0.015
    ):
        return dict(status="refused", reason="invalid_servo_target")
    goal = R.from_euler("y", pitch) * R.from_euler("z", yaw) * R.from_euler("x", np.pi)
    if roll:
        goal = R.from_euler("x", roll) * goal
    forward = _ClosingSpeed() if gentle_push else None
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
        if forward is not None:
            action[0] = min(action[0], forward.limit(pos[0], delta[0]))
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
    y = drawer.get("contact_y", drawer["center"])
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
        packing = _packing(ctx.obs["instruction"])
        # Restrict the high waypoint to avoid swinging the wrist into
        # neighbouring appliances on the way to the front of the panel.
        approach = min(edge - 0.08, x + 0.04) if packing else edge - 0.08
        move("approach", [approach, y, top + 0.18], closed=True, steps=72)
        move("align", [x - 0.08, y, top + 0.04], closed=True)
        # This is a staging pose 80 mm in front of the panel. Reacquire
        # the measured hand pose before pushing. Native closure remains mandatory.
        move("descend", [x - 0.08, y, top - 0.104], closed=True, tolerance=0.008)
        # On a wide reach to the right the gripper housing can meet the
        # counter before the fingers finish the push. Tilt it clear.
        pitch = -0.94 if packing and y < -0.40 else -0.84
        height = top - 0.104
        if packing and edge > 0.70:
            # Tilt farther and lower the push point to pass below an
            # overhanging counter without wedging the gripper housing.
            pitch, height = -1.04, top - 0.146
        move("push", [edge + 0.11, y, height], closed=True, steps=80, pitch=pitch)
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
        if stage == "push" and _packing(ctx.obs["instruction"]):
            kwargs["gentle_push"] = True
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
