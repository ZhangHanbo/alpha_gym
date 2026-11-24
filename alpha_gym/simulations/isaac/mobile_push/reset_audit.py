"""Pure state comparisons for reset diagnostics, not pushing-success evaluation."""

from __future__ import annotations

import math


def difference(expected, actual, *, path="state"):
    """Compare recorded fields; quaternion signs represent the same orientation."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or not set(expected).issubset(actual):
            raise ValueError(f"Missing reset state fields: {path}")
        return max((difference(v, actual[k], path=f"{path}.{k}") for k, v in expected.items()), default=0.0)
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"Reset state dimensions differ: {path}")
        if len(expected) == 4 and path.rsplit(".", 1)[-1] in {"ori", "orientation_xyzw", "orientation_wxyz"}:
            qa, qb = math.hypot(*expected), math.hypot(*actual)
            if not qa or not qb:
                raise ValueError(f"Invalid reset quaternion: {path}")
            dot = abs(sum(a * b for a, b in zip(expected, actual)) / (qa * qb))
            return 2 * math.acos(min(1.0, dot))
        return max(
            (difference(a, b, path=f"{path}[{i}]") for i, (a, b) in enumerate(zip(expected, actual))),
            default=0.0,
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or not math.isfinite(actual):
            raise ValueError(f"Nonfinite or invalid reset scalar: {path}")
        return abs(expected - actual)
    if expected != actual:
        raise ValueError(f"Reset value differs: {path}: expected={expected!r}, actual={actual!r}")
    return 0.0


ROBOT_FIELDS = (
    "dof_names",
    "asset_root_pose",
    "articulation_root_world_pose",
    "root_linear_velocity_world_m_s",
    "root_angular_velocity_world_rad_s",
    "joint_positions_rad_or_m",
    "joint_velocities_rad_or_m_s",
    "dof_limits_rad_or_m",
    "position_targets_rad_or_m",
    "velocity_targets_rad_or_m_s",
    "gains",
    "usd_drives",
)


def audit_reset(task, scene_state, robot, *, scene_tolerance=1e-4, robot_tolerance=1e-6):
    expected = task.initial_scene["state"]
    expected_objects = expected["registry"]["object_registry"]
    observed_objects = scene_state["registry"]["object_registry"]
    if set(expected_objects) != set(observed_objects):
        raise ValueError("Reset object membership differs from frozen initial scene")
    scene_error = difference(expected, scene_state)
    expected_robot = task.effective_robot_state
    robot_errors = {key: difference(expected_robot[key], robot[key], path=key) for key in ROBOT_FIELDS}
    if scene_error > scene_tolerance or max(robot_errors.values()) > robot_tolerance:
        raise ValueError(f"Reset state mismatch: furniture={scene_error}, robot={robot_errors}")
    if robot.get("transient_effort_target_max_abs", 0.0) > robot_tolerance:
        raise ValueError("Transient robot effort targets were not cleared")
    report = {
        "status": "reset_state_verified",
        "scene_state_max_error": scene_error,
        "robot_field_max_errors": robot_errors,
        "scene_tolerance": scene_tolerance,
        "robot_tolerance": robot_tolerance,
        "scene_object_count": len(expected_objects),
        "robot_dof_count": len(robot["dof_names"]),
        "physics_steps_during_reset": 0,
        "controller_scope": "recorded_joint_drives_only_no_policy_executor",
        "dynamic_stability_audited": False,
        "self_collision_audited": False,
        "robot_task_execution_performed": False,
        "feasibility_certified": False,
    }
    adjustment = task.robot_height_adjustment()
    if adjustment is not None:
        report["robot_height_adjustment"] = adjustment
    return report
