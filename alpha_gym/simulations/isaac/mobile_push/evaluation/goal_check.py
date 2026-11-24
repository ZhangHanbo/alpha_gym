"""Terminal furniture pose checks, independent of Isaac Sim and execution history.

This is only the pose part of success evaluation. It does not certify stability,
legal contacts, budgets, support, or a feasible robot execution.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .config import GoalCheckConfig


def validate_final_goal_check(task: dict) -> None:
    if "protected_objects" in task:
        raise ValueError("Migrate protected_objects to auxiliary_movable_objects explicitly")
    roles = []
    for key in ("target_objects", "auxiliary_movable_objects", "goal_checked_objects"):
        ids = task.get(key)
        if not isinstance(ids, list) or any(not isinstance(name, str) or not name for name in ids):
            raise ValueError(f"{key} must be a list of object IDs")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{key} contains duplicate object IDs")
        roles.append(set(ids))
    targets, auxiliaries, checked = roles
    if not targets or targets & auxiliaries or checked != targets | auxiliaries:
        raise ValueError(
            "Goal checks must include every target and auxiliary exactly once; roles must be disjoint"
        )
    check = task.get("final_goal_check")
    if not isinstance(check, dict) or check.get("scope") != "terminal_state":
        raise ValueError("final_goal_check must specify scope: terminal_state")
    if check.get("all_objects_simultaneous") is not True:
        raise ValueError("All furniture must satisfy the goal simultaneously")
    if check.get("pose_components") != "position_xyz_and_quaternion":
        raise ValueError("Goal checks require full 3D position and orientation")
    if check.get("check_joint_positions") is not False:
        raise ValueError("Joint-state goal checks are not yet implemented; use check_joint_positions: false")
    for key in ("position_tolerance_m", "orientation_tolerance_rad"):
        if key not in check:
            raise ValueError(f"Missing explicit goal tolerance: {key}")
        _tolerance(check[key], key)


def _tolerance(value, label: str):
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{label} must be null or a finite nonnegative number")
    return value


def _vector(value, size: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{label} requires {size} components")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(f"{label} must contain finite numbers")
    return list(value)


def _pose(state: dict) -> tuple[list[float], list[float]]:
    root = state.get("root_link")
    if not isinstance(root, dict):
        raise ValueError("Missing root_link pose")
    position = _vector(root.get("pos"), 3, "Position")
    quaternion = _vector(root.get("ori"), 4, "XYZW quaternion")
    norm = math.hypot(*quaternion)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Orientation quaternion must be nonzero")
    return position, [v / norm for v in quaternion]


def _object_states(scene: dict) -> dict:
    # Accept both scene.save() JSON and a JSON-converted scene.dump_state().
    state = scene.get("state", scene)
    if not isinstance(state, dict) or not isinstance(state.get("registry"), dict):
        raise ValueError("Expected scene state.registry.object_registry")
    states = state.get("registry", {}).get("object_registry")
    if not isinstance(states, dict):
        raise ValueError("Expected scene state.registry.object_registry")
    return states


def evaluate_final_goal(
    task: dict,
    goal_scene: dict,
    current_scene: dict,
    *,
    position_tolerance_m: float | None = None,
    orientation_tolerance_rad: float | None = None,
    evaluation_config: GoalCheckConfig | None = None,
) -> dict:
    """Compare ALL checked objects in ONE terminal snapshot, never historical bests.

    A recorded evaluation profile can fill unset task thresholds without changing
    archived files. Numeric overrides are diagnostics. Unset thresholds never pass.
    """
    validate_final_goal_check(task)
    if evaluation_config is not None:
        if not isinstance(evaluation_config, GoalCheckConfig):
            raise ValueError("Load an evaluation config with load_goal_check_config")
        if position_tolerance_m is not None or orientation_tolerance_rad is not None:
            raise ValueError("Do not mix an evaluation config with diagnostic tolerance overrides")
        evaluation_config.assert_file_unchanged()
        task = copy.deepcopy(task)
        for key, value in (
            ("position_tolerance_m", evaluation_config.position_tolerance_m),
            ("orientation_tolerance_rad", evaluation_config.orientation_tolerance_rad),
        ):
            recorded = task["final_goal_check"][key]
            if recorded is not None and not math.isclose(recorded, value, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Evaluation config conflicts with the recorded task threshold: {key}")
            task["final_goal_check"][key] = value
    check = task["final_goal_check"]
    position_tolerance = _tolerance(
        position_tolerance_m if position_tolerance_m is not None else check["position_tolerance_m"],
        "position_tolerance_m",
    )
    orientation_tolerance = _tolerance(
        orientation_tolerance_rad
        if orientation_tolerance_rad is not None
        else check["orientation_tolerance_rad"],
        "orientation_tolerance_rad",
    )
    ready = position_tolerance is not None and orientation_tolerance is not None
    goals, current = _object_states(goal_scene), _object_states(current_scene)
    results = {}
    for name in task["goal_checked_objects"]:
        if name not in goals:
            raise ValueError(f"Goal snapshot is missing checked object: {name}")
        try:
            goal_position, goal_quaternion = _pose(goals[name])
        except (ValueError, AttributeError) as exc:
            raise ValueError(f"Invalid goal pose for {name}: {exc}") from exc
        role = "primary_target" if name in task["target_objects"] else "auxiliary_movable"
        if name not in current:
            results[name] = {"role": role, "at_goal": False, "reason": "missing_current_object"}
            continue
        try:
            position, quaternion = _pose(current[name])
        except (ValueError, AttributeError) as exc:
            results[name] = {
                "role": role,
                "at_goal": False,
                "reason": "invalid_current_pose",
                "detail": str(exc),
            }
            continue
        position_error = math.dist(position, goal_position)
        # atan2 is stable at identical poses and accounts for q and -q equivalence.
        sign = 1 if sum(a * b for a, b in zip(quaternion, goal_quaternion)) >= 0 else -1
        orientation_error = 4 * math.atan2(
            math.dist(quaternion, [sign * v for v in goal_quaternion]),
            math.hypot(*(a + sign * b for a, b in zip(quaternion, goal_quaternion))),
        )
        results[name] = {
            "role": role,
            "position_error_m": position_error,
            "orientation_error_rad": orientation_error,
            "at_goal": (position_error <= position_tolerance and orientation_error <= orientation_tolerance)
            if ready
            else None,
        }
    all_at_goal = all(item["at_goal"] is True for item in results.values()) if ready else None
    report = {
        "task_group_id": task.get("task_group_id"),
        "rules_revision": task.get("rules_revision"),
        "scope": "terminal_state",
        "configuration_ready": ready,
        "all_objects_at_goal": all_at_goal,
        "objects": results,
        "position_tolerance_m": position_tolerance,
        "orientation_tolerance_rad": orientation_tolerance,
        "diagnostic_tolerance_override": position_tolerance_m is not None
        or orientation_tolerance_rad is not None,
        "joint_positions_checked": False,
        "stability_over_time_checked": False,
        "execution_rules_checked": False,
        "task_success_evaluated": False,
    }
    if evaluation_config is not None:
        evaluation_config.assert_file_unchanged()
        report["evaluation_config"] = evaluation_config.summary()
    return report


def check_final_goal_file(task_file: Path, current_file: Path, **tolerances) -> dict:
    task = json.loads(task_file.read_text(encoding="utf-8"))
    goal_path = (task_file.parent / task["goal_scene"]).resolve()
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    current = json.loads(current_file.read_text(encoding="utf-8"))
    return evaluate_final_goal(task, goal, current, **tolerances)
