"""Robot measurements and Cartesian action encoding for the stock R1Pro."""

from __future__ import annotations

from math import atan2, isfinite
from typing import Any

import numpy as np

from . import ACTION_DIM

ARMS = ("left", "right")
MOBILE_CONTRACT = "mobile_cartesian_delta/v1"
_ARM_JOINTS = {"left": slice(7, 14), "right": slice(15, 22)}
_GRIPPER_OUTPUT = {"left": 14, "right": 22}
_BASE_MAX_RATES = np.asarray([0.75, 0.75, 1.0])


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _vector(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = _array(value).astype(float, copy=False)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite with shape {shape}")
    return array


def _pose(position: Any, orientation: Any) -> tuple[np.ndarray, np.ndarray]:
    xyz = _vector(position, (3,), "R1Pro position")
    xyzw = _vector(orientation, (4,), "R1Pro orientation")
    norm = float(np.linalg.norm(xyzw))
    if norm <= 0:
        raise ValueError("R1Pro reported a zero orientation quaternion")
    return xyz, xyzw[[3, 0, 1, 2]] / norm


def _rotation(wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = wxyz
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _indices(value: Any) -> np.ndarray:
    return _array(value).astype(np.intp, copy=False)


def mobile_spec(robot: Any, control_dt: float) -> dict:
    if not isfinite(control_dt) or control_dt <= 0:
        raise ValueError("Invalid stock R1Pro control period")
    lower = _array(robot.joint_lower_limits)
    upper = _array(robot.joint_upper_limits)
    polarity = {"lower": 1.0, "upper": -1.0}[robot._grasping_direction]
    arms = {}
    for arm in ARMS:
        finger = _indices(robot.gripper_control_idx[arm])
        low = _vector(lower[finger], (2,), "R1Pro lower finger limits")
        high = _vector(upper[finger], (2,), "R1Pro upper finger limits")
        closed, opened = sorted((abs(float(low.sum())), abs(float(high.sum()))))
        if opened <= closed or low.min() < 0:
            raise ValueError("Unexpected stock R1Pro finger limits")
        arms[arm] = {"open_width_m": opened, "closed_width_m": closed}
    return {
        "contract": MOBILE_CONTRACT,
        "arms": arms,
        "arm_step_m": 0.012,
        "base_step_m": float(0.6 * _BASE_MAX_RATES[0] * control_dt),
        "base_yaw_step_rad": float(0.6 * _BASE_MAX_RATES[2] * control_dt),
        "control_dt": control_dt,
        "gripper_polarity": polarity,
    }


def _world_jacobian(robot: Any, arm: str, world_from_root: np.ndarray) -> np.ndarray:
    from omnigibson.controllers.controller_view import ControllerView
    from omnigibson.utils.usd_utils import ControllableObjectViewAPI as view

    key, controller_index = robot._controllers[f"arm_{arm}"]
    controller = ControllerView._controller_groups[key]
    row = int(controller.view_row_indices[controller_index])
    path = controller.routing_path
    jacobians = view.get_all_relative_jacobians(path)
    dofs = view.get_all_joint_positions(path).shape[-1]
    columns = _indices(robot.arm_control_idx[arm]) + jacobians.shape[-1] - dofs
    link_row = int(view.get_link_index(path, robot.eef_link_names[arm])) - 1
    if link_row < 0:
        raise ValueError("R1Pro end-effector link does not have an articulation Jacobian")
    matrix = _vector(jacobians[row, link_row], (6, jacobians.shape[-1]), "R1Pro end-effector Jacobian")
    local = matrix[:, columns]
    return np.vstack([world_from_root @ local[:3], world_from_root @ local[3:]])


def measure(robot: Any) -> dict:
    """Snapshot the robot at the same tick as the official onboard camera capture."""
    base_position, base_quat = _pose(*robot.get_position_orientation())
    _, root_quat = _pose(*robot.root_link.get_position_orientation())
    rotation = _rotation(base_quat)
    world_from_base = np.eye(4)
    world_from_base[:3, :3] = rotation
    world_from_base[:3, 3] = base_position
    states: dict[str, dict] = {
        "base": {
            "position": base_position.tolist(),
            "yaw_rad": atan2(rotation[1, 0], rotation[0, 0]),
            "orientation_wxyz": base_quat.tolist(),
            "frame": "world",
        },
    }
    qpos = _vector(robot.get_joint_positions(), (robot.n_dof,), "R1Pro joint positions")
    lower = _array(robot.joint_lower_limits)
    upper = _array(robot.joint_upper_limits)
    hold = np.zeros(ACTION_DIM, dtype=np.float32)
    hold[3:7] = qpos[_indices(robot.trunk_control_idx)]
    arm_control = {}
    for arm in ARMS:
        fingers = _indices(robot.gripper_control_idx[arm])
        joints = _indices(robot.arm_control_idx[arm])
        hold[_ARM_JOINTS[arm]] = qpos[joints]
        position, quat = _pose(*robot.get_eef_pose(arm=arm))
        native_grasp = robot.is_grasping(arm=arm).name.lower()
        states[arm] = {
            "ee_pose_wxyz": [*position.tolist(), *quat.tolist()],
            "gripper_width_m": float(np.sum(np.abs(qpos[fingers]))),
            "frame": "world",
            "native_grasp": {"true": "held", "false": "empty", "unknown": "unknown"}[native_grasp],
        }
        arm_control[arm] = {
            "jacobian_world": _world_jacobian(robot, arm, _rotation(root_quat)),
            "low": lower[joints],
            "high": upper[joints],
        }
    return {"states": states, "world_from_base": world_from_base, "hold": hold, "arm_control": arm_control}


def encode_action(
    spec: dict,
    sample: dict,
    *,
    arm: str | None = None,
    translation_m: Any = None,
    rotation_rad: Any = None,
    base_delta: Any = None,
    gripper_widths: dict[str, float] | None = None,
) -> np.ndarray:
    """Translate one bounded Cartesian delta using the freshest measured Jacobian."""
    action = _vector(sample["hold"], (ACTION_DIM,), "R1Pro hold action").astype(np.float32)
    if base_delta is not None:
        base = _vector(base_delta, (3,), "R1Pro base delta")
        native = base / (spec["control_dt"] * _BASE_MAX_RATES)
        if np.max(np.abs(native)) > 1 + 1e-6:
            raise ValueError("R1Pro base delta exceeds the native per-tick rate")
        action[:3] = np.clip(native, -1, 1)
    if arm is not None:
        if arm not in ARMS:
            raise ValueError(f"Unknown stock R1Pro arm {arm!r}")
        position = np.zeros(3) if translation_m is None else _vector(translation_m, (3,), "R1Pro arm delta")
        rotation = np.zeros(3) if rotation_rad is None else _vector(rotation_rad, (3,), "R1Pro arm rotation")
        if np.linalg.norm(position) > spec["arm_step_m"] + 1e-6 or np.linalg.norm(rotation) > 0.14 + 1e-6:
            raise ValueError("R1Pro arm delta exceeds its per-tick Cartesian limit")
        control = sample["arm_control"][arm]
        jac = _vector(control["jacobian_world"], (6, 7), "R1Pro arm Jacobian")
        correction = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 0.02**2, np.r_[position, rotation])
        current = action[_ARM_JOINTS[arm]]
        low = _vector(control["low"], (7,), "R1Pro arm lower limits")
        high = _vector(control["high"], (7,), "R1Pro arm upper limits")
        action[_ARM_JOINTS[arm]] = np.clip(current + np.clip(correction, -0.09, 0.09), low, high)
    elif translation_m is not None or rotation_rad is not None:
        raise ValueError("R1Pro arm deltas need a named arm")
    widths = gripper_widths or {}
    if widths.keys() - spec["arms"].keys():
        raise ValueError("Unknown stock R1Pro gripper in width setpoints")
    for name, limits in spec["arms"].items():
        width = float(widths.get(name, sample["states"][name]["gripper_width_m"]))
        closed, opened = limits["closed_width_m"], limits["open_width_m"]
        if not isfinite(width) or (name in widths and not closed - 1e-6 <= width <= opened + 1e-6):
            raise ValueError(f"R1Pro {name} gripper width is outside its measured limits")
        normalized = 2 * (width - closed) / (opened - closed) - 1
        action[_GRIPPER_OUTPUT[name]] = spec["gripper_polarity"] * float(np.clip(normalized, -1, 1))
    return action
