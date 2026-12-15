"""Translate dashboard controls to one native step through the shared Env API."""

from __future__ import annotations

from math import cos, prod, sin

import numpy as np

from alpha_gym.simulations.controllers import (
    JOINT_POSITION,
    JOINT_VELOCITY,
    ROBOT_ORDER,
    decode_joint_command,
)
from alpha_gym.simulations.isaac.autolife import ACTION_CONTRACT as AUTOLIFE
from alpha_gym.simulations.isaac.autolife import DOF_NAMES
from alpha_gym.simulations.isaac.behavior_challenge import ACTION_CONTRACT as BEHAVIOR
from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT as FRANKA
from alpha_gym.simulations.pybullet.action import decode_action, hold_action
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.pybullet.flexiv_config import UMI3_MAX_WIDTH_M
from alpha_gym.simulations.pybullet.flexiv_umi_action import ACTION_CONTRACT as FLEXIV
from alpha_gym.simulations.pybullet.flexiv_umi_action import (
    ARM_DIM,
    ARM_ORDER,
    decode_umi_action,
    hold_umi_action,
    quat_wxyz_to_matrix,
)
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError

LIBERO = "libero_pro.osc_pose_delta.v1"
CLASSIC_LIBERO = "libero.normalized_delta7/v1"
ROBOCASA = "robocasa365.pandaomron.normalized12.v1"
_DUAL = frozenset((FRANKA, JOINT_POSITION, JOINT_VELOCITY, FLEXIV, AUTOLIFE, BEHAVIOR))
_BEHAVIOR_GRIPPERS = {"left": 14, "right": 22}
_FRANKA_JOINTS = tuple(f"{arm}.joint_{index}" for arm in ROBOT_ORDER for index in range(1, 8))
_BEHAVIOR_JOINTS = tuple(f"torso_{index}" for index in range(1, 5)) + tuple(
    f"{arm}_arm_{index}" for arm in ROBOT_ORDER for index in range(1, 8)
)


class CommandError(ValueError):
    """A rejected command that did not advance the simulator."""


def _entry(joint_id, label, arm=None):
    return {"id": joint_id, "label": label, **({"arm": arm} if arm else {})}


def _nudge(value, *, allow_zero=True):
    if type(value) is not int or value not in (-1, 0, 1) or (not allow_zero and value == 0):
        raise CommandError("Movement directions must be -1, 0 or 1.")
    return value


def prepare_native_action(values, spec):
    """Check a flat action against the simulator codec without clipping its values."""
    try:
        items = np.asarray(values, dtype=object)
        if not all(type(item) in (float, int) for item in items.flat):
            raise ValueError
        array = np.asarray(values)
        if array.shape == (prod(spec.shape),):
            array = array.reshape(spec.shape)
        action = spec.prepare(array)
    except (ValueError, TypeError, OverflowError) as error:
        raise CommandError(f"Provide finite numeric values with shape {spec.shape}.") from error
    try:
        if spec.contract == FRANKA:
            decode_action(action)
        elif spec.contract == FLEXIV:
            decode_umi_action(action)
        elif spec.contract in (JOINT_POSITION, JOINT_VELOCITY):
            decode_joint_command(
                ActionCommand(action, spec.contract, "joint"),
                maximum_force_n=DualFrankaConfig().max_gripper_force_n,
            )
    except RuntimeContractError as error:
        raise CommandError(str(error)) from error
    return action


class NativeControls:
    """Work from observed positions and retain accepted gripper commands between ticks."""

    def __init__(self, contract):
        self.contract = contract
        self.grippers: dict[str, float] = {}

    def reset(self, proprio, info):
        self.grippers.clear()
        if self.contract in (FRANKA, JOINT_POSITION, JOINT_VELOCITY):
            self.grippers.update(
                {arm: float(np.clip(proprio[7 + 8 * i], 0, 0.08)) for i, arm in enumerate(ROBOT_ORDER)}
            )
        elif self.contract == FLEXIV:
            self.grippers.update(
                {
                    arm: float(np.clip(proprio[arm]["gripper_width_m"] / UMI3_MAX_WIDTH_M, 0, 1))
                    for arm in ARM_ORDER
                }
            )
        elif self.contract == BEHAVIOR:
            holds = info.get("gripper_hold", {})
            if all(type(holds.get(arm)) in (int, float) and abs(holds[arm]) <= 1 for arm in ROBOT_ORDER):
                self.grippers.update(holds)
        elif self.contract == ROBOCASA:
            self.grippers["right"] = 0.0

    def describe(self):
        contract = self.contract
        arms = list(ROBOT_ORDER) if contract in _DUAL else []
        ee = contract in (FRANKA, FLEXIV, LIBERO, CLASSIC_LIBERO, ROBOCASA)
        grip = len(self.grippers) == 2 or contract in (LIBERO, CLASSIC_LIBERO, ROBOCASA)
        joints = []
        if contract in (JOINT_POSITION, JOINT_VELOCITY):
            joints = [_entry(name, f"J{name[-1]}", name.split(".")[0]) for name in _FRANKA_JOINTS]
        elif contract == AUTOLIFE:
            for name in DOF_NAMES[3:]:
                label = name.removeprefix("Joint_")
                side, _, part = label.partition("_")
                side = side.lower()
                joints.append(
                    _entry(
                        name,
                        (part if side in arms else label).replace("_", " "),
                        side if side in arms else None,
                    )
                )
        elif contract == BEHAVIOR and self.grippers:
            for name in _BEHAVIOR_JOINTS:
                side, _, _ = name.partition("_")
                joints.append(
                    _entry(
                        name,
                        f"J{name[-1]}" if side in arms else name.replace("_", " ").title(),
                        side if side in arms else None,
                    )
                )
        base = contract in (AUTOLIFE, ROBOCASA) or (contract == BEHAVIOR and bool(self.grippers))
        return {
            "mode": "ee" if ee else "joint",
            "arms": [_entry(arm, arm.title()) for arm in arms],
            "joints": joints,
            "base": base,
            "strafe": base,
            "gripper": grip,
        }

    def hold(self, proprio, spec):
        contract = self.contract
        if contract == FRANKA:
            return hold_action(self.grippers["left"], self.grippers["right"]).values.copy()
        if contract == FLEXIV:
            return hold_umi_action(
                right_gripper_normalized=self.grippers["right"], left_gripper_normalized=self.grippers["left"]
            ).values.copy()
        if contract in (JOINT_POSITION, JOINT_VELOCITY):
            positions = (
                np.asarray(proprio).reshape(2, 8)[:, :7] if contract == JOINT_POSITION else np.zeros((2, 7))
            )
            return np.concatenate(
                [np.r_[positions[i], self.grippers[arm], 20.0] for i, arm in enumerate(ROBOT_ORDER)]
            )
        if contract == AUTOLIFE:
            count = len(DOF_NAMES)
            positions = np.asarray(proprio["qpos"], dtype=float).copy()
            if spec.low is not None and spec.high is not None:
                positions = np.clip(positions, spec.low[:count], spec.high[:count])
            return np.r_[positions, np.zeros(count)]
        if contract in (LIBERO, CLASSIC_LIBERO):
            # Robosuite's Panda gripper integrates the sign of the last component. Zero keeps its target.
            return np.zeros(7, dtype=float)
        if contract == ROBOCASA:
            values = np.zeros(12, dtype=float)
            values[6] = self.grippers["right"]
            return values
        if contract == BEHAVIOR and self.grippers:
            # Stock proprio order: base velocity, arms and grippers, then trunk joints.
            return np.r_[
                np.zeros(3),
                proprio[53:57],
                proprio[3:10],
                self.grippers["left"],
                proprio[28:35],
                self.grippers["right"],
            ]
        return None

    def move(self, command, proprio, spec, *, env=None):
        contract = self.contract
        controls = self.describe()
        values = self.hold(proprio, spec)
        if values is None:
            raise CommandError("Keyboard controls are unavailable. Use a native action vector.")
        motion = np.asarray(
            [_nudge(command.get(key, 0)) for key in ("forward", "strafe", "turn")], dtype=float
        )
        if any(motion) and not controls["base"]:
            raise CommandError("This environment has no movable base.")

        available_arms = [arm["id"] for arm in controls["arms"]]
        arm = command.get("arm", available_arms[0] if available_arms else None)
        if arm not in available_arms and (arm is not None or available_arms):
            raise CommandError("Choose an available arm.")
        grip = command.get("gripper")
        if "gripper" in command and (type(grip) is not bool or not controls["gripper"]):
            raise CommandError("Use a Boolean gripper command when gripper controls are available.")
        joint = command.get("joint")
        allowed_joints = [entry["id"] for entry in controls["joints"] if entry.get("arm") in (None, arm)]
        if "joint" in command or "direction" in command:
            if not isinstance(joint, str) or joint not in allowed_joints:
                raise CommandError("Choose a joint for the selected arm or body.")
            self._move_joint(values, joint, _nudge(command.get("direction"), allow_zero=False), spec)
        delta = command.get("ee", [0, 0, 0])
        if "ee" in command and (controls["mode"] != "ee" or not isinstance(delta, list) or len(delta) != 3):
            raise CommandError("Use three end-effector axes in end-effector control mode.")
        delta = np.asarray([_nudge(axis) for axis in delta], dtype=float)
        if not (any(motion) or any(delta) or joint is not None or grip is not None):
            raise CommandError("Provide a movement or gripper command.")

        if contract == AUTOLIFE and any(motion):
            yaw = values[2]
            forward, strafe, turn = motion
            values[:3] += (
                0.025 * (cos(yaw) * forward - sin(yaw) * strafe),
                0.025 * (sin(yaw) * forward + cos(yaw) * strafe),
                0.05 * turn,
            )
            if spec.low is not None and spec.high is not None:
                values[:3] = np.clip(values[:3], spec.low[:3], spec.high[:3])
        elif contract == BEHAVIOR:
            values[:3] = motion * 0.25
        elif contract == ROBOCASA and any(motion):
            if env is None:
                raise CommandError("RoboCasa base motion requires the active environment's controller.")
            limits = env.mobile_control_spec
            motion[:2] *= limits["base_step_m"] / max(1.0, np.linalg.norm(motion[:2]))
            motion[2] *= limits["base_yaw_step_rad"]
            values = env.encode_mobile_action(base_delta=motion).copy()
        if contract in (FRANKA, FLEXIV, LIBERO, CLASSIC_LIBERO, ROBOCASA):
            self._move_ee(values, arm, delta, proprio)
        if grip is not None:
            self._move_gripper(values, arm, grip)
        return values

    def _move_joint(self, values, joint, direction, spec):
        contract = self.contract
        if contract in (JOINT_POSITION, JOINT_VELOCITY):
            i, offset = divmod(_FRANKA_JOINTS.index(joint), 7)
            values[9 * i + offset] += (0.2 if contract == JOINT_VELOCITY else 0.025) * direction
        elif contract == AUTOLIFE:
            i = DOF_NAMES.index(joint)
            values[i] += 0.035 * direction
            if spec.low is not None and spec.high is not None:
                values[i] = np.clip(values[i], spec.low[i], spec.high[i])
        else:
            values[spec.components.index(joint)] += 0.025 * direction

    def _move_ee(self, values, arm, delta, proprio):
        if not any(delta):
            return
        delta *= (0.2 if self.contract in (LIBERO, CLASSIC_LIBERO, ROBOCASA) else 0.0125) / max(
            1.0, float(np.linalg.norm(delta))
        )
        offset = 0
        if self.contract == FRANKA:
            offset = 7 * ROBOT_ORDER.index(arm)
        elif self.contract == FLEXIV:
            offset = ARM_DIM * ARM_ORDER.index(arm)
            basis = quat_wxyz_to_matrix(proprio[arm]["ee_pose_wxyz"][3:])
            delta = basis.T @ delta
        values[offset : offset + 3] = delta

    def _move_gripper(self, values, arm, opened):
        contract = self.contract
        if contract in (LIBERO, CLASSIC_LIBERO):
            values[-1] = -1.0 if opened else 1.0
        elif contract == ROBOCASA:
            values[6] = float(not opened)
        elif contract == BEHAVIOR:
            values[_BEHAVIOR_GRIPPERS[arm]] = 1.0 if opened else -1.0
        elif contract == FLEXIV:
            values[ARM_DIM * (ARM_ORDER.index(arm) + 1) - 1] = float(opened)
        else:
            width_index = (7 if contract == FRANKA else 9) * ROBOT_ORDER.index(arm)
            values[width_index + (6 if contract == FRANKA else 7)] = 0.08 if opened else 0.0

    def accept(self, values):
        if not self.grippers:
            return
        if self.contract == BEHAVIOR:
            self.grippers.update(
                {arm: float(np.clip(values[index], -1, 1)) for arm, index in _BEHAVIOR_GRIPPERS.items()}
            )
        elif self.contract == FRANKA:
            self.grippers.update(zip(ROBOT_ORDER, np.clip(values[[6, 13]], 0, 0.08), strict=True))
        elif self.contract == ROBOCASA:
            self.grippers["right"] = float(values[6])
        elif self.contract == FLEXIV:
            self.grippers.update(
                {arm: float(np.clip(values[ARM_DIM * (i + 1) - 1], 0, 1)) for i, arm in enumerate(ARM_ORDER)}
            )
        else:
            self.grippers.update(zip(ROBOT_ORDER, np.clip(values[[7, 16]], 0, 0.08), strict=True))
