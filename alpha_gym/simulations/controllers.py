"""Engine-independent joint commands and position/velocity target limiting.

Commands describe actuator inputs, never measured state differences.  Each arm
has seven joints followed by an absolute gripper width (m) and per-finger force
limit (N).  Backends must execute velocity targets with a velocity servo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError

JOINT_POSITION = "dual_franka_joint_position_width_force_v1"
JOINT_VELOCITY = "dual_franka_joint_velocity_width_force_v1"
CARTESIAN_DELTA_FORCE = "dual_franka_world_delta_rotvec_width_force_v1"
JOINT_ACTION_DIM = 18
JOINT_PROPRIO_DIM = 16
ROBOT_ORDER = ("left", "right")
ControlMode = Literal["position", "velocity"]


@dataclass(frozen=True)
class JointTarget:
    """One explicit, validated actuator command."""

    mode: ControlMode
    values: np.ndarray
    width_m: float
    force_n: float

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64).copy()
        if self.mode not in ("position", "velocity"):
            raise RuntimeContractError(f"unsupported joint mode {self.mode!r}")
        if values.shape != (7,) or not np.isfinite(values).all():
            raise RuntimeContractError("joint targets must be seven finite values")
        if not np.isfinite(self.width_m) or not 0 <= self.width_m <= 0.080001:
            raise RuntimeContractError("gripper width must be in [0, 0.08] m")
        if not np.isfinite(self.force_n) or self.force_n < 0:
            raise RuntimeContractError("gripper force must be finite and nonnegative")
        values.flags.writeable = False
        object.__setattr__(self, "values", values)


def joint_command(targets: dict[str, JointTarget]) -> ActionCommand:
    if set(targets) != set(ROBOT_ORDER):
        raise RuntimeContractError(f"joint command requires exactly {ROBOT_ORDER}")
    modes = {target.mode for target in targets.values()}
    if len(modes) != 1:
        raise RuntimeContractError("one control tick must use the same joint mode on both arms")
    mode = targets["left"].mode
    values = np.concatenate(
        [np.r_[targets[name].values, targets[name].width_m, targets[name].force_n] for name in ROBOT_ORDER]
    )
    return ActionCommand(values, JOINT_POSITION if mode == "position" else JOINT_VELOCITY, "joint")


def decode_joint_command(command: ActionCommand, *, maximum_force_n: float) -> dict[str, JointTarget]:
    if command.contract not in (JOINT_POSITION, JOINT_VELOCITY) or command.frame != "joint":
        raise RuntimeContractError("expected a declared joint position or velocity command")
    if command.values.shape != (JOINT_ACTION_DIM,):
        raise RuntimeContractError(f"joint commands must have shape ({JOINT_ACTION_DIM},)")
    mode: ControlMode = "position" if command.contract == JOINT_POSITION else "velocity"
    result = {}
    for index, name in enumerate(ROBOT_ORDER):
        row = command.values[index * 9 : (index + 1) * 9]
        result[name] = JointTarget(mode, row[:7], float(row[7]), float(row[8]))
        if row[8] > maximum_force_n:
            raise RuntimeContractError(f"{name} gripper force exceeds {maximum_force_n} N")
    return result


def cartesian_with_forces(command: ActionCommand, forces: dict[str, float]) -> ActionCommand:
    """Upgrade the legacy Cartesian command without hiding force state."""
    from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT

    if command.contract != ACTION_CONTRACT or command.values.shape != (14,) or command.frame != "world":
        raise RuntimeContractError("expected a legacy world-frame Cartesian command")
    if set(forces) != set(ROBOT_ORDER):
        raise RuntimeContractError(f"forces must contain exactly {ROBOT_ORDER}")
    return ActionCommand(
        np.concatenate(
            [np.r_[command.values[i * 7 : (i + 1) * 7], forces[n]] for i, n in enumerate(ROBOT_ORDER)]
        ),
        CARTESIAN_DELTA_FORCE,
        "world",
    )


class JointController(Protocol):
    def limit(
        self,
        target: JointTarget,
        *,
        position: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        max_velocity: np.ndarray,
        dt: float,
    ) -> JointTarget: ...


@dataclass(frozen=True)
class JointPositionController:
    """Rate-limited position servo reference; actuator gains belong to the backend."""

    synchronize: bool = False

    def limit(
        self,
        target: JointTarget,
        *,
        position: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        max_velocity: np.ndarray,
        dt: float,
    ) -> JointTarget:
        if target.mode != "position" or not np.isfinite(dt) or dt <= 0:
            raise RuntimeContractError("position controller requires position mode and positive dt")
        # Saturate references, as with velocity limits. A measured hold pose can
        # sit slightly outside a solver joint limit; it must command recovery
        # toward the admissible range rather than aborting the episode.
        desired = np.clip(target.values, lower, upper)
        delta = desired - position
        maximum = np.asarray(max_velocity) * dt
        if self.synchronize:
            fraction = min(1.0, float(np.min(maximum / np.maximum(abs(delta), 1e-12))))
            position_target = desired.copy() if fraction == 1.0 else position + delta * fraction
        else:
            # Feasible position references already are actuator parameters.
            # Reconstructing position + (desired - position) can change their
            # float64 bytes near a zero crossing even when no limiting applies.
            position_target = np.where(
                np.abs(delta) <= maximum, desired, position + np.clip(delta, -maximum, maximum)
            )
        return JointTarget("position", np.clip(position_target, lower, upper), target.width_m, target.force_n)


@dataclass(frozen=True)
class JointVelocityController:
    """Velocity reference limited by speed and predicted joint travel this tick."""

    def limit(
        self,
        target: JointTarget,
        *,
        position: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        max_velocity: np.ndarray,
        dt: float,
    ) -> JointTarget:
        if target.mode != "velocity" or not np.isfinite(dt) or dt <= 0:
            raise RuntimeContractError("velocity controller requires velocity mode and positive dt")
        velocity = np.clip(target.values, -max_velocity, max_velocity)
        # A solver can leave the measured joint slightly outside its limit.
        # Prevent outward travel without forcing an above-limit recovery speed.
        velocity = np.clip(
            velocity,
            np.minimum((lower - position) / dt, 0.0),
            np.maximum((upper - position) / dt, 0.0),
        )
        return JointTarget("velocity", velocity, target.width_m, target.force_n)
