"""Named Franka Panda adapter for PyBullet.

All integer joint/link ids are discovered from the URDF and remain private to
this module.  Callers address robot instances and links by name.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import canonicalize_quat_wxyz, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.runtime_v2 import RobotState

ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
SAFE_JOINT_LIMIT_MARGIN_RAD = 0.01
FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
FINGERTIP_LINK_NAMES = ("panda_leftfinger", "panda_rightfinger")
EE_LINK_NAME = "panda_grasptarget"

# Stable non-singular Panda home used by the existing single-arm embodiment.
DEFAULT_HOME_QPOS = np.asarray(
    [0.0, math.pi / 8, 0.0, -5 * math.pi / 8, 0.0, 3 * math.pi / 4, math.pi / 4],
    dtype=np.float64,
)


@dataclass(frozen=True)
class IKSolution:
    qpos: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    joint_margin_rad: float
    valid: bool
    reason: str = ""


def _quat_angle_xyzw(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-12)
    b /= max(float(np.linalg.norm(b)), 1e-12)
    dot = min(1.0, abs(float(np.dot(a, b))))
    return float(2.0 * math.acos(dot))


class FrankaRobotRuntime:
    """One fixed-base Panda instance in a shared PyBullet client."""

    def __init__(
        self,
        p: Any,
        client: int,
        *,
        name: str,
        urdf_path: str,
        base_position: tuple[float, float, float],
        base_yaw: float,
        config: DualFrankaConfig,
    ) -> None:
        self.p = p
        self.kinematic_query: Callable[[], FrankaRobotRuntime] | None = None
        self.client = client
        self.name = name
        self.config = config
        self.urdf_path = urdf_path
        base_quat = p.getQuaternionFromEuler((0.0, 0.0, float(base_yaw)))
        flags = (
            p.URDF_USE_INERTIA_FROM_FILE
            | p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES
            | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
        )
        self.body_id = p.loadURDF(
            urdf_path,
            basePosition=base_position,
            baseOrientation=base_quat,
            useFixedBase=True,
            flags=flags,
            physicsClientId=client,
        )
        self.base_position = np.asarray(base_position, dtype=np.float64)
        self.base_yaw = float(base_yaw)
        self.joint_index: dict[str, int] = {}
        self.link_index: dict[str, int] = {"panda_link0": -1}
        self.link_name_by_index: dict[int, str] = {-1: "panda_link0"}
        self.joint_lower: dict[str, float] = {}
        self.joint_upper: dict[str, float] = {}
        self.joint_force: dict[str, float] = {}
        self.joint_velocity: dict[str, float] = {}
        self._discover_model()
        self.arm_joint_ids = tuple(self.joint_index[name] for name in ARM_JOINT_NAMES)
        self.finger_joint_ids = tuple(self.joint_index[name] for name in FINGER_JOINT_NAMES)
        self.fingertip_link_ids = tuple(self.link_index[name] for name in FINGERTIP_LINK_NAMES)
        self.ee_link_id = self.link_index[EE_LINK_NAME]
        self.lower_limits = np.asarray([self.joint_lower[n] for n in ARM_JOINT_NAMES])
        self.upper_limits = np.asarray([self.joint_upper[n] for n in ARM_JOINT_NAMES])
        # Avoid driving on the exact hard stops exposed by the URDF.
        self.lower_limits += SAFE_JOINT_LIMIT_MARGIN_RAD
        self.upper_limits -= SAFE_JOINT_LIMIT_MARGIN_RAD
        self.joint_ranges = self.upper_limits - self.lower_limits
        self.max_forces = np.asarray([self.joint_force[n] for n in ARM_JOINT_NAMES])
        self.max_velocities = np.asarray([self.joint_velocity[n] for n in ARM_JOINT_NAMES])
        self.home_qpos = DEFAULT_HOME_QPOS.copy()
        self.target_qpos = self.home_qpos.copy()
        self.target_width_m = 0.08
        self.gripper_force_scale = 1.0
        self.control_mode = "position"
        self.target_qvel = np.zeros(7, dtype=np.float64)
        self.gear_constraint_id = self._configure_dynamics()
        self.reset()

    def _discover_model(self) -> None:
        for joint_id in range(self.p.getNumJoints(self.body_id, physicsClientId=self.client)):
            info = self.p.getJointInfo(self.body_id, joint_id, physicsClientId=self.client)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            self.joint_index[joint_name] = joint_id
            self.link_index[link_name] = joint_id
            self.link_name_by_index[joint_id] = link_name
            self.joint_lower[joint_name] = float(info[8])
            self.joint_upper[joint_name] = float(info[9])
            self.joint_force[joint_name] = float(info[10])
            self.joint_velocity[joint_name] = float(info[11])
        missing_joints = set(ARM_JOINT_NAMES + FINGER_JOINT_NAMES) - self.joint_index.keys()
        missing_links = set(FINGERTIP_LINK_NAMES + (EE_LINK_NAME,)) - self.link_index.keys()
        if missing_joints or missing_links:
            raise RuntimeError(
                f"{self.name}: Panda URDF contract mismatch; missing joints={sorted(missing_joints)}, "
                f"links={sorted(missing_links)}"
            )

    def _configure_dynamics(self) -> int:
        for link_id in range(-1, self.p.getNumJoints(self.body_id, physicsClientId=self.client)):
            self.p.changeDynamics(
                self.body_id,
                link_id,
                linearDamping=0.0,
                angularDamping=0.0,
                physicsClientId=self.client,
            )
        for link_id in self.fingertip_link_ids:
            self.p.changeDynamics(
                self.body_id,
                link_id,
                lateralFriction=self.config.finger_lateral_friction,
                spinningFriction=self.config.finger_spinning_friction,
                restitution=0.0,
                physicsClientId=self.client,
            )
        constraint_id = self.p.createConstraint(
            self.body_id,
            self.finger_joint_ids[0],
            self.body_id,
            self.finger_joint_ids[1],
            jointType=self.p.JOINT_GEAR,
            jointAxis=(1.0, 0.0, 0.0),
            parentFramePosition=(0.0, 0.0, 0.0),
            childFramePosition=(0.0, 0.0, 0.0),
            physicsClientId=self.client,
        )
        self.p.changeConstraint(
            constraint_id,
            gearRatio=-1.0,
            erp=0.1,
            maxForce=50.0,
            physicsClientId=self.client,
        )
        return int(constraint_id)

    @property
    def model_sha256(self) -> str:
        path = Path(self.urdf_path)
        if not path.exists():
            return "pybullet_data_asset"
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def reset(self, qpos: np.ndarray | None = None, *, width_m: float = 0.08) -> None:
        arm = self.home_qpos if qpos is None else np.asarray(qpos, dtype=np.float64).reshape(7)
        for joint_id, value in zip(self.arm_joint_ids, arm, strict=True):
            self.p.resetJointState(
                self.body_id,
                joint_id,
                targetValue=float(value),
                targetVelocity=0.0,
                physicsClientId=self.client,
            )
        width_m = float(np.clip(width_m, 0.0, 0.08))
        for joint_id in self.finger_joint_ids:
            self.p.resetJointState(
                self.body_id,
                joint_id,
                targetValue=width_m / 2.0,
                targetVelocity=0.0,
                physicsClientId=self.client,
            )
        self.target_qpos = arm.copy()
        self.target_width_m = width_m
        self.gripper_force_scale = 1.0
        self.control_mode = "position"
        self.target_qvel = np.zeros(7, dtype=np.float64)
        self.apply_motor_targets()

    def set_gripper_force_scale(self, scale: float) -> None:
        scale = float(scale)
        if not 0.0 < scale <= 2.0:
            raise ValueError("gripper force scale must be in (0, 2]")
        self.gripper_force_scale = scale

    def arm_qpos(self) -> np.ndarray:
        states = self.p.getJointStates(self.body_id, self.arm_joint_ids, physicsClientId=self.client)
        return np.asarray([state[0] for state in states], dtype=np.float64)

    def arm_qvel(self) -> np.ndarray:
        states = self.p.getJointStates(self.body_id, self.arm_joint_ids, physicsClientId=self.client)
        return np.asarray([state[1] for state in states], dtype=np.float64)

    def gripper_width(self) -> float:
        states = self.p.getJointStates(self.body_id, self.finger_joint_ids, physicsClientId=self.client)
        # Contact impulses can overshoot the URDF finger stop by a sub-mm
        # amount. The public state is the calibrated physical aperture.
        return float(np.clip(sum(state[0] for state in states), 0.0, 0.08))

    def ee_pose_xyzw(self) -> tuple[np.ndarray, np.ndarray]:
        state = self.p.getLinkState(
            self.body_id,
            self.ee_link_id,
            computeForwardKinematics=True,
            physicsClientId=self.client,
        )
        return np.asarray(state[4], dtype=np.float64), np.asarray(state[5], dtype=np.float64)

    def ee_pose_wxyz(self) -> np.ndarray:
        position, quat_xyzw = self.ee_pose_xyzw()
        return np.concatenate((position, canonicalize_quat_wxyz(quat_xyzw_to_wxyz(quat_xyzw))))

    def link_pose_xyzw(self, link_name: str) -> tuple[np.ndarray, np.ndarray]:
        link_id = self.link_index[link_name]
        if link_id == -1:
            position, quat = self.p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)
            return np.asarray(position), np.asarray(quat)
        state = self.p.getLinkState(
            self.body_id,
            link_id,
            computeForwardKinematics=True,
            physicsClientId=self.client,
        )
        return np.asarray(state[4]), np.asarray(state[5])

    def solve_ik(
        self,
        position_world: np.ndarray,
        orientation_wxyz: np.ndarray,
        *,
        exhaustive: bool = False,
        local_only: bool = False,
        precise: bool = False,
    ) -> IKSolution:
        if self.kinematic_query is not None:
            return self.kinematic_query().solve_ik(
                position_world,
                orientation_wxyz,
                exhaustive=exhaustive,
                local_only=local_only,
                precise=precise,
            )
        position_world = np.asarray(position_world, dtype=np.float64).reshape(3)
        orientation_xyzw = quat_wxyz_to_xyzw(orientation_wxyz)
        current = self.arm_qpos()
        old_q = self.arm_qpos()
        old_dq = self.arm_qvel()
        position_tolerance = (
            min(self.config.ik_position_tolerance_m, 0.0005)
            if precise
            else self.config.ik_position_tolerance_m
        )
        orientation_tolerance = (
            min(self.config.ik_orientation_tolerance_rad, 0.01)
            if precise
            else self.config.ik_orientation_tolerance_rad
        )
        candidates: list[IKSolution] = []
        # The current configuration remains the preferred rest pose.  A
        # second, known non-singular rest pose prevents DLS from getting
        # trapped on a hard stop during large wrist reorientations such as
        # side-grasp handover.  Joint-rate limiting still makes execution
        # continuous even when this alternate branch is selected.
        rest_poses = [current] if local_only else [current, self.home_qpos]
        for sign in (-1.0, 1.0):
            rest = self.home_qpos.copy()
            rest[[0, 2, 4, 6]] = (sign * 0.7, -sign * 0.8, sign * 0.5, sign * 2.0)
            if not local_only:
                rest_poses.append(rest)
        try:
            for seed_index, rest in enumerate(rest_poses):
                if seed_index >= 2 and (not exhaustive or any(candidate.valid for candidate in candidates)):
                    break
                # ``restPoses`` is only a null-space preference in Bullet's DLS
                # solver; it does not reset the solver's internal starting state.
                # Explicitly seed the kinematic chain so this is a genuine
                # multi-start solve instead of two calls trapped in the same local
                # minimum.  The exact dynamic state is restored before returning.
                for joint_id, value in zip(self.arm_joint_ids, rest, strict=True):
                    self.p.resetJointState(
                        self.body_id,
                        joint_id,
                        targetValue=float(value),
                        targetVelocity=0.0,
                        physicsClientId=self.client,
                    )
                result = self.p.calculateInverseKinematics(
                    self.body_id,
                    self.ee_link_id,
                    targetPosition=position_world.tolist(),
                    targetOrientation=orientation_xyzw.tolist(),
                    lowerLimits=self.lower_limits.tolist(),
                    upperLimits=self.upper_limits.tolist(),
                    jointRanges=self.joint_ranges.tolist(),
                    restPoses=rest.tolist(),
                    jointDamping=[0.01] * 9,
                    solver=self.p.IK_DLS,
                    maxNumIterations=600 if local_only or precise or seed_index >= 2 else 160,
                    residualThreshold=1e-5,
                    physicsClientId=self.client,
                )
                qpos = np.asarray(result[:7], dtype=np.float64)
                if not np.isfinite(qpos).all():
                    candidates.append(IKSolution(qpos, math.inf, math.inf, -math.inf, False, "IK_NONFINITE"))
                    continue
                # Preserve FK when DLS returns an equivalent revolution outside
                # a joint limit. Clipping the unwrapped angle changes the pose.
                for index, value in enumerate(qpos) if exhaustive else ():
                    for wrapped in (value - 2 * math.pi, value + 2 * math.pi):
                        if not self.lower_limits[index] <= value <= self.upper_limits[index] and (
                            self.lower_limits[index] <= wrapped <= self.upper_limits[index]
                        ):
                            qpos[index] = wrapped
                            break
                qpos = np.clip(qpos, self.lower_limits, self.upper_limits)

                # FK validation is performed without advancing physics, then the
                # exact current state (including velocities) is restored below.
                for joint_id, value in zip(self.arm_joint_ids, qpos, strict=True):
                    self.p.resetJointState(
                        self.body_id,
                        joint_id,
                        targetValue=float(value),
                        targetVelocity=0.0,
                        physicsClientId=self.client,
                    )
                actual_position, actual_orientation = self.ee_pose_xyzw()
                position_error = float(np.linalg.norm(actual_position - position_world))
                orientation_error = _quat_angle_xyzw(actual_orientation, orientation_xyzw)
                margin = float(np.min(np.minimum(qpos - self.lower_limits, self.upper_limits - qpos)))
                valid = (
                    position_error <= position_tolerance
                    and orientation_error <= orientation_tolerance
                    and margin >= -1e-8
                )
                candidates.append(
                    IKSolution(
                        qpos,
                        position_error,
                        orientation_error,
                        margin,
                        valid,
                        "" if valid else "FK_RESIDUAL",
                    )
                )
        finally:
            for joint_id, value, velocity in zip(self.arm_joint_ids, old_q, old_dq, strict=True):
                self.p.resetJointState(
                    self.body_id,
                    joint_id,
                    targetValue=float(value),
                    targetVelocity=float(velocity),
                    physicsClientId=self.client,
                )

        return max(
            candidates,
            key=lambda solution: (
                solution.valid,
                solution.joint_margin_rad >= 0.03,
                -float(np.linalg.norm(solution.qpos - current))
                if solution.joint_margin_rad >= 0.03
                else solution.joint_margin_rad,
                -(solution.position_error_m + solution.orientation_error_rad),
            ),
        )

    def set_targets(self, qpos: np.ndarray, width_m: float) -> None:
        self.control_mode = "position"
        self.target_qpos = np.asarray(qpos, dtype=np.float64).reshape(7).copy()
        self.target_width_m = float(np.clip(width_m, 0.0, 0.08))

    def set_velocity_targets(self, velocity: np.ndarray, width_m: float) -> None:
        self.control_mode = "velocity"
        self.target_qvel = np.asarray(velocity, dtype=np.float64).reshape(7).copy()
        self.target_width_m = float(width_m)

    def apply_motor_targets(self, qpos: np.ndarray | None = None, width_m: float | None = None) -> None:
        q = self.target_qpos if qpos is None else np.asarray(qpos, dtype=np.float64)
        width = self.target_width_m if width_m is None else float(width_m)
        if self.control_mode == "velocity" and qpos is None:
            self.p.setJointMotorControlArray(
                self.body_id,
                self.arm_joint_ids,
                controlMode=self.p.VELOCITY_CONTROL,
                targetVelocities=self.target_qvel.tolist(),
                forces=(self.max_forces * self.config.arm_force_scale).tolist(),
                velocityGains=[self.config.arm_velocity_gain] * 7,
                physicsClientId=self.client,
            )
        else:
            self.p.setJointMotorControlArray(
                self.body_id,
                self.arm_joint_ids,
                controlMode=self.p.POSITION_CONTROL,
                targetPositions=q.tolist(),
                targetVelocities=[0.0] * 7,
                forces=(self.max_forces * self.config.arm_force_scale).tolist(),
                positionGains=[self.config.arm_position_gain] * 7,
                velocityGains=[self.config.arm_velocity_gain] * 7,
                physicsClientId=self.client,
            )
        for joint_id in self.finger_joint_ids:
            self.p.setJointMotorControl2(
                self.body_id,
                joint_id,
                controlMode=self.p.POSITION_CONTROL,
                targetPosition=float(np.clip(width / 2.0, 0.0, 0.04)),
                targetVelocity=0.0,
                force=self.config.gripper_force_n * self.gripper_force_scale,
                positionGain=0.25,
                maxVelocity=self.config.gripper_width_speed_m_s / 2,
                velocityGain=1.0,
                physicsClientId=self.client,
            )

    def state(self) -> RobotState:
        qpos = self.arm_qpos()
        qvel = self.arm_qvel()
        return RobotState(
            name=self.name,
            qpos=qpos,
            qvel=qvel,
            ee_pose_wxyz=self.ee_pose_wxyz(),
            gripper_width_m=self.gripper_width(),
        )


__all__ = [
    "ARM_JOINT_NAMES",
    "DEFAULT_HOME_QPOS",
    "EE_LINK_NAME",
    "FINGER_JOINT_NAMES",
    "FINGERTIP_LINK_NAMES",
    "FrankaRobotRuntime",
    "IKSolution",
]
