"""Closed-loop semantic and motion expert for the dual-Franka benchmark.

The expert reads the same environment state after every action.  It never
teleports joints or objects and never creates an object attachment constraint.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask, parse_instruction
from alpha_gym.simulations.pybullet.action import (
    ArmCartesianAction,
    DualCartesianAction,
    encode_action,
    quat_multiply_wxyz,
    rotvec_to_quat_wxyz,
    world_rotation_delta,
)


class ExpertFailure(RuntimeError):
    """Closed-loop rollout failure with a stable machine-readable code."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class ReasoningEvent:
    index: int
    phase: str
    decision: str
    evidence: dict[str, Any]


@dataclass(frozen=True)
class ExpertResult:
    success: bool
    instruction: str
    route: str
    control_steps: int
    failure_code: str | None
    final_object_position: tuple[float, float, float]
    target_position: tuple[float, float, float]
    reasoning: tuple[ReasoningEvent, ...]


FrameCallback = Callable[[str, str, bool], None]


class ClosedLoopDualFrankaExpert:
    """Semantic selection + feedback motion + grasp verification."""

    HANDOVER_RECEIVER_DEPTH_M = 0.014

    @staticmethod
    def _opposing_grasp(evidence: Any) -> bool:
        """Require two physically opposing pad normals for load transfer."""

        return evidence.state == "STABLE" and evidence.opposing_contact_normals

    def __init__(
        self,
        env: CausalDualFrankaEnv,
        *,
        frame_callback: FrameCallback | None = None,
        handover_strategy: str = "air",
    ) -> None:
        if handover_strategy not in {"air", "table"}:
            raise ValueError("handover_strategy must be 'air' or 'table'")
        self.env = env
        self.frame_callback = frame_callback
        self.handover_strategy = handover_strategy
        self.reasoning: list[ReasoningEvent] = []
        self.task: MoveBlockTask | None = None
        self.phase = "idle"

    def _reason(self, phase: str, decision: str, **evidence: Any) -> None:
        self.phase = phase
        event = ReasoningEvent(len(self.reasoning), phase, decision, evidence)
        self.reasoning.append(event)
        self.env.event_log.append(
            {
                "type": "reasoning",
                "control_step": self.env.world.control_step,
                **asdict(event),
            }
        )
        if self.frame_callback is not None:
            self.frame_callback(phase, decision, True)

    def _capture(self, detail: str = "") -> None:
        if self.frame_callback is not None:
            self.frame_callback(self.phase, detail, False)

    def _orientation_for(self, robot_name: str, object_yaw: float) -> np.ndarray:
        # Finger opening axis is local y.  A pi roll points the grasp target
        # down; the right arm uses the equivalent yaw branch nearest its home.
        yaw = float(object_yaw)
        if robot_name == "right":
            yaw += math.pi
        quat_xyzw = self.env.world.p.getQuaternionFromEuler((math.pi, 0.0, yaw))
        return np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]))

    def _orientation_from_euler(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        quat_xyzw = self.env.world.p.getQuaternionFromEuler((roll, pitch, yaw))
        return np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]))

    def _receiver_face_orientation(self, receiver: str) -> tuple[np.ndarray, np.ndarray]:
        """Align the receiver opening with the nearest observed cube face."""

        object_quaternion = self._object_pose()[3:]
        object_rotation = np.asarray(
            self.env.world.p.getMatrixFromQuaternion(
                (
                    object_quaternion[1],
                    object_quaternion[2],
                    object_quaternion[3],
                    object_quaternion[0],
                )
            ),
            dtype=np.float64,
        ).reshape(3, 3)
        current_quaternion = self.env.world.robots[receiver].ee_pose_wxyz()[3:]
        current_rotation = np.asarray(
            self.env.world.p.getMatrixFromQuaternion(
                (
                    current_quaternion[1],
                    current_quaternion[2],
                    current_quaternion[3],
                    current_quaternion[0],
                )
            ),
            dtype=np.float64,
        ).reshape(3, 3)
        current_opening = current_rotation[:, 1]
        object_position = self._object_pose()[:3]
        robot = self.env.world.robots[receiver]
        candidates = []
        for index in range(3):
            face_axis = object_rotation[:, index].copy()
            if float(np.dot(face_axis, current_opening)) < 0.0:
                face_axis *= -1.0
            face_axis /= np.linalg.norm(face_axis)
            horizontal = math.sqrt(max(0.0, 1.0 - float(face_axis[2]) ** 2))
            if horizontal < 0.15:
                continue
            down = np.asarray((0.0, 0.0, -1.0))
            tool_axis = down - float(np.dot(down, face_axis)) * face_axis
            tool_axis /= np.linalg.norm(tool_axis)
            x_axis = np.cross(face_axis, tool_axis)
            x_axis /= np.linalg.norm(x_axis)
            tool_axis = np.cross(x_axis, face_axis)
            rotation = np.column_stack((x_axis, face_axis, tool_axis))
            pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
            roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
            yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
            face_orientation = self._orientation_from_euler(roll, pitch, yaw)
            rotation_delta = world_rotation_delta(current_quaternion, face_orientation)
            for fraction in (0.0, 0.25, 0.50, 0.75, 1.0):
                orientation = quat_multiply_wxyz(
                    rotvec_to_quat_wxyz(fraction * rotation_delta),
                    current_quaternion,
                )
                candidate_rotation = np.asarray(
                    self.env.world.p.getMatrixFromQuaternion(
                        (
                            orientation[1],
                            orientation[2],
                            orientation[3],
                            orientation[0],
                        )
                    ),
                    dtype=np.float64,
                ).reshape(3, 3)
                candidate_opening = candidate_rotation[:, 1]
                candidate_tool = candidate_rotation[:, 2]
                solutions = [
                    robot.solve_ik(object_position - depth * candidate_tool, orientation)
                    for depth in (0.10, 0.06, self.HANDOVER_RECEIVER_DEPTH_M)
                ]
                candidates.append(
                    (
                        (
                            all(solution.valid for solution in solutions),
                            horizontal * abs(float(np.dot(candidate_opening, face_axis))),
                            min(solution.joint_margin_rad for solution in solutions),
                            fraction,
                        ),
                        orientation,
                        candidate_tool,
                    )
                )
        if not candidates:  # pragma: no cover - cube rotations are orthonormal
            raise ExpertFailure("HANDOVER_FACE_UNAVAILABLE", "no horizontal object face")
        _, orientation, tool_axis = max(candidates, key=lambda item: item[0])
        return orientation, tool_axis

    def _select_grasp_orientation(
        self,
        robot_name: str,
        object_yaw: float,
        pregrasp_position: np.ndarray,
        grasp_position: np.ndarray,
        *,
        include_target_route: bool = False,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Choose the best IK branch among a square block's four symmetries."""

        robot = self.env.world.robots[robot_name]
        current = robot.arm_qpos()
        candidates: list[tuple[tuple[float, ...], np.ndarray, float, float, bool]] = []
        start = {name: instance.arm_qpos() for name, instance in self.env.world.robots.items()}
        previous_allowed = self.env.supervisor.allowed_contact_object[robot_name]
        if self.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        self.env.supervisor.set_allowed_contact(robot_name, self.task.object_name)
        for quarter_turns in range(4):
            aligned_yaw = float(object_yaw + quarter_turns * math.pi / 2.0)
            orientation = self._orientation_for(robot_name, aligned_yaw)
            pre_solution = robot.solve_ik(
                pregrasp_position, orientation, exhaustive=self.handover_strategy == "table"
            )
            grasp_solution = robot.solve_ik(
                grasp_position, orientation, exhaustive=self.handover_strategy == "table"
            )
            lift_position = grasp_position.copy()
            # Validate the vertical lift actually executed by _pick.  Testing
            # a clipped, diagonal endpoint can select a wrist branch that
            # cannot lift out of an outer source bin.
            lift_position[2] += 0.11
            lift_solution = robot.solve_ik(
                lift_position, orientation, exhaustive=self.handover_strategy == "table"
            )
            route_solutions = [pre_solution, grasp_solution, lift_solution]
            if include_target_route:
                target_above = self.task.target_position.copy()
                target_above[2] += 0.24
                route_solutions.append(
                    robot.solve_ik(target_above, orientation, exhaustive=self.handover_strategy == "table")
                )
            valid = all(solution.valid for solution in route_solutions)
            margin = min(solution.joint_margin_rad for solution in route_solutions)
            residual = sum(solution.position_error_m for solution in route_solutions) + sum(
                solution.orientation_error_rad for solution in route_solutions
            )
            travel = float(
                np.linalg.norm(pre_solution.qpos - current)
                + np.linalg.norm(grasp_solution.qpos - pre_solution.qpos)
            )
            pre_targets = {name: values.copy() for name, values in start.items()}
            pre_targets[robot_name] = pre_solution.qpos
            grasp_targets = {name: values.copy() for name, values in pre_targets.items()}
            grasp_targets[robot_name] = grasp_solution.qpos
            pre_safe, _ = self.env.supervisor.trajectory_is_safe(start, pre_targets)
            grasp_safe, _ = self.env.supervisor.trajectory_is_safe(pre_targets, grasp_targets)
            collision_safe = pre_safe and grasp_safe
            # Prefer a fully valid, high-margin solution, then low residual and
            # short joint travel.  The last term makes ties deterministic.
            score = (
                float(valid and collision_safe),
                float(valid),
                float(margin >= 0.05),
                -travel,
                margin,
                -residual,
                -float(quarter_turns),
            )
            candidates.append((score, orientation, aligned_yaw, margin, collision_safe))
        self.env.supervisor.set_allowed_contact(robot_name, previous_allowed)
        _, orientation, aligned_yaw, margin, collision_safe = max(
            candidates,
            key=lambda item: item[0],
        )
        return orientation, aligned_yaw, margin, collision_safe

    def _action_for_pose(
        self,
        robot_name: str,
        target_position: np.ndarray,
        target_orientation_wxyz: np.ndarray,
        width_m: float,
        max_translation_step_m: float = 0.035,
        max_rotation_step_rad: float = 0.12,
    ):
        robot = self.env.world.robots[robot_name]
        pose = robot.ee_pose_wxyz()
        delta_position = np.asarray(target_position, dtype=np.float64) - pose[:3]
        delta_position = np.clip(
            delta_position,
            -float(max_translation_step_m),
            float(max_translation_step_m),
        )
        delta_rotation = world_rotation_delta(pose[3:], target_orientation_wxyz)
        norm = float(np.linalg.norm(delta_rotation))
        if norm > max_rotation_step_rad:
            delta_rotation *= max_rotation_step_rad / norm
        active = ArmCartesianAction(
            delta_position,
            delta_rotation,
            float(np.clip(width_m, 0.0, 0.08)),
        )
        other_name = "right" if robot_name == "left" else "left"
        other = ArmCartesianAction(
            np.zeros(3),
            np.zeros(3),
            self.env.world.robots[other_name].target_width_m,
        )
        action = (
            DualCartesianAction(active, other) if robot_name == "left" else DualCartesianAction(other, active)
        )
        return encode_action(action)

    def _move_to(
        self,
        robot_name: str,
        target_position: np.ndarray,
        target_orientation_wxyz: np.ndarray,
        *,
        width_m: float,
        phase: str,
        timeout: int = 160,
        position_tolerance_m: float = 0.010,
        fallback_position_tolerance_m: float | None = None,
        orientation_tolerance_rad: float = 0.10,
        max_translation_step_m: float = 0.035,
        max_rotation_step_rad: float = 0.12,
        fixed_joint_servo: bool = False,
        joint_rate_scale: float = 1.0,
        synchronize_joints: bool = False,
        payload_guard: bool = False,
    ) -> None:
        self.phase = phase
        consecutive_rejects = 0
        payload_lost_steps = 0
        payload_offset = None
        payload_start_ee = None
        payload_start_object = None
        if payload_guard:
            payload_start_ee = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
            payload_start_object = self._object_pose()[:3].copy()
            payload_offset = payload_start_ee - payload_start_object
        joint_goal = None
        if fixed_joint_servo:
            solution = self.env.world.robots[robot_name].solve_ik(
                np.asarray(target_position),
                target_orientation_wxyz,
                exhaustive=self.handover_strategy == "table",
            )
            if solution.valid:
                joint_goal = {name: robot.arm_qpos() for name, robot in self.env.world.robots.items()}
                joint_goal[robot_name] = solution.qpos
        for _ in range(timeout):
            pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            position_error = float(np.linalg.norm(np.asarray(target_position) - pose[:3]))
            rotation_error = float(np.linalg.norm(world_rotation_delta(pose[3:], target_orientation_wxyz)))
            if position_error <= position_tolerance_m and rotation_error <= orientation_tolerance_rad:
                self._capture(f"pose reached; error={position_error * 1000:.1f} mm")
                return
            if joint_goal is None:
                result = self.env.step(
                    self._action_for_pose(
                        robot_name,
                        np.asarray(target_position),
                        target_orientation_wxyz,
                        width_m,
                        max_translation_step_m,
                        max_rotation_step_rad,
                    )
                )
            else:
                target_widths = {name: robot.target_width_m for name, robot in self.env.world.robots.items()}
                target_widths[robot_name] = width_m
                command = joint_goal
                if synchronize_joints:
                    # Preserve the joint-space chord checked by the planner.
                    # Independent per-joint clipping bends that chord and can
                    # sweep the unloaded fingers into the table on a dock move.
                    robot = self.env.world.robots[robot_name]
                    current = robot.arm_qpos()
                    delta = joint_goal[robot_name] - current
                    cap = (
                        joint_rate_scale
                        * 0.82
                        * robot.max_velocities
                        / self.env.world.config.physics.control_hz
                    )
                    fraction = min(1.0, float(np.min(cap / np.maximum(np.abs(delta), 1e-12))))
                    command = {**joint_goal, robot_name: current + fraction * delta}
                result = self.env.step_joint_targets(
                    command,
                    target_widths,
                    rate_scale=joint_rate_scale,
                )
            supervisor = result.info["supervisor"]
            if not supervisor["accepted"]:
                consecutive_rejects += 1
            else:
                consecutive_rejects = 0
            if payload_guard:
                assert payload_start_ee is not None
                assert payload_start_object is not None
                assert payload_offset is not None
                evidence = self.env.grasps.update(robot_name, self.task.object_name if self.task else None)
                live_pose = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
                live_object = self._object_pose()[:3]
                # A loaded transfer whose goal is above the current wrist must
                # never begin by diving toward the table.  PyBullet DLS can
                # occasionally choose that wrong local branch near a Panda
                # singularity while still reducing total Euclidean error.  Cut
                # it off before contact is lost; the caller retries through a
                # prevalidated, rate-limited joint endpoint.
                if joint_goal is None and (
                    float(live_pose[2])
                    < min(float(payload_start_ee[2]), float(np.asarray(target_position)[2])) - 0.005
                    or float(live_object[2])
                    < min(
                        float(payload_start_object[2]),
                        float(np.asarray(target_position)[2] - payload_offset[2]),
                    )
                    - 0.005
                ):
                    raise ExpertFailure(
                        "PAYLOAD_PATH_DIVERGENCE",
                        f"{robot_name}: phase={phase}, step={_}, "
                        f"start_ee={payload_start_ee.round(4).tolist()}, "
                        f"ee={live_pose.round(4).tolist()}, "
                        f"start_object={payload_start_object.round(4).tolist()}, "
                        f"object={live_object.round(4).tolist()}",
                    )
                payload_lost_steps = (
                    0 if evidence.state in {"STABLE", "CANDIDATE"} else payload_lost_steps + 1
                )
                if payload_lost_steps >= 3:
                    live_offset = live_pose - live_object
                    raise ExpertFailure(
                        "PAYLOAD_LOST_IN_TRANSFER",
                        f"{robot_name}: phase={phase}, step={_}, state={evidence.state}, "
                        f"ee={live_pose.round(4).tolist()}, "
                        f"object={live_object.round(4).tolist()}, "
                        f"offset={live_offset.round(4).tolist()}, "
                        f"offset_drift={float(np.linalg.norm(live_offset - payload_offset)):.4f} m",
                    )
            self._capture(f"tracking error={position_error * 1000:.0f} mm")
            if consecutive_rejects >= 8:
                codes = [event["code"] for event in supervisor["safety_events"]]
                findings = [
                    (
                        finding["body_a"],
                        finding["link_a"],
                        finding["body_b"],
                        finding["link_b"],
                        round(float(finding["distance_m"]), 5),
                    )
                    for finding in supervisor.get("collision_findings", ())[:4]
                ]
                raise ExpertFailure(
                    "SAFETY_REJECT",
                    f"{phase}: {codes}; findings={findings}",
                )
        pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        error = float(np.linalg.norm(np.asarray(target_position) - pose[:3]))
        rotation_error = float(np.linalg.norm(world_rotation_delta(pose[3:], target_orientation_wxyz)))
        if (
            fallback_position_tolerance_m is not None
            and error <= fallback_position_tolerance_m
            and rotation_error <= orientation_tolerance_rad
        ):
            # A target object can physically arrest the last few millimetres
            # of an open-jaw approach.  This is not treated as successful
            # grasping: the subsequent bilateral-contact gate remains the
            # authoritative physical acceptance criterion.
            self._capture(f"contact-limited pose reached; error={error * 1000:.1f} mm")
            return
        raise ExpertFailure(
            "TRACKING_TIMEOUT",
            f"{phase}: final position error {error:.4f} m, orientation error {rotation_error:.4f} rad; "
            f"target={np.asarray(target_position).round(4).tolist()}, actual={pose[:3].round(4).tolist()}",
        )

    def _hold_width(
        self,
        robot_name: str,
        width_m: float,
        *,
        phase: str,
        steps: int,
        gripper_only: bool = False,
    ) -> None:
        self.phase = phase
        robot = self.env.world.robots[robot_name]
        target_pose = robot.ee_pose_wxyz()
        joint_holds = {name: runtime.arm_qpos().copy() for name, runtime in self.env.world.robots.items()}
        for _ in range(steps):
            if gripper_only:
                other_name = "right" if robot_name == "left" else "left"
                target_widths = {
                    robot_name: width_m,
                    other_name: self.env.world.robots[other_name].target_width_m,
                }
                # A zero Cartesian delta still invokes Bullet IK and can pick
                # a slightly different null-space solution.  That sub-mm
                # wrist motion is harmless for ordinary free-space holds but
                # can unload both contact pairs during a two-hand transfer.
                # Reuse the central supervisor's named joint mode so this is
                # a literal arm hold while retaining collision checks, atomic
                # stepping, and the ordinary action/event record.
                result = self.env.step_joint_targets(
                    joint_holds,
                    target_widths,
                    rate_scale=1.0,
                )
            else:
                result = self.env.step(
                    self._action_for_pose(robot_name, target_pose[:3], target_pose[3:], width_m)
                )
            self._capture(f"jaw={robot.gripper_width() * 1000:.0f} mm")
            if not result.info["supervisor"]["accepted"]:
                raise ExpertFailure("SAFETY_REJECT", f"gripper command rejected during {phase}")

    def _object_pose(self) -> np.ndarray:
        if self.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        return self.env.world.entity_state(self.task.object_name).pose_wxyz

    def _pick(
        self,
        robot_name: str,
        *,
        object_yaw: float | None = None,
        lift_height_m: float = 0.11,
        grasp_frame_offset_m: float = 0.032,
        include_target_route: bool | None = None,
        gripper_force_scale: float = 1.0,
        center_staging: bool = False,
    ) -> None:
        if self.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        object_pose = self._object_pose()
        _, _, yaw = self.env.world.p.getEulerFromQuaternion(
            (object_pose[4], object_pose[5], object_pose[6], object_pose[3])
        )
        yaw = float(yaw if object_yaw is None else object_yaw)
        extent = self.env.scene.half_extents_m[self.task.physical_object_id]
        pregrasp = object_pose[:3].copy()
        pregrasp[2] = max(object_pose[2] + 0.17, 0.19)
        grasp_point = object_pose[:3].copy()
        # The Panda grasp-target frame sits between the fingers; a small
        # positive offset keeps the rigid palm clear while leaving ample
        # vertical overlap between both finger pads and the block.
        grasp_point[2] = object_pose[2] + float(grasp_frame_offset_m)
        orientation, aligned_yaw, ik_margin, collision_safe = self._select_grasp_orientation(
            robot_name,
            yaw,
            pregrasp,
            grasp_point,
            include_target_route=(
                not self.task.requires_handover if include_target_route is None else include_target_route
            ),
        )
        self._reason(
            f"{robot_name}_pregrasp",
            f"route {robot_name} above the object using the safest square-symmetry IK branch",
            object_position=object_pose[:3].round(4).tolist(),
            object_yaw_rad=round(yaw, 4),
            selected_gripper_yaw_rad=round(aligned_yaw, 4),
            predicted_joint_margin_rad=round(ik_margin, 4),
            predicted_collision_safe=collision_safe,
            half_extent_m=round(extent, 4),
        )
        if self.task.source_id == 1 or center_staging:
            side_sign = -1.0 if robot_name == "left" else 1.0
            for index, waypoint in enumerate(
                (
                    (side_sign * 0.28, 0.08, 0.38),
                    (side_sign * 0.12, 0.18, 0.28),
                )
            ):
                self._move_to(
                    robot_name,
                    np.asarray(waypoint),
                    orientation,
                    width_m=0.08,
                    phase=f"{robot_name}_center_staging_{index}",
                    timeout=220,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.080,
                    orientation_tolerance_rad=0.60,
                    fixed_joint_servo=self.handover_strategy == "table",
                    joint_rate_scale=0.35,
                )
        route_height = 0.28 if self.task.source_id == 1 or center_staging else 0.30
        route_pregrasp = pregrasp.copy()
        route_pregrasp[2] = max(float(route_pregrasp[2]), route_height)
        self._move_to(
            robot_name,
            route_pregrasp,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_pregrasp_high",
            timeout=220,
            position_tolerance_m=0.012,
            fallback_position_tolerance_m=0.150,
            orientation_tolerance_rad=math.pi,
            max_translation_step_m=0.008,
            max_rotation_step_rad=0.05,
        )
        self._move_to(
            robot_name,
            pregrasp,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_pregrasp",
            timeout=220,
            position_tolerance_m=0.008,
            fallback_position_tolerance_m=0.080,
            orientation_tolerance_rad=0.16,
            fixed_joint_servo=True,
            joint_rate_scale=0.50,
        )
        self.env.set_allowed_contact(robot_name, True)
        # Acquire with a low-force jaw first.  At the 68.8 mm upper size
        # boundary there is only 5.6 mm clearance per side in an 80 mm Panda
        # gripper; a full-force edge-first touch can tip the cube before the
        # opposite pad arrives and make its projected width exceed the jaw.
        # Bilateral contact below remains the hard acceptance gate, after
        # which the requested carrying force is restored.
        self.env.world.robots[robot_name].set_gripper_force_scale(min(float(gripper_force_scale), 0.08))
        self._reason(
            f"{robot_name}_approach",
            "descend under feedback while allowing only target fingertip contact",
            grasp_z_m=round(float(grasp_point[2]), 4),
        )
        try:
            self._move_to(
                robot_name,
                grasp_point,
                orientation,
                width_m=0.08,
                phase=f"{robot_name}_approach",
                timeout=240,
                position_tolerance_m=0.003,
                fallback_position_tolerance_m=0.015,
                orientation_tolerance_rad=0.10,
                max_translation_step_m=0.003,
                max_rotation_step_rad=0.03,
                fixed_joint_servo=False,
            )
        except ExpertFailure as exc:
            pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            remaining = float(np.linalg.norm(grasp_point - pose[:3]))
            # Near an outer source edge, iterative Cartesian IK can stall on
            # a joint limit while still far above the object.  The direct IK
            # endpoint was already FK- and collision-validated during grasp
            # planning, so use a slow fixed-joint descent only while there is
            # still ample free-space clearance.  Never use this fallback once
            # contact may have arrested the Cartesian descent.
            if exc.code != "TRACKING_TIMEOUT" or remaining < 0.015:
                raise
            self._reason(
                f"{robot_name}_approach_joint_fallback",
                "Cartesian descent stalled in free space; follow the prevalidated IK endpoint slowly",
                remaining_distance_m=round(remaining, 4),
            )
            self._move_to(
                robot_name,
                grasp_point,
                orientation,
                width_m=0.08,
                phase=f"{robot_name}_approach_joint_fallback",
                timeout=420,
                position_tolerance_m=0.003,
                fallback_position_tolerance_m=0.060,
                orientation_tolerance_rad=0.25,
                fixed_joint_servo=True,
                # This fallback is only entered while the open hand remains
                # in verified free space.  A 0.20 rate scale left Panda joint
                # 7's motor target too close to the measured state for its
                # position servo to overcome damping near the upper limit;
                # the wrist could reach the Cartesian point yet remain about
                # 60 degrees short in yaw.  The central supervisor still
                # applies the official velocity limit and interpolated
                # collision gate, so 0.60 is smooth but provides enough
                # position error for the motor to finish the wrist rotation.
                joint_rate_scale=0.60,
            )
        self._reason(
            f"{robot_name}_close",
            "close the physical fingers and wait for bilateral contact evidence",
        )
        self._hold_width(robot_name, 0.0, phase=f"{robot_name}_close", steps=45)
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if evidence.state != "STABLE" and (evidence.left_finger_contact != evidence.right_finger_contact):
            # The Panda finger gear couples both joints.  A first pad can
            # therefore arrest the symmetric close a millimetre before the
            # opposite pad reaches a light, yawed cube.  Re-open without
            # moving the wrist, re-observe the cube centre, and perform one
            # feedback-centred acquisition.  This remains a physical grasp:
            # success below still requires simultaneous bilateral contact.
            self._reason(
                f"{robot_name}_close_recenter",
                "one finger contacted first; re-open and center the wrist on the observed cube",
                left_contact=evidence.left_finger_contact,
                right_contact=evidence.right_finger_contact,
            )
            self._hold_width(
                robot_name,
                0.08,
                phase=f"{robot_name}_close_recenter_open",
                steps=18,
                gripper_only=True,
            )
            observed = self._object_pose()[:3]
            centered = self.env.world.robots[robot_name].ee_pose_wxyz()[:3].copy()
            centered[:2] = observed[:2]
            centered[2] = observed[2] + float(grasp_frame_offset_m)
            recenter_distance = float(
                np.linalg.norm(centered[:2] - self.env.world.robots[robot_name].ee_pose_wxyz()[:2])
            )
            if recenter_distance <= 0.012:
                self._move_to(
                    robot_name,
                    centered,
                    orientation,
                    width_m=0.08,
                    phase=f"{robot_name}_close_recenter_approach",
                    timeout=160,
                    position_tolerance_m=0.0005,
                    fallback_position_tolerance_m=0.003,
                    orientation_tolerance_rad=0.08,
                    max_translation_step_m=0.002,
                    fixed_joint_servo=False,
                    joint_rate_scale=0.15,
                )
                self._hold_width(
                    robot_name,
                    0.0,
                    phase=f"{robot_name}_close_recenter",
                    steps=45,
                )
                evidence = self.env.grasps.update(robot_name, self.task.object_name)
            else:
                self._reason(
                    f"{robot_name}_close_recenter_abort",
                    "the cube moved beyond the local recenter envelope; use the full re-observation retry",
                    recenter_distance_m=round(recenter_distance, 4),
                )
        if evidence.state != "STABLE":
            raise ExpertFailure(
                "GRASP_NO_BILATERAL_CONTACT",
                f"{robot_name}: state={evidence.state}, force={evidence.normal_force_n:.3f} N, "
                f"width={evidence.gripper_width_m:.4f} m",
            )
        self.env.world.robots[robot_name].set_gripper_force_scale(gripper_force_scale)
        self._hold_width(robot_name, 0.0, phase=f"{robot_name}_secure", steps=8)
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if evidence.state != "STABLE":
            raise ExpertFailure(
                "GRASP_UNSTABLE",
                f"{robot_name}: contact lost while increasing carrying force; state={evidence.state}",
            )
        current_ee = self.env.world.robots[robot_name].ee_pose_wxyz()
        lift = current_ee[:3].copy()
        # Lift vertically out of the populated source bin before translating.
        # A previous diagonal move toward the arm workspace cut across another
        # source slot and could push an otherwise untouched cube.  The v12
        # source geometry keeps this vertical column inside the verified Panda
        # workspace, so lateral routing belongs to the subsequent high-clearance
        # transfer stage.
        lift[2] += lift_height_m
        self._reason(
            f"{robot_name}_lift",
            "bilateral contact is stable; lift and verify the object follows through contact",
            contact_force_n=round(evidence.normal_force_n, 3),
            jaw_width_m=round(evidence.gripper_width_m, 4),
        )
        before_height = float(object_pose[2])
        self._move_to(
            robot_name,
            lift,
            orientation,
            width_m=0.0,
            phase=f"{robot_name}_lift",
            timeout=240,
            position_tolerance_m=0.015,
            fallback_position_tolerance_m=0.025,
            fixed_joint_servo=self.handover_strategy == "table",
            joint_rate_scale=0.60,
            synchronize_joints=self.handover_strategy == "table",
        )
        after_height = float(self._object_pose()[2])
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if after_height < before_height + 0.08 or evidence.state not in {"STABLE", "CANDIDATE"}:
            raise ExpertFailure(
                "GRASP_UNSTABLE",
                f"{robot_name}: height gain={after_height - before_height:.3f}, state={evidence.state}",
            )

    def _pick_with_retry(self, robot_name: str, **kwargs: Any) -> None:
        """Re-observe and retry physical acquisition after a genuine miss."""

        if self.task is None:  # pragma: no cover - caller invariant
            raise RuntimeError("task not initialized")
        extent = float(self.env.scene.half_extents_m[self.task.physical_object_id])
        nominal_offset = float(np.clip(extent, 0.025 if self.handover_strategy == "table" else 0.022, 0.032))
        for attempt in range(4):
            try:
                if attempt == 3:
                    # Exhausting local re-approaches can leave the wrist on a
                    # poor redundancy branch. Clear the bin and re-approach
                    # from the normal dock before the final physical attempt.
                    self._dock(robot_name)
                attempt_kwargs = dict(kwargs)
                if "grasp_frame_offset_m" not in attempt_kwargs:
                    attempt_kwargs["grasp_frame_offset_m"] = (
                        nominal_offset,
                        nominal_offset - 0.004,
                        nominal_offset + 0.004,
                        nominal_offset,
                    )[attempt]
                self._pick(robot_name, **attempt_kwargs)
                return
            except ExpertFailure as error:
                if error.code not in {"GRASP_NO_BILATERAL_CONTACT", "GRASP_UNSTABLE"}:
                    raise
                if attempt == 3:
                    raise
                self._reason(
                    f"{robot_name}_grasp_retry",
                    "bilateral contact was not stable; open, retreat, re-observe, and reacquire",
                    attempt=attempt + 1,
                    failure_code=error.code,
                    failure_detail=error.detail,
                )
            self.env.world.robots[robot_name].set_gripper_force_scale(1.0)
            self._hold_width(robot_name, 0.08, phase=f"{robot_name}_retry_open", steps=20)
            pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            retreat = pose[:3].copy()
            retreat[2] = max(float(retreat[2]) + 0.16, 0.28)
            self._move_to(
                robot_name,
                retreat,
                pose[3:],
                width_m=0.08,
                phase=f"{robot_name}_retry_retreat",
                timeout=180,
                position_tolerance_m=0.012,
                fallback_position_tolerance_m=0.040,
                orientation_tolerance_rad=0.25,
            )
            self.env.set_allowed_contact(robot_name, False)

    def _place(
        self,
        robot_name: str,
        position: np.ndarray,
        *,
        label: str,
        retreat_height_m: float = 0.17,
    ) -> None:
        """Place with bounded, state-feedback recovery after a dropped grasp."""
        for attempt in range(3):
            try:
                self._place_once(robot_name, position, label=label, retreat_height_m=retreat_height_m)
                return
            except ExpertFailure as error:
                if error.code != "PAYLOAD_LOST_IN_TRANSFER" or attempt == 2:
                    raise
                self._reason(
                    f"{robot_name}_{label}_reacquire",
                    "lost grasp; stop, observe the settled payload and reacquire through physical contact",
                    attempt=attempt + 1,
                    failure=error.detail,
                )
                self._hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_reacquire_open",
                    steps=20,
                    gripper_only=True,
                )
                observed = self._object_pose()[:3]
                if not (abs(observed[0]) < 0.60 and abs(observed[1]) < 0.50 and 0 < observed[2] < 0.10):
                    raise
                if max(self.env.collateral_motion().values(), default=0.0) > 0.015:
                    raise
                pose = self.env.world.robots[robot_name].ee_pose_wxyz()
                retreat = pose[:3].copy()
                retreat[2] = max(float(retreat[2]), 0.28)
                self._move_to(
                    robot_name,
                    retreat,
                    pose[3:],
                    width_m=0.08,
                    phase=f"{robot_name}_{label}_reacquire_retreat",
                    timeout=240,
                )
                self._pick_with_retry(robot_name, include_target_route=label == "target")

    def _place_once(
        self,
        robot_name: str,
        position: np.ndarray,
        *,
        label: str,
        retreat_height_m: float = 0.17,
    ) -> None:
        if self.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        current_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        entry_object = self._object_pose()[:3].copy()
        entry_grasp_offset = current_pose[:3] - entry_object
        orientation = current_pose[3:]
        above = np.asarray(position, dtype=np.float64).copy()
        # The centre target folds the forearm closest to a large carried
        # payload and needs extra clearance.  Side targets are farther from
        # the base; raising them as high can approach the workspace boundary
        # and shed the load, so retain the lower verified transfer there.
        transfer_clearance = 0.34 if label == "target" and self.task.target_id == 1 else 0.24
        transfer_step = 0.0015 if label == "target" and self.task.target_id == 1 else 0.003
        above[2] += transfer_clearance
        if self.task.source_id == 1:
            # The far row of the centre source is reachable near table height
            # but not at the side-target carry height.  Retrace the verified
            # pregrasp ingress through an inward waypoint before lifting; a
            # vertical command at x≈0,y≈0.42 otherwise asks the Panda to leave
            # its high workspace and can only converge to a 4--5 cm residual.
            side_sign = -1.0 if robot_name == "left" else 1.0
            center_egress = np.asarray((side_sign * 0.12, 0.18, 0.28), dtype=np.float64)
            try:
                self._move_to(
                    robot_name,
                    center_egress,
                    orientation,
                    width_m=0.0,
                    phase=f"{robot_name}_{label}_center_egress",
                    timeout=260,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.045,
                    orientation_tolerance_rad=0.50,
                    max_translation_step_m=0.003,
                    fixed_joint_servo=False,
                    payload_guard=True,
                )
            except ExpertFailure as error:
                if error.code not in {
                    "PAYLOAD_PATH_DIVERGENCE",
                    "TRACKING_TIMEOUT",
                    "SAFETY_REJECT",
                }:
                    raise
                self._reason(
                    f"{robot_name}_{label}_center_egress_branch_retry",
                    "loaded centre-source egress stalled; use a rate-limited endpoint branch",
                    first_failure_detail=error.detail,
                )
                self._move_to(
                    robot_name,
                    center_egress,
                    orientation,
                    width_m=0.0,
                    phase=f"{robot_name}_{label}_center_egress_branch_retry",
                    timeout=360,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.045,
                    orientation_tolerance_rad=0.50,
                    fixed_joint_servo=True,
                    joint_rate_scale=0.20,
                    payload_guard=True,
                )
        # Separate the high-clearance lift from the lateral transfer.  Asking
        # Cartesian DLS to solve both at once can select a locally improving
        # branch that moves sideways first and briefly dips a loaded wrist
        # into the table.  A vertical prefix makes the free-space topology
        # explicit and preserves the physical grasp before any long traverse.
        carry_height = max(float(above[2]), 0.30)
        vertical = self.env.world.robots[robot_name].ee_pose_wxyz()[:3].copy()
        vertical[2] = carry_height
        try:
            self._move_to(
                robot_name,
                vertical,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_vertical_clearance",
                timeout=220,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.035,
                orientation_tolerance_rad=0.50,
                max_translation_step_m=0.003,
                fixed_joint_servo=False,
                payload_guard=True,
            )
        except ExpertFailure as error:
            if error.code not in {
                "PAYLOAD_PATH_DIVERGENCE",
                "TRACKING_TIMEOUT",
                "SAFETY_REJECT",
            }:
                raise
            self._reason(
                f"{robot_name}_{label}_vertical_branch_retry",
                "Cartesian vertical lift stalled under payload; use a rate-limited endpoint branch",
                first_failure_detail=error.detail,
            )
            self._move_to(
                robot_name,
                vertical,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_vertical_branch_retry",
                timeout=320,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.035,
                orientation_tolerance_rad=0.50,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
                payload_guard=True,
            )
        above[2] = carry_height
        self._reason(f"{robot_name}_{label}_transfer", f"move above {label} using live object feedback")
        try:
            self._move_to(
                robot_name,
                above,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_transfer",
                timeout=400,
                # The placement predicate is translational and square blocks are
                # yaw-symmetric. Under payload the stock Panda position servo may
                # trade wrist angle for translation near its workspace boundary;
                # preserve feedback correction but do not deadlock a valid place.
                orientation_tolerance_rad=0.50,
                max_translation_step_m=transfer_step,
                fallback_position_tolerance_m=0.045,
                fixed_joint_servo=False,
                payload_guard=True,
            )
        except ExpertFailure as error:
            if error.code not in {
                "PAYLOAD_PATH_DIVERGENCE",
                "TRACKING_TIMEOUT",
                "SAFETY_REJECT",
            }:
                raise
            self._reason(
                f"{robot_name}_{label}_transfer_branch_retry",
                "Cartesian DLS stalled under payload; servo to a freshly validated endpoint branch",
                first_failure_detail=error.detail,
            )
            self._move_to(
                robot_name,
                above,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_transfer_branch_retry",
                timeout=320,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.045,
                orientation_tolerance_rad=0.50,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
                payload_guard=True,
            )
        transfer_ee = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
        transfer_object = self._object_pose()[:3]
        transfer_grasp_offset = transfer_ee - transfer_object
        transfer_evidence = self.env.grasps.update(robot_name, self.task.object_name)
        grasp_transform_drift = float(np.linalg.norm(transfer_grasp_offset - entry_grasp_offset))
        if (
            transfer_evidence.state not in {"STABLE", "CANDIDATE"}
            or grasp_transform_drift > 0.040
            or float(transfer_object[2]) < -0.02
        ):
            raise ExpertFailure(
                "PAYLOAD_LOST_IN_TRANSFER",
                f"{robot_name}: state={transfer_evidence.state}, "
                f"entry_object={entry_object.round(4).tolist()}, "
                f"transfer_object={transfer_object.round(4).tolist()}, "
                f"entry_offset={entry_grasp_offset.round(4).tolist()}, "
                f"transfer_offset={transfer_grasp_offset.round(4).tolist()}, "
                f"transform_drift={grasp_transform_drift:.4f} m",
            )
        # Preserve the measured grasp transform.  ``position`` is an object
        # centre target, whereas the Panda Cartesian controller addresses the
        # URDF grasptarget frame; treating them as the same point drives the
        # palm through the payload near the table.
        down = np.asarray(position, dtype=np.float64) + (transfer_ee - transfer_object)
        down[2] += 0.002
        self._reason(f"{robot_name}_{label}_descend", f"lower object onto {label}")
        try:
            self._move_to(
                robot_name,
                down,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_descend",
                timeout=160,
                # Contact can arrest the final few centimetres after the box
                # has physically reached the tabletop.
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.050,
                orientation_tolerance_rad=0.50,
                max_translation_step_m=0.006,
            )
        except ExpertFailure as error:
            if error.code != "TRACKING_TIMEOUT":
                raise
            self._reason(
                f"{robot_name}_{label}_descend_branch_retry",
                "Cartesian descent stalled above contact; follow a validated endpoint branch",
                first_failure_detail=error.detail,
            )
            self._move_to(
                robot_name,
                down,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_descend_branch_retry",
                timeout=320,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.050,
                orientation_tolerance_rad=0.50,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
            )
        # The Cartesian endpoint is a wrist target, while placement success is
        # defined on the observed payload.  Contact or servo compliance can
        # arrest the wrist early, so close the remaining vertical gap from
        # object feedback before opening the fingers.
        for refinement in range(3):
            observed_object = self._object_pose()[:3]
            vertical_gap = float(observed_object[2] - np.asarray(position)[2])
            if vertical_gap <= 0.020:
                break
            current_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            refined = current_pose[:3].copy()
            refined[2] -= min(vertical_gap - 0.010, 0.035)
            self._move_to(
                robot_name,
                refined,
                # Once the payload has contacted its support, preserve the
                # live compliant wrist orientation instead of restoring the
                # free-space carrying orientation.  Near the centre target a
                # loaded Panda can reach the required vertical endpoint while
                # joint 7 cannot recover that old yaw; demanding it caused a
                # false timeout after the object was already seated.
                current_pose[3:],
                width_m=0.0,
                phase=f"{robot_name}_{label}_payload_descend_{refinement}",
                timeout=200,
                position_tolerance_m=0.006,
                fallback_position_tolerance_m=0.050,
                # Placement is accepted only by the physical object-height
                # gate below.  Allow contact-induced wrist compliance here;
                # safety, real grasping, and release remain fully enforced.
                orientation_tolerance_rad=math.pi,
                max_translation_step_m=0.003,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
            )
        if float(self._object_pose()[2] - np.asarray(position)[2]) > 0.025:
            raise ExpertFailure(
                "PAYLOAD_NOT_SEATED",
                f"{robot_name}: {label} payload remains above the support surface",
            )
        self._reason(f"{robot_name}_{label}_release", "open fingers and verify physical release")
        self._hold_width(
            robot_name,
            0.08,
            phase=f"{robot_name}_{label}_release",
            steps=24,
            gripper_only=True,
        )
        self._ensure_physical_release(robot_name, np.asarray(position), label=label)
        retreat = self.env.world.robots[robot_name].ee_pose_wxyz()[:3].copy()
        retreat[2] += retreat_height_m
        try:
            self._move_to(
                robot_name,
                retreat,
                orientation,
                width_m=0.08,
                phase=f"{robot_name}_{label}_retreat",
                timeout=100,
                fallback_position_tolerance_m=0.050,
                orientation_tolerance_rad=0.50,
            )
        except ExpertFailure as error:
            current = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
            if error.code != "TRACKING_TIMEOUT" or not self.env._success() or float(current[2]) < 0.18:
                raise
            self._reason(
                f"{robot_name}_{label}_retreat_safe_branch",
                (
                    "the commanded retreat branch diverged, but the released payload is seated "
                    "and the wrist is clear"
                ),
                actual_position=current.round(4).tolist(),
            )
        self.env.world.robots[robot_name].set_gripper_force_scale(1.0)
        # Settle through four ordinary 20 Hz control ticks so dataset
        # recorders observe every state transition.  Direct physics stepping
        # here used to create an unlabelled 48-step gap in a recorded trace.
        self._hold_width(
            robot_name,
            0.08,
            phase=f"{robot_name}_{label}_settle",
            steps=4,
            gripper_only=True,
        )
        self.env.set_allowed_contact(robot_name, False)

    def _ensure_physical_release(self, robot_name: str, position: np.ndarray, *, label: str) -> None:
        """Verify and, if needed, free open finger pads from a supported cube."""
        if self.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        release_evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
            # A compliant descent may stop a few millimetres above support.
            # Unload the cube onto the support before trying to slide the pads
            # clear; the usual placement tolerance alone is not a release test.
            gap = float(self._object_pose()[2] - np.asarray(position)[2])
            if gap > 0.002:
                pose = self.env.world.robots[robot_name].ee_pose_wxyz()
                seated = pose[:3].copy()
                seated[2] -= min(gap - 0.001, 0.025)
                self._move_to(
                    robot_name,
                    seated,
                    pose[3:],
                    width_m=0.08,
                    phase=f"{robot_name}_{label}_release_support",
                    timeout=240,
                    position_tolerance_m=0.002,
                    orientation_tolerance_rad=0.10,
                    max_translation_step_m=0.0015,
                    max_rotation_step_rad=0.02,
                )
                self._hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_release_support_settle",
                    steps=24,
                    gripper_only=True,
                )
                release_evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
            # A yawed cube's diagonal can exceed the 80 mm open jaw. Releasing
            # a motor command alone does not prove that the payload is free.
            # While the cube is supported, align the open jaws with its faces
            # before lifting the hand; never ignore the contact in the dock.
            robot = self.env.world.robots[robot_name]
            pose = robot.ee_pose_wxyz()
            obj = self._object_pose()
            yaw = self.env.world.p.getEulerFromQuaternion((obj[4], obj[5], obj[6], obj[3]))[2]
            orientations = [self._orientation_for(robot_name, yaw + k * math.pi / 2) for k in range(4)]
            feasible = [
                value for value in orientations if robot.solve_ik(pose[:3], value, exhaustive=True).valid
            ]
            if feasible:
                aligned = min(
                    feasible,
                    key=lambda value: float(np.linalg.norm(world_rotation_delta(pose[3:], value))),
                )
                self._reason(
                    f"{robot_name}_{label}_release_align",
                    "both open fingers still contact the supported cube; align to its faces before retreat",
                )
                self._move_to(
                    robot_name,
                    pose[:3],
                    aligned,
                    width_m=0.08,
                    phase=f"{robot_name}_{label}_release_align",
                    timeout=240,
                    position_tolerance_m=0.006,
                    orientation_tolerance_rad=0.04,
                    max_translation_step_m=0.002,
                    max_rotation_step_rad=0.02,
                )
                self._hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_release_settle",
                    steps=12,
                    gripper_only=True,
                )
            release_evidence = self.env.grasps.update(robot_name, self.task.object_name)
            if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
                # Distal Panda pad edges can hook the upper cube rim even at
                # the full opening target. With the cube seated on its support,
                # lower the open hand by 15 mm to slide those edges off the rim.
                # This is an ordinary supervised motor move, never a contact
                # exemption, constraint change or object-state reset.
                if float(self._object_pose()[2] - position[2]) > 0.010:
                    raise ExpertFailure("PAYLOAD_NOT_SEATED", f"{robot_name}: cannot unhook above support")
                pose = robot.ee_pose_wxyz()
                unhook = pose[:3].copy()
                unhook[2] -= 0.015
                self._move_to(
                    robot_name,
                    unhook,
                    pose[3:],
                    width_m=0.08,
                    phase=f"{robot_name}_{label}_release_unhook",
                    timeout=180,
                    position_tolerance_m=0.003,
                    orientation_tolerance_rad=0.12,
                    max_translation_step_m=0.0015,
                    max_rotation_step_rad=0.02,
                )
                self._hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_release_unhook_settle",
                    steps=24,
                    gripper_only=True,
                )
                release_evidence = self.env.grasps.update(robot_name, self.task.object_name)
                if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
                    raise ExpertFailure(
                        "RELEASE_JAMMED", f"{robot_name}: both open fingers still hold the cube"
                    )

    def _dock(self, robot_name: str, *, synchronize_joints: bool = False) -> None:
        x = -0.46 if robot_name == "left" else 0.46
        dock = np.asarray((x, -0.04, 0.40), dtype=np.float64)
        self._reason(
            f"{robot_name}_dock",
            "move the inactive arm out of the shared workspace before the peer enters",
            dock_position=dock.tolist(),
        )
        current_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        vertical_escape = current_pose[:3].copy()
        vertical_escape[2] = max(float(vertical_escape[2]), 0.38)
        self._move_to(
            robot_name,
            vertical_escape,
            current_pose[3:],
            width_m=0.08,
            phase=f"{robot_name}_dock_escape",
            timeout=180,
            position_tolerance_m=0.012,
            fallback_position_tolerance_m=0.200,
            orientation_tolerance_rad=0.30,
            max_translation_step_m=0.008,
        )
        elevated_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        robot = self.env.world.robots[robot_name]
        dock_orientation = elevated_pose[3:]
        dock_solution = robot.solve_ik(dock, dock_orientation)
        if not dock_solution.valid or (
            self.handover_strategy == "table" and dock_solution.joint_margin_rad < 0.05
        ):
            # The unloaded hand may still have the side-grasp orientation
            # used for handover.  It need not preserve that orientation at
            # the dock, where it can be outside Panda's reachable workspace.
            candidates = [self._orientation_for(robot_name, turn * math.pi / 2) for turn in range(4)]
            feasible = [
                value
                for value in candidates
                if (
                    robot.solve_ik(dock, value).valid and robot.solve_ik(dock, value).joint_margin_rad >= 0.05
                )
            ]
            if feasible:
                dock_orientation = min(
                    feasible,
                    key=lambda value: float(np.linalg.norm(world_rotation_delta(elevated_pose[3:], value))),
                )
        try:
            self._move_to(
                robot_name,
                dock,
                dock_orientation,
                width_m=0.08,
                phase=f"{robot_name}_dock",
                synchronize_joints=synchronize_joints,
                timeout=350 if synchronize_joints else 220,
                fallback_position_tolerance_m=0.080,
                orientation_tolerance_rad=0.30,
                max_translation_step_m=0.008,
                max_rotation_step_rad=0.05,
                fixed_joint_servo=True,
                joint_rate_scale=0.35,
            )
        except ExpertFailure as error:
            actual = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
            side_clear = actual[0] <= -0.44 if robot_name == "left" else actual[0] >= 0.44
            if error.code != "TRACKING_TIMEOUT" or not side_clear or actual[2] < 0.22:
                raise
            self._reason(
                f"{robot_name}_dock_safe_branch",
                "the nominal dock IK stalled at a collision-free side-clear pose",
                actual_position=actual.round(4).tolist(),
            )

    def _air_handover(self, donor: str, receiver: str) -> None:
        """Transfer the load between two physical grippers in free space.

        The donor first turns the cube into a side grasp so that the receiver
        can acquire an orthogonal pair of faces from above.  Both grasp
        trackers must report bilateral contact before the donor is unloaded;
        the receiver must retain that evidence after the donor withdraws.
        """

        if self.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        if {donor, receiver} != {"left", "right"}:
            raise ValueError("handover requires the left and right Panda")

        # A distal-pad grasp leaves the stock Panda hands enough room to
        # overlap around the cube.  Double the donor jaw force only for the
        # high-clearance reorientation so that the longer moment arm cannot
        # peel a fingertip off the object.
        self.env.world.robots[donor].set_gripper_force_scale(2.0)
        donor_sign = -1.0 if donor == "left" else 1.0
        canonical_position = np.asarray((donor_sign * 0.12, -0.15, 0.45))
        current_top = self.env.world.robots[donor].ee_pose_wxyz()[3:]
        canonical_top = self._orientation_for(donor, 0.0)
        canonical_rotation = float(
            np.linalg.norm(
                world_rotation_delta(
                    current_top,
                    canonical_top,
                )
            )
        )
        if donor == "right" and canonical_rotation > 2.8:
            # The right arm has two wrist-symmetric top-down branches.  Choose
            # the feasible one nearest the grasp acquired in this episode;
            # forcing a distant branch can drive joint 7 onto its hard stop.
            canonical_candidates = []
            for quarter_turns in range(4):
                orientation = self._orientation_for(donor, quarter_turns * math.pi / 2.0)
                solution = self.env.world.robots[donor].solve_ik(canonical_position, orientation)
                rotation_travel = float(np.linalg.norm(world_rotation_delta(current_top, orientation)))
                canonical_candidates.append(
                    (solution.valid, -rotation_travel, solution.joint_margin_rad, orientation)
                )
            _, _, _, canonical_top = max(canonical_candidates, key=lambda item: item[:3])
        self._move_to(
            donor,
            canonical_position,
            canonical_top,
            width_m=0.0,
            phase="handover_canonicalize",
            timeout=260,
            position_tolerance_m=0.012,
            orientation_tolerance_rad=0.15,
        )
        current_orientation = self.env.world.robots[donor].ee_pose_wxyz()[3:]
        primary_side_orientation = self._orientation_from_euler(
            0.0,
            donor_sign * math.pi / 2.0,
            math.pi,
        )
        alternate_side_orientation = self._orientation_from_euler(
            0.0,
            donor_sign * -math.pi / 2.0,
            0.0,
        )
        high_side_position = np.asarray((-donor_sign * 0.05, -0.35, 0.45))
        side_candidates = []
        for branch, orientation in (
            ("negative_opening_axis", primary_side_orientation),
            ("positive_opening_axis", alternate_side_orientation),
        ):
            solution = self.env.world.robots[donor].solve_ik(high_side_position, orientation)
            residual = solution.position_error_m + solution.orientation_error_rad
            side_candidates.append(
                (solution.valid, solution.joint_margin_rad, -residual, branch, orientation)
            )
        _, side_margin, _, side_branch, side_orientation = max(
            side_candidates,
            key=lambda item: item[:3],
        )
        rotation_delta = world_rotation_delta(current_orientation, side_orientation)
        waypoints = (
            (0.25, (donor_sign * 0.08, -0.20, 0.47)),
            (0.50, (donor_sign * 0.04, -0.25, 0.47)),
            (0.75, (0.0, -0.30, 0.46)),
            (1.00, (-donor_sign * 0.05, -0.35, 0.45)),
        )
        self._reason(
            "handover_reorient",
            "rotate the donor through verified high-clearance waypoints into a side grasp",
            donor=donor,
            receiver=receiver,
            handover_center_m=[0.0, -0.35, 0.45],
            side_branch=side_branch,
            predicted_joint_margin_rad=round(side_margin, 4),
        )
        for fraction, position in waypoints:
            orientation = quat_multiply_wxyz(
                rotvec_to_quat_wxyz(fraction * rotation_delta),
                current_orientation,
            )
            self._move_to(
                donor,
                np.asarray(position, dtype=np.float64),
                orientation,
                width_m=0.0,
                phase=f"handover_reorient_{fraction:.2f}",
                timeout=220,
                position_tolerance_m=0.012,
                orientation_tolerance_rad=0.40,
                max_rotation_step_rad=0.035,
                fixed_joint_servo=True,
                joint_rate_scale=0.25,
            )
            evidence = self.env.grasps.update(donor, self.task.object_name)
            if evidence.state != "STABLE":
                # A contact pair may unload transiently at the end of a
                # reorientation. Stop the arm and allow the commanded jaw to
                # settle before requiring sustained bilateral support again.
                self._hold_width(donor, 0.0, phase="handover_reorient_settle", steps=12, gripper_only=True)
                evidence = self.env.grasps.update(donor, self.task.object_name)
            if evidence.state != "STABLE":
                raise ExpertFailure(
                    "DONOR_GRASP_LOST",
                    f"{donor}: lost bilateral contact while reorienting; state={evidence.state}",
                )

        # The cube can rotate slightly inside a side grasp while the wrist is
        # turning, especially near the upper end of the supported size range.
        # Estimate that roll from the observed object frame and correct it
        # about the world y/opening axis before the receiver approaches.  This
        # turns edge contact into face contact without touching simulator state.
        object_quaternion = self._object_pose()[3:]
        object_rotation = np.asarray(
            self.env.world.p.getMatrixFromQuaternion(
                (
                    object_quaternion[1],
                    object_quaternion[2],
                    object_quaternion[3],
                    object_quaternion[0],
                )
            ),
            dtype=np.float64,
        ).reshape(3, 3)
        opening_axis = int(np.argmax(np.abs(object_rotation[1, :])))
        vertical_candidates = [index for index in range(3) if index != opening_axis]
        vertical_axis = max(vertical_candidates, key=lambda index: abs(object_rotation[2, index]))
        vertical = object_rotation[:, vertical_axis].copy()
        if vertical[2] < 0.0:
            vertical *= -1.0
        alignment_angle = float(np.clip(math.atan2(-vertical[0], vertical[2]), -0.45, 0.45))
        self._reason(
            "handover_object_align",
            "use observed object orientation to align the receiver with a full face",
            alignment_angle_rad=round(alignment_angle, 4),
            opening_axis=opening_axis,
            vertical_axis=vertical_axis,
        )
        # Apply the measured correction in the world frame.  The previous
        # implementation computed and logged ``alignment_angle`` but then
        # commanded the uncorrected wrist orientation, leaving some cubes
        # tilted by 10--12 degrees.  That made the top-down receiver clamp a
        # sloped edge and created a direction-dependent load-transfer failure.
        side_orientation = quat_multiply_wxyz(
            rotvec_to_quat_wxyz(np.asarray((0.0, alignment_angle, 0.0))),
            side_orientation,
        )
        self._move_to(
            donor,
            np.asarray((-donor_sign * 0.05, -0.35, 0.45), dtype=np.float64),
            side_orientation,
            width_m=0.0,
            phase="handover_present",
            timeout=220,
            orientation_tolerance_rad=0.40,
            fixed_joint_servo=True,
            joint_rate_scale=0.25,
        )

        # A straight Cartesian chord from the dock pose intersects the donor's
        # elbow even though both endpoints are collision-free.  Route around
        # the front/outside of the shared workspace before descending.
        receiver_sign = -donor_sign
        receiver_yaw = math.pi / 2.0 if receiver == "right" else -math.pi / 2.0
        receiver_top = self._orientation_from_euler(math.pi, 0.0, receiver_yaw)
        receiver_orientation = receiver_top
        receiver_waypoints = (
            (receiver_sign * 0.50, -0.20, 0.45),
            (receiver_sign * 0.48, -0.40, 0.50),
            (receiver_sign * 0.32, -0.46, 0.55),
            (receiver_sign * 0.16, -0.44, 0.55),
        )
        for position in receiver_waypoints:
            self._move_to(
                receiver,
                np.asarray(position, dtype=np.float64),
                receiver_top,
                width_m=0.08,
                phase="handover_receiver_staging",
                timeout=220,
                orientation_tolerance_rad=0.15,
            )
        receiver_orientation, receiver_tool_axis = self._receiver_face_orientation(receiver)
        self._reason(
            "handover_receiver_face_plan",
            "orient the open receiver jaw to the observed load-bearing cube faces before approach",
            receiver=receiver,
        )
        object_width = 2.0 * self.env.scene.half_extents_m[self.task.physical_object_id]
        approach_width = min(0.075, object_width + 0.012)
        # Acquisition starts force-limited.  With a full-force jaw the first
        # finger to touch can roll the cube about the donor's opening axis
        # before the opposite finger arrives, increasing the projected width
        # enough that bilateral contact becomes impossible.  Ten newtons is
        # ample for this light payload and lets the feedback-centering phase
        # converge without disturbing the donor grasp.
        self.env.world.robots[receiver].set_gripper_force_scale(0.25)
        self._hold_width(
            receiver,
            approach_width,
            phase="handover_receiver_preclose",
            steps=20,
        )
        # The short final approach uses the handover-specific positive
        # clearance and permits only fingertip contact with the selected box.
        self.env.set_allowed_contact(receiver, True)
        object_position = self._object_pose()[:3]
        lateral_bias = np.zeros(3)
        for height_offset, waypoint_tolerance in ((0.10, 0.090), (0.06, 0.020)):
            self._move_to(
                receiver,
                object_position - height_offset * receiver_tool_axis + lateral_bias,
                receiver_orientation,
                width_m=approach_width,
                phase="handover_receiver_descend",
                timeout=180,
                position_tolerance_m=waypoint_tolerance,
                orientation_tolerance_rad=0.15,
                fixed_joint_servo=True,
                joint_rate_scale=0.35,
            )
        self._reason(
            "handover_receiver_approach",
            "approach an orthogonal face pair while the donor retains the load",
            observed_object_position=object_position.round(4).tolist(),
            minimum_arm_clearance_m=self.env.config.handover_min_safe_distance_m,
        )
        self._move_to(
            receiver,
            object_position - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis + lateral_bias,
            receiver_orientation,
            width_m=approach_width,
            phase="handover_receiver_approach",
            timeout=180,
            position_tolerance_m=0.004,
            orientation_tolerance_rad=0.15,
            max_translation_step_m=0.005,
            fixed_joint_servo=True,
        )
        donor_evidence = self.env.grasps.update(donor, self.task.object_name)
        receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
        for _ in range(30):
            self._hold_width(receiver, 0.0, phase="handover_receiver_close", steps=1)
            donor_evidence = self.env.grasps.update(donor, self.task.object_name)
            receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
            if donor_evidence.state == "STABLE" and self._opposing_grasp(receiver_evidence):
                break
        if donor_evidence.state == "STABLE" and not self._opposing_grasp(receiver_evidence):
            # Enter with a few millimetres of lateral bias so the open finger
            # clears the donor palm.  Once that near finger has closed inward,
            # the collision envelope shrinks and the wrist can be re-centred
            # on the observed cube without any interpenetration.
            receiver_orientation, receiver_tool_axis = self._receiver_face_orientation(receiver)
            centered_object = self._object_pose()[:3]
            current_width = self.env.world.robots[receiver].gripper_width()
            self._reason(
                "handover_receiver_center",
                "re-center after the near finger retracts, then acquire the opposite face",
                observed_object_position=centered_object.round(4).tolist(),
                current_gripper_width_m=round(current_width, 4),
            )
            self._move_to(
                receiver,
                centered_object - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis,
                receiver_orientation,
                width_m=current_width,
                phase="handover_receiver_center",
                timeout=100,
                position_tolerance_m=0.0003,
                orientation_tolerance_rad=0.15,
                max_translation_step_m=0.001,
            )
            for _ in range(60):
                self._hold_width(receiver, 0.0, phase="handover_receiver_close", steps=1)
                donor_evidence = self.env.grasps.update(donor, self.task.object_name)
                receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
                if donor_evidence.state == "STABLE" and self._opposing_grasp(receiver_evidence):
                    break
        for _ in range(3):
            if donor_evidence.state == "STABLE" and self._opposing_grasp(receiver_evidence):
                break
            # Use the re-observed face selected at the first unilateral
            # contact.  Re-solving to a different cube face on every tiny
            # correction can switch IK branches while the hands are close.
            correction = self._object_pose()[:3] - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis
            try:
                self._move_to(
                    receiver,
                    correction,
                    receiver_orientation,
                    width_m=self.env.world.robots[receiver].gripper_width(),
                    phase="handover_receiver_feedback_center",
                    timeout=120,
                    position_tolerance_m=0.0001,
                    orientation_tolerance_rad=0.18,
                    max_translation_step_m=0.0005,
                )
            except ExpertFailure as exc:
                if exc.code not in {"TRACKING_TIMEOUT", "SAFETY_REJECT"}:
                    raise
                break
            self._hold_width(receiver, 0.0, phase="handover_receiver_feedback_close", steps=25)
            donor_evidence = self.env.grasps.update(donor, self.task.object_name)
            receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
        if donor_evidence.state == "STABLE" and not self._opposing_grasp(receiver_evidence):
            # Recover from an edge-first acquisition instead of declaring a
            # terminal failure.  The donor still owns the load, so it is safe
            # to open and retreat the receiver, re-observe the now-settled
            # cube face, and make one fresh low-force approach.
            self._reason(
                "handover_receiver_retry",
                "unilateral contact persisted; retreat, re-observe, and retry the physical acquisition",
                receiver_state=receiver_evidence.state,
            )
            self._hold_width(receiver, 0.075, phase="handover_receiver_retry_open", steps=20)
            retry_pose = self.env.world.robots[receiver].ee_pose_wxyz()
            retry_clear = retry_pose[:3] + np.asarray((0.0, 0.0, 0.10))
            self._move_to(
                receiver,
                retry_clear,
                retry_pose[3:],
                width_m=0.075,
                phase="handover_receiver_retry_retreat",
                timeout=180,
                position_tolerance_m=0.015,
                orientation_tolerance_rad=0.20,
                max_translation_step_m=0.003,
            )
            receiver_orientation, receiver_tool_axis = self._receiver_face_orientation(receiver)
            retry_object = self._object_pose()[:3]
            self._move_to(
                receiver,
                retry_object - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis,
                receiver_orientation,
                width_m=approach_width,
                phase="handover_receiver_retry_approach",
                timeout=180,
                position_tolerance_m=0.004,
                # The donor-held cube is a physical stop: once both receiver
                # pads reach it, the commanded tool-frame centre can remain
                # a few centimetres beyond the contact-limited wrist pose.
                # Bilateral donor/receiver evidence below is still the hard
                # acceptance gate, so this does not turn proximity into a
                # successful handover.
                fallback_position_tolerance_m=0.040,
                orientation_tolerance_rad=0.18,
                max_translation_step_m=0.003,
                fixed_joint_servo=True,
                joint_rate_scale=0.25,
            )
            for _ in range(80):
                self._hold_width(receiver, 0.0, phase="handover_receiver_retry_close", steps=1)
                donor_evidence = self.env.grasps.update(donor, self.task.object_name)
                receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
                if donor_evidence.state == "STABLE" and self._opposing_grasp(receiver_evidence):
                    break
        if donor_evidence.state != "STABLE" or not self._opposing_grasp(receiver_evidence):
            raise ExpertFailure(
                "HANDOVER_DUAL_CONTACT_MISSING",
                f"donor={donor_evidence.state}, receiver={receiver_evidence.state}, "
                f"opposing={receiver_evidence.opposing_contact_normals}",
            )
        # During an orthogonal two-gripper grasp the receiver must not build a
        # large lateral preload against the donor.  That stored energy can
        # eject the light cube as soon as the donor becomes compliant.  A
        # half-scale clamp still exceeds the payload requirement by orders of
        # magnitude while making the load transfer quasi-static.
        self.env.world.robots[receiver].set_gripper_force_scale(0.5)
        self._hold_width(receiver, 0.0, phase="handover_dual_settle", steps=20)
        donor_evidence = self.env.grasps.update(donor, self.task.object_name)
        receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
        if donor_evidence.state != "STABLE" or not self._opposing_grasp(receiver_evidence):
            raise ExpertFailure(
                "HANDOVER_DUAL_CONTACT_MISSING",
                "dual-contact settle failed: "
                f"donor={donor_evidence.state}, receiver={receiver_evidence.state}",
            )
        self._reason(
            "handover_dual_contact",
            "both grippers have independent bilateral contact; begin controlled load transfer",
            donor_force_n=round(donor_evidence.normal_force_n, 3),
            receiver_force_n=round(receiver_evidence.normal_force_n, 3),
        )

        # Freeze the donor jaw at the measured contact width.  Continuing to
        # command zero width would preload the cube laterally and release that
        # stored energy when the donor opens.
        donor_robot = self.env.world.robots[donor]
        receiver_robot = self.env.world.robots[receiver]
        receiver_robot.set_gripper_force_scale(0.25)
        # Keep closing force active while the donor unloads.  Freezing the jaw
        # at its measured aperture leaves no travel to follow the cube's small
        # gravity-induced settling motion, so one pad can unload even though
        # the initial two-finger evidence is valid.  The low force scale keeps
        # this compliant rather than preloading the orthogonal donor grasp.
        receiver_contact_width = 0.0
        receiver_robot.set_targets(receiver_robot.arm_qpos(), receiver_contact_width)
        donor_contact_width = donor_robot.gripper_width()
        donor_robot.set_targets(donor_robot.arm_qpos(), donor_contact_width)
        # Shed donor clamp force in several settled increments.  Switching a
        # 40 N finger directly to a nearly passive joint released enough
        # stored contact energy to eject the smallest cube in one regression
        # case even though both grasp predicates were stable.
        for donor_force_scale, receiver_force_scale in (
            (1.5, 0.25),
            (1.0, 0.25),
            (0.5, 0.25),
            (0.25, 0.25),
            (0.10, 0.25),
        ):
            donor_robot.set_gripper_force_scale(donor_force_scale)
            receiver_robot.set_gripper_force_scale(receiver_force_scale)
            self._hold_width(
                donor,
                donor_contact_width,
                phase="handover_donor_load_shed",
                steps=4,
                gripper_only=True,
            )
        donor_release_width = 0.08
        # The passive load-shed phase lets the measured jaw aperture drift.
        # Start the release ramp from that live aperture; restarting from the
        # earlier contact width would briefly re-clamp and kick the payload.
        donor_release_start_width = donor_robot.gripper_width()
        # One 20 Hz control tick per sub-millimetre jaw increment is already
        # quasi-static; repeating each increment tripled release time and
        # exhausted the default episode horizon on the reverse handover.
        for width_m in np.linspace(donor_release_start_width, donor_release_width, 60)[1:]:
            self._hold_width(
                donor,
                float(width_m),
                phase="handover_donor_force_release",
                steps=1,
                gripper_only=True,
            )

        # Withdraw along the donor tool axis before opening.  With the jaw
        # force-neutral, the pads slide off the cube while the receiver carries
        # the load; opening in-place would inject a lateral impulse through the
        # orthogonal grippers.
        donor_pose = self.env.world.robots[donor].ee_pose_wxyz()
        # Clear the donor wrist as well as both finger pads before asking the
        # receiver to re-centre.  A 45 mm pad-only retreat was sufficient for
        # the larger cubes but left the Panda hands inside the supervisor's
        # positive arm--arm clearance envelope for the smaller 49.6 mm case.
        withdraw = donor_pose[:3] + np.asarray((donor_sign * 0.120, 0.0, 0.0))
        self._move_to(
            donor,
            withdraw,
            side_orientation,
            width_m=donor_release_width,
            phase="handover_donor_withdraw",
            timeout=140,
            position_tolerance_m=0.006,
            orientation_tolerance_rad=0.15,
            fixed_joint_servo=True,
        )
        receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
        if not self._opposing_grasp(receiver_evidence):
            # The donor can displace the cube by a few millimetres while its
            # pads slide away.  With the donor now clear, use the observed
            # cube centre to remove that residual jaw asymmetry.
            centered_object = self._object_pose()[:3]
            current_width = receiver_robot.gripper_width()
            self._move_to(
                receiver,
                centered_object - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis,
                receiver_orientation,
                width_m=current_width,
                phase="handover_receiver_load_center",
                timeout=100,
                position_tolerance_m=0.0003,
                # The held cube arrests the wrist before the tool-frame
                # centre reaches its geometric target. Bilateral contact
                # below remains the authoritative acceptance gate.
                fallback_position_tolerance_m=0.040,
                orientation_tolerance_rad=0.15,
                max_translation_step_m=0.001,
                fixed_joint_servo=True,
                joint_rate_scale=0.25,
            )
            self._hold_width(receiver, 0.0, phase="handover_receiver_load_close", steps=45)
            receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
        if not self._opposing_grasp(receiver_evidence) or self._object_pose()[2] < 0.20:
            raise ExpertFailure(
                "HANDOVER_LOAD_TRANSFER_FAILED",
                f"receiver={receiver_evidence.state}, object_z={self._object_pose()[2]:.3f}",
            )
        receiver_robot.set_gripper_force_scale(0.75)
        self.env.set_allowed_contact(donor, False)
        self._hold_width(donor, 0.08, phase="handover_donor_open", steps=10)
        self._hold_width(
            receiver,
            receiver_contact_width,
            phase="handover_receiver_settle",
            steps=20,
            gripper_only=True,
        )
        receiver_evidence = self.env.grasps.update(receiver, self.task.object_name)
        if not self._opposing_grasp(receiver_evidence):
            raise ExpertFailure(
                "HANDOVER_RECEIVER_GRASP_LOST",
                f"receiver={receiver_evidence.state}",
            )
        self._reason(
            "handover_load_transfer",
            "donor is clear and open; receiver alone retains bilateral load-bearing contact",
            receiver_force_n=round(receiver_evidence.normal_force_n, 3),
            object_height_m=round(float(self._object_pose()[2]), 4),
        )
        donor_robot.set_gripper_force_scale(1.0)
        donor_pose = donor_robot.ee_pose_wxyz()
        for index, clear_position in enumerate(
            (donor_pose[:3] + np.asarray((donor_sign * 0.12, 0.0, 0.08)),)
        ):
            self._move_to(
                donor,
                clear_position,
                donor_pose[3:],
                width_m=0.08,
                phase=f"handover_donor_clear_{index}",
                timeout=220,
                position_tolerance_m=0.012,
                orientation_tolerance_rad=0.50,
                max_translation_step_m=0.008,
            )
        self._dock(donor, synchronize_joints=True)
        receiver_pose = self.env.world.robots[receiver].ee_pose_wxyz()
        direct_target_above = self.task.target_position.copy()
        direct_target_above[2] += 0.18
        direct_solution = self.env.world.robots[receiver].solve_ik(
            direct_target_above,
            receiver_pose[3:],
        )
        if direct_solution.valid and direct_solution.joint_margin_rad >= 0.03:
            self._reason(
                "handover_direct_transfer",
                "the observed receiver grasp has a verified target-workspace IK branch; keep it",
                joint_margin_rad=round(direct_solution.joint_margin_rad, 4),
            )
            return
        object_position = self._object_pose()[:3]
        extent = self.env.scene.half_extents_m[self.task.physical_object_id]
        stabilize_position = np.asarray((object_position[0], object_position[1], extent))
        self._reason(
            "handover_stabilize",
            "place the received load on the central staging patch and regrasp on a target-safe IK branch",
            observed_tilt_rad=round(abs(alignment_angle), 4),
            stabilize_position=stabilize_position.round(4).tolist(),
        )
        self._place(receiver, stabilize_position, label="stabilize", retreat_height_m=0.12)
        self._pick_with_retry(
            receiver,
            lift_height_m=0.12,
            grasp_frame_offset_m=0.025,
            include_target_route=True,
            center_staging=True,
        )

    def run(self, instruction: str | MoveBlockTask) -> ExpertResult:
        """Execute one semantic object-to-target segment.

        Composition datasets resolve the frozen legacy ProgramSpec outside
        this motion layer and pass an explicit MoveBlockTask.  The original
        string interface remains available for the standalone benchmark.
        """

        self.reasoning.clear()
        failure_code: str | None = None
        route = "unresolved"
        try:
            task = (
                instruction
                if isinstance(instruction, MoveBlockTask)
                else parse_instruction(self.env.scene, instruction)
            )
            self.task = task
            self.env.set_task(task)
            self._reason(
                "perceive_and_plan",
                "resolve color, size rank, source and target; choose an embodiment-feasible route",
                instruction=task.instruction,
                semantic_object_id=task.semantic_object_id,
                physical_object_id=task.physical_object_id,
                source_id=task.source_id,
                target_id=task.target_id,
                requires_handover=task.requires_handover,
            )
            donor = "left" if task.source_id == 0 else "right" if task.source_id == 2 else "left"
            if task.source_id == 1:
                if self.handover_strategy == "air":
                    # Home poses can obstruct a perfectly feasible central
                    # grasp. Clear the opposite arm before scoring routes so
                    # that a spurious collision does not force an unnecessary
                    # air transfer, particularly for the widest cubes.
                    target_arm = "left" if task.target_position[0] <= 0.0 else "right"
                    peer = "right" if target_arm == "left" else "left"
                    self._reason(
                        "center_workspace_clear",
                        "clear the peer arm before evaluating central-source grasp routes",
                        target_arm=target_arm,
                    )
                    self._dock(peer)
                object_pose = self._object_pose()
                _, _, object_yaw = self.env.world.p.getEulerFromQuaternion(
                    (object_pose[4], object_pose[5], object_pose[6], object_pose[3])
                )
                pregrasp = object_pose[:3].copy()
                pregrasp[2] = max(object_pose[2] + 0.17, 0.19)
                grasp_point = object_pose[:3].copy()
                grasp_point[2] += 0.020
                arm_scores = {}
                for name in self.env.robot_names:
                    _, _, margin, collision_safe = self._select_grasp_orientation(
                        name,
                        float(object_yaw),
                        pregrasp,
                        grasp_point,
                        include_target_route=self.handover_strategy == "air",
                    )
                    arm_scores[name] = (collision_safe, margin)
                preferred = (
                    target_arm
                    if self.handover_strategy == "air"
                    else ("left" if object_pose[0] <= 0.0 else "right")
                )
                donor = max(
                    self.env.robot_names,
                    key=lambda name: (
                        (arm_scores[name][0], name == preferred, arm_scores[name][1])
                        if self.handover_strategy == "air"
                        else (*arm_scores[name], name == preferred)
                    ),
                )
                self._reason(
                    "center_arm_assignment",
                    "assign the center object to the arm with the safer full-route IK branch",
                    selected_arm=donor,
                    scores={name: list(score) for name, score in arm_scores.items()},
                )
            if task.target_id == 2:
                receiver = "right"
            elif task.target_id == 0:
                receiver = "left"
            elif task.target_position[0] > 0.03:
                receiver = "right"
            elif task.target_position[0] < -0.03:
                receiver = "left"
            else:
                receiver = donor
            if donor == receiver:
                route = f"{donor}_direct"
                self._reason("route", f"{donor} can reach both source and target; use direct pick-place")
                self._dock("right" if donor == "left" else "left")
                self._pick_with_retry(donor, include_target_route=True)
                self._place(donor, task.target_position, label="target")
            else:
                route = f"{donor}_to_{receiver}_{self.handover_strategy}_handover"
                self._reason(
                    "route",
                    (
                        "source and target belong to different workspaces; use direct in-air load transfer"
                        if self.handover_strategy == "air"
                        else (
                            "source and target belong to different workspaces; use a contact-only table relay"
                        )
                    ),
                    donor=donor,
                    receiver=receiver,
                )
                # Keep the non-active arm in a named collision-free dock from
                # the start of the rollout.  Its home pose is static but can
                # still constrain the donor's safest IK branch near the outer
                # source boundary.
                self._dock(receiver)
                self._pick_with_retry(
                    donor,
                    include_target_route=False,
                    gripper_force_scale=2.0 if self.handover_strategy == "air" else 0.5,
                )
                if self.handover_strategy == "table":
                    extent = self.env.scene.half_extents_m[task.physical_object_id]
                    relay_position = np.asarray((0.0, -0.08, extent))
                    self._reason(
                        "handover_table_relay_place",
                        "place the load in the collision-free shared workspace and verify release",
                        relay_position=relay_position.round(4).tolist(),
                    )
                    self._place(donor, relay_position, label="relay_stage", retreat_height_m=0.14)
                    self._dock(donor)
                    self._reason(
                        "handover_table_relay_acquire",
                        "the receiving arm re-observes and physically grasps the released load",
                        receiver=receiver,
                    )
                    self._pick_with_retry(
                        receiver,
                        include_target_route=True,
                        center_staging=True,
                    )
                    self._reason(
                        "handover_table_relay_complete",
                        "receiver alone has stable bilateral contact after donor release",
                        receiver=receiver,
                    )
                else:
                    donor_sign = -1.0 if donor == "left" else 1.0
                    extent = self.env.scene.half_extents_m[task.physical_object_id]
                    donor_stage = np.asarray((donor_sign * 0.24, -0.10, extent))
                    canonical_top = self._orientation_for(donor, 0.0)
                    self._reason(
                        "handover_normalize",
                        "normalize the randomized source grasp on a clear donor-side staging patch",
                        donor=donor,
                        staging_position=donor_stage.round(4).tolist(),
                    )
                    self._move_to(
                        donor,
                        np.asarray((donor_sign * 0.24, -0.10, 0.30)),
                        canonical_top,
                        width_m=0.0,
                        phase="handover_normalize",
                        timeout=260,
                        orientation_tolerance_rad=0.15,
                        fixed_joint_servo=True,
                        joint_rate_scale=0.35,
                    )
                    self._place(
                        donor,
                        donor_stage,
                        label="handover_stage",
                        retreat_height_m=0.12,
                    )
                    self._pick_with_retry(
                        donor,
                        gripper_force_scale=2.0,
                        grasp_frame_offset_m=float(np.clip(extent, 0.025, 0.032)),
                    )
                    self._dock(receiver)
                    self._air_handover(donor, receiver)
                self._place(receiver, task.target_position, label="target")
            success = self.env._success()
            if not success:
                raise ExpertFailure(
                    "WRONG_TARGET",
                    f"final object pose {self._object_pose()[:3]} is outside target tolerance",
                )
            collateral = self.env.collateral_motion()
            max_collateral = max(collateral.values(), default=0.0)
            if max_collateral > 0.015:
                raise ExpertFailure(
                    "COLLATERAL_OBJECT_MOTION",
                    f"maximum non-target displacement={max_collateral:.4f} m",
                )
            self._reason(
                "verify_success",
                "target predicate, object rest, safety trace, and collateral-motion checks all pass",
                final_position=self._object_pose()[:3].round(4).tolist(),
                target_position=task.target_position.round(4).tolist(),
                max_collateral_motion_m=round(max_collateral, 5),
            )
            success = True
        except ExpertFailure as exc:
            failure_code = exc.code
            success = False
            self._reason("failure", exc.detail, failure_code=exc.code)
        if self.task is None:
            raise RuntimeError("instruction parsing did not produce a task")
        final_position = self._object_pose()[:3]
        return ExpertResult(
            success=success,
            instruction=self.task.instruction,
            route=route,
            control_steps=self.env.world.control_step,
            failure_code=failure_code,
            final_object_position=(
                float(final_position[0]),
                float(final_position[1]),
                float(final_position[2]),
            ),
            target_position=(
                float(self.task.target_position[0]),
                float(self.task.target_position[1]),
                float(self.task.target_position[2]),
            ),
            reasoning=tuple(self.reasoning),
        )


__all__ = [
    "ClosedLoopDualFrankaExpert",
    "ExpertFailure",
    "ExpertResult",
    "ReasoningEvent",
]
