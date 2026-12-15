"""Waypoint tracking through public actuator commands and one execution boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.env import EpisodeBoundaryError, FrankaDualPnPEnv
from alpha_gym.benchmarks.franka_dual_pnp.errors import ExpertFailure
from alpha_gym.simulations.controllers import JointTarget, cartesian_with_forces, joint_command
from alpha_gym.simulations.pybullet.action import (
    ArmCartesianAction,
    DualCartesianAction,
    encode_action,
    world_rotation_delta,
)


@dataclass(frozen=True)
class MotionConfig:
    maximum_contact_fallback_m: float = 0.020


class PoseMotionController:
    def __init__(
        self,
        env: FrankaDualPnPEnv,
        *,
        capture: Callable,
        set_phase: Callable,
        task_getter: Callable,
        object_pose: Callable,
        handover_strategy: str,
        config: MotionConfig | None = None,
        execute_tick: Callable | None = None,
    ):
        self.env, self.capture, self.set_phase = env, capture, set_phase
        self.task_getter, self.object_pose = task_getter, object_pose
        self.handover_strategy = handover_strategy
        self.config = config or MotionConfig()
        self.execute_tick = execute_tick
        self.forces = {name: env.config.gripper_force_n for name in env.robot_names}
        self.grasp_width_targets: dict[str, float] = {}
        self.width_requests = {name: robot.target_width_m for name, robot in env.world.robots.items()}

    def width_target(self, name: str, requested: float) -> float:
        """Hold measured jaw contact instead of crushing toward zero width."""
        self.width_requests[name] = requested
        if requested > 0.0:
            self.grasp_width_targets.pop(name, None)
            return requested
        if self.forces[name] < self.env.config.max_gripper_force_n:
            return requested
        task = self.task_getter()
        if task is not None:
            evidence = self.env.grasps.update(name, task.object_name)
            if evidence.state == "STABLE" or name in self.grasp_width_targets:
                # The projected width changes as a carried cube rolls against
                # the pads. A fixed aperture either crushes a corner or loses
                # contact. Regulate the measured fingertip preload instead.
                robot = self.env.world.robots[name]
                contacts = self.env.world.contact_points(
                    body_a=robot.body_id,
                    body_b=self.env.world.object_body_id(task.object_name),
                )
                depths = [
                    max(0.0, -float(contact[8]))
                    for contact in contacts
                    if int(contact[3]) in robot.fingertip_link_ids
                ]
                deepest = max(depths, default=0.0)
                correction = float(np.clip(deepest - 0.0008, -0.0003, 0.0015))
                self.grasp_width_targets[name] = float(
                    np.clip(evidence.gripper_width_m + correction, 0.0, 0.08)
                )
        return self.grasp_width_targets.get(name, requested)

    def set_gripper_force_scale(self, name: str, scale: float) -> None:
        force = float(scale) * self.env.config.gripper_force_n
        if (
            name not in self.forces
            or not np.isfinite(force)
            or not 0 <= force <= self.env.config.max_gripper_force_n
        ):
            raise ValueError("invalid gripper force command")
        self.forces[name] = force

    def _check_result(self, result):
        if result.info.get("safety_violation"):
            raise EpisodeBoundaryError("SAFETY_VIOLATION")
        return result

    def step_cartesian(self, command):
        command = cartesian_with_forces(command, self.forces)
        if self.execute_tick is None:
            return self._check_result(self.env.step(command))
        return self._check_result(self.execute_tick(command, {}, lambda: self.env.step(command)))

    def step_joint_targets(self, targets, widths, *, rate_scale=1.0):
        def apply_targets():
            return self.env.step_joint_targets(targets, widths, rate_scale=rate_scale, forces=self.forces)

        if self.execute_tick is None:
            return self._check_result(apply_targets())
        command = joint_command(
            {
                name: JointTarget("position", targets[name], widths[name], self.forces[name])
                for name in self.env.robot_names
            }
        )
        return self._check_result(self.execute_tick(command, {"rate_scale": rate_scale}, apply_targets))

    def has_contact(self, name: str) -> bool:
        task = self.task_getter()
        if task is None:
            return False
        robot = self.env.world.robots[name]
        hand_links = set(robot.fingertip_link_ids) | {robot.link_index["panda_hand"]}
        return any(
            int(p[3]) in hand_links and float(p[9]) > 1e-4
            for p in self.env.world.p.getContactPoints(
                bodyA=robot.body_id,
                bodyB=self.env.world.object_body_id(task.object_name),
                physicsClientId=self.env.world.client,
            )
        )

    def action_for_pose(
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
            float(np.clip(self.width_target(robot_name, width_m), 0.0, 0.08)),
        )
        other_name = "right" if robot_name == "left" else "left"
        other = ArmCartesianAction(
            np.zeros(3),
            np.zeros(3),
            self.width_target(other_name, self.width_requests[other_name]),
        )
        action = (
            DualCartesianAction(active, other) if robot_name == "left" else DualCartesianAction(other, active)
        )
        return encode_action(action)

    def move_to(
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
        exhaustive_ik: bool = False,
        joint_goal_qpos: np.ndarray | None = None,
        joint_rate_scale: float = 1.0,
        synchronize_joints: bool = False,
        payload_guard: bool = False,
        cartesian_waypoint_step_m: float | None = None,
    ) -> None:
        if cartesian_waypoint_step_m is not None and (
            not fixed_joint_servo
            or joint_goal_qpos is not None
            or not np.isfinite(cartesian_waypoint_step_m)
            or not 0.0 < cartesian_waypoint_step_m <= 0.002
        ):
            raise ValueError("local Cartesian waypoints require native servo and a step in (0, 2mm]")
        self.set_phase(phase)
        consecutive_rejects = 0
        payload_lost_steps = 0
        payload_offset = None
        payload_start_ee = None
        payload_start_object = None
        if payload_guard:
            payload_start_ee = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
            payload_start_object = self.object_pose()[:3].copy()
            payload_offset = payload_start_ee - payload_start_object
        joint_goal = None
        if joint_goal_qpos is not None:
            robot = self.env.world.robots[robot_name]
            values = np.asarray(joint_goal_qpos, dtype=np.float64)
            if (
                not fixed_joint_servo
                or values.shape != (7,)
                or not np.isfinite(values).all()
                or np.any(values < robot.lower_limits)
                or np.any(values > robot.upper_limits)
            ):
                raise ValueError("invalid prevalidated joint waypoint")
            joint_goal = {name: instance.arm_qpos() for name, instance in self.env.world.robots.items()}
            joint_goal[robot_name] = values.copy()
        elif fixed_joint_servo and cartesian_waypoint_step_m is None:
            solution = self.env.world.robots[robot_name].solve_ik(
                np.asarray(target_position),
                target_orientation_wxyz,
                exhaustive=exhaustive_ik or self.handover_strategy == "table",
            )
            if solution.valid:
                joint_goal = {name: robot.arm_qpos() for name, robot in self.env.world.robots.items()}
                joint_goal[robot_name] = solution.qpos
        for _ in range(timeout):
            pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            position_error = float(np.linalg.norm(np.asarray(target_position) - pose[:3]))
            rotation_error = float(np.linalg.norm(world_rotation_delta(pose[3:], target_orientation_wxyz)))
            if position_error <= position_tolerance_m and rotation_error <= orientation_tolerance_rad:
                self.capture(f"pose reached; error={position_error * 1000:.1f} mm")
                return
            if cartesian_waypoint_step_m is not None:
                # A long joint-space chord to a high lift endpoint need not
                # lift the wrist monotonically. Recompute a local IK target
                # from the measured pose instead, with one shared timeout.
                # Only the current IK seed is eligible: the ordinary solver's
                # margin preference may otherwise switch to a distant branch.
                delta = np.asarray(target_position, dtype=np.float64) - pose[:3]
                distance = float(np.linalg.norm(delta))
                waypoint = pose[:3] + delta * min(1.0, cartesian_waypoint_step_m / max(distance, 1e-12))
                robot = self.env.world.robots[robot_name]
                solution = robot.solve_ik(waypoint, target_orientation_wxyz, local_only=True)
                if (
                    not solution.valid
                    or solution.position_error_m > 0.0005
                    or solution.orientation_error_rad > 0.01
                    or float(np.max(np.abs(solution.qpos - robot.arm_qpos()))) > 0.30
                ):
                    raise ExpertFailure(
                        "LOCAL_IK_PATH_UNAVAILABLE",
                        f"{robot_name}: phase={phase}, step={_}, "
                        f"position residual={solution.position_error_m:.6f} m, "
                        f"orientation residual={solution.orientation_error_rad:.6f} rad",
                    )
                joint_goal = {name: instance.arm_qpos() for name, instance in self.env.world.robots.items()}
                joint_goal[robot_name] = solution.qpos
            if joint_goal is None:
                result = self.step_cartesian(
                    self.action_for_pose(
                        robot_name,
                        np.asarray(target_position),
                        target_orientation_wxyz,
                        width_m,
                        max_translation_step_m,
                        max_rotation_step_rad,
                    )
                )
            else:
                target_widths = {
                    name: self.width_target(name, self.width_requests[name]) for name in self.env.robot_names
                }
                target_widths[robot_name] = self.width_target(robot_name, width_m)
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
                        * self.env.config.joint_speed_fraction
                        * robot.max_velocities
                        / self.env.world.config.physics.control_hz
                    )
                    fraction = min(1.0, float(np.min(cap / np.maximum(np.abs(delta), 1e-12))))
                    command = {**joint_goal, robot_name: current + fraction * delta}
                result = self.step_joint_targets(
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
                evidence = self.env.grasps.update(
                    robot_name, self.task_getter().object_name if self.task_getter() else None
                )
                live_pose = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
                live_object = self.object_pose()[:3]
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
            self.capture(f"tracking error={position_error * 1000:.0f} mm")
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
            and error <= min(fallback_position_tolerance_m, self.config.maximum_contact_fallback_m)
            and self.has_contact(robot_name)
            and rotation_error <= orientation_tolerance_rad
        ):
            # A target object can physically arrest the last few millimetres
            # of an open-jaw approach.  This is not treated as successful
            # grasping: the subsequent bilateral-contact gate remains the
            # authoritative physical acceptance criterion.
            self.capture(
                f"observed contact within configured waypoint tolerance; error={error * 1000:.1f} mm"
            )
            return
        raise ExpertFailure(
            "TRACKING_TIMEOUT",
            f"{phase}: final position error {error:.4f} m, orientation error {rotation_error:.4f} rad; "
            f"target={np.asarray(target_position).round(4).tolist()}, actual={pose[:3].round(4).tolist()}",
        )

    def hold_width(
        self,
        robot_name: str,
        width_m: float,
        *,
        phase: str,
        steps: int,
        gripper_only: bool = False,
    ) -> None:
        self.set_phase(phase)
        robot = self.env.world.robots[robot_name]
        target_pose = robot.ee_pose_wxyz()
        joint_holds = {name: runtime.arm_qpos().copy() for name, runtime in self.env.world.robots.items()}
        for _ in range(steps):
            if gripper_only:
                other_name = "right" if robot_name == "left" else "left"
                target_widths = {
                    robot_name: self.width_target(robot_name, width_m),
                    other_name: self.width_target(other_name, self.width_requests[other_name]),
                }
                # A zero Cartesian delta still invokes Bullet IK and can pick
                # a slightly different null-space solution.  That sub-mm
                # wrist motion is harmless for ordinary free-space holds but
                # can unload both contact pairs during a two-hand transfer.
                # Reuse the central supervisor's named joint mode so this is
                # a literal arm hold while retaining collision checks, atomic
                # stepping, and the ordinary action/event record.
                result = self.step_joint_targets(
                    joint_holds,
                    target_widths,
                    rate_scale=1.0,
                )
            else:
                result = self.step_cartesian(
                    self.action_for_pose(robot_name, target_pose[:3], target_pose[3:], width_m)
                )
            self.capture(f"jaw={robot.gripper_width() * 1000:.0f} mm")
            if not result.info["supervisor"]["accepted"]:
                raise ExpertFailure("SAFETY_REJECT", f"gripper command rejected during {phase}")
