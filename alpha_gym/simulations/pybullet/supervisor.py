"""Centralized IK, rate-limit, and collision supervisor for two Panda arms."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from alpha_gym.simulations.controllers import (
    CARTESIAN_DELTA_FORCE,
    JOINT_POSITION,
    JOINT_VELOCITY,
    JointPositionController,
    JointTarget,
    JointVelocityController,
    decode_joint_command,
    joint_command,
)
from alpha_gym.simulations.pybullet.action import (
    DualCartesianAction,
    compose_world_delta,
    decode_action,
)
from alpha_gym.simulations.pybullet.collision import CollisionFinding, CollisionMonitor
from alpha_gym.simulations.pybullet.world import DualFrankaWorld
from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    RuntimeActionRejectedError,
    RuntimeContractError,
    SafetyEvent,
)


@dataclass(frozen=True)
class SupervisorResult:
    requested_action: np.ndarray
    executed_action: np.ndarray
    executed_scale: float
    accepted: bool
    safety_events: tuple[SafetyEvent, ...]
    ik_reports: dict[str, dict[str, Any]]
    collision_findings: tuple[CollisionFinding, ...]
    action_contract: str
    motor_command: np.ndarray
    motor_contract: str
    contact_metrics: dict[str, float]
    native_fixed_point_verified: bool = False


class DualFrankaSupervisor:
    """The only component allowed to issue arm motor targets."""

    def __init__(self, world: DualFrankaWorld) -> None:
        self.world = world
        self.config = world.config
        self.allowed_contact_object: dict[str, str | None] = {"left": None, "right": None}
        self.last_result: SupervisorResult | None = None
        self.physics_observers: list[Callable[[], None]] = []
        self.collisions = CollisionMonitor(world, self.allowed_contact_object)

    def set_allowed_contact(self, robot_name: str, object_name: str | None) -> None:
        if robot_name not in self.world.robots:
            raise KeyError(robot_name)
        if object_name is not None and object_name not in self.world.object_names:
            raise KeyError(object_name)
        self.allowed_contact_object[robot_name] = object_name

    def _legal_position_candidate(
        self, robot_name: str, measured: np.ndarray, desired: np.ndarray, *, rate_scale: float = 1.0
    ) -> np.ndarray:
        """Project into the intersection of joint and unchanged one-tick rate bounds."""
        robot = self.world.robots[robot_name]
        maximum = (
            rate_scale
            * self.config.joint_speed_fraction
            * robot.max_velocities
            / self.config.physics.control_hz
        )
        lower = np.maximum(robot.lower_limits, measured - maximum)
        upper = np.minimum(robot.upper_limits, measured + maximum)
        if np.any(lower > upper):
            raise RuntimeError("measured joint state is outside the legal one-tick recovery envelope")
        return np.clip(desired, lower, upper)

    def _legal_hold_position(
        self, robot_name: str, measured: np.ndarray, *, rate_scale: float = 1.0
    ) -> np.ndarray:
        return self._legal_position_candidate(robot_name, measured, measured, rate_scale=rate_scale)

    def _set_joint_state(self, q_by_robot: dict[str, np.ndarray], *, detect: bool = True) -> None:
        for robot_name, qpos in q_by_robot.items():
            robot = self.world.robots[robot_name]
            for joint_id, value in zip(robot.arm_joint_ids, qpos, strict=True):
                self.world.p.resetJointState(
                    robot.body_id,
                    joint_id,
                    targetValue=float(value),
                    targetVelocity=0.0,
                    physicsClientId=self.world.client,
                )
        if detect:
            self.world.p.performCollisionDetection(physicsClientId=self.world.client)

    def _candidate_collisions(self) -> tuple[CollisionFinding, ...]:
        return self.collisions.findings()

    def collision_findings(self) -> tuple[CollisionFinding, ...]:
        return self.collisions.findings()

    def _current_state_can_open(self) -> bool:
        # Opening an otherwise stationary healthy grasp decreases contact.
        # Use the actual contact gate for this exit, so the stricter approach
        # reserve cannot deadlock a legal grasp between 1 and 2 mm depth.
        return all(
            finding.distance_m >= -self.config.forbidden_penetration_tolerance_m
            for finding in self.collisions.findings(predictive=False)
        )

    def _trajectory_is_safe(
        self,
        start: dict[str, np.ndarray],
        target: dict[str, np.ndarray],
        *,
        width_targets: dict[str, float] | None = None,
    ) -> tuple[bool, tuple[CollisionFinding, ...]]:
        with self.query_context():
            return self._query_trajectory_is_safe(start, target, width_targets=width_targets)

    @contextmanager
    def query_context(self):
        """Yield a synchronized isolated geometry world, preserving live dynamics."""
        actual = self.world
        actual_monitor = self.collisions.world
        query = actual.query_world(reuse_synced=True)
        snapshot = query.save_state()
        self.world = self.collisions.world = query
        try:
            yield query
        finally:
            query.restore_state(snapshot)
            query.remove_state(snapshot)
            self.world = actual
            self.collisions.world = actual_monitor

    def _query_trajectory_is_safe(
        self,
        start: dict[str, np.ndarray],
        target: dict[str, np.ndarray],
        *,
        width_targets: dict[str, float] | None = None,
    ) -> tuple[bool, tuple[CollisionFinding, ...]]:
        max_delta = max(float(np.max(np.abs(target[name] - start[name]))) for name in start)
        count = max(1, int(math.ceil(max_delta / self.config.collision_interpolation_rad)))
        snapshot = self.world.save_state()
        try:
            finger_start = (
                {
                    name: np.asarray(
                        [
                            state[0]
                            for state in self.world.p.getJointStates(
                                robot.body_id, robot.finger_joint_ids, physicsClientId=self.world.client
                            )
                        ]
                    )
                    for name, robot in self.world.robots.items()
                }
                if width_targets is not None
                else {}
            )
            payloads = {}
            for object_name, carrier in self.collisions.payload_carriers.items():
                pose = self.world.robots[carrier].ee_pose_wxyz()
                object_pose = self.world.entity_state(object_name).pose_wxyz
                inverse = self.world.p.invertTransform(pose[:3], np.r_[pose[4:], pose[3]])
                local = self.world.p.multiplyTransforms(
                    *inverse, object_pose[:3], np.r_[object_pose[4:], object_pose[3]]
                )
                payloads[object_name] = (carrier, local)
            for index in range(1, count + 1):
                fraction = index / count
                candidate = {name: start[name] + fraction * (target[name] - start[name]) for name in start}
                self._set_joint_state(candidate, detect=not (payloads or width_targets is not None))
                if width_targets is not None:
                    for name, robot in self.world.robots.items():
                        finger_goal = width_targets[name] / 2
                        for joint, initial in zip(robot.finger_joint_ids, finger_start[name], strict=True):
                            self.world.p.resetJointState(
                                robot.body_id,
                                joint,
                                float(initial + fraction * (finger_goal - initial)),
                                targetVelocity=0.0,
                                physicsClientId=self.world.client,
                            )
                for object_name, (carrier, local) in payloads.items():
                    pose = self.world.robots[carrier].ee_pose_wxyz()
                    predicted = self.world.p.multiplyTransforms(pose[:3], np.r_[pose[4:], pose[3]], *local)
                    # This is a saved-state collision query, not a simulation
                    # action. Keeping a carried block fixed in world space
                    # creates fictitious pad penetration on every translation
                    # and previously throttled valid carries to 1/16 speed.
                    self.world.p.resetBasePositionAndOrientation(
                        self.world.object_body_id(object_name),
                        *predicted,
                        physicsClientId=self.world.client,
                    )
                if payloads or width_targets is not None:
                    self.world.p.performCollisionDetection(physicsClientId=self.world.client)
                findings = self._candidate_collisions()
                if findings:
                    return False, findings
            return True, ()
        finally:
            self.world.restore_state(snapshot)
            self.world.remove_state(snapshot)

    def trajectory_is_safe(
        self,
        start: dict[str, np.ndarray],
        target: dict[str, np.ndarray],
    ) -> tuple[bool, tuple[CollisionFinding, ...]]:
        """Validate a joint-space segment without advancing or mutating the world."""

        expected = set(self.world.robot_names)
        if set(start) != expected or set(target) != expected:
            raise ValueError(f"joint trajectory must contain exactly {sorted(expected)}")
        return self._trajectory_is_safe(start, target)

    def _solve_at_scale(
        self,
        action: DualCartesianAction,
        scale: float,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, dict[str, Any]], tuple[SafetyEvent, ...]]:
        targets: dict[str, np.ndarray] = {}
        reports: dict[str, dict[str, Any]] = {}
        events: list[SafetyEvent] = []
        for name in self.world.robot_names:
            robot = self.world.robots[name]
            arm_action = action.arm(name)
            if (
                np.linalg.norm(arm_action.translation_delta_m) < 1e-12
                and np.linalg.norm(arm_action.rotation_delta_rad) < 1e-12
            ):
                targets[name] = self._legal_hold_position(name, robot.arm_qpos())
                reports[name] = {
                    "valid": True,
                    "position_error_m": 0.0,
                    "orientation_error_rad": 0.0,
                    "joint_margin_rad": float(
                        np.min(
                            np.minimum(
                                targets[name] - robot.lower_limits,
                                robot.upper_limits - targets[name],
                            )
                        )
                    ),
                }
                continue
            pose_target = compose_world_delta(robot.ee_pose_wxyz(), arm_action, scale)
            solution = robot.solve_ik(pose_target[:3], pose_target[3:])
            reports[name] = {
                "valid": solution.valid,
                "position_error_m": solution.position_error_m,
                "orientation_error_rad": solution.orientation_error_rad,
                "joint_margin_rad": solution.joint_margin_rad,
                "reason": solution.reason,
                "target_pose_wxyz": pose_target.tolist(),
            }
            if not solution.valid:
                events.append(
                    SafetyEvent(
                        code=solution.reason or "IK_NO_SOLUTION",
                        requested_scale=1.0,
                        executed_scale=0.0,
                        detail={"robot": name, **reports[name]},
                    )
                )
                return None, reports, tuple(events)
            current = robot.arm_qpos()
            # Keep the established Cartesian servo arithmetic. Its selected
            # endpoint is then projected before the same collision query.
            max_delta = (
                self.config.joint_speed_fraction * robot.max_velocities / self.config.physics.control_hz
            )
            candidate = current + np.clip(solution.qpos - current, -max_delta, max_delta)
            targets[name] = self._legal_position_candidate(name, current, candidate)
        return targets, reports, tuple(events)

    def step(self, command: ActionCommand | np.ndarray) -> SupervisorResult:
        if isinstance(command, ActionCommand) and command.contract in (JOINT_POSITION, JOINT_VELOCITY):
            return self._step_joint_command(command)
        from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT

        original = (
            command
            if isinstance(command, ActionCommand)
            else ActionCommand(command, ACTION_CONTRACT, "world")
        )
        forces = {name: self.config.gripper_force_n for name in self.world.robot_names}
        if original.contract == CARTESIAN_DELTA_FORCE:
            if original.frame != "world" or original.values.shape != (16,):
                raise RuntimeActionRejectedError("Cartesian force command must be world-frame shape (16,)")
            for i, name in enumerate(self.world.robot_names):
                force = float(original.values[i * 8 + 7])
                if not 0 <= force <= self.config.max_gripper_force_n:
                    raise RuntimeActionRejectedError("gripper force outside configured limits")
                forces[name] = force
            command = ActionCommand(
                np.r_[original.values[:7], original.values[8:15]], ACTION_CONTRACT, "world"
            )
        try:
            action = decode_action(
                command,
                max_translation_delta_m=self.config.max_translation_delta_m,
                max_rotation_delta_rad=self.config.max_rotation_delta_rad,
            )
        except RuntimeContractError as error:
            raise RuntimeActionRejectedError(str(error)) from error
        requested = (
            command.values.copy() if isinstance(command, ActionCommand) else np.asarray(command).copy()
        )
        start = {name: robot.arm_qpos() for name, robot in self.world.robots.items()}
        start_width = {name: robot.gripper_width() for name, robot in self.world.robots.items()}
        scales: list[float] = []
        scale = 1.0
        while scale >= self.config.min_action_scale - 1e-12:
            scales.append(scale)
            scale *= 0.5

        all_events: list[SafetyEvent] = []
        final_findings: tuple[CollisionFinding, ...] = ()
        final_reports: dict[str, dict[str, Any]] = {}
        selected_targets: dict[str, np.ndarray] | None = None
        selected_scale = 0.0
        zero_arm_motion = all(
            np.linalg.norm(action.arm(name).translation_delta_m) < 1e-12
            and np.linalg.norm(action.arm(name).rotation_delta_rad) < 1e-12
            for name in self.world.robot_names
        )
        opening_only = zero_arm_motion and all(
            action.arm(name).gripper_width_m >= start_width[name] - 1e-6 for name in self.world.robot_names
        )
        candidate_widths = self._limit_widths(
            {name: action.arm(name).gripper_width_m for name in self.world.robot_names}, start_width
        )
        if opening_only:
            # An arm may finish placement inside the preventive positive
            # clearance band without any penetration. Refusing an opening-
            # only command then deadlocks the hand around the payload. Since
            # opening reduces contact and q is held exactly, accept it unless
            # the current state already contains a forbidden penetration.
            if self._current_state_can_open():
                selected_targets = {name: self._legal_hold_position(name, q) for name, q in start.items()}
                selected_scale = 1.0
        for scale in scales:
            if selected_targets is not None:
                break
            targets, reports, events = self._solve_at_scale(action, scale)
            final_reports = reports
            if targets is None:
                all_events.extend(events)
                continue
            safe, findings = self._trajectory_is_safe(start, targets, width_targets=candidate_widths)
            if safe:
                selected_targets = targets
                selected_scale = scale
                break
            final_findings = findings
            all_events.append(
                SafetyEvent(
                    code=findings[0].code if findings else "COLLISION_RISK",
                    requested_scale=1.0,
                    executed_scale=0.0,
                    detail={"candidate_scale": scale, "findings": [asdict(f) for f in findings]},
                )
            )

        if selected_targets is None:
            selected_targets = {name: self._legal_hold_position(name, q) for name, q in start.items()}
            all_events.append(
                SafetyEvent(
                    code="SAFETY_REJECT",
                    requested_scale=1.0,
                    executed_scale=0.0,
                    detail={},
                )
            )
        elif selected_scale < 1.0:
            all_events.append(
                SafetyEvent(
                    code="ACTION_SCALED",
                    requested_scale=1.0,
                    executed_scale=selected_scale,
                    detail={},
                )
            )

        if selected_scale > 0.0:
            target_widths = candidate_widths
        else:
            # A rejected command must be atomic: holding the arm while still
            # closing its fingers would make the logged safety decision false.
            target_widths = start_width
            forces = {
                name: self.config.gripper_force_n * robot.gripper_force_scale
                for name, robot in self.world.robots.items()
            }
        motor = {
            name: JointTarget("position", selected_targets[name], target_widths[name], forces[name])
            for name in self.world.robot_names
        }
        metrics = self._execute(motor, start, start_width)
        executed_action = np.asarray(requested, dtype=np.float64).copy()
        for offset, name in ((0, "left"), (7, "right")):
            executed_action[offset : offset + 6] *= selected_scale
            executed_action[offset + 6] = target_widths[name]
        if original.contract == CARTESIAN_DELTA_FORCE:
            executed_action = np.r_[executed_action[:7], forces["left"], executed_action[7:], forces["right"]]
        result = SupervisorResult(
            requested_action=original.values.copy(),
            executed_action=executed_action,
            executed_scale=selected_scale,
            accepted=selected_scale > 0.0,
            safety_events=tuple(all_events),
            ik_reports=final_reports,
            collision_findings=final_findings,
            action_contract=original.contract,
            motor_command=joint_command(motor).values.copy(),
            motor_contract=JOINT_POSITION,
            contact_metrics=metrics,
            native_fixed_point_verified=True,
        )
        self.last_result = result
        return result

    def step_joint_targets(
        self,
        targets: dict[str, np.ndarray],
        target_widths: dict[str, float],
        *,
        rate_scale: float = 1.0,
        forces: dict[str, float] | None = None,
    ) -> SupervisorResult:
        """Compatibility convenience for the public position-control command."""
        forces = forces or {name: self.config.gripper_force_n for name in self.world.robot_names}
        return self._step_joint_command(
            joint_command(
                {
                    name: JointTarget("position", targets[name], target_widths[name], forces[name])
                    for name in self.world.robot_names
                }
            ),
            rate_scale=rate_scale,
        )

    def _plan_joint_command(
        self, command: ActionCommand, *, rate_scale: float = 1.0
    ) -> tuple[dict[str, JointTarget], dict[str, np.ndarray], dict[str, float], SupervisorResult]:
        """The shared native filter, with no actuator writes or physics steps."""
        if not np.isfinite(rate_scale) or not 0 < rate_scale <= 1:
            raise ValueError("joint rate scale must be in (0, 1]")
        try:
            targets = decode_joint_command(command, maximum_force_n=self.config.max_gripper_force_n)
        except RuntimeContractError as error:
            raise RuntimeActionRejectedError(str(error)) from error
        start = {name: robot.arm_qpos() for name, robot in self.world.robots.items()}
        widths = {name: robot.gripper_width() for name, robot in self.world.robots.items()}
        velocity_mode = command.contract == JOINT_VELOCITY
        controller = JointVelocityController() if velocity_mode else JointPositionController()
        dt = 1 / self.config.physics.control_hz
        limited = {}
        for name, robot in self.world.robots.items():
            limited[name] = controller.limit(
                targets[name],
                position=start[name],
                lower=robot.lower_limits,
                upper=robot.upper_limits,
                max_velocity=rate_scale * self.config.joint_speed_fraction * robot.max_velocities,
                dt=dt,
            )
            if not velocity_mode:
                target = limited[name]
                limited[name] = JointTarget(
                    target.mode,
                    self._legal_position_candidate(name, start[name], target.values, rate_scale=rate_scale),
                    target.width_m,
                    target.force_n,
                )
        events = []
        if not velocity_mode:
            for name, target in targets.items():
                robot = self.world.robots[name]
                if np.any(target.values < robot.lower_limits) or np.any(target.values > robot.upper_limits):
                    events.append(SafetyEvent("JOINT_LIMIT_CLIPPED", 1.0, 1.0, {"robot": name}))
        findings: tuple[CollisionFinding, ...] = ()
        scale = 1.0
        selected = None
        stationary = all(
            np.allclose(t.values, np.zeros(7) if velocity_mode else start[n], atol=1e-12, rtol=0)
            for n, t in limited.items()
        )
        opening = all(t.width_m >= widths[n] - 1e-6 for n, t in limited.items())
        candidate_widths = self._limit_widths({n: t.width_m for n, t in limited.items()}, widths)
        if stationary and opening and self._current_state_can_open():
            selected = limited
        while selected is None and scale >= self.config.min_action_scale - 1e-12:
            candidate = {
                name: (
                    start[name] + scale * target.values * dt
                    if velocity_mode
                    else target.values.copy()
                    if scale == 1.0
                    else start[name] + scale * (target.values - start[name])
                )
                for name, target in limited.items()
            }
            if not velocity_mode:
                # Interpolating from a measured overshoot can leave even a
                # scaled candidate outside the safe joint domain. Project
                # before the same geometry query, never after acceptance.
                candidate = {
                    name: self._legal_position_candidate(name, start[name], q, rate_scale=rate_scale)
                    for name, q in candidate.items()
                }
            safe, findings = self._trajectory_is_safe(start, candidate, width_targets=candidate_widths)
            if safe:
                selected = {
                    name: JointTarget(
                        target.mode,
                        scale * target.values if velocity_mode else candidate[name],
                        target.width_m,
                        target.force_n,
                    )
                    for name, target in limited.items()
                }
                break
            events.append(
                SafetyEvent(
                    findings[0].code if findings else "COLLISION_RISK",
                    1.0,
                    0.0,
                    {"findings": [asdict(f) for f in findings]},
                )
            )
            scale *= 0.5
        if selected is None:
            scale = 0.0
            selected = {
                name: JointTarget(
                    target.mode,
                    np.zeros(7)
                    if velocity_mode
                    else self._legal_hold_position(name, start[name], rate_scale=rate_scale),
                    widths[name],
                    self.config.gripper_force_n * self.world.robots[name].gripper_force_scale,
                )
                for name, target in targets.items()
            }
            events.append(SafetyEvent("SAFETY_REJECT", 1.0, 0.0, {}))
        elif scale < 1:
            events.append(SafetyEvent("ACTION_SCALED", 1.0, scale, {}))
        limited_widths = candidate_widths if scale > 0 else widths
        selected = {
            n: JointTarget(t.mode, t.values, limited_widths[n], t.force_n) for n, t in selected.items()
        }
        executed = joint_command(selected)
        result = SupervisorResult(
            command.values.copy(),
            executed.values.copy(),
            scale,
            scale > 0,
            tuple(events),
            {
                name: {
                    "mode": "joint_velocity" if velocity_mode else "joint_position",
                    "goal_qpos": target.values.tolist(),
                }
                for name, target in targets.items()
            },
            findings,
            command.contract,
            executed.values.copy(),
            executed.contract,
            {},
        )
        return selected, start, widths, result

    def _step_joint_command(self, command: ActionCommand, *, rate_scale: float = 1.0) -> SupervisorResult:
        selected, start, widths, result = self._plan_joint_command(command, rate_scale=rate_scale)
        result = replace(
            result, contact_metrics=self._execute(selected, start, widths), native_fixed_point_verified=True
        )
        self.last_result = result
        return result

    def preview_native_command(self, command: ActionCommand) -> ActionCommand:
        """Run the same native filter in an isolated, unstepped geometry world."""
        with self.query_context():
            selected, _, _, _ = self._plan_joint_command(command)
            return joint_command(selected)

    def _assert_native_fixed_point(self, targets: dict[str, JointTarget]) -> None:
        command = joint_command(targets)
        filtered = self.preview_native_command(command)
        if command.contract != filtered.contract or not np.array_equal(command.values, filtered.values):
            raise RuntimeError("selected actuator command is not an exact native-filter fixed point")

    def _limit_widths(self, targets, start):
        with self.query_context():
            return self._query_limit_widths(targets, start)

    def _query_limit_widths(self, targets, start):
        delta = self.config.gripper_width_speed_m_s / self.config.physics.control_hz
        limited = {
            n: float(np.clip(w, max(0.0, start[n] - delta), min(0.08, start[n] + delta)))
            for n, w in targets.items()
        }
        candidates = {
            name: self.collisions.allowed_contact_objects[name]
            | ({allowed} if (allowed := self.allowed_contact_object[name]) is not None else set())
            for name in limited
        }
        closing = [name for name in limited if limited[name] < start[name] - 1e-9 and candidates[name]]
        if not closing:
            return limited
        snapshot = self.world.save_state()
        try:
            # Arm interpolation previously omitted jaw motion entirely. A
            # 4 mm width command could pass its arm-only query and crush a
            # unilateral contact past the actual 2 mm rejection threshold.
            # Reserve half that tolerance for contact dynamics. This changes
            # preventive motor targets, never the physical acceptance rule.
            reserve = (
                self.config.allowed_finger_penetration_m * self.config.preventive_finger_penetration_fraction
            )
            for name in closing:
                robot = self.world.robots[name]
                object_ids = [self.world.object_body_id(value) for value in sorted(candidates[name])]

                def penetration(width):
                    for joint in robot.finger_joint_ids:
                        self.world.p.resetJointState(
                            robot.body_id,
                            joint,
                            width / 2,
                            targetVelocity=0,
                            physicsClientId=self.world.client,
                        )
                    return max(
                        (
                            -float(point[8])
                            for object_id in object_ids
                            for point in self.world.p.getClosestPoints(
                                robot.body_id, object_id, distance=0, physicsClientId=self.world.client
                            )
                            if int(point[3]) in robot.fingertip_link_ids
                        ),
                        default=0.0,
                    )

                candidate = limited[name]
                # Both entry and final verification use the same strict
                # reserve. A tolerance only on the final test previously
                # published a command that the next identical native query
                # would alter by another 10 micrometres.
                for _ in range(8):
                    depth = penetration(candidate)
                    if depth <= reserve or candidate == start[name]:
                        break
                    candidate = min(start[name], candidate + 2 * (depth - reserve) + 1e-5)
                if candidate < start[name] and penetration(candidate) > reserve:
                    candidate = start[name]
                limited[name] = float(candidate)
            return limited
        finally:
            self.world.restore_state(snapshot)
            self.world.remove_state(snapshot)

    def _execute(self, targets: dict[str, JointTarget], start, start_width) -> dict[str, float]:
        """Single actuator writer, shared by all public commands and experts."""
        metrics = {
            "minimum_all_contact_distance_m": 0.0,
            "minimum_allowed_contact_distance_m": 0.0,
            "minimum_forbidden_distance_m": 0.0,
            "maximum_contact_force_n": 0.0,
            "violating_contact_count": 0.0,
            "violating_physics_steps": 0.0,
        }
        # This invariant covers Cartesian, native, scaled and rejected/hold
        # commands before any motor receives them. Learned native requests
        # still pass through the exact same planner and all safety gates.
        self._assert_native_fixed_point(targets)
        substeps = self.config.physics.substeps_per_control
        for index in range(1, substeps + 1):
            fraction = index / substeps
            for name, target in targets.items():
                robot = self.world.robots[name]
                width = start_width[name] + fraction * (target.width_m - start_width[name])
                robot.gripper_force_scale = target.force_n / self.config.gripper_force_n
                if target.mode == "position":
                    robot.set_targets(start[name] + fraction * (target.values - start[name]), width)
                else:
                    robot.set_velocity_targets(target.values, width)
            self.world.step_physics(1)
            measured = self.collisions.measure()
            for observe in tuple(self.physics_observers):
                observe()
            for key, value in measured.items():
                if key.startswith("minimum"):
                    metrics[key] = min(metrics[key], value)
                elif key == "violating_contact_count":
                    metrics[key] += value
                else:
                    metrics[key] = max(metrics[key], value)
            metrics["violating_physics_steps"] += float(measured["violating_contact_count"] > 0)
        self.world.control_step += 1
        return metrics


__all__ = ["CollisionFinding", "DualFrankaSupervisor", "SupervisorResult"]
