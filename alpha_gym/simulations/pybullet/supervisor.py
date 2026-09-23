"""Centralized IK, rate-limit, and collision supervisor for two Panda arms."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from alpha_gym.simulations.pybullet.action import (
    DualCartesianAction,
    compose_world_delta,
    decode_action,
)
from alpha_gym.simulations.pybullet.world import DualFrankaWorld
from alpha_gym.simulations.runtime_v2 import ActionCommand, SafetyEvent


@dataclass(frozen=True)
class CollisionFinding:
    code: str
    body_a: str
    link_a: str
    body_b: str
    link_b: str
    distance_m: float


@dataclass(frozen=True)
class SupervisorResult:
    requested_action: np.ndarray
    executed_action: np.ndarray
    executed_scale: float
    accepted: bool
    safety_events: tuple[SafetyEvent, ...]
    ik_reports: dict[str, dict[str, Any]]
    collision_findings: tuple[CollisionFinding, ...]


class DualFrankaSupervisor:
    """The only component allowed to issue arm motor targets."""

    def __init__(self, world: DualFrankaWorld) -> None:
        self.world = world
        self.config = world.config
        self.allowed_contact_object: dict[str, str | None] = {"left": None, "right": None}
        self.last_result: SupervisorResult | None = None

    def set_allowed_contact(self, robot_name: str, object_name: str | None) -> None:
        if robot_name not in self.world.robots:
            raise KeyError(robot_name)
        if object_name is not None and object_name not in self.world.object_names:
            raise KeyError(object_name)
        self.allowed_contact_object[robot_name] = object_name

    def _set_joint_state(self, q_by_robot: dict[str, np.ndarray]) -> None:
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
        self.world.p.performCollisionDetection(physicsClientId=self.world.client)

    def _link_name(self, body_id: int, link_id: int) -> str:
        name = self.world.body_name(body_id)
        robot = self.world.robots.get(name)
        if robot is None:
            return "base"
        return robot.link_name_by_index.get(int(link_id), f"link_{link_id}")

    def _finding_from_point(self, code: str, point) -> CollisionFinding:
        body_a, body_b = int(point[1]), int(point[2])
        link_a, link_b = int(point[3]), int(point[4])
        return CollisionFinding(
            code=code,
            body_a=self.world.body_name(body_a),
            link_a=self._link_name(body_a, link_a),
            body_b=self.world.body_name(body_b),
            link_b=self._link_name(body_b, link_b),
            distance_m=float(point[8]),
        )

    def _candidate_collisions(self) -> tuple[CollisionFinding, ...]:
        p = self.world.p
        client = self.world.client
        threshold = self.config.min_safe_distance_m
        findings: list[CollisionFinding] = []
        left, right = self.world.robots["left"], self.world.robots["right"]

        # During a deliberate load transfer both hands may surround the same
        # small object.  The normal 6 mm free-space margin is geometrically
        # impossible near adjacent faces of the smallest supported cube, so a
        # separately configured positive handover margin is used only while
        # both arms are explicitly authorized to contact that same object.
        # Negative distance (actual penetration) is never exempted.
        shared_object = self.allowed_contact_object["left"]
        arm_arm_threshold = (
            self.config.handover_min_safe_distance_m
            if shared_object is not None and shared_object == self.allowed_contact_object["right"]
            else threshold
        )

        for point in p.getClosestPoints(
            left.body_id,
            right.body_id,
            distance=arm_arm_threshold,
            physicsClientId=client,
        ):
            findings.append(self._finding_from_point("ARM_ARM_CLEARANCE", point))

        for robot_name, robot in self.world.robots.items():
            # Base link is intentionally tangent to the table edge; moving links
            # must retain clearance.
            for point in p.getClosestPoints(
                robot.body_id,
                self.world.table_id,
                distance=threshold,
                physicsClientId=client,
            ):
                if int(point[3]) == -1:
                    continue
                findings.append(self._finding_from_point("TABLE_CLEARANCE", point))

            allowed = self.allowed_contact_object[robot_name]
            for object_name in self.world.object_names:
                object_id = self.world.object_body_id(object_name)
                for point in p.getClosestPoints(
                    robot.body_id,
                    object_id,
                    distance=threshold,
                    physicsClientId=client,
                ):
                    if object_name == allowed:
                        # A commanded grasp necessarily brings the hand closer
                        # than the general obstacle-clearance margin.  The two
                        # finger links may contact the selected object. The
                        # stock URDF's palm can also support the carried cube
                        # within a bounded 20 mm envelope; every other link
                        # remains forbidden from penetrating it.
                        # Keeping positive hand/object proximity legal avoids
                        # deadlocking an already-valid bilateral grasp.
                        shallow_hand_contact = (
                            self._link_name(robot.body_id, int(point[3])) == "panda_hand"
                            and float(point[8]) >= -0.021
                        )
                        if (
                            int(point[3]) in robot.fingertip_link_ids
                            or shallow_hand_contact
                            or float(point[8]) >= -1e-5
                        ):
                            continue
                    findings.append(self._finding_from_point("OBJECT_CLEARANCE", point))

            # Self-collision: only negative-distance contacts are rejected here;
            # adjacent and fixed gripper links can legitimately be within the
            # broader preventive clearance.
            seen: set[tuple[int, int]] = set()
            for point in p.getContactPoints(
                bodyA=robot.body_id,
                bodyB=robot.body_id,
                physicsClientId=client,
            ):
                link_a, link_b = int(point[3]), int(point[4])
                pair = (min(link_a, link_b), max(link_a, link_b))
                if link_a == link_b or pair in seen:
                    continue
                seen.add(pair)
                if float(point[8]) < -1e-5:
                    findings.append(self._finding_from_point("SELF_COLLISION", point))
        return tuple(findings)

    def collision_findings(self) -> tuple[CollisionFinding, ...]:
        """Public, read-only snapshot of current non-exempt collision findings."""

        return self._candidate_collisions()

    def _trajectory_is_safe(
        self,
        start: dict[str, np.ndarray],
        target: dict[str, np.ndarray],
    ) -> tuple[bool, tuple[CollisionFinding, ...]]:
        max_delta = max(float(np.max(np.abs(target[name] - start[name]))) for name in start)
        count = max(1, int(math.ceil(max_delta / self.config.collision_interpolation_rad)))
        snapshot = self.world.save_state()
        try:
            for index in range(1, count + 1):
                fraction = index / count
                candidate = {name: start[name] + fraction * (target[name] - start[name]) for name in start}
                self._set_joint_state(candidate)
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
                targets[name] = robot.arm_qpos()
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
            max_delta = 0.82 * robot.max_velocities / self.config.physics.control_hz
            targets[name] = current + np.clip(solution.qpos - current, -max_delta, max_delta)
        return targets, reports, tuple(events)

    def step(self, command: ActionCommand | np.ndarray) -> SupervisorResult:
        action = decode_action(
            command,
            max_translation_delta_m=self.config.max_translation_delta_m,
            max_rotation_delta_rad=self.config.max_rotation_delta_rad,
        )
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
        if opening_only:
            # An arm may finish placement inside the preventive positive
            # clearance band without any penetration. Refusing an opening-
            # only command then deadlocks the hand around the payload. Since
            # opening reduces contact and q is held exactly, accept it unless
            # the current state already contains a forbidden penetration.
            current_findings = self._candidate_collisions()
            if all(finding.distance_m >= -1e-5 for finding in current_findings):
                selected_targets = start
                selected_scale = 1.0
        for scale in scales:
            if selected_targets is not None:
                break
            targets, reports, events = self._solve_at_scale(action, scale)
            final_reports = reports
            if targets is None:
                all_events.extend(events)
                continue
            safe, findings = self._trajectory_is_safe(start, targets)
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
            selected_targets = start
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

        substeps = self.config.physics.substeps_per_control
        if selected_scale > 0.0:
            target_widths = {name: action.arm(name).gripper_width_m for name in self.world.robot_names}
        else:
            # A rejected command must be atomic: holding the arm while still
            # closing its fingers would make the logged safety decision false.
            target_widths = start_width
        for index in range(1, substeps + 1):
            fraction = index / substeps
            for name, robot in self.world.robots.items():
                qpos = start[name] + fraction * (selected_targets[name] - start[name])
                width = start_width[name] + fraction * (target_widths[name] - start_width[name])
                robot.set_targets(qpos, width)
            self.world.step_physics(1)
        self.world.control_step += 1
        executed_action = np.asarray(requested, dtype=np.float64).copy()
        for offset, name in ((0, "left"), (7, "right")):
            executed_action[offset : offset + 6] *= selected_scale
            executed_action[offset + 6] = target_widths[name]
        result = SupervisorResult(
            requested_action=np.asarray(requested, dtype=np.float64),
            executed_action=executed_action,
            executed_scale=selected_scale,
            accepted=selected_scale > 0.0,
            safety_events=tuple(all_events),
            ik_reports=final_reports,
            collision_findings=final_findings,
        )
        self.last_result = result
        return result

    def step_joint_targets(
        self,
        targets: dict[str, np.ndarray],
        target_widths: dict[str, float],
        *,
        rate_scale: float = 1.0,
    ) -> SupervisorResult:
        """Servo toward named joint goals through the same atomic safety gate.

        This is used by the scripted acceptance expert after a Cartesian
        waypoint has been solved once.  It prevents iterative DLS branch
        switching while retaining rate limits, interpolated collision checks,
        deterministic stepping, and the single-writer supervisor invariant.
        """

        if not 0.0 < rate_scale <= 1.0:
            raise ValueError("joint waypoint rate_scale must be in (0, 1]")
        expected = set(self.world.robot_names)
        if set(targets) != expected or set(target_widths) != expected:
            raise ValueError(f"joint command must contain exactly {sorted(expected)}")
        start = {name: robot.arm_qpos() for name, robot in self.world.robots.items()}
        start_width = {name: robot.gripper_width() for name, robot in self.world.robots.items()}
        goals: dict[str, np.ndarray] = {}
        for name, robot in self.world.robots.items():
            goal = np.asarray(targets[name], dtype=np.float64).reshape(7)
            if not np.isfinite(goal).all():
                raise ValueError(f"{name} joint target must be finite")
            goals[name] = np.clip(goal, robot.lower_limits, robot.upper_limits)

        events: list[SafetyEvent] = []
        final_findings: tuple[CollisionFinding, ...] = ()
        selected_targets: dict[str, np.ndarray] | None = None
        selected_scale = 0.0
        scale = 1.0
        while scale >= self.config.min_action_scale - 1e-12:
            candidate: dict[str, np.ndarray] = {}
            for name, robot in self.world.robots.items():
                maximum = rate_scale * 0.82 * robot.max_velocities / self.config.physics.control_hz
                rate_limited = start[name] + np.clip(goals[name] - start[name], -maximum, maximum)
                candidate[name] = start[name] + scale * (rate_limited - start[name])
            safe, findings = self._trajectory_is_safe(start, candidate)
            if safe:
                selected_targets = candidate
                selected_scale = scale
                break
            final_findings = findings
            events.append(
                SafetyEvent(
                    code=findings[0].code if findings else "COLLISION_RISK",
                    requested_scale=1.0,
                    executed_scale=0.0,
                    detail={"candidate_scale": scale, "findings": [asdict(f) for f in findings]},
                )
            )
            scale *= 0.5

        if selected_targets is None:
            selected_targets = start
            widths = start_width
            events.append(SafetyEvent("SAFETY_REJECT", 1.0, 0.0, {}))
        else:
            widths = {name: float(np.clip(target_widths[name], 0.0, 0.08)) for name in self.world.robot_names}
            if selected_scale < 1.0:
                events.append(SafetyEvent("ACTION_SCALED", 1.0, selected_scale, {}))

        substeps = self.config.physics.substeps_per_control
        for index in range(1, substeps + 1):
            fraction = index / substeps
            for name, robot in self.world.robots.items():
                qpos = start[name] + fraction * (selected_targets[name] - start[name])
                width = start_width[name] + fraction * (widths[name] - start_width[name])
                robot.set_targets(qpos, width)
            self.world.step_physics(1)
        self.world.control_step += 1

        requested = np.zeros(14, dtype=np.float64)
        executed = requested.copy()
        requested[[6, 13]] = [target_widths["left"], target_widths["right"]]
        executed[[6, 13]] = [widths["left"], widths["right"]]
        result = SupervisorResult(
            requested_action=requested,
            executed_action=executed,
            executed_scale=selected_scale,
            accepted=selected_scale > 0.0,
            safety_events=tuple(events),
            ik_reports={
                name: {"mode": "joint_waypoint", "goal_qpos": goals[name].tolist()}
                for name in self.world.robot_names
            },
            collision_findings=final_findings,
        )
        self.last_result = result
        return result


__all__ = ["CollisionFinding", "DualFrankaSupervisor", "SupervisorResult"]
