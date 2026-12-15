"""Closed-loop semantic and motion expert for the dual-Franka benchmark.

This privileged expert reads simulator ground truth after every action. Its
results measure physical controller feasibility, not perception accuracy. It never
teleports joints or objects and never creates an object attachment constraint.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp.env import EpisodeBoundaryError, FrankaDualPnPEnv
from alpha_gym.benchmarks.franka_dual_pnp.errors import ExpertFailure
from alpha_gym.benchmarks.franka_dual_pnp.motion import PoseMotionController
from alpha_gym.benchmarks.franka_dual_pnp.programs import MoveBlockTask, parse_instruction
from alpha_gym.simulations.pybullet.action import (
    world_rotation_delta,
)

from .handover import AirHandoverController
from .release import PlacementController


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

    def __init__(
        self,
        env: FrankaDualPnPEnv,
        *,
        frame_callback: FrameCallback | None = None,
        handover_strategy: str = "air",
        execute_tick: Callable | None = None,
    ) -> None:
        if handover_strategy not in {"air", "table"}:
            raise ValueError("handover_strategy must be 'air' or 'table'")
        self.env = env
        self.frame_callback = frame_callback
        self.handover_strategy = handover_strategy
        self.reasoning: list[ReasoningEvent] = []
        self.task: MoveBlockTask | None = None
        self.phase = "idle"
        self.motion = PoseMotionController(
            env,
            capture=self._capture,
            set_phase=lambda phase: setattr(self, "phase", phase),
            task_getter=lambda: self.task,
            object_pose=self.object_pose,
            handover_strategy=handover_strategy,
            execute_tick=execute_tick,
        )

        self.placement_controller = PlacementController(env, self.motion, self)
        self.handover_controller = AirHandoverController(env, self.motion, self)

    def place(self, *args, **kwargs) -> None:
        self.placement_controller.place(*args, **kwargs)

    def reason(self, phase: str, decision: str, **evidence: Any) -> None:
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

    def orientation_for(self, robot_name: str, object_yaw: float) -> np.ndarray:
        # Finger opening axis is local y.  A pi roll points the grasp target
        # down; the right arm uses the equivalent yaw branch nearest its home.
        yaw = float(object_yaw)
        if robot_name == "right":
            yaw += math.pi
        quat_xyzw = self.env.world.p.getQuaternionFromEuler((math.pi, 0.0, yaw))
        return np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]))

    def orientation_from_euler(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        quat_xyzw = self.env.world.p.getQuaternionFromEuler((roll, pitch, yaw))
        return np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]))

    def _continuous_grasp_ingress(
        self,
        robot_name: str,
        orientation: np.ndarray,
        grasp_solution: Any,
        grasp_position: np.ndarray,
        pregrasp_position: np.ndarray,
        high_position: np.ndarray,
    ) -> dict[str, Any] | None:
        """Plan the contact column and a reachable high free-space waypoint.

        The ordinary IK validity tolerance is useful for free-space routing,
        but can accept a wrist clipped at a limit with several degrees of
        error. A deep, open-jaw ingress needs the stricter local-path contract.
        All virtual joint writes below affect the independent query world.
        """
        if (
            not grasp_solution.valid
            or grasp_solution.position_error_m > 0.0005
            or grasp_solution.orientation_error_rad > 0.01
            or not np.allclose(grasp_position[:2], pregrasp_position[:2], atol=1e-8)
        ):
            return None
        anchors = sorted(
            {
                float(pregrasp_position[2]),
                float(grasp_position[2]) + 0.11,
            }
        )
        if anchors[0] <= grasp_position[2]:
            return None
        path = [(grasp_position.copy(), grasp_solution.qpos.copy())]
        margin = float(grasp_solution.joint_margin_rad)
        pregrasp_qpos = high_qpos = selected_high_position = None
        with self.env.supervisor.query_context() as query:
            robot = query.robots[robot_name]
            previous_position = grasp_position.copy()
            previous_qpos = grasp_solution.qpos.copy()
            for height in anchors:
                endpoint = grasp_position.copy()
                endpoint[2] = height
                steps = max(1, int(math.ceil(float(height - previous_position[2]) / 0.002)))
                start = previous_position.copy()
                for index in range(1, steps + 1):
                    position = start + (endpoint - start) * (index / steps)
                    robot.reset(previous_qpos, width_m=0.08)
                    solution = robot.solve_ik(position, orientation, local_only=True)
                    if (
                        not solution.valid
                        or solution.position_error_m > 0.0005
                        or solution.orientation_error_rad > 0.01
                        or float(np.max(np.abs(solution.qpos - previous_qpos))) > 0.30
                    ):
                        return None
                    previous_qpos = solution.qpos.copy()
                    previous_position = position
                    margin = min(margin, float(solution.joint_margin_rad))
                    path.append((position.copy(), previous_qpos.copy()))
                if height == float(pregrasp_position[2]):
                    pregrasp_qpos = previous_qpos.copy()
            if pregrasp_qpos is None:  # pragma: no cover - anchors invariant
                return None
            # The contact/lift column must be precise and vertical. The
            # preceding high route is free space: forcing it to share the
            # far-edge object's XY can exceed the fixed-orientation reach.
            # Keep the original route height and search towards this arm's
            # base, checking every candidate with the original collision gate.
            inward = np.asarray(robot.base_position[:2]) - high_position[:2]
            inward /= max(float(np.linalg.norm(inward)), 1e-12)
            for distance in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
                candidate = high_position.copy()
                candidate[:2] += distance * inward
                robot.reset(pregrasp_qpos, width_m=0.08)
                solution = robot.solve_ik(candidate, orientation, exhaustive=True, precise=True)
                if not solution.valid:
                    continue
                pre_targets = {name: instance.arm_qpos() for name, instance in query.robots.items()}
                pre_targets[robot_name] = pregrasp_qpos
                high_targets = {**pre_targets, robot_name: solution.qpos}
                safe, _ = self.env.supervisor.trajectory_is_safe(pre_targets, high_targets)
                if safe:
                    high_qpos = solution.qpos.copy()
                    selected_high_position = candidate
                    margin = min(margin, float(solution.joint_margin_rad))
                    break
        if pregrasp_qpos is None or high_qpos is None:  # pragma: no cover - anchors invariant
            return None
        return {
            "pregrasp_qpos": pregrasp_qpos,
            "high_qpos": high_qpos,
            "high_position": selected_high_position,
            "grasp_qpos": grasp_solution.qpos.copy(),
            "path": path,
            "minimum_joint_margin_rad": margin,
            "lift_height_validated_m": 0.11,
        }

    def _select_grasp_orientation(
        self,
        robot_name: str,
        object_yaw: float,
        pregrasp_position: np.ndarray,
        grasp_position: np.ndarray,
        *,
        include_target_route: bool = False,
        route_height_m: float | None = None,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Choose the best IK branch among a square block's four symmetries."""

        if self.handover_strategy == "air":
            return self._select_air_grasp_orientation(
                robot_name,
                object_yaw,
                pregrasp_position,
                grasp_position,
                include_target_route=include_target_route,
            )
        robot = self.env.world.robots[robot_name]
        current = robot.arm_qpos()
        candidates: list[tuple[tuple[float, ...], np.ndarray, float, float, bool, Any]] = []
        start = {name: instance.arm_qpos() for name, instance in self.env.world.robots.items()}
        if self.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        route_height = (
            (0.28 if self.task.source_id == 1 else 0.30) if route_height_m is None else route_height_m
        )
        high_position = pregrasp_position.copy()
        high_position[2] = max(float(high_position[2]), route_height)
        for quarter_turns in range(4):
            aligned_yaw = float(object_yaw + quarter_turns * math.pi / 2.0)
            orientation = self.orientation_for(robot_name, aligned_yaw)
            pre_solution = robot.solve_ik(
                pregrasp_position, orientation, exhaustive=self.handover_strategy == "table"
            )
            grasp_solution = robot.solve_ik(grasp_position, orientation, exhaustive=True, precise=True)
            lift_position = grasp_position.copy()
            # Validate the vertical lift actually executed by _pick.  Testing
            # a clipped, diagonal endpoint can select a wrist branch that
            # cannot lift out of an outer source bin.
            lift_position[2] += 0.11
            lift_solution = robot.solve_ik(
                lift_position, orientation, exhaustive=self.handover_strategy == "table"
            )
            route_solutions = [pre_solution, grasp_solution, lift_solution]
            ingress = self._continuous_grasp_ingress(
                robot_name, orientation, grasp_solution, grasp_position, pregrasp_position, high_position
            )
            if include_target_route:
                target_above = self.task.target_position.copy()
                # Match PlacementController's actual carry endpoint. Scoring
                # a lower centre endpoint selected a branch that could grasp
                # but could never reach the subsequent 34 cm carry route.
                target_above[2] += 0.34 if self.task.target_id == 1 else 0.24
                route_solutions.append(
                    robot.solve_ik(target_above, orientation, exhaustive=self.handover_strategy == "table")
                )
            valid = ingress is not None and all(solution.valid for solution in route_solutions[3:])
            margins = [solution.joint_margin_rad for solution in route_solutions]
            if ingress is not None:
                margins = [
                    ingress["minimum_joint_margin_rad"],
                    *(solution.joint_margin_rad for solution in route_solutions[3:]),
                ]
            margin = min(margins)
            residual = sum(solution.position_error_m for solution in route_solutions) + sum(
                solution.orientation_error_rad for solution in route_solutions
            )
            pre_qpos = pre_solution.qpos if ingress is None else ingress["pregrasp_qpos"]
            high_qpos = pre_solution.qpos if ingress is None else ingress["high_qpos"]
            travel = float(
                np.linalg.norm(high_qpos - current)
                + np.linalg.norm(pre_qpos - high_qpos)
                + np.linalg.norm(grasp_solution.qpos - pre_qpos)
            )
            high_targets = {name: values.copy() for name, values in start.items()}
            high_targets[robot_name] = high_qpos
            pre_targets = {name: values.copy() for name, values in start.items()}
            pre_targets[robot_name] = pre_qpos
            high_safe, _ = self.env.supervisor.trajectory_is_safe(start, high_targets)
            pre_safe, _ = self.env.supervisor.trajectory_is_safe(high_targets, pre_targets)
            grasp_safe = ingress is not None
            if ingress is not None:
                points = [
                    q
                    for position, q in reversed(ingress["path"])
                    if position[2] <= pregrasp_position[2] + 1e-9
                ]
                for from_qpos, to_qpos in zip(points, points[1:], strict=False):
                    from_targets = {**start, robot_name: from_qpos}
                    to_targets = {**start, robot_name: to_qpos}
                    safe, _ = self.env.supervisor.trajectory_is_safe(from_targets, to_targets)
                    if not safe:
                        grasp_safe = False
                        break
            collision_safe = high_safe and pre_safe and grasp_safe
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
            candidates.append((score, orientation, aligned_yaw, margin, collision_safe, ingress))
        _, orientation, aligned_yaw, margin, collision_safe, ingress = max(
            candidates,
            key=lambda item: item[0],
        )
        self._selected_grasp_ingress = ingress
        return orientation, aligned_yaw, margin, collision_safe

    def object_pose(self) -> np.ndarray:
        if self.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        return self.env.world.entity_state(self.task.object_name).pose_wxyz

    @staticmethod
    def _source_grasp_frame_offset(half_extent_m: float) -> float:
        # The pad starts about 11 mm below the Panda grasp-target frame.
        # Put that lower edge near the block's centre instead of placing
        # the frame near its top: shallow tip contact can appear bilateral
        # while resting on the table, then slip as soon as lifting starts.
        # The bounds keep the rigid palm clear across supported block sizes.
        return float(np.clip(0.5 * half_extent_m, 0.010, 0.017))

    def _pick(
        self,
        robot_name: str,
        *,
        object_yaw: float | None = None,
        lift_height_m: float = 0.11,
        grasp_frame_offset_m: float | None = None,
        include_target_route: bool | None = None,
        gripper_force_scale: float = 1.0,
        center_staging: bool = False,
    ) -> None:
        if self.handover_strategy == "air":
            self._pick_air(
                robot_name,
                object_yaw=object_yaw,
                lift_height_m=lift_height_m,
                grasp_frame_offset_m=grasp_frame_offset_m,
                include_target_route=include_target_route,
                gripper_force_scale=gripper_force_scale,
                center_staging=center_staging,
            )
            return
        if self.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        object_pose = self.object_pose()
        _, _, yaw = self.env.world.p.getEulerFromQuaternion(
            (object_pose[4], object_pose[5], object_pose[6], object_pose[3])
        )
        yaw = float(yaw if object_yaw is None else object_yaw)
        extent = self.env.scene.half_extents_m[self.task.physical_object_id]
        if grasp_frame_offset_m is None:
            grasp_frame_offset_m = self._source_grasp_frame_offset(float(extent))
        pregrasp = object_pose[:3].copy()
        pregrasp[2] = max(object_pose[2] + 0.17, 0.19)
        grasp_point = object_pose[:3].copy()
        # The Panda grasp-target frame sits between the fingers; a small
        # positive offset keeps the rigid palm clear while leaving ample
        # vertical overlap between both finger pads and the block.
        grasp_point[2] = object_pose[2] + float(grasp_frame_offset_m)
        route_height = 0.28 if self.task.source_id == 1 or center_staging else 0.30
        orientation, aligned_yaw, ik_margin, collision_safe = self._select_grasp_orientation(
            robot_name,
            yaw,
            pregrasp,
            grasp_point,
            include_target_route=(
                not self.task.requires_handover if include_target_route is None else include_target_route
            ),
            route_height_m=route_height,
        )
        ingress = self._selected_grasp_ingress
        if ingress is None:
            raise ExpertFailure(
                "GRASP_INGRESS_PATH_UNAVAILABLE", f"{robot_name}: no precise continuous grasp branch"
            )
        self.reason(
            f"{robot_name}_pregrasp",
            f"route {robot_name} above the object using the safest square-symmetry IK branch",
            object_position=object_pose[:3].round(4).tolist(),
            object_yaw_rad=round(yaw, 4),
            selected_gripper_yaw_rad=round(aligned_yaw, 4),
            predicted_joint_margin_rad=round(ik_margin, 4),
            predicted_collision_safe=collision_safe,
            half_extent_m=round(extent, 4),
            grasp_frame_offset_m=round(grasp_frame_offset_m, 4),
            validated_vertical_waypoints=len(ingress["path"]),
            validated_lift_height_m=ingress["lift_height_validated_m"],
            reachable_high_waypoint_m=ingress["high_position"].round(4).tolist(),
        )
        if self.task.source_id == 1 or center_staging:
            side_sign = -1.0 if robot_name == "left" else 1.0
            for index, waypoint in enumerate(
                (
                    (side_sign * 0.28, 0.08, 0.38),
                    (side_sign * 0.12, 0.18, 0.28),
                )
            ):
                self.motion.move_to(
                    robot_name,
                    np.asarray(waypoint),
                    orientation,
                    width_m=0.08,
                    phase=f"{robot_name}_center_staging_{index}",
                    timeout=220,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.020,
                    orientation_tolerance_rad=0.60,
                    fixed_joint_servo=self.handover_strategy == "table",
                    joint_rate_scale=0.35,
                )
        route_pregrasp = ingress["high_position"].copy()
        self.motion.move_to(
            robot_name,
            route_pregrasp,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_pregrasp_high",
            timeout=220,
            position_tolerance_m=0.012,
            fallback_position_tolerance_m=0.020,
            orientation_tolerance_rad=math.pi,
            max_translation_step_m=0.008,
            max_rotation_step_rad=0.05,
            fixed_joint_servo=True,
            joint_goal_qpos=ingress["high_qpos"],
            synchronize_joints=True,
            joint_rate_scale=0.50,
        )
        self.motion.move_to(
            robot_name,
            pregrasp,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_pregrasp",
            timeout=220,
            # Complete jaw alignment above the block. At the largest cube
            # size, a 0.16 rad yaw residual consumes almost the entire open
            # jaw clearance before the fingertips reach the side faces.
            position_tolerance_m=0.0015,
            fallback_position_tolerance_m=0.003,
            orientation_tolerance_rad=0.025,
            fixed_joint_servo=True,
            joint_goal_qpos=ingress["pregrasp_qpos"],
            synchronize_joints=True,
            joint_rate_scale=0.50,
        )
        # Acquire with a low-force jaw first.  At the 68.8 mm upper size
        # boundary there is only 5.6 mm clearance per side in an 80 mm Panda
        # gripper; a full-force edge-first touch can tip the cube before the
        # opposite pad arrives and make its projected width exceed the jaw.
        # Bilateral contact below remains the hard acceptance gate, after
        # which the requested carrying force is restored.
        self.motion.set_gripper_force_scale(robot_name, min(float(gripper_force_scale), 0.08))
        aligned_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        self.reason(
            f"{robot_name}_approach",
            "descend under feedback while allowing only target fingertip contact",
            grasp_z_m=round(float(grasp_point[2]), 4),
            pregrasp_position_error_m=round(float(np.linalg.norm(pregrasp - aligned_pose[:3])), 6),
            pregrasp_rotation_error_rad=round(
                float(np.linalg.norm(world_rotation_delta(aligned_pose[3:], orientation))), 6
            ),
            open_jaw_width_m=round(self.env.world.robots[robot_name].gripper_width(), 6),
        )
        # Keep the open jaw on the aligned descent column. A whole-endpoint
        # joint chord or Cartesian DLS branch switch can turn the wrist while
        # the pads are already beside the block, despite a feasible endpoint.
        # The local native path shares the original 240-tick total deadline.
        self.motion.move_to(
            robot_name,
            grasp_point,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_approach",
            timeout=240,
            position_tolerance_m=0.001,
            fallback_position_tolerance_m=0.003,
            orientation_tolerance_rad=0.04,
            fixed_joint_servo=True,
            synchronize_joints=True,
            joint_rate_scale=0.60,
            cartesian_waypoint_step_m=0.002,
        )
        self.reason(
            f"{robot_name}_close",
            "close the physical fingers and wait for bilateral contact evidence",
        )
        self.motion.hold_width(robot_name, 0.0, phase=f"{robot_name}_close", steps=45)
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if evidence.state != "STABLE" and (evidence.left_finger_contact != evidence.right_finger_contact):
            # The Panda finger gear couples both joints.  A first pad can
            # therefore arrest the symmetric close a millimetre before the
            # opposite pad reaches a light, yawed cube.  Re-open without
            # moving the wrist, re-observe the cube centre, and perform one
            # feedback-centred acquisition.  This remains a physical grasp:
            # success below still requires simultaneous bilateral contact.
            self.reason(
                f"{robot_name}_close_recenter",
                "one finger contacted first; re-open and center the wrist on the observed cube",
                left_contact=evidence.left_finger_contact,
                right_contact=evidence.right_finger_contact,
            )
            self.motion.hold_width(
                robot_name,
                0.08,
                phase=f"{robot_name}_close_recenter_open",
                steps=18,
                gripper_only=True,
            )
            observed = self.object_pose()[:3]
            centered = self.env.world.robots[robot_name].ee_pose_wxyz()[:3].copy()
            centered[:2] = observed[:2]
            centered[2] = observed[2] + float(grasp_frame_offset_m)
            recenter_distance = float(
                np.linalg.norm(centered[:2] - self.env.world.robots[robot_name].ee_pose_wxyz()[:2])
            )
            if recenter_distance <= 0.012:
                self.motion.move_to(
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
                self.motion.hold_width(
                    robot_name,
                    0.0,
                    phase=f"{robot_name}_close_recenter",
                    steps=45,
                )
                evidence = self.env.grasps.update(robot_name, self.task.object_name)
            else:
                self.reason(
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
        self.motion.set_gripper_force_scale(robot_name, gripper_force_scale)
        self.motion.hold_width(robot_name, 0.0, phase=f"{robot_name}_secure", steps=8)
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
        self.reason(
            f"{robot_name}_lift",
            "bilateral contact is stable; lift and verify the object follows through contact",
            contact_force_n=round(evidence.normal_force_n, 3),
            jaw_width_m=round(evidence.gripper_width_m, 4),
        )
        before_height = float(object_pose[2])
        self.motion.move_to(
            robot_name,
            lift,
            current_ee[3:],
            width_m=0.0,
            phase=f"{robot_name}_lift",
            timeout=240,
            position_tolerance_m=0.015,
            fallback_position_tolerance_m=0.020,
            fixed_joint_servo=True,
            joint_rate_scale=0.60,
            synchronize_joints=True,
            cartesian_waypoint_step_m=0.002,
        )
        after_height = float(self.object_pose()[2])
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if after_height < before_height + 0.08 or evidence.state not in {"STABLE", "CANDIDATE"}:
            raise ExpertFailure(
                "GRASP_UNSTABLE",
                f"{robot_name}: height gain={after_height - before_height:.3f}, state={evidence.state}",
            )

    def pick(self, robot_name: str, **kwargs: Any) -> None:
        """Re-observe and retry physical acquisition after a genuine miss."""

        if self.task is None:  # pragma: no cover - caller invariant
            raise RuntimeError("task not initialized")
        extent = float(self.env.scene.half_extents_m[self.task.physical_object_id])
        nominal_offset = self._source_grasp_frame_offset(extent)
        for attempt in range(4):
            try:
                if attempt == 3:
                    # Exhausting local re-approaches can leave the wrist on a
                    # poor redundancy branch. Clear the bin and re-approach
                    # from the normal dock before the final physical attempt.
                    self.dock(robot_name)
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
                self.reason(
                    f"{robot_name}_grasp_retry",
                    "bilateral contact was not stable; open, retreat, re-observe, and reacquire",
                    attempt=attempt + 1,
                    failure_code=error.code,
                    failure_detail=error.detail,
                )
            self.motion.set_gripper_force_scale(robot_name, 1.0)
            self.motion.hold_width(robot_name, 0.08, phase=f"{robot_name}_retry_open", steps=20)
            pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            retreat = pose[:3].copy()
            retreat[2] = max(float(retreat[2]) + 0.16, 0.28)
            self.motion.move_to(
                robot_name,
                retreat,
                pose[3:],
                width_m=0.08,
                phase=f"{robot_name}_retry_retreat",
                timeout=180,
                position_tolerance_m=0.012,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.25,
            )

    def dock(self, robot_name: str, *, synchronize_joints: bool = False) -> None:
        x = -0.46 if robot_name == "left" else 0.46
        dock = np.asarray((x, -0.04, 0.40), dtype=np.float64)
        self.reason(
            f"{robot_name}dock",
            "move the inactive arm out of the shared workspace before the peer enters",
            dock_position=dock.tolist(),
        )
        current_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        vertical_escape = current_pose[:3].copy()
        vertical_escape[2] = max(float(vertical_escape[2]), 0.38)
        self.motion.move_to(
            robot_name,
            vertical_escape,
            current_pose[3:],
            width_m=0.08,
            phase=f"{robot_name}_dock_escape",
            timeout=180,
            position_tolerance_m=0.012,
            fallback_position_tolerance_m=0.020,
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
            candidates = [self.orientation_for(robot_name, turn * math.pi / 2) for turn in range(4)]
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
            self.motion.move_to(
                robot_name,
                dock,
                dock_orientation,
                width_m=0.08,
                phase=f"{robot_name}dock",
                synchronize_joints=synchronize_joints,
                timeout=350 if synchronize_joints else 220,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.30,
                max_translation_step_m=0.008,
                max_rotation_step_rad=0.05,
                fixed_joint_servo=True,
                joint_rate_scale=0.35,
            )
        except ExpertFailure as error:
            actual = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
            side_clear = actual[0] <= -0.44 if robot_name == "left" else actual[0] >= 0.44
            if (
                error.code != "TRACKING_TIMEOUT"
                or not side_clear
                or actual[2] < 0.22
                or self.env.supervisor.collision_findings()
            ):
                raise
            self.reason(
                f"{robot_name}_dock_safe_branch",
                "the nominal dock IK stalled at a collision-free side-clear pose",
                actual_position=actual.round(4).tolist(),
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
            self.reason(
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
                    self.reason(
                        "center_workspace_clear",
                        "clear the peer arm before evaluating central-source grasp routes",
                        target_arm=target_arm,
                    )
                    self.dock(peer)
                object_pose = self.object_pose()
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
                self.reason(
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
                self.reason("route", f"{donor} can reach both source and target; use direct pick-place")
                self.dock("right" if donor == "left" else "left")
                self.pick(donor, include_target_route=True)
                self.place(donor, task.target_position, label="target")
            else:
                route = f"{donor}_to_{receiver}_{self.handover_strategy}_handover"
                self.reason(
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
                self.dock(receiver)
                self.pick(
                    donor,
                    include_target_route=False,
                    # The 40 N acquisition command drove the stock Panda pads
                    # beyond the unchanged 2 mm contact tolerance before lift.
                    # Acquire with the nominal, explicit actuator force; load
                    # transfer has its own feedback/force schedule.
                    gripper_force_scale=1.0 if self.handover_strategy == "air" else 0.5,
                    **({"grasp_frame_offset_m": 0.017} if self.handover_strategy == "air" else {}),
                )
                if self.handover_strategy == "table":
                    extent = self.env.scene.half_extents_m[task.physical_object_id]
                    relay_position = np.asarray((0.0, -0.08, extent))
                    self.reason(
                        "handover_table_relay_place",
                        "place the load in the collision-free shared workspace and verify release",
                        relay_position=relay_position.round(4).tolist(),
                    )
                    self.place(donor, relay_position, label="relay_stage", retreat_height_m=0.14)
                    self.dock(donor)
                    self.reason(
                        "handover_table_relay_acquire",
                        "the receiving arm re-observes and physically grasps the released load",
                        receiver=receiver,
                    )
                    self.pick(
                        receiver,
                        include_target_route=True,
                        center_staging=True,
                    )
                    self.reason(
                        "handover_table_relay_complete",
                        "receiver alone has stable bilateral contact after donor release",
                        receiver=receiver,
                    )
                else:
                    donor_sign = -1.0 if donor == "left" else 1.0
                    extent = self.env.scene.half_extents_m[task.physical_object_id]
                    donor_stage = np.asarray((donor_sign * 0.24, -0.10, extent))
                    canonical_top = self.orientation_for(donor, 0.0)
                    self.reason(
                        "handover_normalize",
                        "normalize the randomized source grasp on a clear donor-side staging patch",
                        donor=donor,
                        staging_position=donor_stage.round(4).tolist(),
                    )
                    self.motion.move_to(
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
                    self.place(
                        donor,
                        donor_stage,
                        label="handover_stage",
                        retreat_height_m=0.12,
                    )
                    self.pick(
                        donor,
                        gripper_force_scale=1.0,
                        # Put the cube inside the pad span before rotating it.
                        # A 25--32 mm offset only catches the lower fingertips;
                        # that shallow edge grasp rolls out under a side load.
                        grasp_frame_offset_m=0.017,
                    )
                    self.dock(receiver)
                    self.handover_controller.transfer(donor, receiver)
                self.place(receiver, task.target_position, label="target")
            success = self.env._success()
            if not success:
                raise ExpertFailure(
                    "WRONG_TARGET",
                    f"final object pose {self.object_pose()[:3]} is outside target tolerance",
                )
            collateral = self.env.collateral_motion()
            max_collateral = max(collateral.values(), default=0.0)
            if max_collateral > 0.015:
                raise ExpertFailure(
                    "COLLATERAL_OBJECT_MOTION",
                    f"maximum non-target displacement={max_collateral:.4f} m",
                )
            self.reason(
                "verify_success",
                "released placement stable on support, safety trace, and collateral-motion checks all pass",
                final_position=self.object_pose()[:3].round(4).tolist(),
                target_position=task.target_position.round(4).tolist(),
                max_collateral_motion_m=round(max_collateral, 5),
            )
            success = True
        except (ExpertFailure, EpisodeBoundaryError) as exc:
            success = exc.code == "EPISODE_COMPLETE" and self.env._success()
            failure_code = None if success else exc.code
            self.reason("verify_success" if success else "failure", str(exc), failure_code=failure_code)
        if self.task is None:
            raise RuntimeError("instruction parsing did not produce a task")
        final_position = self.object_pose()[:3]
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

    def _select_air_grasp_orientation(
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
        if self.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        for quarter_turns in range(4):
            aligned_yaw = float(object_yaw + quarter_turns * math.pi / 2.0)
            orientation = self.orientation_for(robot_name, aligned_yaw)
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
                # Match PlacementController's actual carry endpoint. Scoring
                # a lower centre endpoint selected a branch that could grasp
                # but could never reach the subsequent 34 cm carry route.
                target_above[2] += 0.34 if self.task.target_id == 1 else 0.24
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
        _, orientation, aligned_yaw, margin, collision_safe = max(
            candidates,
            key=lambda item: item[0],
        )
        return orientation, aligned_yaw, margin, collision_safe

    def _pick_air(
        self,
        robot_name: str,
        *,
        object_yaw: float | None = None,
        lift_height_m: float = 0.11,
        grasp_frame_offset_m: float | None = None,
        include_target_route: bool | None = None,
        gripper_force_scale: float = 1.0,
        center_staging: bool = False,
    ) -> None:
        if self.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        object_pose = self.object_pose()
        _, _, yaw = self.env.world.p.getEulerFromQuaternion(
            (object_pose[4], object_pose[5], object_pose[6], object_pose[3])
        )
        yaw = float(yaw if object_yaw is None else object_yaw)
        extent = self.env.scene.half_extents_m[self.task.physical_object_id]
        if grasp_frame_offset_m is None:
            grasp_frame_offset_m = self._source_grasp_frame_offset(float(extent))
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
        self.reason(
            f"{robot_name}_pregrasp",
            f"route {robot_name} above the object using the safest square-symmetry IK branch",
            object_position=object_pose[:3].round(4).tolist(),
            object_yaw_rad=round(yaw, 4),
            selected_gripper_yaw_rad=round(aligned_yaw, 4),
            predicted_joint_margin_rad=round(ik_margin, 4),
            predicted_collision_safe=collision_safe,
            half_extent_m=round(extent, 4),
            grasp_frame_offset_m=round(grasp_frame_offset_m, 4),
        )
        if self.task.source_id == 1 or center_staging:
            side_sign = -1.0 if robot_name == "left" else 1.0
            for index, waypoint in enumerate(
                (
                    (side_sign * 0.28, 0.08, 0.38),
                    (side_sign * 0.12, 0.18, 0.28),
                )
            ):
                self.motion.move_to(
                    robot_name,
                    np.asarray(waypoint),
                    orientation,
                    width_m=0.08,
                    phase=f"{robot_name}_center_staging_{index}",
                    timeout=220,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.020,
                    orientation_tolerance_rad=0.60,
                    fixed_joint_servo=self.handover_strategy == "table",
                    joint_rate_scale=0.35,
                )
        route_height = 0.28 if self.task.source_id == 1 or center_staging else 0.30
        route_pregrasp = pregrasp.copy()
        route_pregrasp[2] = max(float(route_pregrasp[2]), route_height)
        self.motion.move_to(
            robot_name,
            route_pregrasp,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_pregrasp_high",
            timeout=220,
            position_tolerance_m=0.012,
            fallback_position_tolerance_m=0.020,
            orientation_tolerance_rad=math.pi,
            max_translation_step_m=0.008,
            max_rotation_step_rad=0.05,
        )
        self.motion.move_to(
            robot_name,
            pregrasp,
            orientation,
            width_m=0.08,
            phase=f"{robot_name}_pregrasp",
            timeout=220,
            position_tolerance_m=0.008,
            fallback_position_tolerance_m=0.020,
            orientation_tolerance_rad=0.16,
            fixed_joint_servo=True,
            joint_rate_scale=0.50,
        )
        # Acquire with a low-force jaw first.  At the 68.8 mm upper size
        # boundary there is only 5.6 mm clearance per side in an 80 mm Panda
        # gripper; a full-force edge-first touch can tip the cube before the
        # opposite pad arrives and make its projected width exceed the jaw.
        # Bilateral contact below remains the hard acceptance gate, after
        # which the requested carrying force is restored.
        self.motion.set_gripper_force_scale(robot_name, min(float(gripper_force_scale), 0.08))
        self.reason(
            f"{robot_name}_approach",
            "descend under feedback while allowing only target fingertip contact",
            grasp_z_m=round(float(grasp_point[2]), 4),
        )
        try:
            self.motion.move_to(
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
            self.reason(
                f"{robot_name}_approach_joint_fallback",
                "Cartesian descent stalled in free space; follow the prevalidated IK endpoint slowly",
                remaining_distance_m=round(remaining, 4),
            )
            self.motion.move_to(
                robot_name,
                grasp_point,
                orientation,
                width_m=0.08,
                phase=f"{robot_name}_approach_joint_fallback",
                timeout=420,
                position_tolerance_m=0.003,
                fallback_position_tolerance_m=0.020,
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
        self.reason(
            f"{robot_name}_close",
            "close the physical fingers and wait for bilateral contact evidence",
        )
        self.motion.hold_width(robot_name, 0.0, phase=f"{robot_name}_close", steps=45)
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if evidence.state != "STABLE" and (evidence.left_finger_contact != evidence.right_finger_contact):
            # The Panda finger gear couples both joints.  A first pad can
            # therefore arrest the symmetric close a millimetre before the
            # opposite pad reaches a light, yawed cube.  Re-open without
            # moving the wrist, re-observe the cube centre, and perform one
            # feedback-centred acquisition.  This remains a physical grasp:
            # success below still requires simultaneous bilateral contact.
            self.reason(
                f"{robot_name}_close_recenter",
                "one finger contacted first; re-open and center the wrist on the observed cube",
                left_contact=evidence.left_finger_contact,
                right_contact=evidence.right_finger_contact,
            )
            self.motion.hold_width(
                robot_name,
                0.08,
                phase=f"{robot_name}_close_recenter_open",
                steps=18,
                gripper_only=True,
            )
            observed = self.object_pose()[:3]
            centered = self.env.world.robots[robot_name].ee_pose_wxyz()[:3].copy()
            centered[:2] = observed[:2]
            centered[2] = observed[2] + float(grasp_frame_offset_m)
            recenter_distance = float(
                np.linalg.norm(centered[:2] - self.env.world.robots[robot_name].ee_pose_wxyz()[:2])
            )
            if recenter_distance <= 0.012:
                self.motion.move_to(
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
                self.motion.hold_width(
                    robot_name,
                    0.0,
                    phase=f"{robot_name}_close_recenter",
                    steps=45,
                )
                evidence = self.env.grasps.update(robot_name, self.task.object_name)
            else:
                self.reason(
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
        self.motion.set_gripper_force_scale(robot_name, gripper_force_scale)
        self.motion.hold_width(robot_name, 0.0, phase=f"{robot_name}_secure", steps=8)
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
        self.reason(
            f"{robot_name}_lift",
            "bilateral contact is stable; lift and verify the object follows through contact",
            contact_force_n=round(evidence.normal_force_n, 3),
            jaw_width_m=round(evidence.gripper_width_m, 4),
        )
        before_height = float(object_pose[2])
        self.motion.move_to(
            robot_name,
            lift,
            orientation,
            width_m=0.0,
            phase=f"{robot_name}_lift",
            timeout=240,
            position_tolerance_m=0.015,
            fallback_position_tolerance_m=0.020,
            fixed_joint_servo=self.handover_strategy == "table",
            joint_rate_scale=0.60,
            synchronize_joints=self.handover_strategy == "table",
        )
        after_height = float(self.object_pose()[2])
        evidence = self.env.grasps.update(robot_name, self.task.object_name)
        if after_height < before_height + 0.08 or evidence.state not in {"STABLE", "CANDIDATE"}:
            raise ExpertFailure(
                "GRASP_UNSTABLE",
                f"{robot_name}: height gain={after_height - before_height:.3f}, state={evidence.state}",
            )


__all__ = [
    "ClosedLoopDualFrankaExpert",
    "ExpertFailure",
    "ExpertResult",
    "ReasoningEvent",
]
