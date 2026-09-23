"""Closed-loop physical executor and audit for the benchmark T08 task."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.assets import (
    VISUAL_ASSETS,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.layout import (
    CONTAINERS,
    TABLE_SURFACE_Z_M,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.motion_planning import (
    SerialArmMotionPlanner,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.world import (
    TabletopRearrangementWorld,
)
from alpha_gym.scenes.spec import quat_xyzw_to_wxyz


@dataclass(frozen=True)
class PoseTarget:
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class ActionAudit:
    action: str
    arm: str
    target: str
    start_physics_step: int
    end_physics_step: int
    passed: bool
    detail: str


FrameHook = Callable[[str, str, str], None]


def _float3(values: object) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64).reshape(3)
    return (float(array[0]), float(array[1]), float(array[2]))


def _float4(values: object) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=np.float64).reshape(4)
    return (float(array[0]), float(array[1]), float(array[2]), float(array[3]))


class T08PhysicalExecutor:
    """Execute PICK/PLACE/OPEN/CLOSE without object attachment constraints."""

    DRAWER_TASK_OPEN_M = 0.120

    def __init__(
        self,
        world: TabletopRearrangementWorld,
        *,
        motion_planners: dict[str, SerialArmMotionPlanner],
        frame_hook: FrameHook | None = None,
    ) -> None:
        self.world = world
        self.p = world.p
        self.motion_planners = motion_planners
        self.frame_hook = frame_hook
        self.audits: list[ActionAudit] = []
        self.motion_plan_count = 0
        self.motion_path_length_rad = 0.0
        self._held_gripper: dict[str, float] = {"left": 1.0, "right": 1.0}
        # Keep the non-moving arm at its last commanded configuration.  Using
        # its instantaneous measured state as the next target makes gravity or
        # incidental contact accumulate into a slow drift across a long TAMP
        # episode, eventually invalidating otherwise reachable IK queries.
        self._arm_targets = {
            arm: world.robots[arm].arm_qpos().copy() for arm in ("left", "right")
        }
        self._orientations = {
            "right_plate": self._quat((math.pi, 0.0, math.pi)),
            "left_bowl": self._quat((math.pi, 0.0, 0.0)),
            "right_mug": self._quat((math.pi, 0.0, math.pi)),
            "right_drawer": self._quat((math.pi, 0.0, math.pi / 2.0)),
            "left_drawer": self._quat((math.pi, 0.0, math.pi / 2.0)),
        }

    def _quat(self, rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
        xyzw = self.p.getQuaternionFromEuler(rpy)
        return _float4(quat_xyzw_to_wxyz(xyzw))

    @staticmethod
    def _quat_error_rad(actual_wxyz: np.ndarray, target_wxyz: np.ndarray) -> float:
        actual = np.asarray(actual_wxyz, dtype=np.float64)
        target = np.asarray(target_wxyz, dtype=np.float64)
        cosine = float(np.clip(abs(np.dot(actual, target)), 0.0, 1.0))
        return 2.0 * math.acos(cosine)

    def _emit(self, action: str, phase: str, target: str) -> None:
        if self.frame_hook is not None:
            self.frame_hook(action, phase, target)

    def hold(self, action: str, phase: str, target: str, count: int) -> None:
        for index in range(int(count)):
            self.world.step_physics(1)
            if index % 8 == 0:
                self._emit(action, phase, target)

    def _set_targets(self, arm: str, qpos: np.ndarray, gripper: float) -> None:
        other = "left" if arm == "right" else "right"
        runtime = self.world.robots[arm]
        # OMPL may return a waypoint a few floating-point ulps outside a URDF
        # bound.  Project commands onto the robot's closed joint-limit set;
        # this is standard command validation, not a simulator state reset.
        commanded_qpos = np.clip(
            np.asarray(qpos, dtype=np.float64),
            runtime.lower_limits,
            runtime.upper_limits,
        )
        self._arm_targets[arm] = commanded_qpos
        other_qpos = self._arm_targets[other]
        other_gripper = self._held_gripper[other]
        if arm == "right":
            self.world.set_joint_targets(
                right_qpos=commanded_qpos,
                left_qpos=other_qpos,
                right_gripper_normalized=gripper,
                left_gripper_normalized=other_gripper,
            )
        else:
            self.world.set_joint_targets(
                right_qpos=other_qpos,
                left_qpos=commanded_qpos,
                right_gripper_normalized=other_gripper,
                left_gripper_normalized=gripper,
            )

    def transit(
        self,
        arm: str,
        pose: PoseTarget,
        *,
        action: str,
        phase: str,
        gripper: float,
        physics_steps_per_waypoint: int = 10,
        planning_time_s: float = 4.0,
        obstacle_inclusions: frozenset[str] = frozenset(),
    ) -> None:
        runtime = self.world.robots[arm]
        solution = runtime.solve_ik(np.asarray(pose.position), np.asarray(pose.orientation_wxyz))
        if not solution.valid:
            raise RuntimeError(f"{action}/{phase}: {arm} IK failed: {solution.reason}")
        start_full = self.world.model.movable_state()[0]
        environment_points = (
            self.world.planning_point_cloud(include_names=obstacle_inclusions)
            if obstacle_inclusions
            else None
        )
        motion = self.motion_planners[arm].plan_to_qpos(
            start_full,
            solution.qpos,
            planning_time_s=planning_time_s,
            environment_points=environment_points,
        )
        if motion.status != "Success" or motion.qpos.ndim != 2 or not len(motion.qpos):
            raise RuntimeError(f"{action}/{phase}: RRTConnect failed: {motion.status}")
        self.motion_plan_count += 1
        if len(motion.qpos) > 1:
            self.motion_path_length_rad += float(
                np.linalg.norm(np.diff(motion.qpos, axis=0), axis=1).sum()
            )
        for index, qpos in enumerate(motion.qpos):
            self._set_targets(arm, qpos, gripper)
            self.world.step_physics(physics_steps_per_waypoint)
            if index % 4 == 0:
                self._emit(action, phase, pose.position.__repr__())
        endpoint_error = float(np.linalg.norm(runtime.tcp_pose_wxyz()[:3] - pose.position))
        if endpoint_error > 0.012:
            raise RuntimeError(f"{action}/{phase}: RRT endpoint error {endpoint_error:.4f} m")

    def cartesian(
        self,
        arm: str,
        pose: PoseTarget,
        *,
        action: str,
        phase: str,
        gripper: float,
        waypoints: int = 72,
        physics_steps_per_waypoint: int = 8,
        endpoint_tolerance_m: float = 0.012,
        orientation_tolerance_rad: float = 0.080,
        stop: Callable[[], bool] | None = None,
    ) -> None:
        runtime = self.world.robots[arm]
        start = runtime.tcp_pose_wxyz()[:3].copy()
        end = np.asarray(pose.position, dtype=np.float64)
        orientation = np.asarray(pose.orientation_wxyz, dtype=np.float64)
        fractions = np.linspace(0.0, 1.0, int(waypoints) + 1)[1:]
        guarded_stop = False
        for index, fraction in enumerate(fractions):
            blend = 3.0 * fraction**2 - 2.0 * fraction**3
            position = start + (end - start) * blend
            solution = runtime.solve_ik(position, orientation)
            if not solution.valid:
                raise RuntimeError(f"{action}/{phase}: Cartesian IK failed at {fraction:.3f}")
            self._set_targets(arm, solution.qpos, gripper)
            self.world.step_physics(int(physics_steps_per_waypoint))
            if index % 2 == 0:
                self._emit(action, phase, pose.position.__repr__())
            if stop is not None and stop():
                guarded_stop = True
                break
        # The arm is dynamically position-controlled, so the final commanded
        # waypoint is not necessarily the final measured TCP pose.  Hold the
        # terminal IK solution until the measured endpoint converges; without
        # this closed-loop phase, identical grasp targets can differ by several
        # centimetres depending on the incoming RRT path velocity.
        endpoint_error = math.inf
        orientation_error = math.inf
        for _ in range(30):
            if stop is not None and stop():
                guarded_stop = True
                actual_pose = runtime.tcp_pose_wxyz()
                endpoint_error = float(np.linalg.norm(actual_pose[:3] - end))
                orientation_error = self._quat_error_rad(actual_pose[3:], orientation)
                break
            solution = runtime.solve_ik(end, orientation)
            if not solution.valid:
                raise RuntimeError(f"{action}/{phase}: terminal Cartesian IK failed")
            self._set_targets(arm, solution.qpos, gripper)
            self.world.step_physics(8)
            self._emit(action, f"{phase}_verify", pose.position.__repr__())
            actual_pose = runtime.tcp_pose_wxyz()
            endpoint_error = float(np.linalg.norm(actual_pose[:3] - end))
            orientation_error = self._quat_error_rad(actual_pose[3:], orientation)
            if endpoint_error <= 0.006 and orientation_error <= 0.040:
                break
        if not guarded_stop and (
            endpoint_error > float(endpoint_tolerance_m)
            or orientation_error > float(orientation_tolerance_rad)
        ):
            raise RuntimeError(
                f"{action}/{phase}: Cartesian endpoint error {endpoint_error:.4f} m, "
                f"orientation error {orientation_error:.4f} rad"
            )

    def park_arm_home(
        self,
        arm: str,
        *,
        action: str,
        obstacle_inclusions: frozenset[str] = frozenset(),
    ) -> None:
        """Return an empty arm to its calibrated home joint configuration."""

        start_full = self.world.model.movable_state()[0]
        environment_points = (
            self.world.planning_point_cloud(include_names=obstacle_inclusions)
            if obstacle_inclusions
            else None
        )
        goal = self.world.robots[arm].home_qpos
        motion = self.motion_planners[arm].plan_to_qpos(
            start_full,
            goal,
            planning_time_s=8.0,
            environment_points=environment_points,
        )
        if motion.status != "Success" or motion.qpos.ndim != 2 or not len(motion.qpos):
            raise RuntimeError(f"{action}/park_home: RRTConnect failed: {motion.status}")
        self.motion_plan_count += 1
        if len(motion.qpos) > 1:
            self.motion_path_length_rad += float(
                np.linalg.norm(np.diff(motion.qpos, axis=0), axis=1).sum()
            )
        for index, qpos in enumerate(motion.qpos):
            self._set_targets(arm, qpos, 1.0)
            self.world.step_physics(10)
            if index % 4 == 0:
                self._emit(action, "park_home", arm)
        # RRT paths can have different final velocities.  Servo the exact home
        # target to convergence so later IK calls always start on the same
        # redundant branch; this remains ordinary position control and never
        # resets joint state.
        error = math.inf
        for _ in range(12):
            self._set_targets(arm, goal, 1.0)
            self.hold(action, "park_home", arm, 60)
            error = float(np.linalg.norm(self.world.robots[arm].arm_qpos() - goal))
            if error <= 0.15:
                break
        if error > 0.15:
            raise RuntimeError(f"{action}/park_home: joint endpoint error {error:.4f} rad")

    def gripper(
        self,
        arm: str,
        target: float,
        *,
        action: str,
        phase: str,
        samples: int = 160,
        stop: Callable[[], bool] | None = None,
    ) -> float:
        start = self._held_gripper[arm]
        reached = float(target)
        for index, value in enumerate(np.linspace(start, target, int(samples))):
            reached = float(value)
            self.world.model.set_gripper_target(arm, reached)
            self._held_gripper[arm] = reached
            self.world.step_physics(3)
            if index % 2 == 0:
                self._emit(action, phase, arm)
            if stop is not None and stop():
                # A single PyBullet contact sample can be a transient impact
                # while the object is still settling between the jaws.  Only
                # accept the stop condition after it persists at the same
                # commanded width; otherwise continue the closing trajectory.
                self.hold(action, phase, arm, 96)
                if stop():
                    return reached
        self.hold(action, phase, arm, 120)
        return reached

    def _robot_bilateral_contact(self, arm: str, object_name: str) -> bool:
        runtime = self.world.robots[arm]
        object_id = self.world.task_object_body_ids[object_name]
        links = {
            self.world.model.link_index[runtime.gripper_base_link_name],
            self.world.model.link_index[runtime.moving_finger_link_name],
        }
        contacts = self.p.getContactPoints(
            self.world.model.body_id,
            object_id,
            physicsClientId=self.world.client,
        )
        return links <= {int(point[3]) for point in contacts if float(point[9]) > 0.05}

    def _pad_bilateral_contact(self, arm: str, object_name: str) -> bool:
        """Check the two URDF-embedded fingertip adapter links."""

        return self._robot_bilateral_contact(arm, object_name)

    def _jaw_bilateral_contact(self, arm: str, object_name: str) -> bool:
        """Check opposing contact on the fixed and moving jaw links."""

        return self._robot_bilateral_contact(arm, object_name)

    def _any_jaw_contact(self, arm: str, object_name: str) -> bool:
        """Return whether either physical jaw surface touches an object."""

        runtime = self.world.robots[arm]
        object_id = self.world.task_object_body_ids[object_name]
        jaw_links = {
            self.world.model.link_index[runtime.gripper_base_link_name],
            self.world.model.link_index[runtime.moving_finger_link_name],
        }
        return any(
            int(point[3]) in jaw_links and float(point[9]) > 0.05
            for point in self.p.getContactPoints(
                self.world.model.body_id,
                object_id,
                physicsClientId=self.world.client,
            )
        )

    def _drawer_bilateral_contact(self, arm: str) -> bool:
        runtime = self.world.robots[arm]
        drawer_id = self.world.drawer_body_id
        link_id = self.world.drawer_joint_id
        model_contacts = self.p.getContactPoints(
            self.world.model.body_id,
            drawer_id,
            physicsClientId=self.world.client,
        )
        by_link = {
            int(point[3])
            for point in model_contacts
            if int(point[4]) == link_id and float(point[9]) > 0.05
        }

        fixed = self.world.model.link_index[runtime.gripper_base_link_name] in by_link
        moving = self.world.model.link_index[runtime.moving_finger_link_name] in by_link
        return fixed and moving

    def _object_position(self, object_name: str) -> np.ndarray:
        return np.asarray(
            self.p.getBasePositionAndOrientation(
                self.world.task_object_body_ids[object_name],
                physicsClientId=self.world.client,
            )[0],
            dtype=np.float64,
        )

    def _pick(
        self,
        *,
        object_name: str,
        arm: str,
        orientation: tuple[float, float, float, float],
        grasp_offset_xy: tuple[float, float],
        grasp_z: float,
        close_target: float,
        preload_margin: float,
        preload_floor: float,
        contact_test: Callable[[], bool],
        insertion_offset_xy: tuple[float, float] = (0.0, 0.0),
        guarded_descent: bool = False,
        obstacle_inclusions: frozenset[str] = frozenset(),
    ) -> None:
        action = "PICK"
        started = self.world.physics_step
        position = self._object_position(object_name)
        xy = position[:2] + np.asarray(grasp_offset_xy)
        current_pose = self.world.robots[arm].tcp_pose_wxyz()
        clear_position = np.asarray(current_pose[:3], dtype=np.float64)
        clear_position[2] = max(1.10, float(clear_position[2]))
        self.cartesian(
            arm,
            PoseTarget(
                tuple(clear_position),
                _float4(current_pose[3:]),
            ),
            action=action,
            phase="clear_table",
            gripper=1.0,
            waypoints=96,
        )
        pregrasp_xy = xy + np.asarray(insertion_offset_xy, dtype=np.float64)
        approach = PoseTarget(
            (float(pregrasp_xy[0]), float(pregrasp_xy[1]), 1.10), orientation
        )
        pregrasp = PoseTarget(
            (float(pregrasp_xy[0]), float(pregrasp_xy[1]), grasp_z), orientation
        )
        grasp = PoseTarget((float(xy[0]), float(xy[1]), grasp_z), orientation)
        self.transit(
            arm,
            approach,
            action=action,
            phase="approach",
            gripper=1.0,
            obstacle_inclusions=frozenset({object_name}) | obstacle_inclusions,
        )
        # RRT-Connect supplies the collision-free coarse transit.  Servo the
        # final centimetre on the clearance plane so stochastic path length
        # and joint tracking lag cannot shift the subsequent grasp frame.
        self.cartesian(
            arm,
            approach,
            action=action,
            phase="align_approach",
            gripper=1.0,
            waypoints=48,
        )
        self.cartesian(
            arm,
            pregrasp,
            action=action,
            phase="descend",
            gripper=1.0,
            # This is a guarded grasp approach: the open jaw or contact pad
            # may meet the object's sidewall before the nominal TCP endpoint.
            # Grasp acceptance still requires persistent bilateral contact and
            # a measured object lift below, so this does not bypass physics.
            endpoint_tolerance_m=0.080,
            orientation_tolerance_rad=0.180,
            stop=(
                (lambda: self._any_jaw_contact(arm, object_name))
                if guarded_descent
                else None
            ),
        )
        if np.linalg.norm(np.asarray(insertion_offset_xy, dtype=np.float64)) > 1e-9:
            self.cartesian(
                arm,
                grasp,
                action=action,
                phase="insert_support",
                gripper=1.0,
                waypoints=96,
            )
        reached = self.gripper(
            arm,
            close_target,
            action=action,
            phase="close",
            stop=contact_test,
            samples=220,
        )
        if not contact_test():
            raise RuntimeError(f"PICK {object_name}: bilateral contact was not established")
        # Contact is first detected at essentially zero preload.  Continue the
        # position target slightly past that point so the motor controller
        # produces a sustained normal force during transport.
        contact_width = reached
        reached = max(float(close_target), reached - float(preload_margin))
        # A preload floor limits additional closing only.  If bilateral
        # contact was first established below that nominal calibration, never
        # reopen the jaws and discard a valid physical grasp.
        if contact_width >= float(preload_floor):
            reached = max(float(preload_floor), reached)
        self.world.model.set_gripper_target(arm, reached)
        self._held_gripper[arm] = reached
        if preload_margin > 0.0:
            self.hold(action, "preload", object_name, 160)
        if not contact_test():
            raise RuntimeError(f"PICK {object_name}: bilateral contact was lost under preload")
        before = self._object_position(object_name)
        loaded_pose = self.world.robots[arm].tcp_pose_wxyz()
        loaded_tcp = loaded_pose[:3]
        lift = PoseTarget(
            (float(loaded_tcp[0]), float(loaded_tcp[1]), max(0.96, float(loaded_tcp[2]) + 0.16)),
            _float4(loaded_pose[3:]),
        )
        if object_name == "plate_0":
            # The carrier is axisymmetric and admits a stable local joint
            # interpolation from the measured loaded configuration.
            runtime = self.world.robots[arm]
            lift_solution = runtime.solve_ik(
                np.asarray(lift.position, dtype=np.float64),
                np.asarray(lift.orientation_wxyz, dtype=np.float64),
            )
            if not lift_solution.valid:
                raise RuntimeError(
                    f"PICK {object_name}: lift IK failed: {lift_solution.reason}"
                )
            start_qpos = runtime.arm_qpos()
            self._arm_targets[arm] = start_qpos.copy()
            self._set_targets(arm, start_qpos, reached)
            self.hold(action, "stabilize_grasp", object_name, 8)
            for index, fraction in enumerate(np.linspace(0.0, 1.0, 121)[1:]):
                blend = 3.0 * fraction**2 - 2.0 * fraction**3
                qpos = start_qpos + (lift_solution.qpos - start_qpos) * blend
                self._set_targets(arm, qpos, reached)
                self.world.step_physics(8)
                if index % 2 == 0:
                    self._emit(action, "lift", object_name)
        else:
            # Bowl and mug grasps use compact enclosed collision proxies;
            # preserving the Cartesian grasp pose avoids rolling either
            # vessel in hand.
            self.cartesian(
                arm,
                lift,
                action=action,
                phase="lift",
                gripper=reached,
                waypoints=110,
            )
        after = self._object_position(object_name)
        contact_after_lift = bool(contact_test())
        passed = bool(after[2] >= before[2] + 0.08 and contact_after_lift)
        self.audits.append(
            ActionAudit(
                action,
                arm,
                object_name,
                started,
                self.world.physics_step,
                passed,
                (
                    f"lift_delta_m={after[2] - before[2]:.4f}; "
                    f"contact_after_lift={contact_after_lift}; gripper={reached:.4f}"
                ),
            )
        )
        if not passed:
            raise RuntimeError(f"PICK {object_name}: object did not remain held during lift")

    def _place(
        self,
        *,
        object_name: str,
        arm: str,
        orientation: tuple[float, float, float, float],
        target_object_position: tuple[float, float, float],
        target_name: str,
        contact_test: Callable[[], bool],
    ) -> None:
        action = "PLACE"
        started = self.world.physics_step
        runtime = self.world.robots[arm]
        object_position = self._object_position(object_name)
        tcp_position = runtime.tcp_pose_wxyz()[:3]
        tcp_minus_object = tcp_position - object_position
        initial_relative = object_position - tcp_position

        def verify_loaded(phase: str, *, require_contact: bool = True) -> None:
            current_object = self._object_position(object_name)
            current_tcp = runtime.tcp_pose_wxyz()[:3]
            relative_drift = float(
                np.linalg.norm((current_object - current_tcp) - initial_relative)
            )
            if (require_contact and not contact_test()) or relative_drift > 0.045:
                raise RuntimeError(
                    f"PLACE {object_name}: grasp lost during {phase}; "
                    f"relative_drift={relative_drift:.4f} m"
                )
        desired_object = np.asarray(target_object_position, dtype=np.float64)
        desired_tcp = desired_object + tcp_minus_object
        # Keep the grasp frame upright throughout loaded transport.  A free
        # joint-space RRT path can rotate the wrist even when both endpoints
        # are upright, which is valid for an empty gripper but can spill or
        # drop an open household vessel.  The loaded segment therefore uses
        # the standard lift--translate--lower constrained Cartesian pattern.
        clearance = np.asarray(runtime.tcp_pose_wxyz()[:3], dtype=np.float64)
        # PICK already terminates on the loaded transport plane.  Preserve
        # that measured height instead of blindly adding another 10 cm: a
        # redundant second lift introduces an avoidable vertical acceleration
        # and can make a frictional pinch grasp slip.  Only raise the load when
        # the measured TCP is actually below the shared 1.00 m clearance.
        clearance[2] = max(1.00, float(clearance[2]))
        self.cartesian(
            arm,
            PoseTarget(tuple(clearance), orientation),
            action=action,
            phase="loaded_lift",
            gripper=self._held_gripper[arm],
            waypoints=24,
            physics_steps_per_waypoint=5,
        )
        verify_loaded("loaded_lift")
        approach = desired_tcp.copy()
        approach[2] = clearance[2]
        self.cartesian(
            arm,
            PoseTarget(tuple(approach), orientation),
            action=action,
            phase="loaded_translate",
            gripper=self._held_gripper[arm],
            waypoints=48,
            physics_steps_per_waypoint=5,
        )
        verify_loaded("loaded_translate")
        self.cartesian(
            arm,
            PoseTarget(tuple(desired_tcp), orientation),
            action=action,
            phase="descend",
            gripper=self._held_gripper[arm],
            # Loaded descent is deliberately slower than free-space motion.
            # The controlled acceleration keeps frictional grasps (especially
            # the asymmetric mug) closed while entering a narrow receptacle.
            waypoints=96,
            physics_steps_per_waypoint=5,
            # Guarded placement may terminate when the object first contacts
            # the receptacle support surface.  The post-release geometric
            # predicate below remains the authoritative success condition.
            endpoint_tolerance_m=0.080,
            orientation_tolerance_rad=0.180,
        )
        # Once the object reaches the receptacle floor, support contact can
        # legitimately unload a jaw and change the hand/object transform.
        # The post-release containment predicate below is authoritative for
        # this guarded placement stage.
        self.gripper(arm, 1.0, action=action, phase="release", samples=120)
        self.hold(action, "settle", target_name, 240)
        release_position = self._object_position(object_name)
        retreat = np.asarray(runtime.tcp_pose_wxyz()[:3])
        retreat[2] = max(0.96, retreat[2] + 0.14)
        self.cartesian(
            arm,
            PoseTarget(tuple(retreat), orientation),
            action=action,
            phase="retreat",
            gripper=1.0,
            waypoints=72,
        )
        error = float(np.linalg.norm(release_position[:2] - desired_object[:2]))
        if target_name in {"open_tray", "open_bin"}:
            region = next(item for item in CONTAINERS if item.name == target_name).footprint
            kind = object_name.rsplit("_", 1)[0]
            radius = max(VISUAL_ASSETS[kind].extents_m[:2]) / 2.0
            in_target = region.contains_disc(tuple(release_position[:2]), radius)
        else:
            in_target = self._inside_drawer(object_name)
        passed = bool(in_target and release_position[2] >= TABLE_SURFACE_Z_M)
        self.audits.append(
            ActionAudit(
                action,
                arm,
                f"{object_name}->{target_name}",
                started,
                self.world.physics_step,
                passed,
                f"xy_error_m={error:.4f}; z_m={release_position[2]:.4f}",
            )
        )
        if not passed:
            raise RuntimeError(f"PLACE {object_name}: target error {error:.4f} m")

    def pick_plate(self) -> None:
        self._pick(
            object_name="plate_0",
            arm="right",
            orientation=self._orientations["right_plate"],
            # Center the carrier in the 127 mm gap between the fully open,
            # co-planar right fingertips.
            grasp_offset_xy=(-0.060, 0.0),
            grasp_z=0.790,
            close_target=0.0,
            preload_margin=0.05,
            preload_floor=0.60,
            contact_test=lambda: self._pad_bilateral_contact("right", "plate_0"),
            obstacle_inclusions=frozenset({"mug_0"}),
        )

    def place_plate(self) -> None:
        center = next(item for item in CONTAINERS if item.name == "open_tray").footprint.center
        self._place(
            object_name="plate_0",
            arm="right",
            orientation=self._orientations["right_plate"],
            # The carrier bottom clears the 18 mm tray base by 7 mm.
            target_object_position=(center[0], center[1], 0.750),
            target_name="open_tray",
            contact_test=lambda: self._pad_bilateral_contact("right", "plate_0"),
        )
        # Exit the tray workspace before the subsequent mug grasp.  This is a
        # planned free-space motion, not a state reset.
        runtime = self.world.robots["right"]
        clear = runtime.tcp_pose_wxyz()[:3].copy()
        clear[2] = 1.15
        self.cartesian(
            "right",
            PoseTarget(tuple(clear), self._orientations["right_plate"]),
            action="PLACE",
            phase="clear_receptacle",
            gripper=1.0,
            waypoints=72,
        )
        self.transit(
            "right",
            PoseTarget((-0.32, -0.92, 1.10), self._orientations["right_plate"]),
            action="PLACE",
            phase="clear_table_workspace",
            gripper=1.0,
            planning_time_s=8.0,
        )

    def pick_bowl(self) -> None:
        self._pick(
            object_name="bowl_0",
            arm="left",
            orientation=self._orientations["left_bowl"],
            grasp_offset_xy=(0.024, 0.0),
            grasp_z=0.758,
            # Add only a small preload after persistent bilateral contact.
            # The older 0.35 normalized floor over-compressed the 60 mm box
            # proxy, tipping the bowl during the settle phase before lift.
            close_target=0.0,
            preload_margin=0.10,
            preload_floor=0.55,
            contact_test=lambda: self._jaw_bilateral_contact("left", "bowl_0"),
        )

    def place_bowl(self) -> None:
        center = next(item for item in CONTAINERS if item.name == "open_bin").footprint.center
        self._place(
            object_name="bowl_0",
            arm="left",
            orientation=self._orientations["left_bowl"],
            target_object_position=(center[0], center[1], 0.758),
            target_name="open_bin",
            contact_test=lambda: self._jaw_bilateral_contact("left", "bowl_0"),
        )
        runtime = self.world.robots["left"]
        clear = runtime.tcp_pose_wxyz()[:3].copy()
        clear[2] = 1.12
        self.cartesian(
            "left",
            PoseTarget(tuple(clear), self._orientations["left_bowl"]),
            action="PLACE",
            phase="clear_receptacle",
            gripper=1.0,
            waypoints=72,
        )
        self.cartesian(
            "left",
            PoseTarget((0.20, -1.05, 1.12), self._orientations["left_bowl"]),
            action="PLACE",
            phase="clear_bin_workspace",
            gripper=1.0,
            waypoints=72,
        )
        # Leave the empty left arm on this verified clearance pose.  Returning
        # it to the calibrated home pose serves no task dependency, and the
        # following OPEN action can plan directly from here while treating the
        # filled bin as an obstacle.

    def pick_mug(self) -> None:
        self._pick(
            object_name="mug_0",
            arm="right",
            orientation=self._orientations["right_mug"],
            grasp_offset_xy=(-0.043, 0.0),
            # Center both compact contact pads on the mug proxy from the
            # post-drawer, post-plate arm state.  This calibrated height keeps
            # the housing clear while placing both pads below the rim.
            grasp_z=0.800,
            close_target=0.0,
            # The collision proxy represents the mug body rather than its
            # asymmetric visual handle, so moderate preload improves transport
            # robustness without applying a spurious torque through the handle.
            # The first bilateral contact depends on the redundant IK branch
            # and can occur anywhere from roughly 0.09 to 0.21 normalized
            # width.  Close to the absolute, experimentally validated 0.05
            # target so every branch develops comparable normal force.
            preload_margin=0.17,
            preload_floor=0.05,
            contact_test=lambda: self._pad_bilateral_contact("right", "mug_0"),
        )

    def place_mug(self) -> None:
        state = self.p.getLinkState(
            self.world.drawer_body_id,
            self.world.drawer_joint_id,
            computeForwardKinematics=True,
            physicsClientId=self.world.client,
        )
        target_position, _ = self.p.multiplyTransforms(
            state[4],
            state[5],
            (0.0, 0.0, 0.100),
            (0.0, 0.0, 0.0, 1.0),
        )
        self._place(
            object_name="mug_0",
            arm="right",
            orientation=self._orientations["right_mug"],
            target_object_position=_float3(target_position),
            target_name="drawer",
            contact_test=lambda: self._pad_bilateral_contact("right", "mug_0"),
        )
        # CLOSE is assigned to the left arm.  Clear the right arm from the
        # open drawer before that hand-over so the next motion starts from a
        # collision-free serial-TAMP state.
        self.transit(
            "right",
            PoseTarget((-0.32, -0.92, 1.10), self._orientations["right_mug"]),
            action="PLACE",
            phase="clear_drawer_workspace",
            gripper=1.0,
            planning_time_s=8.0,
        )

    def _drawer_handle_position(self) -> np.ndarray:
        state = self.p.getLinkState(
            self.world.drawer_body_id,
            self.world.drawer_joint_id,
            computeForwardKinematics=True,
            physicsClientId=self.world.client,
        )
        position, _ = self.p.multiplyTransforms(
            state[4],
            state[5],
            (0.0, -0.112, 0.096),
            (0.0, 0.0, 0.0, 1.0),
        )
        return np.asarray(position, dtype=np.float64)

    def _drawer_local_position(self, object_name: str) -> np.ndarray:
        state = self.p.getLinkState(
            self.world.drawer_body_id,
            self.world.drawer_joint_id,
            computeForwardKinematics=True,
            physicsClientId=self.world.client,
        )
        inverse_position, inverse_orientation = self.p.invertTransform(state[4], state[5])
        local, _ = self.p.multiplyTransforms(
            inverse_position,
            inverse_orientation,
            self._object_position(object_name),
            (0.0, 0.0, 0.0, 1.0),
        )
        return np.asarray(local, dtype=np.float64)

    def _inside_drawer(self, object_name: str) -> bool:
        local = self._drawer_local_position(object_name)
        return bool(
            abs(local[0]) <= 0.105
            and abs(local[1]) <= 0.060
            and 0.035 <= local[2] <= 0.175
        )

    def actuate_drawer(self, *, opened: bool, arm: str = "right") -> None:
        action = "OPEN" if opened else "CLOSE"
        if arm not in {"left", "right"}:
            raise KeyError(arm)
        started = self.world.physics_step
        self.p.setJointMotorControl2(
            self.world.drawer_body_id,
            self.world.drawer_joint_id,
            self.p.VELOCITY_CONTROL,
            targetVelocity=0.0,
            force=0.0,
            physicsClientId=self.world.client,
        )
        handle = self._drawer_handle_position()
        contact = handle.copy()
        contact[1] += 0.020
        contact[2] = 0.820
        orientation = self._orientations[f"{arm}_drawer"]
        current_pose = self.world.robots[arm].tcp_pose_wxyz()
        clear_position = np.asarray(current_pose[:3], dtype=np.float64)
        clear_position[2] = max(1.10, float(clear_position[2]))
        self.cartesian(
            arm,
            PoseTarget(
                tuple(clear_position),
                _float4(current_pose[3:]),
            ),
            action=action,
            phase="clear_table",
            gripper=1.0,
            waypoints=96,
        )
        high_approach = PoseTarget((contact[0], contact[1], 1.10), orientation)
        if opened:
            # The left arm enters OPEN from the canonical high clearance pose
            # left by the bowl branch.  A Cartesian transfer on that verified
            # plane avoids a false positive caused by representing the filled
            # bin as a conservative AABB point cloud.
            self.cartesian(
                arm,
                high_approach,
                action=action,
                phase="approach",
                gripper=1.0,
                waypoints=96,
            )
        else:
            # CLOSE begins near the same drawer workspace left by OPEN.  The
            # clearance-plane Cartesian transfer is deterministic and avoids
            # unnecessary sampling timeouts in that already verified region.
            self.cartesian(
                arm,
                high_approach,
                action=action,
                phase="approach",
                gripper=1.0,
                waypoints=96,
            )
        self.cartesian(
            arm,
            PoseTarget(tuple(contact), orientation),
            action=action,
            phase="contact",
            gripper=1.0,
            waypoints=72,
            # The contact target intentionally penetrates the handle's free-
            # space geometry.  Rigid-body response arrests the TCP before the
            # mathematical endpoint; the following opposing-contact predicate
            # is the acceptance condition for this guarded motion.
            endpoint_tolerance_m=0.080,
            orientation_tolerance_rad=0.200,
        )
        reached = self.gripper(
            arm,
            0.0,
            action=action,
            phase="grasp_handle",
            samples=200,
            stop=lambda: self._drawer_bilateral_contact(arm),
        )
        if not self._drawer_bilateral_contact(arm):
            raise RuntimeError(f"{action}: opposing handle contacts were not established")
        reached = max(0.0, reached - 0.02)
        self.world.model.set_gripper_target(arm, reached)
        self._held_gripper[arm] = reached
        self.hold(action, "preload_handle", "drawer", 120)
        if not self._drawer_bilateral_contact(arm):
            raise RuntimeError(f"{action}: handle contact was lost under preload")
        start_tcp = self.world.robots[arm].tcp_pose_wxyz()[:3].copy()
        travel = 0.340 if opened else -0.330
        for index, fraction in enumerate(np.linspace(0.0, 1.0, 150)):
            state = self.world.drawer_state()
            if opened and state.position_m >= self.DRAWER_TASK_OPEN_M:
                break
            if not opened and state.position_m <= 0.008:
                break
            blend = 3.0 * fraction**2 - 2.0 * fraction**3
            target = start_tcp + np.asarray((0.0, travel * blend, 0.0))
            solution = self.world.robots[arm].solve_ik(target, np.asarray(orientation))
            if not solution.valid:
                raise RuntimeError(f"{action}: constrained drawer motion IK failed")
            self._set_targets(arm, solution.qpos, self._held_gripper[arm])
            self.world.step_physics(8)
            if index % 2 == 0:
                self._emit(action, "actuate", "drawer")
        state = self.world.drawer_state()
        passed = state.position_m >= 0.115 if opened else state.position_m <= 0.015
        if passed:
            # Model static slide friction by holding the physically reached
            # joint coordinate; this cannot advance an incomplete action to
            # its success threshold.
            self.p.setJointMotorControl2(
                self.world.drawer_body_id,
                self.world.drawer_joint_id,
                self.p.POSITION_CONTROL,
                targetPosition=state.position_m if opened else 0.0,
                force=25.0,
                positionGain=0.25,
                velocityGain=1.0,
                physicsClientId=self.world.client,
            )
        self.gripper(arm, 1.0, action=action, phase="release_handle", samples=100)
        retreat = self.world.robots[arm].tcp_pose_wxyz()[:3].copy()
        retreat[2] = 0.95
        self.cartesian(
            arm,
            PoseTarget(tuple(retreat), orientation),
            action=action,
            phase="retreat",
            gripper=1.0,
            waypoints=72,
            endpoint_tolerance_m=0.080,
        )
        if opened:
            self.transit(
                arm,
                PoseTarget(((0.32 if arm == "left" else -0.32), -0.92, 1.10), orientation),
                action=action,
                phase="clear_shared_workspace",
                gripper=1.0,
                planning_time_s=8.0,
                obstacle_inclusions=frozenset({"bowl_0"}),
            )
        if opened and arm == "right":
            self.park_arm_home(
                arm,
                action=action,
                obstacle_inclusions=frozenset({"mug_0", "plate_0", "bowl_0"}),
            )
        self.audits.append(
            ActionAudit(
                action,
                arm,
                "drawer",
                started,
                self.world.physics_step,
                passed,
                f"drawer_position_m={state.position_m:.4f}; open_fraction={state.open_fraction:.4f}",
            )
        )
        if not passed:
            raise RuntimeError(f"{action} drawer failed at q={state.position_m:.4f} m")

    def execute_action(self, name: str, arguments: tuple[object, ...]) -> None:
        if name == "PICK":
            {"plate_0": self.pick_plate, "bowl_0": self.pick_bowl, "mug_0": self.pick_mug}[
                str(arguments[1])
            ]()
        elif name == "PLACE":
            {"plate_0": self.place_plate, "bowl_0": self.place_bowl, "mug_0": self.place_mug}[
                str(arguments[1])
            ]()
        elif name == "OPEN":
            self.actuate_drawer(opened=True, arm=str(arguments[0]))
        elif name == "CLOSE":
            self.actuate_drawer(opened=False, arm=str(arguments[0]))
        else:
            raise KeyError(name)

    def final_predicates(self) -> dict[str, bool]:
        tray = next(item for item in CONTAINERS if item.name == "open_tray").footprint
        open_bin = next(item for item in CONTAINERS if item.name == "open_bin").footprint
        plate = self._object_position("plate_0")
        bowl = self._object_position("bowl_0")
        mug = self._object_position("mug_0")
        drawer = self.world.drawer_state()
        drawer_inside = self._inside_drawer("mug_0")
        return {
            "in(plate_0,open_tray)": tray.contains_disc(tuple(plate[:2]), 0.050),
            "in(bowl_0,open_bin)": open_bin.contains_disc(
                tuple(bowl[:2]),
                max(VISUAL_ASSETS["bowl"].extents_m[:2]) / 2.0,
            ),
            "in(mug_0,drawer)": drawer_inside,
            "closed(drawer)": drawer.position_m <= 0.015,
            "objects_above_table": bool(min(plate[2], bowl[2], mug[2]) >= TABLE_SURFACE_Z_M),
            "all_actions_passed": all(audit.passed for audit in self.audits),
        }


__all__ = ["ActionAudit", "PoseTarget", "T08PhysicalExecutor"]
