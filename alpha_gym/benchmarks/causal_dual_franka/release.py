"""Physical release primitives, separated from task selection and actuation."""

from __future__ import annotations

import math

import numpy as np

from alpha_gym.simulations.pybullet.action import (
    world_rotation_delta,
)

from .env import CausalDualFrankaEnv
from .errors import ExpertFailure
from .manipulation import ManipulationContext
from .motion import PoseMotionController


class PlacementController:
    def __init__(self, env: CausalDualFrankaEnv, motion: PoseMotionController, context: ManipulationContext):
        self.env, self.motion, self.context = env, motion, context

    def place(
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
                self.context.reason(
                    f"{robot_name}_{label}_reacquire",
                    "lost grasp; stop, observe the settled payload and reacquire through physical contact",
                    attempt=attempt + 1,
                    failure=error.detail,
                )
                self.motion.hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_reacquire_open",
                    steps=20,
                    gripper_only=True,
                )
                observed = self.context.object_pose()[:3]
                if not (abs(observed[0]) < 0.60 and abs(observed[1]) < 0.50 and 0 < observed[2] < 0.10):
                    raise
                if max(self.env.collateral_motion().values(), default=0.0) > 0.015:
                    raise
                pose = self.env.world.robots[robot_name].ee_pose_wxyz()
                retreat = pose[:3].copy()
                retreat[2] = max(float(retreat[2]), 0.28)
                self.motion.move_to(
                    robot_name,
                    retreat,
                    pose[3:],
                    width_m=0.08,
                    phase=f"{robot_name}_{label}_reacquire_retreat",
                    timeout=240,
                )
                self.context.pick(robot_name, include_target_route=label == "target")

    def _place_once(
        self,
        robot_name: str,
        position: np.ndarray,
        *,
        label: str,
        retreat_height_m: float = 0.17,
    ) -> None:
        if self.context.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        current_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
        entry_object = self.context.object_pose()[:3].copy()
        entry_grasp_offset = current_pose[:3] - entry_object
        orientation = current_pose[3:]
        above = np.asarray(position, dtype=np.float64).copy()
        # The centre target folds the forearm closest to a large carried
        # payload and needs extra clearance.  Side targets are farther from
        # the base; raising them as high can approach the workspace boundary
        # and shed the load, so retain the lower verified transfer there.
        transfer_clearance = 0.34 if label == "target" and self.context.task.target_id == 1 else 0.24
        transfer_step = 0.0015 if label == "target" and self.context.task.target_id == 1 else 0.003
        above[2] += transfer_clearance
        if self.context.task.source_id == 1:
            # The far row of the centre source is reachable near table height
            # but not at the side-target carry height.  Retrace the verified
            # pregrasp ingress through an inward waypoint before lifting; a
            # vertical command at x≈0,y≈0.42 otherwise asks the Panda to leave
            # its high workspace and can only converge to a 4--5 cm residual.
            side_sign = -1.0 if robot_name == "left" else 1.0
            center_egress = np.asarray((side_sign * 0.12, 0.18, 0.28), dtype=np.float64)
            try:
                self.motion.move_to(
                    robot_name,
                    center_egress,
                    orientation,
                    width_m=0.0,
                    phase=f"{robot_name}_{label}_center_egress",
                    timeout=260,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.020,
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
                self.context.reason(
                    f"{robot_name}_{label}_center_egress_branch_retry",
                    "loaded centre-source egress stalled; use a rate-limited endpoint branch",
                    first_failure_detail=error.detail,
                )
                self.motion.move_to(
                    robot_name,
                    center_egress,
                    orientation,
                    width_m=0.0,
                    phase=f"{robot_name}_{label}_center_egress_branch_retry",
                    timeout=360,
                    position_tolerance_m=0.012,
                    fallback_position_tolerance_m=0.020,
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
            self.motion.move_to(
                robot_name,
                vertical,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_vertical_clearance",
                timeout=220,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.020,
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
            self.context.reason(
                f"{robot_name}_{label}_vertical_branch_retry",
                "Cartesian vertical lift stalled under payload; use a rate-limited endpoint branch",
                first_failure_detail=error.detail,
            )
            self.motion.move_to(
                robot_name,
                vertical,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_vertical_branch_retry",
                timeout=320,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.50,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
                payload_guard=True,
            )
        above[2] = carry_height
        self.context.reason(
            f"{robot_name}_{label}_transfer", f"move above {label} using live object feedback"
        )
        try:
            self.motion.move_to(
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
                fallback_position_tolerance_m=0.020,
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
            self.context.reason(
                f"{robot_name}_{label}_transfer_branch_retry",
                "Cartesian DLS stalled under payload; servo to a freshly validated endpoint branch",
                first_failure_detail=error.detail,
            )
            self.motion.move_to(
                robot_name,
                above,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_transfer_branch_retry",
                timeout=320,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.50,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
                payload_guard=True,
            )
        transfer_ee = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
        transfer_object = self.context.object_pose()[:3]
        transfer_grasp_offset = transfer_ee - transfer_object
        transfer_evidence = self.env.grasps.update(robot_name, self.context.task.object_name)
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
        self.context.reason(f"{robot_name}_{label}_descend", f"lower object onto {label}")
        try:
            self.motion.move_to(
                robot_name,
                down,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_descend",
                timeout=160,
                # Contact can arrest the final few centimetres after the box
                # has physically reached the tabletop.
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.50,
                max_translation_step_m=0.006,
            )
        except ExpertFailure as error:
            if error.code != "TRACKING_TIMEOUT":
                raise
            self.context.reason(
                f"{robot_name}_{label}_descend_branch_retry",
                "Cartesian descent stalled above contact; follow a validated endpoint branch",
                first_failure_detail=error.detail,
            )
            self.motion.move_to(
                robot_name,
                down,
                orientation,
                width_m=0.0,
                phase=f"{robot_name}_{label}_descend_branch_retry",
                timeout=320,
                position_tolerance_m=0.010,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.50,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
            )
        # The Cartesian endpoint is a wrist target, while placement success is
        # defined on the observed payload.  Contact or servo compliance can
        # arrest the wrist early, so close the remaining vertical gap from
        # object feedback before opening the fingers.
        for refinement in range(3):
            observed_object = self.context.object_pose()[:3]
            vertical_gap = float(observed_object[2] - np.asarray(position)[2])
            if vertical_gap <= 0.020:
                break
            current_pose = self.env.world.robots[robot_name].ee_pose_wxyz()
            refined = current_pose[:3].copy()
            refined[2] -= min(vertical_gap - 0.010, 0.035)
            self.motion.move_to(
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
                fallback_position_tolerance_m=0.020,
                # Placement is accepted only by the physical object-height
                # gate below.  Allow contact-induced wrist compliance here;
                # safety, real grasping, and release remain fully enforced.
                orientation_tolerance_rad=math.pi,
                max_translation_step_m=0.003,
                fixed_joint_servo=True,
                joint_rate_scale=0.20,
            )
        if float(self.context.object_pose()[2] - np.asarray(position)[2]) > 0.025:
            raise ExpertFailure(
                "PAYLOAD_NOT_SEATED",
                f"{robot_name}: {label} payload remains above the support surface",
            )
        self.context.reason(f"{robot_name}_{label}_release", "open fingers and verify physical release")
        self.motion.hold_width(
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
            self.motion.move_to(
                robot_name,
                retreat,
                orientation,
                width_m=0.08,
                phase=f"{robot_name}_{label}_retreat",
                timeout=100,
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.50,
            )
        except ExpertFailure as error:
            current = self.env.world.robots[robot_name].ee_pose_wxyz()[:3]
            if error.code != "TRACKING_TIMEOUT" or not self.env._success() or float(current[2]) < 0.18:
                raise
            self.context.reason(
                f"{robot_name}_{label}_retreat_safe_branch",
                (
                    "the commanded retreat branch diverged, but the released payload is seated "
                    "and the wrist is clear"
                ),
                actual_position=current.round(4).tolist(),
            )
        self.motion.set_gripper_force_scale(robot_name, 1.0)
        # Settle through four ordinary 20 Hz control ticks so dataset
        # recorders observe every state transition.  Direct physics stepping
        # here used to create an unlabelled 48-step gap in a recorded trace.
        self.motion.hold_width(
            robot_name,
            0.08,
            phase=f"{robot_name}_{label}_settle",
            steps=4,
            gripper_only=True,
        )

    def _ensure_physical_release(self, robot_name: str, position: np.ndarray, *, label: str) -> None:
        """Verify and, if needed, free open finger pads from a supported cube."""
        if self.context.task is None:  # pragma: no cover - internal invariant
            raise RuntimeError("task not initialized")
        release_evidence = self.env.grasps.update(robot_name, self.context.task.object_name)
        if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
            # A compliant descent may stop a few millimetres above support.
            # Unload the cube onto the support before trying to slide the pads
            # clear; the usual placement tolerance alone is not a release test.
            gap = float(self.context.object_pose()[2] - np.asarray(position)[2])
            if gap > 0.002:
                pose = self.env.world.robots[robot_name].ee_pose_wxyz()
                seated = pose[:3].copy()
                seated[2] -= min(gap - 0.001, 0.025)
                self.motion.move_to(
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
                self.motion.hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_release_support_settle",
                    steps=24,
                    gripper_only=True,
                )
                release_evidence = self.env.grasps.update(robot_name, self.context.task.object_name)
        if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
            # A yawed cube's diagonal can exceed the 80 mm open jaw. Releasing
            # a motor command alone does not prove that the payload is free.
            # While the cube is supported, align the open jaws with its faces
            # before lifting the hand; never ignore the contact in the dock.
            robot = self.env.world.robots[robot_name]
            pose = robot.ee_pose_wxyz()
            obj = self.context.object_pose()
            yaw = self.env.world.p.getEulerFromQuaternion((obj[4], obj[5], obj[6], obj[3]))[2]
            orientations = [self.context.orientation_for(robot_name, yaw + k * math.pi / 2) for k in range(4)]
            feasible = [
                value for value in orientations if robot.solve_ik(pose[:3], value, exhaustive=True).valid
            ]
            if feasible:
                aligned = min(
                    feasible,
                    key=lambda value: float(np.linalg.norm(world_rotation_delta(pose[3:], value))),
                )
                self.context.reason(
                    f"{robot_name}_{label}_release_align",
                    "both open fingers still contact the supported cube; align to its faces before retreat",
                )
                self.motion.move_to(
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
                self.motion.hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_release_settle",
                    steps=12,
                    gripper_only=True,
                )
            release_evidence = self.env.grasps.update(robot_name, self.context.task.object_name)
            if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
                # Distal Panda pad edges can hook the upper cube rim even at
                # the full opening target. With the cube seated on its support,
                # lower the open hand by 15 mm to slide those edges off the rim.
                # This is an ordinary supervised motor move, never a contact
                # exemption, constraint change or object-state reset.
                if float(self.context.object_pose()[2] - position[2]) > 0.010:
                    raise ExpertFailure("PAYLOAD_NOT_SEATED", f"{robot_name}: cannot unhook above support")
                pose = robot.ee_pose_wxyz()
                unhook = pose[:3].copy()
                unhook[2] -= 0.015
                self.motion.move_to(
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
                self.motion.hold_width(
                    robot_name,
                    0.08,
                    phase=f"{robot_name}_{label}_release_unhook_settle",
                    steps=24,
                    gripper_only=True,
                )
                release_evidence = self.env.grasps.update(robot_name, self.context.task.object_name)
                if release_evidence.left_finger_contact and release_evidence.right_finger_contact:
                    raise ExpertFailure(
                        "RELEASE_JAMMED", f"{robot_name}: both open fingers still hold the cube"
                    )
