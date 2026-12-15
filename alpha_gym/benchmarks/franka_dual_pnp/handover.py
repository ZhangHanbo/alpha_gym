"""Physical handover primitives, separated from task selection and actuation."""

from __future__ import annotations

import math

import numpy as np

from alpha_gym.simulations.pybullet.action import (
    quat_multiply_wxyz,
    rotvec_to_quat_wxyz,
    world_rotation_delta,
)

from .env import FrankaDualPnPEnv
from .errors import ExpertFailure
from .manipulation import ManipulationContext, opposing_grasp
from .motion import PoseMotionController


class AirHandoverController:
    HANDOVER_RECEIVER_DEPTH_M = 0.014
    HANDOVER_CENTER_Z_M = 0.42

    def __init__(self, env: FrankaDualPnPEnv, motion: PoseMotionController, context: ManipulationContext):
        self.env, self.motion, self.context = env, motion, context

    def _receiver_approach_width(self, receiver, orientation, tool_axis) -> float:
        """Screen the actual Panda collision mesh before inserting open pads."""
        task = self.context.task
        assert task is not None
        position = self.context.object_pose()[:3] - self.HANDOVER_RECEIVER_DEPTH_M * tool_axis
        with self.env.supervisor.query_context() as query:
            robot = query.robots[receiver]
            donor = query.robots["left" if receiver == "right" else "right"]
            object_id = query.object_body_id(task.object_name)
            solution = robot.solve_ik(position, orientation, exhaustive=True)
            p = query.p
            for joint, value in zip(robot.arm_joint_ids, solution.qpos, strict=True):
                p.resetJointState(robot.body_id, joint, value, physicsClientId=query.client)
            object_width = 2.0 * self.env.scene.half_extents_m[task.physical_object_id]
            for width in np.arange(object_width + 0.004, 0.0751, 0.001):
                for joint in robot.finger_joint_ids:
                    p.resetJointState(robot.body_id, joint, width / 2, physicsClientId=query.client)
                points = p.getClosestPoints(
                    robot.body_id, object_id, distance=0.02, physicsClientId=query.client
                )
                gap = min(
                    (float(point[8]) for point in points if int(point[3]) in robot.fingertip_link_ids),
                    default=0.02,
                )
                peer = p.getClosestPoints(
                    robot.body_id,
                    donor.body_id,
                    distance=self.env.config.handover_min_safe_distance_m,
                    physicsClientId=query.client,
                )
                if gap >= 0.001 and not peer:
                    return float(width)
        raise ExpertFailure("HANDOVER_APPROACH_UNAVAILABLE", "no open-pad aperture clears the cube and donor")

    def _receiver_face_orientation(self, receiver: str) -> tuple[np.ndarray, np.ndarray]:
        """Align the receiver opening with the nearest observed cube face."""

        object_quaternion = self.context.object_pose()[3:]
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
        donor = "right" if receiver == "left" else "left"
        donor_quaternion = self.env.world.robots[donor].ee_pose_wxyz()[3:]
        donor_rotation = np.asarray(
            self.env.world.p.getMatrixFromQuaternion(
                (
                    donor_quaternion[1],
                    donor_quaternion[2],
                    donor_quaternion[3],
                    donor_quaternion[0],
                )
            ),
            dtype=np.float64,
        ).reshape(3, 3)
        donor_opening = donor_rotation[:, 1]
        object_position = self.context.object_pose()[:3]
        robot = self.env.world.robots[receiver]
        candidates = []
        for index in range(3):
            face_axis = object_rotation[:, index].copy()
            face_axis /= np.linalg.norm(face_axis)
            horizontal = math.sqrt(max(0.0, 1.0 - float(face_axis[2]) ** 2))
            if horizontal < 0.15 or abs(float(np.dot(face_axis, donor_opening))) > 0.75:
                continue
            # Both signs describe the same physical face pair, but differ by
            # a half turn of the receiver wrist. Search both native IK branches
            # instead of replacing an unreachable face grasp with an oblique
            # interpolation that can only touch one corner.
            for sign in (1.0, -1.0):
                opening = sign * face_axis
                down = np.asarray((0.0, 0.0, -1.0))
                candidate_tool = down - float(np.dot(down, opening)) * opening
                candidate_tool /= np.linalg.norm(candidate_tool)
                x_axis = np.cross(opening, candidate_tool)
                x_axis /= np.linalg.norm(x_axis)
                rotation = np.column_stack((x_axis, opening, candidate_tool))
                pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
                roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
                yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
                orientation = self.context.orientation_from_euler(roll, pitch, yaw)
                final_solution = robot.solve_ik(
                    object_position - self.HANDOVER_RECEIVER_DEPTH_M * candidate_tool,
                    orientation,
                    exhaustive=True,
                )
                entries = [
                    (
                        depth,
                        robot.solve_ik(
                            object_position - depth * candidate_tool, orientation, exhaustive=True
                        ),
                    )
                    for depth in (0.06, 0.05, 0.04, 0.03)
                ]
                valid_entries = [(depth, solution) for depth, solution in entries if solution.valid]
                entry_depth, entry_solution = max(valid_entries or entries, key=lambda item: item[0])
                solutions = [entry_solution, final_solution]
                candidates.append(
                    (
                        (
                            all(solution.valid for solution in solutions),
                            horizontal,
                            -float(np.linalg.norm(world_rotation_delta(current_quaternion, orientation))),
                            min(solution.joint_margin_rad for solution in solutions),
                        ),
                        orientation,
                        candidate_tool,
                        entry_depth,
                    )
                )
        if not candidates:  # pragma: no cover - cube rotations are orthonormal
            raise ExpertFailure("HANDOVER_FACE_UNAVAILABLE", "no horizontal object face")
        score, orientation, tool_axis, self.receiver_entry_depth_m = max(candidates, key=lambda item: item[0])
        if not score[0]:
            raise ExpertFailure("HANDOVER_FACE_UNAVAILABLE", "no reachable orthogonal face grasp")
        return orientation, tool_axis

    def transfer(self, donor: str, receiver: str) -> None:
        """Transfer the load between two physical grippers in free space.

        The donor first turns the cube into a side grasp so that the receiver
        can acquire an orthogonal pair of faces from above.  Both grasp
        trackers must report bilateral contact before the donor is unloaded;
        the receiver must retain that evidence after the donor withdraws.
        """

        if self.context.task is None:  # pragma: no cover
            raise RuntimeError("task not initialized")
        if {donor, receiver} != {"left", "right"}:
            raise ValueError("handover requires the left and right Panda")

        # Keep enough actuator force to retain bilateral contact while the
        # aperture feedback bounds position preload during reorientation.
        self.motion.set_gripper_force_scale(donor, 2.0)
        donor_sign = -1.0 if donor == "left" else 1.0
        canonical_position = np.asarray((donor_sign * 0.12, -0.15, 0.45))
        current_top = self.env.world.robots[donor].ee_pose_wxyz()[3:]
        canonical_top = self.context.orientation_for(donor, 0.0)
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
                orientation = self.context.orientation_for(donor, quarter_turns * math.pi / 2.0)
                solution = self.env.world.robots[donor].solve_ik(canonical_position, orientation)
                rotation_travel = float(np.linalg.norm(world_rotation_delta(current_top, orientation)))
                canonical_candidates.append(
                    (solution.valid, -rotation_travel, solution.joint_margin_rad, orientation)
                )
            _, _, _, canonical_top = max(canonical_candidates, key=lambda item: item[:3])
        self.motion.move_to(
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
        primary_side_orientation = self.context.orientation_from_euler(
            0.0,
            donor_sign * math.pi / 2.0,
            math.pi,
        )
        alternate_side_orientation = self.context.orientation_from_euler(
            0.0,
            donor_sign * -math.pi / 2.0,
            0.0,
        )
        waypoints = (
            (0.25, (donor_sign * 0.08, -0.20, 0.47)),
            (0.50, (donor_sign * 0.04, -0.25, 0.47)),
            (0.75, (0.0, -0.30, 0.46)),
            (1.00, (-donor_sign * 0.05, -0.35, self.HANDOVER_CENTER_Z_M)),
        )
        side_candidates = []
        robot = self.env.world.robots[donor]
        p, client = self.env.world.p, self.env.world.client
        object_pose = self.context.object_pose()
        pose = robot.ee_pose_wxyz()
        inverse = p.invertTransform(pose[:3], np.r_[pose[4:], pose[3]])
        local_object = p.multiplyTransforms(*inverse, object_pose[:3], np.r_[object_pose[4:], object_pose[3]])
        for branch, orientation in (
            ("negative_opening_axis", primary_side_orientation),
            ("positive_opening_axis", alternate_side_orientation),
        ):
            solutions, safe, travel = [], True, 0.0
            delta = world_rotation_delta(current_orientation, orientation)
            with self.env.supervisor.query_context() as query:
                robot = query.robots[donor]
                p, client = query.p, query.client
                for fraction, position in waypoints:
                    target_orientation = quat_multiply_wxyz(
                        rotvec_to_quat_wxyz(fraction * delta), current_orientation
                    )
                    solution = robot.solve_ik(np.asarray(position), target_orientation, exhaustive=True)
                    start = {name: instance.arm_qpos() for name, instance in query.robots.items()}
                    target = {**start, donor: solution.qpos}
                    segment_safe, _ = self.env.supervisor.trajectory_is_safe(start, target)
                    safe = safe and segment_safe
                    travel += float(np.linalg.norm(solution.qpos - start[donor]))
                    solutions.append(solution)
                    for joint, value in zip(robot.arm_joint_ids, solution.qpos, strict=True):
                        p.resetJointState(robot.body_id, joint, value, physicsClientId=client)
                    new_pose = robot.ee_pose_wxyz()
                    predicted = p.multiplyTransforms(
                        new_pose[:3], np.r_[new_pose[4:], new_pose[3]], *local_object
                    )
                    p.resetBasePositionAndOrientation(
                        query.object_body_id(self.context.task.object_name),
                        *predicted,
                        physicsClientId=client,
                    )
                valid = all(solution.valid for solution in solutions)
                margin = min(solution.joint_margin_rad for solution in solutions)
                side_candidates.append(
                    ((valid and safe, valid, -travel, margin), branch, orientation, solutions)
                )
        score, side_branch, side_orientation, side_solutions = max(side_candidates, key=lambda item: item[0])
        if not score[0]:
            raise ExpertFailure("HANDOVER_REORIENT_UNAVAILABLE", "no safe continuous donor IK path")
        side_margin = score[3]
        rotation_delta = world_rotation_delta(current_orientation, side_orientation)
        self.context.reason(
            "handover_reorient",
            "rotate the donor through verified high-clearance waypoints into a side grasp",
            donor=donor,
            receiver=receiver,
            handover_center_m=[0.0, -0.35, self.HANDOVER_CENTER_Z_M],
            side_branch=side_branch,
            predicted_joint_margin_rad=round(side_margin, 4),
        )
        for (fraction, position), solution in zip(waypoints, side_solutions, strict=True):
            orientation = quat_multiply_wxyz(
                rotvec_to_quat_wxyz(fraction * rotation_delta),
                current_orientation,
            )
            self.motion.move_to(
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
                joint_goal_qpos=solution.qpos,
                joint_rate_scale=0.25,
            )
            evidence = self.env.grasps.update(donor, self.context.task.object_name)
            if evidence.state != "STABLE":
                # A contact pair may unload transiently at the end of a
                # reorientation. Stop the arm and allow the commanded jaw to
                # settle before requiring sustained bilateral support again.
                self.motion.hold_width(
                    donor, 0.0, phase="handover_reorient_settle", steps=12, gripper_only=True
                )
                evidence = self.env.grasps.update(donor, self.context.task.object_name)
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
        object_quaternion = self.context.object_pose()[3:]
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
        self.context.reason(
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
        self.motion.move_to(
            donor,
            np.asarray((-donor_sign * 0.05, -0.35, self.HANDOVER_CENTER_Z_M), dtype=np.float64),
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
        receiver_top = self.context.orientation_from_euler(math.pi, 0.0, receiver_yaw)
        receiver_orientation = receiver_top
        receiver_waypoints = (
            (receiver_sign * 0.50, -0.20, 0.45),
            (receiver_sign * 0.48, -0.40, 0.50),
            (receiver_sign * 0.32, -0.46, self.HANDOVER_CENTER_Z_M + 0.10),
            (receiver_sign * 0.16, -0.44, self.HANDOVER_CENTER_Z_M + 0.10),
        )
        for position in receiver_waypoints:
            self.motion.move_to(
                receiver,
                np.asarray(position, dtype=np.float64),
                receiver_top,
                width_m=0.08,
                phase="handover_receiver_staging",
                timeout=220,
                orientation_tolerance_rad=0.15,
            )
        receiver_orientation, receiver_tool_axis = self._receiver_face_orientation(receiver)
        self.context.reason(
            "handover_receiver_face_plan",
            "orient the open receiver jaw to the observed load-bearing cube faces before approach",
            receiver=receiver,
        )
        # A wide open jaw sweeps its outer finger into the donor palm before
        # its inner pad reaches the cube. Face alignment permits a 2 mm gap
        # per side without this unnecessary outward sweep.
        approach_width = self._receiver_approach_width(receiver, receiver_orientation, receiver_tool_axis)
        # Acquisition starts force-limited.  With a full-force jaw the first
        # finger to touch can roll the cube about the donor's opening axis
        # before the opposite finger arrives, increasing the projected width
        # enough that bilateral contact becomes impossible.  Ten newtons is
        # ample for this light payload and lets the feedback-centering phase
        # converge without disturbing the donor grasp.
        self.motion.set_gripper_force_scale(receiver, 0.25)
        self.motion.hold_width(
            receiver,
            approach_width,
            phase="handover_receiver_preclose",
            steps=20,
        )
        # The short final approach uses the handover-specific positive
        # clearance and permits only fingertip contact with the selected box.
        object_position = self.context.object_pose()[:3]
        lateral_bias = np.zeros(3)
        # A face-aligned Panda wrist can reach the load while the same wrist
        # orientation higher above it lies outside the arm's workspace. The
        # preceding outside staging waypoints already provide clearance.
        for height_offset, waypoint_tolerance in ((self.receiver_entry_depth_m, 0.010),):
            self.motion.move_to(
                receiver,
                object_position - height_offset * receiver_tool_axis + lateral_bias,
                receiver_orientation,
                width_m=approach_width,
                phase="handover_receiver_descend",
                timeout=180,
                position_tolerance_m=waypoint_tolerance,
                orientation_tolerance_rad=0.15,
                fixed_joint_servo=True,
                exhaustive_ik=True,
                # Keep the wrist aligned during descent. Independent joint
                # saturation sweeps a fingertip through the presented cube.
                synchronize_joints=True,
                joint_rate_scale=0.35,
            )
        self.context.reason(
            "handover_receiver_approach",
            "approach an orthogonal face pair while the donor retains the load",
            observed_object_position=object_position.round(4).tolist(),
            minimum_arm_clearance_m=self.env.config.handover_min_safe_distance_m,
        )
        self.motion.move_to(
            receiver,
            object_position - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis + lateral_bias,
            receiver_orientation,
            width_m=approach_width,
            phase="handover_receiver_approach",
            timeout=180,
            position_tolerance_m=0.004,
            orientation_tolerance_rad=0.15,
            max_translation_step_m=0.001,
            max_rotation_step_rad=0.02,
        )
        donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
        receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        for _ in range(30):
            self.motion.hold_width(receiver, 0.0, phase="handover_receiver_close", steps=1, gripper_only=True)
            donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
            receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
            if donor_evidence.state == "STABLE" and opposing_grasp(receiver_evidence):
                break
        if donor_evidence.state == "STABLE" and not opposing_grasp(receiver_evidence):
            # Enter with a few millimetres of lateral bias so the open finger
            # clears the donor palm.  Once that near finger has closed inward,
            # the collision envelope shrinks and the wrist can be re-centred
            # on the observed cube without any interpenetration.
            receiver_orientation, receiver_tool_axis = self._receiver_face_orientation(receiver)
            centered_object = self.context.object_pose()[:3]
            current_width = self.env.world.robots[receiver].gripper_width()
            self.context.reason(
                "handover_receiver_center",
                "re-center after the near finger retracts, then acquire the opposite face",
                observed_object_position=centered_object.round(4).tolist(),
                current_gripper_width_m=round(current_width, 4),
            )
            self.motion.move_to(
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
                self.motion.hold_width(
                    receiver, 0.0, phase="handover_receiver_close", steps=1, gripper_only=True
                )
                donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
                receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
                if donor_evidence.state == "STABLE" and opposing_grasp(receiver_evidence):
                    break
        for _ in range(3):
            if donor_evidence.state == "STABLE" and opposing_grasp(receiver_evidence):
                break
            # Use the re-observed face selected at the first unilateral
            # contact.  Re-solving to a different cube face on every tiny
            # correction can switch IK branches while the hands are close.
            correction = self.context.object_pose()[:3] - self.HANDOVER_RECEIVER_DEPTH_M * receiver_tool_axis
            try:
                self.motion.move_to(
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
            self.motion.hold_width(
                receiver, 0.0, phase="handover_receiver_feedback_close", steps=25, gripper_only=True
            )
            donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
            receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        if donor_evidence.state == "STABLE" and not opposing_grasp(receiver_evidence):
            # Recover from an edge-first acquisition instead of declaring a
            # terminal failure.  The donor still owns the load, so it is safe
            # to open and retreat the receiver, re-observe the now-settled
            # cube face, and make one fresh low-force approach.
            self.context.reason(
                "handover_receiver_retry",
                "unilateral contact persisted; retreat, re-observe, and retry the physical acquisition",
                receiver_state=receiver_evidence.state,
            )
            self.motion.hold_width(receiver, 0.075, phase="handover_receiver_retry_open", steps=20)
            retry_pose = self.env.world.robots[receiver].ee_pose_wxyz()
            retry_clear = retry_pose[:3] + np.asarray((0.0, 0.0, 0.10))
            self.motion.move_to(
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
            retry_object = self.context.object_pose()[:3]
            self.motion.move_to(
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
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.18,
                max_translation_step_m=0.003,
                fixed_joint_servo=True,
                joint_rate_scale=0.25,
            )
            for _ in range(80):
                self.motion.hold_width(
                    receiver, 0.0, phase="handover_receiver_retry_close", steps=1, gripper_only=True
                )
                donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
                receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
                if donor_evidence.state == "STABLE" and opposing_grasp(receiver_evidence):
                    break
        if donor_evidence.state != "STABLE" or not opposing_grasp(receiver_evidence):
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
        self.motion.set_gripper_force_scale(receiver, 0.5)
        self.motion.hold_width(receiver, 0.0, phase="handover_dual_settle", steps=20, gripper_only=True)
        donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
        receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        if donor_evidence.state != "STABLE" or not opposing_grasp(receiver_evidence):
            self.motion.hold_width(
                receiver, 0.0, phase="handover_dual_contact_settle", steps=12, gripper_only=True
            )
            donor_evidence = self.env.grasps.update(donor, self.context.task.object_name)
            receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        if donor_evidence.state != "STABLE" or not opposing_grasp(receiver_evidence):
            raise ExpertFailure(
                "HANDOVER_DUAL_CONTACT_MISSING",
                "dual-contact settle failed: "
                f"donor={donor_evidence.state}, receiver={receiver_evidence.state}",
            )
        self.context.reason(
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
        self.motion.set_gripper_force_scale(receiver, 0.25)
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
            self.motion.set_gripper_force_scale(donor, donor_force_scale)
            self.motion.set_gripper_force_scale(receiver, receiver_force_scale)
            self.motion.hold_width(
                donor,
                donor_contact_width,
                phase="handover_donor_load_shed",
                steps=4,
                gripper_only=True,
            )
        # Withdraw along the donor tool axis before opening.  With the jaw
        # force-neutral, the pads slide off the cube while the receiver carries
        # the load; opening in-place would inject a lateral impulse through the
        # orthogonal grippers.
        donor_pose = self.env.world.robots[donor].ee_pose_wxyz()
        # The clamp has been unloaded; give the opening servo enough force to
        # overcome static pad friction before the arm slides away.
        self.motion.set_gripper_force_scale(donor, 0.5)
        self.motion.hold_width(donor, 0.08, phase="handover_donor_force_release", steps=25, gripper_only=True)
        donor_pose = self.env.world.robots[donor].ee_pose_wxyz()
        donor_quaternion = donor_pose[3:]
        donor_rotation = np.asarray(
            self.env.world.p.getMatrixFromQuaternion((*donor_quaternion[1:], donor_quaternion[0]))
        ).reshape(3, 3)
        donor_release_width = donor_robot.gripper_width()
        self.motion.set_gripper_force_scale(receiver, 0.5)
        # Clear the donor wrist as well as both finger pads before asking the
        # receiver to re-centre.  A 45 mm pad-only retreat was sufficient for
        # the larger cubes but left the Panda hands inside the supervisor's
        # positive arm--arm clearance envelope for the smaller 49.6 mm case.
        withdraw = donor_pose[:3] - 0.120 * donor_rotation[:, 2]
        self.motion.move_to(
            donor,
            withdraw,
            donor_pose[3:],
            width_m=donor_release_width,
            phase="handover_donor_withdraw",
            timeout=140,
            position_tolerance_m=0.006,
            orientation_tolerance_rad=0.15,
            max_translation_step_m=0.001,
            max_rotation_step_rad=0.02,
        )
        self.motion.set_gripper_force_scale(donor, 1.0)
        self.motion.hold_width(donor, 0.08, phase="handover_donor_open_clear", steps=15, gripper_only=True)
        receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        if self.context.object_pose()[2] < 0.20:
            raise ExpertFailure("HANDOVER_LOAD_TRANSFER_LOST", "receiver did not retain the airborne load")
        if not opposing_grasp(receiver_evidence):
            # The donor can displace the cube by a few millimetres while its
            # pads slide away.  With the donor now clear, use the observed
            # cube centre to remove that residual jaw asymmetry.
            centered_object = self.context.object_pose()[:3]
            current_width = receiver_robot.gripper_width()
            self.motion.move_to(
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
                fallback_position_tolerance_m=0.020,
                orientation_tolerance_rad=0.15,
                max_translation_step_m=0.001,
                fixed_joint_servo=True,
                joint_rate_scale=0.25,
            )
            self.motion.hold_width(receiver, 0.0, phase="handover_receiver_load_close", steps=45)
            receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        if not opposing_grasp(receiver_evidence) or self.context.object_pose()[2] < 0.20:
            raise ExpertFailure(
                "HANDOVER_LOAD_TRANSFER_FAILED",
                f"receiver={receiver_evidence.state}, object_z={self.context.object_pose()[2]:.3f}",
            )
        self.motion.set_gripper_force_scale(receiver, 0.75)
        self.motion.hold_width(donor, 0.08, phase="handover_donor_open", steps=10)
        self.motion.hold_width(
            receiver,
            receiver_contact_width,
            phase="handover_receiver_settle",
            steps=20,
            gripper_only=True,
        )
        receiver_evidence = self.env.grasps.update(receiver, self.context.task.object_name)
        if not opposing_grasp(receiver_evidence):
            raise ExpertFailure(
                "HANDOVER_RECEIVER_GRASP_LOST",
                f"receiver={receiver_evidence.state}",
            )
        self.context.reason(
            "handover_load_transfer",
            "donor is clear and open; receiver alone retains bilateral load-bearing contact",
            receiver_force_n=round(receiver_evidence.normal_force_n, 3),
            object_height_m=round(float(self.context.object_pose()[2]), 4),
        )
        self.motion.set_gripper_force_scale(donor, 1.0)
        donor_pose = donor_robot.ee_pose_wxyz()
        for index, clear_position in enumerate(
            (donor_pose[:3] + np.asarray((donor_sign * 0.12, 0.0, 0.08)),)
        ):
            self.motion.move_to(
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
        self.context.dock(donor, synchronize_joints=True)
        receiver_pose = self.env.world.robots[receiver].ee_pose_wxyz()
        direct_target_above = self.context.task.target_position.copy()
        direct_target_above[2] += 0.18
        direct_solution = self.env.world.robots[receiver].solve_ik(
            direct_target_above,
            receiver_pose[3:],
        )
        if direct_solution.valid and direct_solution.joint_margin_rad >= 0.03:
            self.context.reason(
                "handover_direct_transfer",
                "the observed receiver grasp has a verified target-workspace IK branch; keep it",
                joint_margin_rad=round(direct_solution.joint_margin_rad, 4),
            )
            return
        object_position = self.context.object_pose()[:3]
        extent = self.env.scene.half_extents_m[self.context.task.physical_object_id]
        stabilize_position = np.asarray((object_position[0], object_position[1], extent))
        self.context.reason(
            "handover_stabilize",
            "place the received load on the central staging patch and regrasp on a target-safe IK branch",
            observed_tilt_rad=round(abs(alignment_angle), 4),
            stabilize_position=stabilize_position.round(4).tolist(),
        )
        self.context.place(receiver, stabilize_position, label="stabilize", retreat_height_m=0.12)
        self.context.pick(
            receiver,
            lift_height_m=0.12,
            grasp_frame_offset_m=0.025,
            include_target_route=True,
            center_staging=True,
        )
