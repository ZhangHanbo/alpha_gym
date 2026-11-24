"""Closed-loop program rollout and synchronized physical trace recording."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.expert import (
    ClosedLoopDualFrankaExpert,
    ExpertFailure,
    ExpertResult,
)
from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask
from alpha_gym.benchmarks.causal_dual_franka_composition.legacy_schema import ProgramSpec
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import (
    CompositionSceneSpec,
    move_task,
    select_objects,
    semantic_subtask,
    z_id,
)
from alpha_gym.benchmarks.placement import trajectory_placement_valid
from alpha_gym.simulations.pybullet.action import world_rotation_delta
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.runtime_v2 import StepResult

ROLLOUT_RECIPE = "franka_corrective_v8"
ACTION_HORIZON = 16
SAMPLE_STRIDE = 4


def composition_sim_config() -> DualFrankaConfig:
    """Return the frozen simulator configuration used by this dataset."""

    # The source bins intentionally contain three independently randomized
    # blocks. Preserve the frozen 1 micrometre predictive margin (half that
    # during handover), which avoids mesh-discretization false rejects near
    # a neighbouring cube. This is not the default runtime's larger margin.
    # Actual penetration is separately forbidden by every rollout gate.
    return DualFrankaConfig(
        max_control_steps=20_000,
        terminate_on_success=False,
        min_safe_distance_m=0.000001,
        handover_min_safe_distance_m=0.0000005,
    )


@dataclass(frozen=True)
class SegmentRecord:
    segment_index: int
    clause_index: int
    object_id: int
    semantic_object_id: int
    target_id: int
    target_slot: int
    target_position_m: tuple[float, float, float]
    z_id: int
    action_start: int
    action_end: int
    route: str
    subtask_zh: str
    subtask_en: str
    result: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TraceRecorder:
    """Record state[t] -> executed_action[t] -> state[t+1] exactly."""

    def __init__(self, env: CausalDualFrankaEnv) -> None:
        self.env = env
        self.current_expert: ClosedLoopDualFrankaExpert | None = None
        self.manual_phase: str | None = None
        self.segment_index = -1
        self.clause_index = -1
        self.object_id = -1
        self.target_id = -1
        self.target_slot = -1
        self.current_z = -1
        self.requested_actions: list[np.ndarray] = []
        self.executed_actions: list[np.ndarray] = []
        self.requested_contracts: list[str] = []
        self.requested_dims: list[int] = []
        self.executed_contracts: list[str] = []
        self.native_fixed_points: list[bool] = []
        self.realized_motion: list[np.ndarray] = []
        self.contact_metrics: list[list[float]] = []
        self.safety_scales: list[float] = []
        self.safety_code_bits: list[int] = []
        self.semantic_segment_ids: list[int] = []
        self.clause_ids: list[int] = []
        self.object_ids: list[int] = []
        self.target_ids: list[int] = []
        self.z_ids: list[int] = []
        self.phases: list[str] = []
        self.active_arms: list[int] = []
        self.grasp_states: list[np.ndarray] = []
        self.minimum_distances: list[float] = []
        self.joint_servo_steps: list[bool] = []
        self.motor_joint_targets: list[np.ndarray] = []
        self.motor_width_targets: list[np.ndarray] = []
        self.motor_gripper_forces: list[np.ndarray] = []
        self.allowed_contacts: list[list[str]] = []
        self.states: list[dict[str, np.ndarray | int]] = []
        self.segments: list[SegmentRecord] = []
        self.states.append(self._snapshot())
        env.add_step_listener(self._listener)

    def close(self) -> None:
        if self._listener in self.env._step_listeners:
            self.env.remove_step_listener(self._listener)

    def bind_expert(self, expert: ClosedLoopDualFrankaExpert) -> None:
        self.current_expert = expert

    def start_segment(
        self,
        *,
        segment_index: int,
        clause_index: int,
        object_id: int,
        target_id: int,
        target_slot: int,
        z_value: int,
    ) -> int:
        self.segment_index = int(segment_index)
        self.clause_index = int(clause_index)
        self.object_id = int(object_id)
        self.target_id = int(target_id)
        self.target_slot = int(target_slot)
        self.current_z = int(z_value)
        return len(self.executed_actions)

    def finish_segment(
        self,
        *,
        action_start: int,
        scene: CompositionSceneSpec,
        result: ExpertResult,
    ) -> None:
        subtask_zh, subtask_en = semantic_subtask(
            scene,
            self.object_id,
            self.target_id,
        )
        self.segments.append(
            SegmentRecord(
                segment_index=self.segment_index,
                clause_index=self.clause_index,
                object_id=self.object_id,
                semantic_object_id=scene.semantic_object_ids[self.object_id],
                target_id=self.target_id,
                target_slot=self.target_slot,
                target_position_m=result.target_position,
                z_id=self.current_z,
                action_start=action_start,
                action_end=len(self.executed_actions),
                route=result.route,
                subtask_zh=subtask_zh,
                subtask_en=subtask_en,
                result=asdict(result),
            )
        )

    def _phase(self) -> str:
        if self.manual_phase is not None:
            return self.manual_phase
        if self.current_expert is not None:
            return self.current_expert.phase
        return "unlabelled"

    def _listener(self, result: StepResult) -> None:
        supervisor = result.info["supervisor"]
        self.allowed_contacts.append(
            [self.env.supervisor.allowed_contact_object[name] or "" for name in ("left", "right")]
        )
        phase = self._phase()
        next_state = self._snapshot()
        joint_servo = supervisor["action_contract"].startswith("dual_franka_joint_")
        raw_requested = np.asarray(supervisor["requested_action"], dtype=np.float64)
        requested = np.zeros(18, dtype=np.float64)
        requested[: len(raw_requested)] = raw_requested
        # Actuator inputs are labels. Measured Cartesian motion is observation only.
        executed = np.asarray(supervisor["motor_command"], dtype=np.float64)
        previous_pose = np.asarray(self.states[-1]["ee_pose_wxyz"])
        next_pose = np.asarray(next_state["ee_pose_wxyz"])
        realized = np.zeros(14, dtype=np.float64)
        for arm_index, offset in enumerate((0, 7)):
            realized[offset : offset + 3] = next_pose[arm_index, :3] - previous_pose[arm_index, :3]
            realized[offset + 3 : offset + 6] = world_rotation_delta(
                previous_pose[arm_index, 3:], next_pose[arm_index, 3:]
            )
            realized[offset + 6] = np.asarray(next_state["gripper_width_m"])[arm_index]
        self.requested_actions.append(requested)
        self.requested_dims.append(len(raw_requested))
        self.requested_contracts.append(supervisor["action_contract"])
        self.executed_actions.append(executed)
        self.executed_contracts.append(supervisor["motor_contract"])
        self.native_fixed_points.append(supervisor["native_fixed_point_verified"] is True)
        self.realized_motion.append(realized)
        metrics = supervisor["contact_metrics"]
        self.contact_metrics.append(
            [
                metrics[k]
                for k in (
                    "minimum_all_contact_distance_m",
                    "minimum_allowed_contact_distance_m",
                    "minimum_forbidden_distance_m",
                    "violating_physics_steps",
                )
            ]
        )
        self.safety_scales.append(float(supervisor["executed_scale"]))
        codes = {event["code"] for event in supervisor["safety_events"]}
        self.safety_code_bits.append(
            int("ACTION_SCALED" in codes)
            | (int("SAFETY_REJECT" in codes) << 1)
            | (int(bool(codes - {"ACTION_SCALED", "SAFETY_REJECT"})) << 2)
        )
        self.semantic_segment_ids.append(self.segment_index)
        self.clause_ids.append(self.clause_index)
        self.object_ids.append(self.object_id)
        self.target_ids.append(self.target_id)
        self.z_ids.append(self.current_z)
        self.phases.append(phase)
        self.active_arms.append(0 if phase.startswith("left") else 1 if phase.startswith("right") else 2)
        grasp = result.info.get("grasp", {})
        state_codes = {"EMPTY": 0, "CANDIDATE": 1, "STABLE": 2, "LOST": 3}
        self.grasp_states.append(
            np.asarray(
                [
                    state_codes.get(grasp.get(name, {}).get("state", "EMPTY"), -1)
                    for name in ("left", "right")
                ],
                dtype=np.int8,
            )
        )
        self.minimum_distances.append(float(result.info.get("minimum_forbidden_distance_m", 0.0)))
        self.joint_servo_steps.append(joint_servo)
        robots = [self.env.world.robots[name] for name in ("left", "right")]
        self.motor_joint_targets.append(executed.reshape(2, 9)[:, :7].copy())
        self.motor_width_targets.append(np.asarray([r.target_width_m for r in robots]))
        self.motor_gripper_forces.append(
            np.asarray([r.config.gripper_force_n * r.gripper_force_scale for r in robots])
        )
        self.states.append(next_state)

    def _snapshot(self) -> dict[str, np.ndarray | int]:
        arm_qpos = []
        arm_qvel = []
        finger_qpos = []
        finger_qvel = []
        ee_pose = []
        widths = []
        proprio: list[float] = []
        for name in ("left", "right"):
            robot = self.env.world.robots[name]
            robot_state = robot.state()
            arm_qpos.append(robot_state.qpos)
            arm_qvel.append(robot_state.qvel)
            fingers = self.env.world.p.getJointStates(
                robot.body_id, robot.finger_joint_ids, physicsClientId=self.env.world.client
            )
            finger_qpos.append([state[0] for state in fingers])
            finger_qvel.append([state[1] for state in fingers])
            ee_pose.append(robot_state.ee_pose_wxyz)
            widths.append(robot_state.gripper_width_m)
            proprio.extend(float(value) for value in robot_state.qpos)
            proprio.append(float(robot_state.gripper_width_m))
        object_pose = []
        object_velocity = []
        for name in self.env.world.object_names:
            entity_state = self.env.world.entity_state(name)
            object_pose.append(entity_state.pose_wxyz)
            object_velocity.append(
                np.concatenate((entity_state.linear_velocity, entity_state.angular_velocity))
            )
        contacts = self.env.world.contacts()
        contact_summary = np.asarray(
            (
                len(contacts),
                max((contact.normal_force_n for contact in contacts), default=0.0),
                sum(contact.normal_force_n for contact in contacts),
            ),
            dtype=np.float64,
        )
        support, robot_contact = self.env.object_contact_forces()
        return {
            "object_support_force_n": support,
            "object_robot_contact_force_n": robot_contact,
            "arm_qpos": np.asarray(arm_qpos, dtype=np.float64),
            "arm_qvel": np.asarray(arm_qvel, dtype=np.float64),
            "finger_qpos": np.asarray(finger_qpos, dtype=np.float64),
            "finger_qvel": np.asarray(finger_qvel, dtype=np.float64),
            "ee_pose_wxyz": np.asarray(ee_pose, dtype=np.float64),
            "gripper_width_m": np.asarray(widths, dtype=np.float64),
            "proprioception": np.asarray(proprio, dtype=np.float32),
            "object_pose_wxyz": np.asarray(object_pose, dtype=np.float64),
            "object_velocity": np.asarray(object_velocity, dtype=np.float64),
            "contact_summary": contact_summary,
            "physics_step": self.env.world.physics_step,
            "control_step": self.env.world.control_step,
        }

    def arrays(self) -> dict[str, np.ndarray]:
        if len(self.states) != len(self.executed_actions) + 1:
            raise AssertionError("state/action temporal alignment is broken")
        arrays = {key: np.asarray([state[key] for state in self.states]) for key in self.states[0]}
        import json

        task_events = [event for event in self.env.event_log if event["type"] == "task_boundary"]
        arrays["task_boundary_step"] = np.asarray(
            [event["control_step"] for event in task_events], dtype=np.int64
        )
        arrays["task_boundary_json"] = np.asarray(
            [json.dumps(event["task"], sort_keys=True) for event in task_events], dtype=np.str_
        )
        arrays.update(
            {
                "requested_action": np.asarray(self.requested_actions, dtype=np.float64),
                "requested_action_dim": np.asarray(self.requested_dims, dtype=np.int8),
                "requested_action_contract": np.asarray(self.requested_contracts, dtype="<U80"),
                "executed_action_contract": np.asarray(self.executed_contracts, dtype="<U80"),
                "realized_cartesian_motion": np.asarray(self.realized_motion),
                "physical_contact_metrics": np.asarray(self.contact_metrics),
                "executed_action": np.asarray(self.executed_actions, dtype=np.float64),
                "native_command_fixed_point": np.asarray(self.native_fixed_points, dtype=np.bool_),
                "safety_scale": np.asarray(self.safety_scales, dtype=np.float32),
                "safety_code_bits": np.asarray(self.safety_code_bits, dtype=np.uint8),
                "semantic_segment_id": np.asarray(self.semantic_segment_ids, dtype=np.int16),
                "clause_id": np.asarray(self.clause_ids, dtype=np.int8),
                "object_id": np.asarray(self.object_ids, dtype=np.int8),
                "target_id": np.asarray(self.target_ids, dtype=np.int8),
                "z_id": np.asarray(self.z_ids, dtype=np.int16),
                "phase": np.asarray(self.phases, dtype="<U72"),
                "active_arm": np.asarray(self.active_arms, dtype=np.int8),
                "grasp_state": np.asarray(self.grasp_states, dtype=np.int8),
                "minimum_forbidden_distance_m": np.asarray(self.minimum_distances, dtype=np.float32),
                "joint_servo_step": np.asarray(self.joint_servo_steps, dtype=np.bool_),
                "motor_joint_target": np.asarray(self.motor_joint_targets, dtype=np.float64),
                "motor_gripper_width_m": np.asarray(self.motor_width_targets, dtype=np.float64),
                "motor_gripper_force_n": np.asarray(self.motor_gripper_forces, dtype=np.float64),
                "allowed_contact_object": np.asarray(self.allowed_contacts, dtype="<U32"),
            }
        )
        return arrays


def _sample_initial_configuration(env: CausalDualFrankaEnv, *, scene_seed: int) -> dict[str, Any]:
    """Create a task-independent, deterministic, collision-free q-start."""

    rng = np.random.default_rng(np.random.SeedSequence([int(scene_seed), 0x494E4954, 0x4652414E]))
    boundary = bool(rng.random() < 0.30)
    targets: dict[str, np.ndarray] = {}
    for name in ("left", "right"):
        sign = -1.0 if name == "left" else 1.0
        x = sign * float(rng.uniform(0.41, 0.49))
        if boundary:
            y = float(rng.choice((-1.0, 1.0)) * rng.uniform(0.28, 0.36))
        else:
            y = float(rng.uniform(-0.20, 0.20))
        z = float(rng.uniform(0.30, 0.40))
        quat_xyzw = env.world.p.getQuaternionFromEuler((math.pi, 0.0, 0.0 if name == "left" else math.pi))
        orientation = np.asarray((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]))
        solution = env.world.robots[name].solve_ik(np.asarray((x, y, z)), orientation)
        if not solution.valid:
            raise ExpertFailure(
                "INITIAL_CONFIGURATION_IK",
                f"{name} initial target {(x, y, z)} is invalid: {solution.reason}",
            )
        targets[name] = solution.qpos
    for name, qpos in targets.items():
        env.world.robots[name].reset(qpos, width_m=0.08)
    env.world.step_physics(env.config.physics.settling_steps)
    findings = env.supervisor.collision_findings()
    if findings:
        raise ExpertFailure(
            "INITIAL_CONFIGURATION_COLLISION",
            "; ".join(finding.code for finding in findings[:4]),
        )
    return {
        "boundary": boundary,
        "qpos": {name: targets[name].round(8).tolist() for name in targets},
    }


def _donor_for(env: CausalDualFrankaEnv, task: MoveBlockTask) -> str:
    if task.source_id == 0:
        return "left"
    if task.source_id == 2:
        return "right"
    object_x = float(env.world.entity_state(task.object_name).pose_wxyz[0])
    return "left" if object_x <= 0.0 else "right"


def _non_target_endpoint_clearance(
    env: CausalDualFrankaEnv,
    robot_name: str,
    targets: dict[str, np.ndarray],
    target_object: str,
    *,
    query_distance_m: float = 0.06,
) -> float:
    """Measure conservative hand/arm clearance at a candidate endpoint."""

    with env.supervisor.query_context() as query:
        env.supervisor._set_joint_state(targets)
        robot = query.robots[robot_name]
        minimum = query_distance_m
        for object_name in query.object_names:
            if object_name == target_object:
                continue
            points = query.p.getClosestPoints(
                robot.body_id,
                query.object_body_id(object_name),
                distance=query_distance_m,
                physicsClientId=query.client,
            )
            if points:
                minimum = min(minimum, *(float(point[8]) for point in points))
        return minimum


def _contact_miss_retreat_plan(
    env: CausalDualFrankaEnv,
    robot_name: str,
    contact_targets: dict[str, np.ndarray],
    contact_position: np.ndarray,
    orientation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Check the unchanged 18cm retreat before accepting a miss direction.

    A reachable contact probe near the outer workspace is not sufficient:
    lifting that probe straight upwards can leave the IK solver without a
    valid fixed-orientation successor. Search only the original circle of misses,
    and retain its sampled magnitude and correction budget.
    """
    retreat = contact_position.copy()
    retreat[2] = max(float(retreat[2]) + 0.18, 0.28)
    with env.supervisor.query_context() as query:
        for name, robot in query.robots.items():
            robot.reset(
                contact_targets[name],
                width_m=0.08 if name == robot_name else robot.gripper_width(),
            )
        solution = query.robots[robot_name].solve_ik(retreat, orientation, exhaustive=True)
        if not solution.valid:
            return None
        targets = {**contact_targets, robot_name: solution.qpos}
        safe, _ = env.supervisor.trajectory_is_safe(contact_targets, targets)
        if not safe:
            return None
        return retreat, solution.qpos.copy()


def _inject_corrective_recovery(
    env: CausalDualFrankaEnv,
    expert: ClosedLoopDualFrankaExpert,
    task: MoveBlockTask,
    *,
    recipe_seed: int,
    segment_index: int,
) -> dict[str, Any]:
    """Physically realize the v9 off-path and contact-miss distributions."""

    rng = np.random.default_rng(np.random.SeedSequence([int(recipe_seed), int(segment_index), 0x434F5252]))
    donor = _donor_for(env, task)
    inactive = "right" if donor == "left" else "left"
    # Random initial configurations are task-independent.  As in the legacy
    # corrective generator, first retract the inactive hand so a centre-scene
    # perturbation is not spuriously rejected by the other random start.
    expert.dock(inactive)
    object_pose = env.world.entity_state(task.object_name).pose_wxyz
    _, _, object_yaw = env.world.p.getEulerFromQuaternion(
        (object_pose[4], object_pose[5], object_pose[6], object_pose[3])
    )
    pregrasp = object_pose[:3].copy()
    pregrasp[2] = max(float(object_pose[2]) + 0.17, 0.19)
    nominal_contact = object_pose[:3].copy()
    # Preserve corrective_v9's contact probe height (4 cm above the object
    # centre).  The normal Panda acquisition later uses its separately
    # calibrated 24 mm grasp-frame offset; conflating the two caused a closed
    # miss probe to sweep the cube into the jaw and become an accidental grasp.
    nominal_contact[2] += 0.040
    orientation, _, _, _ = expert._select_grasp_orientation(
        donor,
        float(object_yaw),
        pregrasp,
        nominal_contact,
        include_target_route=not task.requires_handover,
    )
    fraction_index = int(rng.integers(3))
    approach_fraction = (0.25, 0.50, 0.75)[fraction_index]
    approach_magnitude = (0.04, 0.08, 0.12)[fraction_index]
    current = env.world.robots[donor].ee_pose_wxyz()[:3]
    nominal = current + approach_fraction * (pregrasp - current)
    # The legacy spherical gripper could perturb in any direction normal to
    # the nominal approach.  Restricting that circle to world XY makes some
    # 8/12 cm samples unreachable for a joint-limited Panda.  Sample the true
    # normal plane instead: this preserves the exact legacy magnitude and
    # approach fraction while letting the embodiment choose a reachable
    # direction.  The seed-dependent phase keeps the population stochastic.
    approach_direction = pregrasp - current
    approach_direction /= max(float(np.linalg.norm(approach_direction)), 1e-12)
    basis_seed = np.asarray(rng.normal(size=3), dtype=np.float64)
    basis_u = basis_seed - float(np.dot(basis_seed, approach_direction)) * approach_direction
    if float(np.linalg.norm(basis_u)) < 1e-8:
        basis_seed = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        basis_u = basis_seed - float(np.dot(basis_seed, approach_direction)) * approach_direction
    basis_u /= float(np.linalg.norm(basis_u))
    basis_v = np.cross(approach_direction, basis_u)
    candidate_angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)

    # The legacy corrective distribution constrains the translational offset,
    # not the wrist orientation at its turning point.  A single top-down IK
    # branch can lose the whole normal circle near a Panda wrist limit even
    # though the same physical perturbation is reachable through a square-
    # symmetric grasp branch.  Search those equivalent orientations while
    # preserving the exact sampled displacement and final nominal grasp pose.
    def feasible_offsets(
        orientations: list[np.ndarray],
        *,
        minimum_z: float,
        maximum_z: float,
    ) -> list[tuple[float, int, np.ndarray, np.ndarray]]:
        candidates: list[tuple[float, int, np.ndarray, np.ndarray]] = []
        for orientation_index, candidate_orientation in enumerate(orientations):
            for angle in candidate_angles:
                normal = math.cos(float(angle)) * basis_u + math.sin(float(angle)) * basis_v
                candidate = nominal + approach_magnitude * normal
                if not minimum_z <= float(candidate[2]) <= maximum_z:
                    continue
                solution = env.world.robots[donor].solve_ik(candidate, candidate_orientation)
                if solution.valid and solution.joint_margin_rad >= -1e-8:
                    candidates.append(
                        (
                            solution.joint_margin_rad,
                            -orientation_index,
                            candidate,
                            np.asarray(candidate_orientation),
                        )
                    )
        return candidates

    # Preserve the canonical branch whenever it has a feasible perturbation;
    # only invoke the expanded embodiment fallback for an otherwise rejected
    # legacy sample.
    feasible = feasible_offsets([orientation], minimum_z=0.18, maximum_z=0.58)
    if not feasible:
        fallback_orientations = [
            env.world.robots[donor].ee_pose_wxyz()[3:],
            *(
                expert.orientation_for(donor, float(object_yaw) + quarter * math.pi / 2.0)
                for quarter in range(4)
            ),
        ]
        feasible = feasible_offsets(fallback_orientations, minimum_z=0.16, maximum_z=0.60)
    selected_off_path = max(feasible, key=lambda item: item[:2]) if feasible else None
    off_path = selected_off_path[2] if selected_off_path is not None else None
    off_path_orientation = selected_off_path[3] if selected_off_path is not None else None
    if off_path is None:
        raise ExpertFailure(
            "CORRECTIVE_OFF_PATH_UNREACHABLE",
            f"{donor} cannot realize {approach_magnitude:.2f} m off-path perturbation",
        )
    assert off_path_orientation is not None
    expert.phase = "recovery_off_path"
    expert.motion.move_to(
        donor,
        off_path,
        off_path_orientation,
        width_m=0.08,
        phase="recovery_off_path",
        timeout=260,
        # corrective_v9 defines the turning point by its translational
        # displacement in the approach-normal plane.  Wrist orientation is
        # deliberately unconstrained there; the strict 0.10 rad suffix below
        # restores the selected grasp branch before nominal contact.
        orientation_tolerance_rad=math.pi,
        max_translation_step_m=0.006,
        max_rotation_step_rad=0.04,
        fixed_joint_servo=False,
    )
    realized_off_path = env.world.robots[donor].ee_pose_wxyz()[:3].copy()
    expert.motion.hold_width(donor, 0.08, phase="recovery_turning_point", steps=1)
    try:
        expert.motion.move_to(
            donor,
            pregrasp,
            orientation,
            width_m=0.08,
            phase="recovery_corrective_suffix",
            timeout=260,
            position_tolerance_m=0.006,
            orientation_tolerance_rad=0.10,
            fixed_joint_servo=True,
            joint_rate_scale=0.20,
        )
    except ExpertFailure as error:
        if error.code not in {"SAFETY_REJECT", "TRACKING_TIMEOUT"}:
            raise
        correction_high = pregrasp.copy()
        correction_high[2] = max(float(correction_high[2]), 0.30)
        side_sign = -1.0 if donor == "left" else 1.0
        vertical_escape = env.world.robots[donor].ee_pose_wxyz()[:3].copy()
        vertical_escape[2] = max(float(vertical_escape[2]), 0.36)
        for waypoint in (
            vertical_escape,
            np.asarray((side_sign * 0.30, 0.02, 0.40)),
            correction_high,
        ):
            expert.motion.move_to(
                donor,
                waypoint,
                orientation,
                width_m=0.08,
                phase="recovery_corrective_detour",
                timeout=260,
                position_tolerance_m=0.012,
                fallback_position_tolerance_m=0.200,
                orientation_tolerance_rad=math.pi,
                max_translation_step_m=0.008,
                max_rotation_step_rad=0.04,
                fixed_joint_servo=False,
            )
        orientation, _, _, _ = expert._select_grasp_orientation(
            donor,
            float(object_yaw),
            pregrasp,
            nominal_contact,
            include_target_route=not task.requires_handover,
        )
        expert.motion.move_to(
            donor,
            correction_high,
            orientation,
            width_m=0.08,
            phase="recovery_corrective_reorient",
            timeout=260,
            position_tolerance_m=0.012,
            fallback_position_tolerance_m=0.050,
            orientation_tolerance_rad=0.15,
            max_rotation_step_rad=0.035,
            fixed_joint_servo=True,
            joint_rate_scale=0.20,
        )
        expert.motion.move_to(
            donor,
            pregrasp,
            orientation,
            width_m=0.08,
            phase="recovery_corrective_suffix",
            timeout=260,
            position_tolerance_m=0.010,
            fallback_position_tolerance_m=0.100,
            orientation_tolerance_rad=0.10,
            max_translation_step_m=0.006,
            max_rotation_step_rad=0.04,
            fixed_joint_servo=False,
        )
    bridge = pregrasp.copy()
    bridge[2] -= 0.010
    expert.motion.move_to(
        donor,
        bridge,
        orientation,
        width_m=0.08,
        phase="approach_nominal_bridge",
        timeout=80,
        position_tolerance_m=0.010,
        fallback_position_tolerance_m=0.100,
        orientation_tolerance_rad=0.10,
    )

    contact_magnitude = (0.02, 0.04, 0.06)[int(rng.integers(3))]
    failed_close = contact_magnitude >= 0.04
    contact = nominal_contact
    other_positions = np.asarray(
        [
            env.world.entity_state(name).pose_wxyz[:3]
            for name in env.world.object_names
            if name != task.object_name
        ]
    )
    contact_angles = float(rng.uniform(-math.pi, math.pi)) + np.linspace(
        0.0, 2.0 * math.pi, 96, endpoint=False
    )
    candidates = np.asarray(
        [
            contact + contact_magnitude * np.asarray((math.cos(angle), math.sin(angle), 0.0))
            for angle in contact_angles
        ]
    )
    if contact_magnitude <= 0.02:
        candidates[:, 2] += 0.120
    elif contact_magnitude <= 0.04:
        candidates[:, 2] += 0.120
    else:
        candidates[:, 2] += 0.080
    clearances = np.min(
        np.linalg.norm(candidates[:, None, :] - other_positions[None, :, :], axis=2),
        axis=1,
    )
    rotation = np.asarray(
        env.world.p.getMatrixFromQuaternion((orientation[1], orientation[2], orientation[3], orientation[0])),
        dtype=np.float64,
    ).reshape(3, 3)
    opening_xy = rotation[:2, 1]
    opening_xy /= max(float(np.linalg.norm(opening_xy)), 1e-12)
    env.set_allowed_contact(donor, True)
    contact_start_targets = {name: instance.arm_qpos() for name, instance in env.world.robots.items()}
    reachable_candidates: list[tuple[float, float, float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    for clearance, candidate in zip(clearances, candidates, strict=True):
        solution = env.world.robots[donor].solve_ik(candidate, orientation)
        if solution.valid and solution.joint_margin_rad >= -1e-8:
            contact_targets = {name: value.copy() for name, value in contact_start_targets.items()}
            contact_targets[donor] = solution.qpos
            robust_clearance = _non_target_endpoint_clearance(
                env,
                donor,
                contact_targets,
                task.object_name,
            )
            if robust_clearance < 0.001:
                continue
            retreat_plan = _contact_miss_retreat_plan(env, donor, contact_targets, candidate, orientation)
            if retreat_plan is None:
                continue
            miss_direction = candidate[:2] - contact[:2]
            miss_direction /= max(float(np.linalg.norm(miss_direction)), 1e-12)
            # For the 4/6 cm failed-close cases, a miss along the opening axis
            # puts the cube outside a closed jaw and guarantees unilateral or
            # empty contact.  The jaw is narrowed above the scene before the
            # descent, so this does not sweep an open finger through the cube.
            # The 2 cm case has no close command and instead favours clearance.
            opening_alignment = abs(float(np.dot(miss_direction, opening_xy)))
            reachable_candidates.append(
                (
                    opening_alignment if failed_close else -opening_alignment,
                    robust_clearance,
                    float(clearance),
                    solution.joint_margin_rad,
                    candidate,
                    retreat_plan[0],
                    retreat_plan[1],
                )
            )
    if not reachable_candidates:
        raise ExpertFailure(
            "CORRECTIVE_CONTACT_MISS_UNREACHABLE",
            f"{donor} cannot realize {contact_magnitude:.2f} m contact miss",
        )
    if failed_close:
        # Offset across the finger length rather than along the closing axis.
        # The 4 cm case is also lifted above the thick pad envelope so the
        # near finger cannot push the largest cube into an accidental pinch.
        selected_candidate = max(
            reachable_candidates,
            key=lambda item: (-item[0], item[1], item[2], item[3]),
        )
    else:
        selected_candidate = max(
            reachable_candidates,
            key=lambda item: (item[1], -item[0], item[2], item[3]),
        )
    missed_contact, retreat, retreat_qpos = selected_candidate[4:]
    approach_width = 0.0 if failed_close else 0.08
    if failed_close:
        expert.motion.hold_width(
            donor,
            approach_width,
            phase="recovery_failed_close_prepare",
            steps=14,
        )
    expert.motion.move_to(
        donor,
        missed_contact,
        orientation,
        width_m=approach_width,
        phase="recovery_contact_miss",
        timeout=220,
        position_tolerance_m=0.006,
        fallback_position_tolerance_m=max(0.012, contact_magnitude + 0.005),
        orientation_tolerance_rad=0.25,
        max_translation_step_m=0.004,
        fixed_joint_servo=True,
        joint_rate_scale=0.20,
    )
    realized_missed_contact = env.world.robots[donor].ee_pose_wxyz()[:3].copy()
    if failed_close:
        expert.motion.hold_width(donor, 0.0, phase="recovery_failed_close", steps=1)
        evidence = env.grasps.update(donor, task.object_name)
        if evidence.state == "STABLE":
            raise ExpertFailure(
                "RECOVERY_UNEXPECTED_GRASP",
                f"{contact_magnitude:.2f} m contact miss produced stable grasp",
            )
        expert.motion.hold_width(donor, 0.08, phase="recovery_reopen", steps=18)
    expert.motion.move_to(
        donor,
        retreat,
        orientation,
        width_m=0.08,
        phase="recovery_contact_retreat",
        timeout=160,
        position_tolerance_m=0.015,
        fallback_position_tolerance_m=0.200,
        orientation_tolerance_rad=0.30,
        fixed_joint_servo=True,
        joint_goal_qpos=retreat_qpos,
        synchronize_joints=True,
    )
    expert.motion.move_to(
        donor,
        pregrasp,
        orientation,
        width_m=0.08,
        phase="recovery_contact_correct",
        timeout=260,
        position_tolerance_m=0.010,
        fallback_position_tolerance_m=0.080,
        orientation_tolerance_rad=0.15,
        max_translation_step_m=0.006,
        fixed_joint_servo=True,
        joint_rate_scale=0.20,
    )
    env.set_allowed_contact(donor, False)
    return {
        "approach_fraction": approach_fraction,
        "approach_magnitude_m": approach_magnitude,
        "contact_magnitude_m": contact_magnitude,
        "failed_close": failed_close,
        "donor": donor,
        "nominal_approach_point": nominal.tolist(),
        "requested_off_path_point": off_path.tolist(),
        "realized_off_path_point": realized_off_path.tolist(),
        "realized_approach_offset_m": float(np.linalg.norm(realized_off_path - nominal)),
        "nominal_contact_point": contact.tolist(),
        "requested_missed_contact_point": missed_contact.tolist(),
        "realized_missed_contact_point": realized_missed_contact.tolist(),
        "realized_contact_xy_offset_m": float(np.linalg.norm(realized_missed_contact[:2] - contact[:2])),
        "requested_retreat_point": retreat.tolist(),
        "retreat_endpoint_and_path_prevalidated": True,
    }


def _return_to_home(
    env: CausalDualFrankaEnv,
    recorder: TraceRecorder,
    *,
    timeout_per_arm: int = 220,
) -> None:
    recorder.manual_phase = "segment_return_home"
    try:
        if recorder.current_expert is None:  # pragma: no cover - caller invariant
            raise RuntimeError("return-home requires a bound expert")
        # A pair of mirrored Cartesian docks is the canonical inter-segment
        # home.  Driving both joint-space home vectors sequentially can sweep
        # the second elbow through the already-homed peer even though both end
        # configurations are collision-free.
        recorder.current_expert.dock("left")
        recorder.current_expert.dock("right")
    finally:
        recorder.manual_phase = None


@dataclass(frozen=True)
class ProgramRollout:
    arrays: dict[str, np.ndarray]
    segments: tuple[SegmentRecord, ...]
    initial_configuration: dict[str, Any]
    selected_objects: tuple[tuple[int, ...], ...]
    success: bool
    final_targets: dict[int, int]
    max_unrequested_displacement_m: float
    minimum_forbidden_distance_m: float
    corrective_records: tuple[dict[str, Any], ...] = ()
    rollout_recipe: str = ROLLOUT_RECIPE
    corrective_seed: int | None = None


def generate_program_rollout(
    scene: CompositionSceneSpec,
    program: ProgramSpec,
    *,
    expert_seed: int,
    recipe: str = ROLLOUT_RECIPE,
    corrective_seed: int | None = None,
) -> ProgramRollout:
    """Run a complete ProgramSpec with physical direct/table-relay routes."""

    if recipe not in {"franka_nominal_v1", ROLLOUT_RECIPE}:
        raise ValueError(f"unsupported rollout recipe {recipe!r}")
    config = composition_sim_config()
    runtime_scene = scene.runtime_scene
    with CausalDualFrankaEnv(scene=runtime_scene, config=config) as env:
        env.reset()
        if recipe == ROLLOUT_RECIPE:
            initial_configuration = _sample_initial_configuration(
                env,
                scene_seed=scene.seed,
            )
        else:
            initial_configuration = {
                "boundary": False,
                "qpos": {
                    name: env.world.robots[name].arm_qpos().round(8).tolist() for name in env.robot_names
                },
            }
        initial_objects = {
            name: env.world.entity_state(name).pose_wxyz.copy() for name in env.world.object_names
        }
        recorder = TraceRecorder(env)
        selections = select_objects(scene, program, expert_seed=expert_seed)
        corrective_records: list[dict[str, Any]] = []
        final_targets: dict[int, int] = {}
        final_target_positions: dict[int, np.ndarray] = {}
        target_slot_counts = {0: 0, 1: 0, 2: 0}
        segment_index = 0
        try:
            for clause_index, (clause, object_ids) in enumerate(
                zip(program.clauses, selections, strict=True)
            ):
                for object_id in object_ids:
                    target_slot = target_slot_counts[int(clause.target)]
                    task = move_task(
                        scene,
                        object_id,
                        clause.target,
                        target_slot=target_slot,
                    )
                    target_slot_counts[int(clause.target)] += 1
                    env.begin_segment(task)
                    action_start = recorder.start_segment(
                        segment_index=segment_index,
                        clause_index=clause_index,
                        object_id=object_id,
                        target_id=clause.target,
                        target_slot=target_slot,
                        z_value=z_id(scene, object_id, clause.target),
                    )
                    expert = ClosedLoopDualFrankaExpert(
                        env,
                        handover_strategy="table",
                    )
                    expert.task = task
                    env.set_task(task)
                    recorder.bind_expert(expert)
                    if recipe == ROLLOUT_RECIPE:
                        corrective = _inject_corrective_recovery(
                            env,
                            expert,
                            task,
                            recipe_seed=(expert_seed if corrective_seed is None else int(corrective_seed)),
                            segment_index=segment_index,
                        )
                        corrective_records.append({"segment_index": segment_index, **corrective})
                    result = expert.run(task)
                    if not result.success:
                        raise ExpertFailure(
                            result.failure_code or "EXPERT_FAILURE",
                            f"segment {segment_index}: {result.reasoning[-1].decision}",
                        )
                    _return_to_home(env, recorder)
                    if not env._success():
                        raise ExpertFailure(
                            "POST_HOME_TARGET_LOST",
                            f"segment {segment_index} target moved during return-home",
                        )
                    collateral = env.collateral_motion()
                    if max(collateral.values(), default=0.0) > 0.015:
                        raise ExpertFailure(
                            "POST_HOME_COLLATERAL",
                            f"segment {segment_index} collateral={max(collateral.values()):.4f}",
                        )
                    recorder.finish_segment(
                        action_start=action_start,
                        scene=scene,
                        result=result,
                    )
                    final_targets[object_id] = int(clause.target)
                    final_target_positions[object_id] = task.target_position.copy()
                    segment_index += 1
            arrays = recorder.arrays()
        finally:
            recorder.close()

        for object_id in final_targets:
            if not trajectory_placement_valid(
                arrays,
                object_id=object_id,
                end_index=len(arrays["object_pose_wxyz"]) - 1,
                half_extent_m=scene.half_extents_m[object_id],
                target=final_target_positions[object_id],
                xy_tolerance_m=0.10,
                criteria=env.placement.criteria,
            ):
                raise ExpertFailure(
                    "PROGRAM_PREDICATE_FAILED", f"object {object_id} is not released and stable at its target"
                )
        unrequested = set(range(len(scene.legacy_colors))) - set(final_targets)
        max_unrequested = max(
            (
                float(
                    np.linalg.norm(
                        env.world.entity_state(f"block_{object_id}").pose_wxyz[:3]
                        - initial_objects[f"block_{object_id}"][:3]
                    )
                )
                for object_id in unrequested
            ),
            default=0.0,
        )
        if max_unrequested > 0.015:
            raise ExpertFailure(
                "PROGRAM_COLLATERAL",
                f"maximum unrequested displacement {max_unrequested:.4f} m",
            )
        return ProgramRollout(
            arrays=arrays,
            segments=tuple(recorder.segments),
            initial_configuration=initial_configuration,
            selected_objects=selections,
            success=True,
            final_targets=final_targets,
            max_unrequested_displacement_m=max_unrequested,
            minimum_forbidden_distance_m=env.minimum_forbidden_distance_m,
            corrective_records=tuple(corrective_records),
            rollout_recipe=recipe,
            corrective_seed=(int(expert_seed) if corrective_seed is None else int(corrective_seed)),
        )


__all__ = [
    "ACTION_HORIZON",
    "ROLLOUT_RECIPE",
    "SAMPLE_STRIDE",
    "composition_sim_config",
    "ProgramRollout",
    "SegmentRecord",
    "TraceRecorder",
    "generate_program_rollout",
]
