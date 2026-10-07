"""Engineering acceptance suite for the dual-Franka PyBullet runtime."""

from __future__ import annotations

import hashlib
import json
import math
import resource
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert
from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task
from alpha_gym.benchmarks.causal_dual_franka.scene import instruction_for, make_scene_spec
from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT, hold_action
from alpha_gym.simulations.runtime_v2 import ActionCommand


@dataclass(frozen=True)
class ValidationCase:
    name: str
    passed: bool
    metrics: dict[str, Any]
    failure: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    benchmark: str
    profile: str
    cases: tuple[ValidationCase, ...]

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["passed"] = self.passed
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
        return payload


def _case(name: str, function) -> ValidationCase:
    try:
        passed, metrics = function()
        return ValidationCase(name, bool(passed), metrics, None if passed else "threshold_failed")
    except Exception as exc:  # noqa: BLE001 - acceptance must preserve the failure taxonomy
        return ValidationCase(name, False, {}, f"{type(exc).__name__}: {exc}")


def validate_resets(*, count: int = 1_000, seed: int = 11) -> tuple[bool, dict[str, Any]]:
    scene = make_scene_spec(seed)
    max_pose_error = 0.0
    max_zero_command_drift = 0.0
    with CausalDualFrankaEnv(scene=scene) as env:
        reference = env.reset()
        reference_objects = {
            name: state.pose_wxyz.copy() for name, state in reference["debug"]["objects"].items()
        }
        for _ in range(int(count)):
            observation = env.reset()
            for name, state in observation["debug"]["objects"].items():
                max_pose_error = max(
                    max_pose_error,
                    float(np.max(np.abs(state.pose_wxyz - reference_objects[name]))),
                )
            before = {name: robot.ee_pose_wxyz().copy() for name, robot in env.world.robots.items()}
            env.step(hold_action())
            for name, robot in env.world.robots.items():
                max_zero_command_drift = max(
                    max_zero_command_drift,
                    float(np.linalg.norm(robot.ee_pose_wxyz()[:3] - before[name][:3])),
                )
    passed = max_pose_error <= 1e-9 and max_zero_command_drift <= 0.002
    return passed, {
        "resets": int(count),
        "max_pose_error": max_pose_error,
        "max_zero_command_drift_m": max_zero_command_drift,
    }


def validate_workspace(*, grid_size: int = 7, seed: int = 5) -> tuple[bool, dict[str, Any]]:
    scene = make_scene_spec(seed)
    totals = {"left": 0, "right": 0}
    reached = {"left": 0, "right": 0}
    shared = 0
    max_position_error = 0.0
    max_orientation_error = 0.0
    xs = np.linspace(-0.46, 0.46, grid_size)
    ys = np.linspace(-0.34, 0.30, grid_size)
    zs = (0.12, 0.26, 0.42)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        expert = ClosedLoopDualFrankaExpert(env)
        for x in xs:
            for y in ys:
                for z in zs:
                    successes = []
                    for name in env.robot_names:
                        totals[name] += 1
                        orientation = expert.orientation_for(name, 0.0)
                        solution = env.world.robots[name].solve_ik(np.asarray((x, y, z)), orientation)
                        successes.append(solution.valid)
                        if solution.valid:
                            reached[name] += 1
                            max_position_error = max(max_position_error, solution.position_error_m)
                            max_orientation_error = max(max_orientation_error, solution.orientation_error_rad)
                    shared += int(all(successes))
    passed = shared > 0 and reached["left"] > 0 and reached["right"] > 0
    return passed, {
        "grid_points": int(grid_size * grid_size * len(zs)),
        "reachable": reached,
        "shared_reachable": shared,
        "max_fk_position_error_m": max_position_error,
        "max_fk_orientation_error_rad": max_orientation_error,
    }


def validate_tracking(*, seed: int = 6) -> tuple[bool, dict[str, Any]]:
    scene = make_scene_spec(seed)
    errors: list[float] = []
    orientation_errors: list[float] = []
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        expert = ClosedLoopDualFrankaExpert(env)
        targets = {
            "left": ((-0.38, -0.08, 0.42), (-0.20, -0.20, 0.36)),
            "right": ((0.38, -0.08, 0.42), (0.20, -0.20, 0.36)),
        }
        for name in env.robot_names:
            orientation = expert.orientation_for(name, 0.0)
            for index, target in enumerate(targets[name]):
                expert.motion.move_to(
                    name,
                    np.asarray(target),
                    orientation,
                    width_m=0.08,
                    phase=f"tracking_{name}_{index}",
                    position_tolerance_m=0.005,
                    orientation_tolerance_rad=math.radians(3.0),
                )
                pose = env.world.robots[name].ee_pose_wxyz()
                errors.append(float(np.linalg.norm(pose[:3] - target)))
                from alpha_gym.simulations.pybullet.action import world_rotation_delta

                orientation_errors.append(float(np.linalg.norm(world_rotation_delta(pose[3:], orientation))))
    maximum_position = max(errors, default=math.inf)
    maximum_orientation = max(orientation_errors, default=math.inf)
    return maximum_position < 0.005 and maximum_orientation < math.radians(3), {
        "samples": len(errors),
        "max_position_error_m": maximum_position,
        "max_orientation_error_rad": maximum_orientation,
    }


def validate_collision_rejection(*, seed: int = 7) -> tuple[bool, dict[str, Any]]:
    scene = make_scene_spec(seed)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        inward = np.zeros(14)
        inward[[0, 7]] = (0.035, -0.035)
        inward[[6, 13]] = 0.08
        rejected_at = None
        codes: set[str] = set()
        for step in range(30):
            result = env.step(ActionCommand(inward, ACTION_CONTRACT, "world"))
            codes.update(event["code"] for event in result.info["supervisor"]["safety_events"])
            if not result.info["supervisor"]["accepted"]:
                rejected_at = step
                break
        penetrations = [
            contact.distance_m
            for contact in env.world.contacts()
            if {contact.body_a, contact.body_b} == {"left", "right"} and contact.distance_m < -1e-5
        ]
    passed = rejected_at is not None and "ARM_ARM_CLEARANCE" in codes and not penetrations
    return passed, {
        "rejected_at_control_step": rejected_at,
        "safety_codes": sorted(codes),
        "penetrations": len(penetrations),
    }


def validate_grasp_matrix(*, seed: int = 4) -> tuple[bool, dict[str, Any]]:
    scene = make_scene_spec(seed)
    cases: list[dict[str, Any]] = []
    for source in range(3):
        members = [index for index, value in enumerate(scene.initial_sources) if value == source]
        for physical_id in sorted(members, key=lambda index: scene.half_extents_m[index]):
            semantic_id = scene.semantic_object_ids[physical_id]
            instruction = instruction_for(semantic_id, source, source)
            with CausalDualFrankaEnv(scene=scene) as env:
                env.reset()
                result = ClosedLoopDualFrankaExpert(env).run(instruction)
                cases.append(
                    {
                        "source": source,
                        "width_m": 2.0 * scene.half_extents_m[physical_id],
                        "success": result.success,
                        "failure_code": result.failure_code,
                    }
                )
    success_rate = sum(case["success"] for case in cases) / len(cases)
    return success_rate == 1.0, {"cases": cases, "success_rate": success_rate}


def validate_replay(*, seed: int = 12, steps: int = 40) -> tuple[bool, dict[str, Any]]:
    traces = []
    for _ in range(2):
        scene = make_scene_spec(seed)
        with CausalDualFrankaEnv(scene=scene) as env:
            env.reset()
            for index in range(steps):
                action = np.zeros(14)
                action[6] = action[13] = 0.08
                action[2] = 0.002 if index < steps // 2 else -0.002
                env.step(ActionCommand(action, ACTION_CONTRACT, "world"))
            traces.append(
                np.concatenate(
                    [env.world.robots[name].arm_qpos() for name in env.robot_names]
                    + [env.world.entity_state(name).pose_wxyz for name in env.world.object_names]
                )
            )
    maximum_difference = float(np.max(np.abs(traces[0] - traces[1])))
    return maximum_difference <= 1e-10, {
        "steps": int(steps),
        "max_state_difference": maximum_difference,
    }


def validate_cameras(*, seed: int = 2) -> tuple[bool, dict[str, Any]]:
    with CausalDualFrankaEnv(scene=make_scene_spec(seed)) as env:
        env.reset()
        frames = {name: env.render(name) for name in env.world.CAMERA_NAMES}
        signatures = {name: hashlib.sha256(frame.rgb.tobytes()).hexdigest() for name, frame in frames.items()}
        shapes = {name: list(frame.rgb.shape) for name, frame in frames.items()}
        finite = all(
            np.isfinite(frame.intrinsics).all() and np.isfinite(frame.extrinsics_world_from_camera).all()
            for frame in frames.values()
        )
        wrist_contract = {
            name: {
                "portrait": frame.rgb.shape[:2] == (384, 288),
                "black_corners": bool(np.count_nonzero(frame.rgb[[0, 0, -1, -1], [0, -1, 0, -1]]) == 0),
                "nonempty_optical_center": bool(np.count_nonzero(frame.rgb[192, 144]) > 0),
            }
            for name, frame in frames.items()
            if "wrist" in name
        }
    passed = (
        finite
        and len(set(signatures.values())) == len(signatures)
        and all(all(checks.values()) for checks in wrist_contract.values())
    )
    return passed, {
        "shapes": shapes,
        "sha256": signatures,
        "finite_calibration": finite,
        "wrist_fisheye_contract": wrist_contract,
    }


def validate_soak(*, physics_steps: int = 100_000, seed: int = 13) -> tuple[bool, dict[str, Any]]:
    before_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with CausalDualFrankaEnv(scene=make_scene_spec(seed)) as env:
        env.reset()
        chunk = 1_000
        for _ in range(0, int(physics_steps), chunk):
            env.world.step_physics(min(chunk, int(physics_steps) - env.world.physics_step))
        state = env.world.observe()
        values = np.concatenate(
            [state["robots"][name].qpos for name in env.robot_names]
            + [state["objects"][name].pose_wxyz for name in env.world.object_names]
        )
        finite = bool(np.isfinite(values).all())
    after_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_growth_kib = max(0, int(after_rss - before_rss))
    return finite, {
        "physics_steps": int(physics_steps),
        "finite_state": finite,
        "peak_rss_growth_kib": rss_growth_kib,
    }


def validate_handover_smoke(*, seeds: int = 3) -> tuple[bool, dict[str, Any]]:
    """Validate the production contact-only table-relay route."""

    cases = []
    for seed in range(seeds):
        scene = make_scene_spec(seed)
        for direction in ("left_to_right", "right_to_left"):
            with CausalDualFrankaEnv(scene=scene) as env:
                env.reset()
                task = make_cross_table_task(scene, direction=direction)
                result = ClosedLoopDualFrankaExpert(
                    env,
                    handover_strategy="table",
                ).run(task.instruction)
                phases = {event.phase for event in result.reasoning}
                cases.append(
                    {
                        "seed": seed,
                        "direction": direction,
                        "success": result.success,
                        "failure_code": result.failure_code,
                        "relay_complete": "handover_table_relay_complete" in phases,
                        "minimum_forbidden_distance_m": env.minimum_forbidden_distance_m,
                    }
                )
    success_rate = sum(case["success"] for case in cases) / max(1, len(cases))
    passed = bool(
        success_rate >= 0.95
        and all(case["minimum_forbidden_distance_m"] >= -1e-5 for case in cases)
        and all(case["relay_complete"] for case in cases if case["success"])
    )
    return passed, {
        "cases": cases,
        "success_rate": success_rate,
        "minimum_success_rate": 0.95,
    }


def validate_air_handover_examples() -> tuple[bool, dict[str, Any]]:
    """Exercise one deterministic, physical in-air load transfer per direction."""

    cases = []
    for seed, direction in ((0, "left_to_right"), (0, "right_to_left")):
        scene = make_scene_spec(seed)
        with CausalDualFrankaEnv(scene=scene) as env:
            env.reset()
            task = make_cross_table_task(scene, direction=direction)
            result = ClosedLoopDualFrankaExpert(
                env,
                handover_strategy="air",
            ).run(task.instruction)
            phases = {event.phase for event in result.reasoning}
            cases.append(
                {
                    "seed": seed,
                    "direction": direction,
                    "success": result.success,
                    "failure_code": result.failure_code,
                    "dual_contact": "handover_dual_contact" in phases,
                    "load_transfer": "handover_load_transfer" in phases,
                    "minimum_forbidden_distance_m": env.minimum_forbidden_distance_m,
                }
            )
    passed = all(
        case["success"]
        and case["dual_contact"]
        and case["load_transfer"]
        and case["minimum_forbidden_distance_m"] >= -1e-5
        for case in cases
    )
    return passed, {"cases": cases}


def run_system_validation(*, profile: str = "quick") -> ValidationReport:
    if profile not in {"quick", "full"}:
        raise ValueError("profile must be 'quick' or 'full'")
    full = profile == "full"
    cases = (
        _case("reset", lambda: validate_resets(count=1_000 if full else 10)),
        _case("workspace", lambda: validate_workspace(grid_size=9 if full else 5)),
        _case("tracking", validate_tracking),
        _case("collision", validate_collision_rejection),
        _case("grasp_matrix", validate_grasp_matrix),
        _case("handover", lambda: validate_handover_smoke(seeds=100 if full else 2)),
        _case("air_handover_examples", validate_air_handover_examples),
        _case("cameras", validate_cameras),
        _case("replay", lambda: validate_replay(steps=100 if full else 20)),
        _case("soak", lambda: validate_soak(physics_steps=100_000 if full else 2_000)),
    )
    return ValidationReport("causal_pybullet_dual_franka_v1", profile, cases)


__all__ = [
    "ValidationCase",
    "ValidationReport",
    "run_system_validation",
    "validate_cameras",
    "validate_collision_rejection",
    "validate_grasp_matrix",
    "validate_air_handover_examples",
    "validate_handover_smoke",
    "validate_replay",
    "validate_resets",
    "validate_soak",
    "validate_tracking",
    "validate_workspace",
]
