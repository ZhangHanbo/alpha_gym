"""Resumable, atomic generation of the full dual-Franka benchmark."""

from __future__ import annotations

import fcntl
import itertools
import json
import os
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_gym.benchmarks.causal_dual_franka.errors import ExpertFailure
from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    FORMAT_VERSION,
    SHARD_MANIFEST_VERSION,
    atomic_write_json,
    canonical_json_sha256,
    observation_reference,
    sha256_file,
    shard_file_checksums,
    write_jsonl,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.legacy_schema import (
    any_color_programs,
    atomic_programs,
    build_pair_splits,
    semantic_macro_programs,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.normalization import training_sums
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
    DATASET_ID,
    DEFAULT_SEED_NAMESPACE,
    MAX_GENERATION_ATTEMPTS,
    EpisodePlan,
    build_episode_plans,
    build_task_definitions,
    corrective_seed_for_attempt,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
    ACTION_HORIZON,
    ROLLOUT_RECIPE,
    SAMPLE_STRIDE,
    ProgramRollout,
    composition_sim_config,
    generate_program_rollout,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.samples import (
    ACTION_DIM,
    SAMPLE_SCHEMA,
    sample_rows,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import (
    CompositionSceneSpec,
    make_composition_scene,
)
from alpha_gym.benchmarks.placement import PlacementCriteria, trajectory_placement_valid
from alpha_gym.benchmarks.reproducibility import dependency_identity, source_identity
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY

GENERATION_ORDER = "risk_hash_32waves_then_move_count_v2"


def _implementation_contract() -> dict[str, Any]:
    import pybullet_data

    repository = Path(__file__).resolve().parents[3]
    relative_files = tuple(
        path.relative_to(repository).as_posix()
        for path in sorted((repository / "alpha_gym").rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    file_hashes = {name: sha256_file(repository / name) for name in relative_files}
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf"
    simulator_configuration = asdict(composition_sim_config())
    value = {
        "source_files_sha256": file_hashes,
        "source_bundle_sha256": canonical_json_sha256(file_hashes),
        "panda_urdf": str(urdf),
        "panda_urdf_sha256": sha256_file(urdf),
        "simulator_configuration": simulator_configuration,
        "simulator_configuration_sha256": canonical_json_sha256(simulator_configuration),
        "dependencies": {name: version(name) for name in ("alpha_gym", "numpy", "pyarrow", "pybullet")},
        "loaded_implementation": source_identity(repository),
        "loaded_dependencies": dependency_identity(include_data=True),
        "renderer": {
            "name": "dual_franka_tinyrenderer_umi_fisheye_v3",
            "source_sha256": sha256_file(Path(__file__).with_name("render.py")),
            "mode": "state_restoration_without_advancing_dynamics",
            "depth_contract": "native_z_buffer; invalid pixels have false validity and far-plane sentinel",
        },
    }
    return value


def _safe_root(path: Path) -> Path:
    resolved = path.resolve()
    forbidden = {Path("/").resolve(), Path.home().resolve(), Path.cwd().resolve()}
    if resolved in forbidden or len(resolved.parts) < 5:
        raise ValueError(f"refusing broad dataset path: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    (resolved / "shards").mkdir(exist_ok=True)
    (resolved / "checkpoints").mkdir(exist_ok=True)
    return resolved


def _legal_sequences(scene: CompositionSceneSpec, plan: EpisodePlan) -> list[list[list[int]]]:
    per_clause: list[list[tuple[int, ...]]] = []
    colors = np.asarray(scene.legacy_colors)
    sources = np.asarray(scene.initial_sources)
    sizes = np.asarray(scene.half_extents_m)
    for clause in plan.program.clauses:
        if clause.family in {"color", "any_color"}:
            candidates = np.flatnonzero(colors == int(clause.selector))
        elif clause.family == "source":
            candidates = np.flatnonzero(sources == int(clause.selector))
        else:
            order = np.argsort(-sizes)
            assert clause.count is not None
            count = clause.count
            candidates = order[:count] if clause.selector == "largest" else order[::-1][:count]
        if clause.family == "any_color":
            assert clause.count is not None
            count = clause.count
        else:
            count = len(candidates)
        per_clause.append(list(itertools.permutations((int(value) for value in candidates), count)))
    sequences: set[tuple[tuple[int, int], ...]] = set()
    for ordered_clauses in itertools.product(*per_clause):
        tokens: list[tuple[int, int]] = []
        used: set[int] = set()
        for clause, ordering in zip(plan.program.clauses, ordered_clauses, strict=True):
            if used & set(ordering):
                continue
            used.update(ordering)
            tokens.extend(
                (scene.semantic_object_ids[object_id], int(clause.target)) for object_id in ordering
            )
        sequences.add(tuple(tokens))
    return [
        [[semantic_id, target_id] for semantic_id, target_id in sequence] for sequence in sorted(sequences)
    ]


def _realized_sequence(rollout: ProgramRollout) -> list[list[int]]:
    return [[int(segment.semantic_object_id), int(segment.target_id)] for segment in rollout.segments]


def _planned_move_count(plan: EpisodePlan) -> int:
    total = 0
    for clause in plan.program.clauses:
        if clause.family in {"color", "source"}:
            total += 3
        else:
            assert clause.count is not None
            total += clause.count
    return total


def _generation_priority(job: tuple[Any, ...]) -> tuple[int, int, int, int]:
    shard_index = int(job[1])
    indexed_plans = job[2]
    maximum_moves = max(_planned_move_count(plan) for _, plan in indexed_plans)
    # Exercise every split, task family, and replica range early instead of
    # spending the first several hours exclusively on one difficulty cohort.
    # The first 16 hex digits provide a deterministic 64-bit shuffle key; 32
    # waves keep the queue broadly stratified while retaining hardest-first
    # ordering inside each wave.  Final episode order is still defined only by
    # episode_index, so this changes failure-discovery latency, not the dataset.
    risk_key = int(
        canonical_json_sha256([plan.episode_id for _, plan in indexed_plans])[:16],
        16,
    )
    return (risk_key % 32, -maximum_moves, risk_key, shard_index)


@lru_cache(maxsize=1)
def _native_joint_domain() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import xml.etree.ElementTree as ET

    import pybullet_data

    from alpha_gym.simulations.pybullet.franka import ARM_JOINT_NAMES, SAFE_JOINT_LIMIT_MARGIN_RAD

    urdf = ET.parse(Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf").getroot()
    limits = {joint.attrib["name"]: joint.find("limit") for joint in urdf.findall("joint")}
    values = []
    for name in ARM_JOINT_NAMES:
        limit = limits[name]
        if limit is None:
            raise RuntimeError("native Panda joint limit is missing")
        values.append([float(limit.attrib[key]) for key in ("lower", "upper", "velocity")])
    domain = np.asarray(values, dtype=np.float64)
    return (
        domain[:, 0] + SAFE_JOINT_LIMIT_MARGIN_RAD,
        domain[:, 1] - SAFE_JOINT_LIMIT_MARGIN_RAD,
        domain[:, 2],
    )


def audit_motor_parameter_domain(arrays: Any) -> dict[str, Any]:
    """Reject motor parameters that cannot be requested in the same native domain."""
    lower, upper, velocities = _native_joint_domain()
    config = composition_sim_config()
    actions = np.asarray(arrays["executed_action"])
    if actions.dtype != np.float64 or actions.ndim != 2 or actions.shape[1] != 18:
        raise AssertionError("authoritative motor parameters must be native18D float64")
    if not np.isfinite(actions).all():
        raise AssertionError("native motor parameters must be finite")
    motor = actions.reshape(-1, 2, 9)
    if np.any(motor[:, :, 7] < 0) or np.any(motor[:, :, 7] > 0.08):
        raise AssertionError("motor width parameters are outside the native domain")
    if np.any(motor[:, :, 8] < 0) or np.any(motor[:, :, 8] > config.max_gripper_force_n):
        raise AssertionError("motor force parameters are outside the native domain")
    contracts = np.asarray(arrays["executed_action_contract"])
    position = contracts == JOINT_POSITION
    start = np.asarray(arrays["arm_qpos"][:-1])
    if not np.isfinite(start).all():
        raise AssertionError("native motor initial joint positions must be finite")
    maximum = config.joint_speed_fraction * velocities / config.physics.control_hz
    lo = np.maximum(lower, start[position] - maximum)
    hi = np.minimum(upper, start[position] + maximum)
    if np.any(motor[position, :, :7] < lo) or np.any(motor[position, :, :7] > hi):
        raise AssertionError("motor position parameters exceed joint or one-tick rate domain")
    velocity = contracts == JOINT_VELOCITY
    if np.any(np.abs(motor[velocity, :, :7]) > config.joint_speed_fraction * velocities):
        raise AssertionError("motor velocity parameters exceed the native rate domain")
    if not np.all(position | velocity):
        raise AssertionError("motor parameters have an unknown native contract")
    if "native_command_fixed_point" not in arrays:
        raise AssertionError("native command fixed-point evidence is missing")
    fixed = np.asarray(arrays["native_command_fixed_point"])
    if fixed.dtype != np.bool_ or fixed.shape != (len(actions),) or not np.all(fixed):
        raise AssertionError("every applied motor command must be a verified native-filter fixed point")
    return {
        "passed": True,
        "actions": len(actions),
        "precision": "float64",
        "domain": "unchanged_joint_rate_width_force",
        "native_fixed_point_actions_checked": len(actions),
    }


def validate_rollout(
    scene: CompositionSceneSpec,
    plan: EpisodePlan,
    rollout: ProgramRollout,
) -> dict[str, Any]:
    """Episode-local physics, semantic, and temporal gate."""

    arrays = rollout.arrays
    actions = arrays["executed_action"]
    action_count = len(actions)
    state_fields = (
        "arm_qpos",
        "arm_qvel",
        "finger_qpos",
        "finger_qvel",
        "ee_pose_wxyz",
        "gripper_width_m",
        "proprioception",
        "object_pose_wxyz",
        "object_velocity",
        "object_support_force_n",
        "object_robot_contact_force_n",
        "contact_summary",
        "physics_step",
        "control_step",
    )
    action_fields = (
        "requested_action",
        "executed_action",
        "native_command_fixed_point",
        "safety_scale",
        "safety_code_bits",
        "semantic_segment_id",
        "clause_id",
        "object_id",
        "target_id",
        "z_id",
        "phase",
        "active_arm",
        "grasp_state",
        "minimum_forbidden_distance_m",
        "joint_servo_step",
        "requested_action_contract",
        "executed_action_contract",
        "requested_action_dim",
        "physical_contact_metrics",
    )
    for key in state_fields:
        if key not in arrays or len(arrays[key]) != action_count + 1:
            raise AssertionError(f"{plan.episode_id}: state field {key} is not T+1")
    from alpha_gym.benchmarks.causal_dual_franka_composition.format import EXACT_STATE_FIELDS

    for key in EXACT_STATE_FIELDS:
        if arrays[key].dtype != np.dtype(np.float64):
            raise AssertionError(f"{plan.episode_id}: exact state {key} must retain native float64")
    for key in ("finger_qpos", "finger_qvel"):
        if arrays[key].shape != (action_count + 1, 2, 2):
            raise AssertionError(f"{plan.episode_id}: {key} must preserve each individual finger")
    for key in action_fields:
        if key not in arrays or len(arrays[key]) != action_count:
            raise AssertionError(f"{plan.episode_id}: action field {key} is not T")
    motor_shapes = {
        "motor_joint_target": (action_count, 2, 7),
        "motor_gripper_width_m": (action_count, 2),
        "motor_gripper_force_n": (action_count, 2),
    }
    for key, shape in motor_shapes.items():
        if key in arrays or rollout.rollout_recipe == ROLLOUT_RECIPE:
            if key not in arrays or arrays[key].shape != shape:
                raise AssertionError(f"{plan.episode_id}: motor field {key} must have shape {shape}")
    for key, value in arrays.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise AssertionError(f"{plan.episode_id}: non-finite {key}")
    if actions.shape != (action_count, ACTION_DIM):
        raise AssertionError(f"{plan.episode_id}: bad action shape {actions.shape}")
    motor_domain = audit_motor_parameter_domain(arrays)
    if arrays["proprioception"].shape != (action_count + 1, 16):
        raise AssertionError(f"{plan.episode_id}: bad proprioception shape")
    if not np.all(np.diff(arrays["physics_step"]) == 12):
        raise AssertionError(f"{plan.episode_id}: physics timestamps are not 240/20 Hz")
    if not np.all(np.diff(arrays["control_step"]) == 1):
        raise AssertionError(f"{plan.episode_id}: control timestamps are not consecutive")
    if int(arrays["control_step"][-1]) > composition_sim_config().max_control_steps:
        raise AssertionError("episode exceeded the configured time limit")
    if not set(arrays["executed_action_contract"]) <= {JOINT_POSITION, JOINT_VELOCITY}:
        raise AssertionError("unrecognized actuator command contract")
    if np.any(arrays["physical_contact_metrics"][:, 3] > 0):
        raise AssertionError("forbidden contact occurred during a physical substep")
    widths = arrays["gripper_width_m"]
    if float(widths.min()) < -1e-3 or float(widths.max()) > 0.0805:
        raise AssertionError(f"{plan.episode_id}: gripper width out of range")
    if not rollout.success or not rollout.segments:
        raise AssertionError(f"{plan.episode_id}: unsuccessful/empty rollout")
    expected_start = 0
    for segment in rollout.segments:
        if segment.segment_index != len(
            [item for item in rollout.segments if item.segment_index < segment.segment_index]
        ):
            raise AssertionError(f"{plan.episode_id}: non-consecutive segment index")
        if segment.action_start != expected_start or segment.action_end <= segment.action_start:
            raise AssertionError(f"{plan.episode_id}: segment action ranges are not atomic")
        expected_start = segment.action_end
        if not np.all(
            arrays["semantic_segment_id"][segment.action_start : segment.action_end] == segment.segment_index
        ):
            raise AssertionError(f"{plan.episode_id}: segment label drift")
        if not trajectory_placement_valid(
            arrays,
            object_id=segment.object_id,
            end_index=segment.action_end,
            half_extent_m=scene.half_extents_m[segment.object_id],
            target=np.asarray(segment.target_position_m),
            xy_tolerance_m=0.10,
            criteria=PlacementCriteria(),
        ):
            raise AssertionError(f"{plan.episode_id}: released stable placement predicate failed")
    if expected_start != action_count:
        raise AssertionError(f"{plan.episode_id}: actions outside segments")
    legal = _legal_sequences(scene, plan)
    realized = _realized_sequence(rollout)
    if realized not in legal:
        raise AssertionError(f"{plan.episode_id}: realized semantic sequence is illegal")
    if rollout.max_unrequested_displacement_m > 0.015:
        raise AssertionError(f"{plan.episode_id}: collateral object motion")
    if rollout.minimum_forbidden_distance_m < -1e-5:
        raise AssertionError(f"{plan.episode_id}: forbidden penetration observed")
    correction_errors: list[float] = []
    contact_errors: list[float] = []
    failed_closes = 0
    for record in rollout.corrective_records:
        requested_off = np.asarray(record["requested_off_path_point"])
        nominal = np.asarray(record["nominal_approach_point"])
        intended_approach = float(record["approach_magnitude_m"])
        if abs(float(np.linalg.norm(requested_off - nominal)) - intended_approach) > 1e-8:
            raise AssertionError(f"{plan.episode_id}: approach perturbation command drift")
        requested_contact = np.asarray(record["requested_missed_contact_point"])
        nominal_contact = np.asarray(record["nominal_contact_point"])
        intended_contact = float(record["contact_magnitude_m"])
        if abs(float(np.linalg.norm(requested_contact[:2] - nominal_contact[:2])) - intended_contact) > 1e-8:
            raise AssertionError(f"{plan.episode_id}: contact perturbation command drift")
        correction_errors.append(abs(float(record["realized_approach_offset_m"]) - intended_approach))
        contact_errors.append(abs(float(record["realized_contact_xy_offset_m"]) - intended_contact))
        failed_closes += int(record["failed_close"])
    if rollout.rollout_recipe.startswith("franka_corrective_v"):
        if len(rollout.corrective_records) != len(rollout.segments):
            raise AssertionError(f"{plan.episode_id}: corrective coverage is incomplete")
        if max(correction_errors, default=0.0) > 0.015:
            raise AssertionError(f"{plan.episode_id}: realized approach offset exceeds 15 mm tolerance")
        if max(contact_errors, default=0.0) > 0.010:
            raise AssertionError(f"{plan.episode_id}: realized contact offset exceeds 10 mm tolerance")
    return {
        "passed": True,
        "actions": action_count,
        "segments": len(rollout.segments),
        "joint_servo_steps": int(np.sum(arrays["joint_servo_step"])),
        "scaled_actions": int(np.sum(arrays["safety_scale"] < 1.0)),
        "failed_close_attempts": failed_closes,
        "max_realized_approach_error_m": max(correction_errors, default=0.0),
        "max_realized_contact_error_m": max(contact_errors, default=0.0),
        "minimum_forbidden_distance_m": rollout.minimum_forbidden_distance_m,
        "object_attachment_constraints": 0,
        "actuator_domain_audit": motor_domain,
    }


def _task_catalog() -> dict[str, Any]:
    return {
        "schema_version": FORMAT_VERSION,
        "dataset_id": DATASET_ID,
        "atomic": [program.to_dict() for program in atomic_programs()],
        "multi_solution": [program.to_dict() for program in any_color_programs()],
        "semantic_macros": [program.to_dict() for program in semantic_macro_programs()],
        "pair_splits": build_pair_splits().to_dict(),
        "task_definitions": [definition.to_dict() for definition in build_task_definitions()],
    }


@contextmanager
def _disk_publication_guard(root: Path, min_free_bytes: int, projected_bytes: int):
    # Serialize physical file growth, not CPU simulation. Account for the
    # complete uncompressed payload before starting a compressed publication;
    # retain 64 MiB for small concurrent JSON journals and progress records.
    with (root / "disk_publication.lock").open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            if shutil.disk_usage(root).free < min_free_bytes + projected_bytes + 64 * 1024**2:
                raise RuntimeError("dataset disk low-water mark reached before payload publication")
            yield
            if shutil.disk_usage(root).free < min_free_bytes:
                raise RuntimeError("dataset disk low-water mark crossed by concurrent external disk growth")
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _save_rollout(path: Path, rollout: ProgramRollout, *, root: Path, min_free_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    maximum_size = sum(array.nbytes + 65_536 for array in rollout.arrays.values())
    with _disk_publication_guard(root, min_free_bytes, maximum_size):
        np.savez_compressed(path, **rollout.arrays)


def _save_samples(path: Path, table: pa.Table, *, root: Path, min_free_bytes: int) -> None:
    with _disk_publication_guard(root, min_free_bytes, table.nbytes * 2 + 1024**2):
        pq.write_table(
            table,
            path,
            compression="zstd",
            compression_level=7,
            use_dictionary=("split", "task_id", "audit_motion_phase"),
        )


def _valid_next_targets(
    legal: list[list[list[int]]],
    realized: list[list[int]],
    segment_index: int,
) -> list[list[int]]:
    prefix = realized[:segment_index]
    return [
        list(pair)
        for pair in sorted(
            {
                tuple(sequence[segment_index])
                for sequence in legal
                if sequence[:segment_index] == prefix and len(sequence) > segment_index
            }
        )
    ]


EPISODE_CHECKPOINT_VERSION = 1


def _is_complete_episode_checkpoint(path: Path, episode_index: int, episode_id: str) -> bool:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return bool(
        manifest.get("checkpoint_version") == EPISODE_CHECKPOINT_VERSION
        and manifest.get("episode_index") == episode_index
        and manifest.get("episode_id") == episode_id
        and manifest.get("checksums")
        and manifest["checksums"] == shard_file_checksums(path)
    )


def _checkpoint_episode(
    *,
    checkpoint_root: Path,
    shard_name: str,
    episode_index: int,
    plan: EpisodePlan,
    stride: int,
    recipe: str,
    max_generation_attempts: int,
    min_free_bytes: int = 0,
) -> Path:
    """Generate and atomically publish one fully audited episode bundle."""

    bundle = checkpoint_root / f"episode_{episode_index:05d}"
    if bundle.exists():
        if _is_complete_episode_checkpoint(bundle, episode_index, plan.episode_id):
            return bundle
        raise RuntimeError(f"visible episode checkpoint is corrupt: {bundle}")
    temporary = checkpoint_root / f".episode_{episode_index:05d}.{os.getpid()}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    if shutil.disk_usage(checkpoint_root).free < min_free_bytes:
        raise RuntimeError("dataset disk low-water mark reached; resume after restoring the declared reserve")
    journal_path = checkpoint_root.parent.parent / "attempts" / f"episode_{episode_index:05d}.json"
    journal = json.loads(journal_path.read_text()) if journal_path.exists() else {}
    if journal and journal.get("episode_id") != plan.episode_id:
        raise RuntimeError("attempt journal identity mismatch")
    rejected_attempts: list[dict[str, Any]] = list(journal.get("rejected_attempts", []))
    for index, previous in enumerate(rejected_attempts):
        if previous["attempt"] != index or previous["corrective_seed"] != corrective_seed_for_attempt(
            plan, index
        ):
            raise RuntimeError("attempt journal changed the frozen retry population")
    scene = make_composition_scene(plan.scene_seed, domain=plan.scene_domain)
    for generation_attempt in range(len(rejected_attempts), max_generation_attempts):
        corrective_seed = corrective_seed_for_attempt(plan, generation_attempt)
        atomic_write_json(
            journal_path,
            {
                "episode_id": plan.episode_id,
                "status": "running",
                "attempt": generation_attempt,
                "corrective_seed": corrective_seed,
                "rejected_attempts": rejected_attempts,
            },
        )
        attempt_stage = "control"
        try:
            rollout = generate_program_rollout(
                scene,
                plan.program,
                expert_seed=plan.expert_seed,
                recipe=recipe,
                corrective_seed=corrective_seed,
            )
            attempt_stage = "validation"
            rollout_audit = validate_rollout(scene, plan, rollout)
        except Exception as error:
            # Only an explicit expert failure or a rollout validation rejection
            # consumes the precommitted corrective attempt. I/O, allocation,
            # configuration and unexpected software failures stop at this same
            # seed; they are never counted as physical failures.
            if not (
                isinstance(error, ExpertFailure)
                or (attempt_stage == "validation" and isinstance(error, AssertionError))
            ):
                raise
            rejected_attempts.append(
                {
                    "attempt": generation_attempt,
                    "corrective_seed": corrective_seed,
                    "error_type": type(error).__name__,
                    "failure_code": _generation_failure_code(error),
                    "error": str(error),
                }
            )
            atomic_write_json(
                journal_path,
                {
                    "episode_id": plan.episode_id,
                    "status": "rejected",
                    "attempt": generation_attempt,
                    "corrective_seed": corrective_seed,
                    "rejected_attempts": rejected_attempts,
                },
            )
        else:
            # Journal publication is outside the rejection handler. A failed
            # write must propagate with the original attempt/seed unchanged.
            atomic_write_json(
                journal_path,
                {
                    "episode_id": plan.episode_id,
                    "status": "accepted",
                    "attempt": generation_attempt,
                    "corrective_seed": corrective_seed,
                    "rejected_attempts": rejected_attempts,
                },
            )
            break
    else:
        # ExpertFailure carries structured constructor arguments and is
        # intentionally not pickleable.  ProcessPool must receive a built-in
        # exception or the useful diagnostic becomes BrokenProcessPool.
        raise RuntimeError(
            f"{plan.episode_id}: exhausted {max_generation_attempts} audited attempts: "
            f"{json.dumps(rejected_attempts, ensure_ascii=False)}\n{traceback.format_exc()}"
        ) from None
    legal = _legal_sequences(scene, plan)
    realized = _realized_sequence(rollout)
    trajectory_relative = Path("shards") / shard_name / "trajectories" / plan.split / f"{plan.episode_id}.npz"
    dataset_root = checkpoint_root.parent.parent
    _save_rollout(temporary / "trajectory.npz", rollout, root=dataset_root, min_free_bytes=min_free_bytes)
    episode_row = {
        "schema_version": FORMAT_VERSION,
        "episode_index": episode_index,
        **plan.identity_dict(),
        "task_name_zh": plan.task_name_zh,
        "task_name_en": plan.task_name_en,
        "program": plan.program.to_dict(),
        "scene": scene.to_dict(),
        "scene_sha256": scene.sha256,
        "initial_configuration": rollout.initial_configuration,
        "selected_objects": [list(value) for value in rollout.selected_objects],
        "trajectory": trajectory_relative.as_posix(),
        "trajectory_sha256": sha256_file(temporary / "trajectory.npz"),
        "num_frames": len(rollout.arrays["arm_qpos"]),
        "num_actions": len(rollout.arrays["executed_action"]),
        "num_segments": len(rollout.segments),
        "route_summary": [segment.route for segment in rollout.segments],
        "legal_subgoal_sequences": legal,
        "realized_subgoal_sequence": realized,
        "corrective_records": list(rollout.corrective_records),
        "rollout_recipe": rollout.rollout_recipe,
        "generation_attempt": generation_attempt,
        "corrective_seed": rollout.corrective_seed,
        "rejected_attempts": rejected_attempts,
        "rollout_audit": rollout_audit,
        "initial_state_fingerprint": canonical_json_sha256(
            {
                "scene": scene.to_dict(),
                "initial_configuration": rollout.initial_configuration,
            }
        ),
        "object_attachment_constraints": 0,
    }
    atomic_write_json(temporary / "episode.json", episode_row)
    segment_rows: list[dict[str, Any]] = []
    history: list[str] = []
    for segment in rollout.segments:
        start_reference = observation_reference(
            episode_id=plan.episode_id,
            trajectory=trajectory_relative.as_posix(),
            frame_index=segment.action_start,
            scene_sha256=scene.sha256,
        )
        end_reference = observation_reference(
            episode_id=plan.episode_id,
            trajectory=trajectory_relative.as_posix(),
            frame_index=segment.action_end,
            scene_sha256=scene.sha256,
        )
        segment_rows.append(
            {
                "schema_version": FORMAT_VERSION,
                "segment_id": f"{plan.episode_id}:{segment.segment_index}",
                "episode_id": plan.episode_id,
                "task_id": plan.task_id,
                "split": plan.split,
                **segment.to_dict(),
                "teacher_input": {
                    "task": plan.task_name_en,
                    "history": list(history),
                    "start_observation": start_reference,
                    "end_observation": end_reference,
                },
                "valid_next_semantic_targets": _valid_next_targets(
                    legal,
                    realized,
                    segment.segment_index,
                ),
                "actual_semantic_target": [segment.semantic_object_id, segment.target_id],
            }
        )
        history.append(segment.subtask_en)
    write_jsonl(temporary / "segments.jsonl", segment_rows)
    rows = sample_rows(
        plan,
        rollout,
        episode_index=episode_index,
        trajectory=trajectory_relative.as_posix(),
        scene_sha256=scene.sha256,
        stride=stride,
    )
    _save_samples(
        temporary / "samples.parquet",
        pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA),
        root=dataset_root,
        min_free_bytes=min_free_bytes,
    )
    executed = rollout.arrays["executed_action"]
    stats = {
        "episodes": 1,
        "segments": len(segment_rows),
        "samples": len(rows),
        "actions": len(executed),
        "rejected_attempts": len(rejected_attempts),
        "rejection_counts": dict(Counter(item["failure_code"] for item in rejected_attempts)),
        "split": plan.split,
        "action_sum": executed.sum(axis=0, dtype=np.float64).tolist(),
        "action_square_sum": np.square(executed, dtype=np.float64).sum(axis=0).tolist(),
    }
    atomic_write_json(temporary / "stats.json", stats)
    checkpoint_manifest = {
        "checkpoint_version": EPISODE_CHECKPOINT_VERSION,
        "schema_version": FORMAT_VERSION,
        "episode_index": episode_index,
        "episode_id": plan.episode_id,
        "checksums": shard_file_checksums(temporary),
    }
    atomic_write_json(temporary / "manifest.json", checkpoint_manifest)
    temporary.replace(bundle)
    return bundle


def _link_or_copy(source: Path, destination: Path, *, root: Path, min_free_bytes: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        # WSL/Windows volumes may not support hardlinks. Serialize and budget
        # the real byte growth instead of assuming checkpoint links are free.
        with _disk_publication_guard(root, min_free_bytes, source.stat().st_size + 1024**2):
            shutil.copy2(source, destination)


def _assemble_shard(
    *,
    root: Path,
    shard_index: int,
    indexed_plans: list[tuple[int, EpisodePlan]],
    bundles: list[Path],
    min_free_bytes: int = 0,
) -> dict[str, Any]:
    """Assemble immutable episode checkpoints into one atomic final shard."""

    shard_name = f"shard_{shard_index:05d}"
    final_dir = root / "shards" / shard_name
    temporary = root / "shards" / f".{shard_name}.{os.getpid()}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    episode_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    sample_tables: list[pa.Table] = []
    stats_rows: list[dict[str, Any]] = []
    for (episode_index, plan), bundle in zip(indexed_plans, bundles, strict=True):
        if not _is_complete_episode_checkpoint(bundle, episode_index, plan.episode_id):
            raise RuntimeError(f"episode checkpoint became corrupt during assembly: {bundle}")
        episode_row = json.loads((bundle / "episode.json").read_text(encoding="utf-8"))
        episode_rows.append(episode_row)
        segment_rows.extend(
            json.loads(line)
            for line in (bundle / "segments.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        )
        sample_tables.append(pq.read_table(bundle / "samples.parquet"))
        stats_rows.append(json.loads((bundle / "stats.json").read_text(encoding="utf-8")))
        trajectory = temporary / Path(episode_row["trajectory"]).relative_to(Path("shards") / shard_name)
        _link_or_copy(bundle / "trajectory.npz", trajectory, root=root, min_free_bytes=min_free_bytes)
    write_jsonl(temporary / "episodes.jsonl", episode_rows)
    write_jsonl(temporary / "segment_labels.jsonl", segment_rows)
    samples = pa.concat_tables(sample_tables) if sample_tables else pa.Table.from_pylist([], SAMPLE_SCHEMA)
    _save_samples(temporary / "samples.parquet", samples, root=root, min_free_bytes=min_free_bytes)
    rejection_counts = sum(
        (Counter(item["rejection_counts"]) for item in stats_rows),
        Counter(),
    )
    split_counts = Counter(item["split"] for item in stats_rows)
    local_audits = [row["rollout_audit"] for row in episode_rows]
    action_count = sum(int(item["actions"]) for item in stats_rows)
    rejected_attempt_count = sum(int(item["rejected_attempts"]) for item in stats_rows)
    atomic_write_json(
        temporary / "audit.json",
        {
            "passed": True,
            "episodes": len(episode_rows),
            "segments": len(segment_rows),
            "samples": samples.num_rows,
            "actions": action_count,
            "rejected_attempts": rejected_attempt_count,
            "rejection_counts": dict(rejection_counts),
            "maximum_realized_approach_error_m": max(
                (item["max_realized_approach_error_m"] for item in local_audits),
                default=0.0,
            ),
            "maximum_realized_contact_error_m": max(
                (item["max_realized_contact_error_m"] for item in local_audits),
                default=0.0,
            ),
        },
    )
    manifest = {
        "manifest_version": SHARD_MANIFEST_VERSION,
        "schema_version": FORMAT_VERSION,
        "shard_index": shard_index,
        "episode_start": indexed_plans[0][0],
        "episode_stop": indexed_plans[-1][0] + 1,
        "episodes": len(episode_rows),
        "segments": len(segment_rows),
        "samples": samples.num_rows,
        "actions": action_count,
        "rejected_attempts": rejected_attempt_count,
        "rejection_counts": dict(rejection_counts),
        "split_counts": dict(split_counts),
        **training_sums(stats_rows),
        "checksums": shard_file_checksums(temporary),
    }
    atomic_write_json(temporary / "manifest.json", manifest)
    temporary.replace(final_dir)
    return manifest


def _build_shard_worker(arguments: tuple[Any, ...]) -> dict[str, Any]:
    root_text, shard_index, indexed_plans, stride, recipe, max_generation_attempts, min_free_bytes = arguments
    root = Path(root_text)
    shard_name = f"shard_{shard_index:05d}"
    checkpoint_root = root / "checkpoints" / shard_name
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    for stale in checkpoint_root.glob(".*.tmp"):
        shutil.rmtree(stale)
    bundles = [
        _checkpoint_episode(
            checkpoint_root=checkpoint_root,
            shard_name=shard_name,
            episode_index=episode_index,
            plan=plan,
            stride=stride,
            recipe=recipe,
            max_generation_attempts=max_generation_attempts,
            min_free_bytes=min_free_bytes,
        )
        for episode_index, plan in indexed_plans
    ]
    manifest = _assemble_shard(
        root=root,
        shard_index=shard_index,
        indexed_plans=indexed_plans,
        bundles=bundles,
        min_free_bytes=min_free_bytes,
    )
    shutil.rmtree(checkpoint_root)
    return manifest


def _generation_failure_code(error: Exception) -> str:
    structured = getattr(error, "code", None)
    if structured:
        return str(structured)
    message = str(error)
    prefix, separator, _ = message.partition(":")
    if separator and prefix and prefix.replace("_", "").isupper():
        return prefix
    if isinstance(error, AssertionError) and "penetration" in message.lower():
        return "FORBIDDEN_PENETRATION"
    return type(error).__name__.upper()


def _terminate_executor(executor: ProcessPoolExecutor) -> None:
    """Cancel queued work and terminate live workers after a shard failure."""

    processes = tuple(getattr(executor, "_processes", {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()


def _is_complete_shard(path: Path) -> bool:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return bool(manifest.get("checksums")) and manifest["checksums"] == shard_file_checksums(path)


def generate_dataset(
    output: Path,
    *,
    train_replicas: int = 50,
    eval_replicas: int = 50,
    max_episodes: int | None = None,
    shard_size: int = 64,
    stride: int = SAMPLE_STRIDE,
    seed_namespace: str = DEFAULT_SEED_NAMESPACE,
    rollout_recipe: str = ROLLOUT_RECIPE,
    workers: int = 1,
    max_generation_attempts: int = MAX_GENERATION_ATTEMPTS,
    min_free_gib: float = 12.0,
) -> dict[str, Any]:
    """Generate every configured episode, then publish COMPLETE atomically."""

    if shard_size < 1 or stride < 1 or workers < 1 or max_generation_attempts < 1:
        raise ValueError("shard_size, stride, workers, and max_generation_attempts must be positive")
    if not np.isfinite(min_free_gib) or min_free_gib < 0:
        raise ValueError("min_free_gib must be finite and nonnegative")
    min_free_bytes = int(min_free_gib * 1024**3)
    if rollout_recipe not in {"franka_nominal_v1", ROLLOUT_RECIPE}:
        raise ValueError(f"unsupported rollout recipe {rollout_recipe!r}")
    root = _safe_root(output)
    lock_stream = (root / "run.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"another generator owns {root}") from error
    plans = list(
        build_episode_plans(
            train_replicas=train_replicas,
            eval_replicas=eval_replicas,
            seed_namespace=seed_namespace,
        )
    )
    if max_episodes is not None:
        plans = plans[:max_episodes]
    catalog = _task_catalog()
    implementation = _implementation_contract()
    configuration_without_hash = {
        "dataset_root": str(root),
        "schema_version": FORMAT_VERSION,
        "dataset_id": DATASET_ID,
        "train_replicas": train_replicas,
        "eval_replicas": eval_replicas,
        "max_episodes": max_episodes,
        "shard_size": shard_size,
        "stride": stride,
        "action_horizon": ACTION_HORIZON,
        "seed_namespace": seed_namespace,
        "rollout_recipe": rollout_recipe,
        "physics_hz": 240,
        "control_hz": 20,
        "teacher_endpoints": "lazy_deterministic_state_rerender",
        "policy_action": "explicit_joint_position_or_velocity_width_force_18d",
        "object_attachment_constraints": 0,
        "max_generation_attempts": max_generation_attempts,
        "generation_order": GENERATION_ORDER,
        "episode_checkpoint_version": EPISODE_CHECKPOINT_VERSION,
        "implementation_sha256": implementation["source_bundle_sha256"],
        "simulator_configuration_sha256": implementation["simulator_configuration_sha256"],
        "panda_urdf_sha256": implementation["panda_urdf_sha256"],
        "loaded_dependencies_sha256": canonical_json_sha256(implementation["loaded_dependencies"]),
        "renderer_sha256": canonical_json_sha256(implementation["renderer"]),
    }
    configuration = {
        **configuration_without_hash,
        "configuration_sha256": canonical_json_sha256(configuration_without_hash),
    }
    try:
        for filename, value in (
            ("run_config.json", configuration),
            ("task_catalog.json", catalog),
        ):
            path = root / filename
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
                raise RuntimeError(f"existing {filename} belongs to a different configuration")
            if not path.exists():
                atomic_write_json(path, value)
        protocol = {
            "schema_version": FORMAT_VERSION,
            "evaluation_role": "development_regression_oracle_physics",
            "test_contamination": "historical test_* cases were used for controller development",
            "task_catalog_sha256": canonical_json_sha256(catalog),
            "configuration_sha256": configuration["configuration_sha256"],
            "implementation_contract": implementation,
            "temporal_contract": "state[t] -> executed_action[t] -> state[t+1]",
            "actuator_precision_contract": {
                "stored_execution_parameters": "native18D float64 joint endpoint, width, force",
                "physical_execution": "deterministic 12-substep interpolation from native float64 state",
                "training_labels": "exact float32 cast of stored float64 execution parameters",
                "deployment": (
                    "native18D requests always pass safety/rate filtering; "
                    "feasible goals retain float64 bytes"
                ),
                "fixed_point_evidence": (
                    "every selected actuator parameter is re-filtered by the same native planner "
                    "in an isolated unstepped query world before physical execution; exact bytes required"
                ),
            },
            "state_storage_contract": "native_float64_arm_individual_finger_object_pose_velocity_v1",
            "render_restore_contract": "individual_finger_qpos_qvel_required_no_symmetric_fallback",
            "sample_contract": "H16 stride4; no semantic-segment or route-stage crossing",
            "camera_contract": {
                "base_0_rgb": "384x288 world-aligned overhead",
                "left_wrist_0_rgb": "288x384 145deg equidistant fisheye; gripper visible",
                "right_wrist_0_rgb": "288x384 145deg equidistant fisheye; gripper visible",
            },
            "deployment_visible_allowlist": [
                "task",
                "history",
                "observation_reference",
                "proprioception",
            ],
            "privileged_fields": [
                "program",
                "scene",
                "semantic_segment_id",
                "route_stage_id",
                "phase",
                "object_pose_wxyz",
                "contacts",
                "success",
            ],
            "migration_exceptions": [
                "Franka geometry RNG is isolated from the exact legacy discrete RNG",
                "table relay expands motion phases but remains one semantic segment",
                "chunks additionally stop at route-stage boundaries",
                "actual actuator commands are labels; measured motion is audit-only",
            ],
            "generation_retry_contract": (
                "scene, semantic selection, and initial qpos remain fixed; only corrective seed changes; "
                "every rejected attempt is retained in episode metadata"
            ),
            "generation_order": GENERATION_ORDER,
            "resume_contract": (
                "each audited episode is checksum-sealed in an atomic checkpoint; interrupted shards "
                "reuse valid episode checkpoints exactly once before atomic shard publication"
            ),
        }
        atomic_write_json(root / "protocol.json", protocol)
        atomic_write_json(
            root / "run.pid.json",
            {
                "pid": os.getpid(),
                "started_at_unix": time.time(),
                "workers": workers,
                "min_free_bytes": min_free_bytes,
            },
        )
        # The exclusive lock proves these directories cannot belong to a live
        # writer.  They are intentionally invisible remnants of an interrupted
        # atomic shard and are never considered resumable data.
        for stale in (root / "shards").glob(".*.tmp"):
            shutil.rmtree(stale)
        indexed = list(enumerate(plans))
        jobs: list[tuple[Any, ...]] = []
        manifests: dict[int, dict[str, Any]] = {}
        for shard_index, start in enumerate(range(0, len(indexed), shard_size)):
            final_dir = root / "shards" / f"shard_{shard_index:05d}"
            if final_dir.exists() and _is_complete_shard(final_dir):
                manifests[shard_index] = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
                completed_checkpoint = root / "checkpoints" / f"shard_{shard_index:05d}"
                if completed_checkpoint.exists():
                    shutil.rmtree(completed_checkpoint)
            elif final_dir.exists():
                raise RuntimeError(f"visible shard is corrupt: {final_dir}")
            else:
                jobs.append(
                    (
                        str(root),
                        shard_index,
                        indexed[start : start + shard_size],
                        stride,
                        rollout_recipe,
                        max_generation_attempts,
                        min_free_bytes,
                    )
                )
        jobs.sort(key=_generation_priority)
        total_shards = (len(plans) + shard_size - 1) // shard_size
        started = time.time()
        if jobs:
            executor = ProcessPoolExecutor(max_workers=workers)
            try:
                futures = {executor.submit(_build_shard_worker, job): job[1] for job in jobs}
                for future in as_completed(futures):
                    shard_index = futures[future]
                    manifests[shard_index] = future.result()
                    completed = sum(int(item["episodes"]) for item in manifests.values())
                    progress = {
                        "status": "running",
                        "episodes_completed": completed,
                        "episodes_total": len(plans),
                        "shards_completed": len(manifests),
                        "shards_total": total_shards,
                        "elapsed_seconds": time.time() - started,
                        "last_completed_shard": shard_index,
                        "updated_at_unix": time.time(),
                    }
                    atomic_write_json(root / "progress.json", progress)
                    print(
                        f"validated shard {shard_index + 1}/{total_shards}: "
                        f"{completed}/{len(plans)} episodes",
                        flush=True,
                    )
            except BaseException:
                _terminate_executor(executor)
                raise
            else:
                executor.shutdown(wait=True)
        ordered = [manifests[index] for index in range(total_shards)]
        metadata = {
            "schema_version": FORMAT_VERSION,
            "dataset_id": DATASET_ID,
            "configuration": configuration,
            "episodes": sum(int(item["episodes"]) for item in ordered),
            "segments": sum(int(item["segments"]) for item in ordered),
            "samples": sum(int(item["samples"]) for item in ordered),
            "actions": sum(int(item["actions"]) for item in ordered),
            "rejected_attempts": sum(int(item["rejected_attempts"]) for item in ordered),
            "rejection_counts": dict(sum((Counter(item["rejection_counts"]) for item in ordered), Counter())),
            "shards": len(ordered),
            "split_counts": {
                split: sum(int(item["split_counts"].get(split, 0)) for item in ordered)
                for split in sorted({key for item in ordered for key in item["split_counts"]})
            },
            "task_catalog_sha256": protocol["task_catalog_sha256"],
            "protocol_sha256": canonical_json_sha256(protocol),
            "completed_at_unix": time.time(),
        }
        atomic_write_json(root / "metadata.json", metadata)
        atomic_write_json(
            root / "progress.json",
            {
                "status": "generated_pending_global_validation",
                "episodes_completed": len(plans),
                "episodes_total": len(plans),
                "shards_completed": total_shards,
                "shards_total": total_shards,
                "elapsed_seconds": time.time() - started,
                "updated_at_unix": time.time(),
            },
        )
        (root / "FAILED.json").unlink(missing_ok=True)
        return metadata
    except Exception as error:
        atomic_write_json(
            root / "FAILED.json",
            {
                "pid": os.getpid(),
                "failed_at_unix": time.time(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        lock_stream.close()


__all__ = ["generate_dataset", "validate_rollout"]
