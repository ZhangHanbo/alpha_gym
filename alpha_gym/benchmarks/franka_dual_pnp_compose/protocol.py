"""Portable, simulator-free population for Dual Franka ordered composition v1."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

import numpy as np

from .holdout import independent_composition_programs
from .legacy_schema import semantic_macro_programs, stable_int
from .plans import EpisodePlan, TaskDefinition

PROTOCOL_ID = "franka_dual_pnp_compose/v1"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
HORIZON = 20_000
REPLICAS = {"dev": 5, "eval": 50}


@lru_cache(maxsize=1)
def definitions() -> tuple[TaskDefinition, ...]:
    """Dev repeats known orders. Eval uses new ordered tuples of known clauses."""
    return tuple(
        TaskDefinition(
            task_id=program.program_id,
            split=split,
            task_kind="ordered_composition",
            program=program,
            task_name_en=program.text_en,
            task_name_zh=program.text_zh,
        )
        for split, programs in (
            ("dev", semantic_macro_programs()),
            ("eval", independent_composition_programs()),
        )
        for program in programs
    )


def is_protocol_task(task_id: str) -> bool:
    return any(task.task_id == task_id for task in definitions())


def scene_namespace(split: str) -> str:
    return f"alpha_gym.franka_dual_pnp_compose.v1.{split}"


def resolve(task_id: str, replica_index: int = 0) -> EpisodePlan:
    """Resolve the portable task slug and replica without consuming any simulator randomness."""
    task = next((item for item in definitions() if item.task_id == task_id), None)
    if task is None:
        raise ValueError(f"Unknown {PROTOCOL_ID} task {task_id!r}")
    count = REPLICAS[task.split]
    if type(replica_index) is not int or not 0 <= replica_index < count:
        raise ValueError(f"{task.split} replica index must be between 0 and {count - 1}")
    prefix = f"{scene_namespace(task.split)}:{task_id}"
    return EpisodePlan(
        episode_id=f"{task_id}_r{replica_index:02d}",
        task_id=task_id,
        split=task.split,
        task_kind=task.task_kind,
        program=task.program,
        task_name_en=task.task_name_en,
        task_name_zh=task.task_name_zh,
        replica_index=replica_index,
        scene_seed=stable_int(f"{prefix}:scene:{replica_index}"),
        expert_seed=stable_int(f"{prefix}:expert:{replica_index}"),
        surface_kind=task.surface_kind,
        scene_domain=task.scene_domain,
        base_train_program_id=task.base_train_program_id,
    )


def population() -> tuple[EpisodePlan, ...]:
    return tuple(resolve(t.task_id, i) for t in definitions() for i in range(REPLICAS[t.split]))


def physical_digest(debug: dict[str, Any]) -> str:
    """Fingerprint measured physical state independently of episode IDs and instructions."""
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        values = np.asarray(value, dtype="<f8")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite measured reset state")
        digest.update(values.tobytes())

    for name in sorted(debug["objects"]):
        entity = debug["objects"][name]
        for value in (entity.pose_wxyz, entity.linear_velocity, entity.angular_velocity):
            update(value)
    for name in sorted(debug["robots"]):
        robot = debug["robots"][name]
        for value in (robot.qpos, robot.qvel, robot.gripper_width_m):
            update(value)
    return digest.hexdigest()
