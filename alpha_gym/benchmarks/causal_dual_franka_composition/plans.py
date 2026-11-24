"""Frozen task definitions and deterministic episode plans."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from alpha_gym.benchmarks.causal_dual_franka_composition.legacy_schema import (
    ProgramSpec,
    any_color_programs,
    atomic_programs,
    build_pair_splits,
    semantic_macro_programs,
    stable_int,
)

DATASET_ID = "causal_pybullet_dual_franka_composition_v2"
DEFAULT_SEED_NAMESPACE = "dual-franka-composition-v1"
MAX_GENERATION_ATTEMPTS = 16
SPLIT_PROGRAM_COUNTS = {
    "train": 132,
    "validation": 6,
    "test_id": 24,
    "test_composition": 24,
    "test_paraphrase": 24,
    "test_semantic": 24,
    "test_visual": 24,
}


@dataclass(frozen=True)
class TaskDefinition:
    task_id: str
    split: str
    task_kind: str
    program: ProgramSpec
    task_name_zh: str
    task_name_en: str
    surface_kind: str = "canonical"
    scene_domain: str = "id"
    base_train_program_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["program"] = self.program.to_dict()
        return value


@dataclass(frozen=True)
class EpisodePlan:
    episode_id: str
    task_id: str
    split: str
    task_kind: str
    program: ProgramSpec
    task_name_zh: str
    task_name_en: str
    replica_index: int
    scene_seed: int
    expert_seed: int
    surface_kind: str
    scene_domain: str
    base_train_program_id: str | None
    matched_scene_group: int | None = None

    def identity_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "split": self.split,
            "task_kind": self.task_kind,
            "program_id": self.program.program_id,
            "replica_index": self.replica_index,
            "scene_seed": self.scene_seed,
            "expert_seed": self.expert_seed,
            "surface_kind": self.surface_kind,
            "scene_domain": self.scene_domain,
            "base_train_program_id": self.base_train_program_id,
            "matched_scene_group": self.matched_scene_group,
        }


def _pair_surface_name(program: ProgramSpec, surface_kind: str) -> tuple[str, str]:
    if surface_kind == "canonical":
        return program.text_zh, program.text_en
    if surface_kind == "paraphrase":
        first, second = program.clauses
        return (
            f"先完成这一步：{first.text_zh()}；完成后再做：{second.text_zh()}。",
            f"First complete this step: {first.text_en()}; after that, do this: {second.text_en()}.",
        )
    raise ValueError(f"unknown pair surface kind: {surface_kind}")


def _semantic_macro_surface_name(program: ProgramSpec) -> tuple[str, str]:
    clause_text_zh = "；".join(clause.text_zh() for clause in program.clauses)
    clause_text_en = "; ".join(clause.text_en() for clause in program.clauses)
    if program.family == "color":
        return (
            f"把桌面上的方块按颜色完整归类。依次执行以下归类规则：{clause_text_zh}。",
            f"Completely organize the table by block color. Apply these rules in order: {clause_text_en}.",
        )
    return (
        f"根据方块开始时所在的区域完成一次整体重排。依次执行以下规则：{clause_text_zh}。",
        "Completely reorganize the blocks by their initial regions. "
        f"Apply these rules in order: {clause_text_en}.",
    )


def build_task_definitions() -> tuple[TaskDefinition, ...]:
    """Reproduce the legacy 132/6/24x5 program population exactly."""

    definitions: list[TaskDefinition] = []
    for program_index, program in enumerate(atomic_programs()):
        definitions.append(
            TaskDefinition(
                task_id=f"train_atomic_{program_index:02d}",
                split="train",
                task_kind="atomic",
                program=program,
                task_name_zh=program.text_zh,
                task_name_en=program.text_en,
            )
        )
    pair_splits = build_pair_splits()
    for program_index, program in enumerate(pair_splits.train):
        definitions.append(
            TaskDefinition(
                task_id=f"train_pair_{program_index:02d}",
                split="train",
                task_kind="seen_pair",
                program=program,
                task_name_zh=program.text_zh,
                task_name_en=program.text_en,
            )
        )
    for program_index, program in enumerate(any_color_programs()):
        definitions.append(
            TaskDefinition(
                task_id=f"train_any_{program_index:02d}",
                split="train",
                task_kind="multi_solution",
                program=program,
                task_name_zh=program.text_zh,
                task_name_en=program.text_en,
            )
        )

    train_pairs_by_family = {
        family: [program for program in pair_splits.train if program.family == family]
        for family in ("color", "source", "rank")
    }
    id_programs = tuple(
        program for family in ("color", "source", "rank") for program in train_pairs_by_family[family][:8]
    )
    for program_index, program in enumerate(pair_splits.validation):
        definitions.append(
            TaskDefinition(
                task_id=f"validation_{program_index:02d}",
                split="validation",
                task_kind="seen_pair_new_scene",
                program=program,
                task_name_zh=program.text_zh,
                task_name_en=program.text_en,
                base_train_program_id=program.program_id,
            )
        )
    test_specs = (
        ("test_id", "seen_pair_new_scene", id_programs, "canonical", "id"),
        (
            "test_composition",
            "heldout_ordered_pair",
            pair_splits.composition,
            "canonical",
            "id",
        ),
        (
            "test_paraphrase",
            "seen_program_new_paraphrase",
            id_programs,
            "paraphrase",
            "id",
        ),
        (
            "test_semantic",
            "unseen_three_clause_semantic_macro",
            semantic_macro_programs(),
            "semantic",
            "id",
        ),
        ("test_visual", "seen_program_visual_ood", id_programs, "canonical", "visual_ood"),
    )
    for split, task_kind, programs, surface_kind, scene_domain in test_specs:
        for program_index, program in enumerate(programs):
            if split == "test_semantic":
                name_zh, name_en = _semantic_macro_surface_name(program)
            else:
                name_zh, name_en = _pair_surface_name(program, surface_kind)
            definitions.append(
                TaskDefinition(
                    task_id=f"{split}_{program_index:02d}",
                    split=split,
                    task_kind=task_kind,
                    program=program,
                    task_name_zh=name_zh,
                    task_name_en=name_en,
                    surface_kind=surface_kind,
                    scene_domain=scene_domain,
                    base_train_program_id=(
                        program.program_id if split not in {"test_composition", "test_semantic"} else None
                    ),
                )
            )
    counts = Counter(definition.split for definition in definitions)
    if counts != SPLIT_PROGRAM_COUNTS:
        raise AssertionError(f"task count mismatch: {counts} != {SPLIT_PROGRAM_COUNTS}")
    return tuple(definitions)


def build_episode_plans(
    *,
    train_replicas: int = 50,
    eval_replicas: int = 50,
    seed_namespace: str = DEFAULT_SEED_NAMESPACE,
) -> tuple[EpisodePlan, ...]:
    """Compile immutable physical episode identities.

    The five test splits retain matched structural scene seeds.  A required
    non-empty namespace gives the Franka population a new physical identity
    instead of relabelling the historical dual-sphere episodes.
    """

    if train_replicas < 1 or eval_replicas < 1:
        raise ValueError("replica counts must be positive")
    if not seed_namespace.strip():
        raise ValueError("the Franka dataset requires a non-empty seed namespace")
    prefix = f"{seed_namespace}:"
    plans: list[EpisodePlan] = []
    for definition in build_task_definitions():
        replicas = train_replicas if definition.split == "train" else eval_replicas
        task_index = int(definition.task_id.rsplit("_", 1)[-1]) if definition.split != "train" else None
        for replica_index in range(replicas):
            matched_scene_group = None
            if definition.split.startswith("test_"):
                if task_index is None:  # pragma: no cover
                    raise AssertionError("test task index is missing")
                scene_seed = stable_int(f"{prefix}matched_test_scene:{task_index}:{replica_index}")
                matched_scene_group = task_index * eval_replicas + replica_index
            else:
                scene_seed = stable_int(f"{prefix}{definition.task_id}:scene:{replica_index}")
            plans.append(
                EpisodePlan(
                    episode_id=f"{definition.task_id}_r{replica_index:02d}",
                    task_id=definition.task_id,
                    split=definition.split,
                    task_kind=definition.task_kind,
                    program=definition.program,
                    task_name_zh=definition.task_name_zh,
                    task_name_en=definition.task_name_en,
                    replica_index=replica_index,
                    scene_seed=scene_seed,
                    expert_seed=stable_int(f"{prefix}{definition.program.program_id}:expert:{replica_index}"),
                    surface_kind=definition.surface_kind,
                    scene_domain=definition.scene_domain,
                    base_train_program_id=definition.base_train_program_id,
                    matched_scene_group=matched_scene_group,
                )
            )
    expected = {
        "train": 132 * train_replicas,
        "validation": 6 * eval_replicas,
        "test_id": 24 * eval_replicas,
        "test_composition": 24 * eval_replicas,
        "test_paraphrase": 24 * eval_replicas,
        "test_semantic": 24 * eval_replicas,
        "test_visual": 24 * eval_replicas,
    }
    counts = Counter(plan.split for plan in plans)
    if counts != expected:
        raise AssertionError(f"episode count mismatch: {counts} != {expected}")
    return tuple(plans)


def corrective_seed_for_attempt(plan: EpisodePlan, attempt: int) -> int:
    """Return the frozen corrective seed without changing scene/semantics."""

    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    if attempt == 0:
        return int(plan.expert_seed)
    return stable_int(f"dual-franka-corrective-retry-v1:{plan.scene_seed}:{plan.expert_seed}:{attempt}")


__all__ = [
    "DATASET_ID",
    "DEFAULT_SEED_NAMESPACE",
    "MAX_GENERATION_ATTEMPTS",
    "SPLIT_PROGRAM_COUNTS",
    "EpisodePlan",
    "TaskDefinition",
    "build_episode_plans",
    "build_task_definitions",
    "corrective_seed_for_attempt",
]
