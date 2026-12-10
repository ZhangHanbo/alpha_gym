"""Frozen composition resets and a native score for arbitrary tool-driven episodes."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.programs import MoveBlockTask
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import EpisodePlan, build_episode_plans
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import (
    make_composition_scene,
    move_task,
    select_objects,
)


@dataclass(frozen=True)
class ProgramScore:
    target_results: dict[str, bool]
    max_unrequested_displacement_m: float

    @property
    def success(self) -> bool:
        return all(self.target_results.values()) and self.max_unrequested_displacement_m <= 0.015


def max_unrequested_displacement(
    env: CausalDualFrankaEnv,
    initial_positions: dict[str, np.ndarray],
    requested: Collection[str],
) -> float:
    return max(
        (
            float(np.linalg.norm(env.entity_state(name).pose_wxyz[:3] - position))
            for name, position in initial_positions.items()
            if name not in requested
        ),
        default=0.0,
    )


def score_program(
    env: CausalDualFrankaEnv,
    targets: tuple[MoveBlockTask, ...],
    initial_positions: dict[str, np.ndarray],
) -> ProgramScore:
    """Measure current physical placements and the 15 mm collateral limit."""

    target_results = {task.object_name: env.task_succeeded(task) for task in targets}
    return ProgramScore(target_results, max_unrequested_displacement(env, initial_positions, target_results))


@dataclass(frozen=True)
class CompositionEpisode:
    env: CausalDualFrankaEnv
    plan: EpisodePlan
    targets: tuple[MoveBlockTask, ...]
    initial_positions: dict[str, np.ndarray]
    alternatives: tuple[tuple[MoveBlockTask, ...], ...] = ()

    def score(self) -> ProgramScore:
        if not self.alternatives:
            return score_program(self.env, self.targets, self.initial_positions)
        scores = (score_program(self.env, targets, self.initial_positions) for targets in self.alternatives)
        return max(
            scores,
            key=lambda score: (
                score.success,
                sum(score.target_results.values()),
                -score.max_unrequested_displacement_m,
            ),
        )


@lru_cache(maxsize=1)
def _plans() -> dict[str, EpisodePlan]:
    return {plan.episode_id: plan for plan in build_episode_plans()}


def make_composition_episode(task_id: str, *, replica_index: int = 0) -> CompositionEpisode:
    """Reset the declared program replica and capture its evaluator-only goals."""

    from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
        _sample_initial_configuration,
        composition_sim_config,
    )

    if not isinstance(task_id, str) or type(replica_index) is not int or not 0 <= replica_index < 50:
        raise ValueError("Composition requires a task ID and a replica index between 0 and 49")
    plan = _plans().get(f"{task_id}_r{replica_index:02d}")
    if plan is None:
        raise ValueError(f"Unknown frozen composition program {task_id!r}")
    scene = make_composition_scene(plan.scene_seed, domain=plan.scene_domain)
    selections = select_objects(scene, plan.program, expert_seed=plan.expert_seed)
    slots = [0, 0, 0]
    tasks = []
    for clause, object_ids in zip(plan.program.clauses, selections, strict=True):
        for object_id in object_ids:
            tasks.append(move_task(scene, object_id, clause.target, target_slot=slots[clause.target]))
            slots[clause.target] += 1
    alternatives: tuple[tuple[MoveBlockTask, ...], ...] = ()
    if plan.program.family == "any_color":
        (clause,) = plan.program.clauses
        candidates = [index for index, color in enumerate(scene.legacy_colors) if color == clause.selector]
        alternatives = tuple(
            tuple(
                move_task(scene, object_id, clause.target, target_slot=slot)
                for slot, object_id in enumerate(selection)
            )
            for selection in permutations(candidates, len(tasks))
        )
    env = CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config())
    try:
        env.reset(options={"task": tasks[0]})
        _sample_initial_configuration(env, scene_seed=plan.scene_seed)
        positions = {name: env.entity_state(name).pose_wxyz[:3].copy() for name in env.world.object_names}
        return CompositionEpisode(env, plan, tuple(tasks), positions, alternatives)
    except BaseException:
        env.close()
        raise
