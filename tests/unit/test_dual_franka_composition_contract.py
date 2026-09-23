from __future__ import annotations

from collections import Counter

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
    SPLIT_PROGRAM_COUNTS,
    build_episode_plans,
    build_task_definitions,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import (
    make_composition_scene,
    select_objects,
)


def test_frozen_program_population_and_order() -> None:
    definitions = build_task_definitions()
    assert len(definitions) == 258
    assert Counter(item.split for item in definitions) == SPLIT_PROGRAM_COUNTS
    assert definitions[0].task_id == "train_atomic_00"
    assert definitions[131].task_id == "train_any_11"
    assert definitions[-1].task_id == "test_visual_23"
    assert len({item.task_id for item in definitions}) == len(definitions)


def test_matched_test_scenes_keep_structural_and_robot_identity() -> None:
    plans = build_episode_plans(train_replicas=1, eval_replicas=1)
    matched_zero = [item for item in plans if item.matched_scene_group == 0]
    assert len(matched_zero) == 5
    assert len({item.scene_seed for item in matched_zero}) == 1
    scenes = [make_composition_scene(item.scene_seed, domain=item.scene_domain) for item in matched_zero]
    structural = [
        (
            scene.legacy_colors,
            scene.half_extents_m,
            scene.initial_sources,
            scene.initial_positions,
            scene.initial_yaws,
            scene.semantic_object_ids,
        )
        for scene in scenes
    ]
    assert all(value == structural[0] for value in structural)
    assert Counter(scene.domain for scene in scenes) == {"id": 4, "visual_ood": 1}


def test_scene_discrete_rng_and_multi_solution_selection_are_deterministic() -> None:
    scene = make_composition_scene(248520352)
    assert scene.legacy_colors == (2, 0, 2, 1, 2, 0, 1, 0, 1)
    assert sorted(scene.semantic_object_ids) == list(range(9))
    assert np.allclose(np.asarray(scene.initial_positions)[:, 2], scene.half_extents_m)
    any_color = next(
        definition for definition in build_task_definitions() if definition.task_kind == "multi_solution"
    )
    first = select_objects(scene, any_color.program, expert_seed=17)
    second = select_objects(scene, any_color.program, expert_seed=17)
    assert first == second
    assert len(first[0]) == int(any_color.program.clauses[0].count)
