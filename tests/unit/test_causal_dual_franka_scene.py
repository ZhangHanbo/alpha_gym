"""Causal-scene determinism and no-shortcut semantics."""

import numpy as np
import pytest

from alpha_gym.benchmarks.causal_dual_franka import (
    make_cross_table_task,
    make_scene_spec,
    parse_instruction,
)


def test_scene_is_deterministic_and_physically_graspable():
    first = make_scene_spec(17)
    second = make_scene_spec(17)
    different = make_scene_spec(18)
    assert first.sha256 == second.sha256
    assert first.sha256 != different.sha256
    widths = np.asarray(first.half_extents_m) * 2.0
    assert widths.min() == pytest.approx(0.0432)
    assert widths.max() == pytest.approx(0.0688)


def test_semantic_ids_are_not_physical_slot_ids_and_instruction_round_trips():
    scene = make_scene_spec(7)
    assert sorted(scene.semantic_object_ids) == list(range(9))
    assert scene.semantic_object_ids != tuple(range(9))
    task = make_cross_table_task(scene, direction="left_to_right")
    parsed = parse_instruction(scene, task.instruction)
    assert parsed.physical_object_id == task.physical_object_id
    assert parsed.semantic_object_id == task.semantic_object_id
    assert parsed.requires_handover


def test_scene_keeps_conservative_gripper_approach_clearance():
    scene = make_scene_spec(5)
    for source in range(3):
        members = [i for i, value in enumerate(scene.initial_sources) if value == source]
        for position, first in enumerate(members):
            for second in members[position + 1 :]:
                distance = np.linalg.norm(
                    np.asarray(scene.initial_positions[first][:2])
                    - np.asarray(scene.initial_positions[second][:2])
                )
                required = np.sqrt(2.0) * (scene.half_extents_m[first] + scene.half_extents_m[second]) + 0.030
                assert distance >= required - 1e-9
