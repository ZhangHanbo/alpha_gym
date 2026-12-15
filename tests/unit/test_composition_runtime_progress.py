from types import SimpleNamespace

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp_compose.legacy_schema import Clause, ProgramSpec
from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import ProgramProgress
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene, move_task
from alpha_gym.benchmarks.placement import PlacementCriteria


def states_for(scene):
    return [
        SimpleNamespace(
            pose_wxyz=np.r_[position, 1.0, 0.0, 0.0, 0.0],
            linear_velocity=np.zeros(3),
            angular_velocity=np.zeros(3),
        )
        for position in scene.initial_positions
    ]


def observe(progress, states, start):
    for step in range(start, start + 5):
        progress.update(step, states, np.ones(9), np.zeros(9))


def put_clause(progress, states, clause_index):
    clause = progress.program.clauses[clause_index]
    for slot, object_id in enumerate(progress.candidates[clause_index]):
        states[object_id].pose_wxyz[:3] = move_task(
            progress.scene, object_id, clause.target, target_slot=slot
        ).target_position


def test_full_program_requires_ordered_physical_coverage_and_release():
    scene = make_composition_scene(12)
    program = ProgramSpec("test", (Clause("color", 0, 0), Clause("color", 2, 1)), "color")
    progress = ProgramProgress(scene, program, PlacementCriteria())
    states = states_for(scene)
    put_clause(progress, states, 0)
    observe(progress, states, 1)
    assert not progress.report()["success"]
    put_clause(progress, states, 1)
    observe(progress, states, 6)
    assert progress.report()["success"]
    object_id = progress.candidates[0][0]
    states[object_id].linear_velocity[0] = 0.1
    observe(progress, states, 11)
    assert not progress.report()["success"]


def test_same_final_objects_in_reverse_clause_order_fail():
    scene = make_composition_scene(12)
    program = ProgramSpec("test", (Clause("color", 0, 0), Clause("color", 2, 1)), "color")
    progress = ProgramProgress(scene, program, PlacementCriteria())
    states = states_for(scene)
    put_clause(progress, states, 1)
    observe(progress, states, 1)
    put_clause(progress, states, 0)
    observe(progress, states, 6)
    assert progress.report()["ordered_coverage_complete"]
    assert not progress.report()["success"]
    assert progress.report()["failure_code"] == "ORDER_DEPENDENCY_VIOLATION"


def test_later_motion_cannot_share_the_preceding_completion_tick():
    scene = make_composition_scene(12)
    program = ProgramSpec("tie", (Clause("rank", 0, "largest", 1), Clause("rank", 2, "smallest", 1)), "rank")
    progress = ProgramProgress(scene, program, PlacementCriteria())
    states = states_for(scene)
    put_clause(progress, states, 0)
    for step in range(1, 5):
        progress.update(step, states, np.ones(9), np.zeros(9))
    put_clause(progress, states, 1)
    progress.update(5, states, np.ones(9), np.zeros(9))
    assert progress.report()["failure_code"] == "ORDER_DEPENDENCY_VIOLATION"


def test_any_color_accepts_alternative_member_but_rejects_collateral_and_held_object():
    scene = make_composition_scene(12)
    program = ProgramSpec("any", (Clause("any_color", 1, 0, 1),), "any_color")
    progress = ProgramProgress(scene, program, PlacementCriteria())
    states = states_for(scene)
    object_id = progress.candidates[0][-1]
    states[object_id].pose_wxyz[:3] = move_task(scene, object_id, 1, target_slot=2).target_position
    for step in range(1, 6):
        force = np.zeros(9)
        force[object_id] = 1.0
        progress.update(step, states, np.ones(9), force)
    assert not progress.report()["success"]
    observe(progress, states, 6)
    assert progress.report()["success"]
    other = next(index for index in range(9) if index != object_id)
    states[other].pose_wxyz[0] += 0.016
    observe(progress, states, 11)
    assert not progress.report()["success"]
    assert progress.report()["maximum_unrequested_displacement_m"] > 0.015


def test_progress_report_cannot_rewrite_required_counts_or_placement_history():
    scene = make_composition_scene(12)
    program = ProgramSpec("test", (Clause("color", 0, 0), Clause("color", 2, 1)), "color")
    progress = ProgramProgress(scene, program, PlacementCriteria())
    states = states_for(scene)
    put_clause(progress, states, 0)
    observe(progress, states, 1)
    report = progress.report()
    report["required_counts"][1] = 0
    report["placement_events"][0]["object_id"] = -1
    actual = progress.report()
    assert actual["required_counts"][1] > 0
    assert actual["placement_events"][0]["object_id"] >= 0
    assert not actual["success"]
