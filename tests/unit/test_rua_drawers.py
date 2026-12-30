"""Exact conjunctions, observation-only control and refusal on missing visual evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_drawers as public
from alpha_gym.data_engine.harness.adapters import libero_operations
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import drawers
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

REFS = [
    *(f"libero_classic/libero_90/{n}" for n in (0, 1, 3, 4, 5, 8, 22, 23, 24, 26, 28, 32)),
    "libero_classic/libero_10/3",
    "libero_pro/libero_goal_task/3",
    *(f"libero_pro/libero_10_{n}/3" for n in ("swap", "lan", "object", "task")),
]


@pytest.mark.parametrize("ref", REFS)
def test_drawer_conjunctions_match_both_interfaces(ref):
    task = registered(ref)
    text = task["instruction"]
    target = drawers.binding(ref)
    goal = target.intent.goal
    assert public_goal(text, task["environment"]) == goal
    family, profiles = bindings(ref)
    assert family == "cabinet_drawer" and set(profiles) == {"robot_rgbd", "benchmark_rgb"}
    for profile in profiles:
        (program,) = programs(goal, profile, registry(task["environment"], profile), {})
        assert program.calls == public.PATHS[goal]
    assert "drawer" in plan(text)[0]
    problem = drawers._problem(target)
    operations = [op.name for op in problem.operators]
    moves = [drawers._identity(target, op) for op in operations]

    def permits(sequence):
        return refinements(dict(goal=goal, alternatives=[dict(moves=sequence)], selected=0), text)

    assert permits(moves)
    assert not permits(moves[:-1])
    assert not permits([dict(moves[0], object="other"), *moves[1:]])
    if len(moves) > 1:
        assert not permits(moves[::-1])
    for i, move in enumerate(moves):
        if "container" in move:
            wrong = moves.copy()
            wrong[i] = dict(move, container="unrequested_compartment")
            assert not permits(wrong)


@pytest.mark.parametrize(
    "text",
    [
        "put the black bowl in the top drawer of the cabinet",
        "do not close the bottom drawer of the cabinet",
        "open the middle drawer and put the bowl inside",
        "put the front butter in the drawer and take it out",
        "close the top drawer of the cabinet and turn the stove on",
        "take the black bowl from the top drawer and put it on plate",
    ],
)
def test_never_discard_a_clause_or_shadow_another_skill(text):
    assert public.requested(text) is None


@pytest.mark.parametrize("direction", [None, [1, 0, 0], [0, 3, 0], [0, np.nan, 0], [0, 1]])
def test_visibility_required_before_motion(direction):
    instruction = "close the top drawer of the cabinet"
    ctx = SimpleNamespace(obs={"instruction": instruction})
    ctx.call = lambda *a, **k: dict(
        status="success", position=[0.0, 0.03, 1.089], frame="world", direction=direction
    )
    assert public.execute(ctx, "drawer_close") == "uncertain"


@pytest.mark.parametrize("ref", REFS)
def test_public_program_calls_exact_declared_path_and_never_marks_pose_as_success(ref):
    instruction = registered(ref)["instruction"]
    intent = public.requested(instruction)
    goal = intent.goal
    calls = []
    stage_log = []

    def locate(tool, *, query):
        assert tool == "locate" and query in public.QUERIES
        calls.append(tool)
        if query == "flush top drawer":
            position = [0.0, -0.205, 1.089]
        elif query.startswith("extended"):
            position = [0.0, -0.055, 0.946 if "bottom" in query else 1.089]
        else:
            position = [-0.12, 0.18, 0.91]
        return dict(status="success", frame="world", position=position, direction=[0, -1, 0])

    def stage(name, point, quat, grip, count, speed):
        assert 0 < count <= 60
        assert np.linalg.norm(quat) == pytest.approx(1.0)
        if point is not None:
            assert np.isfinite(point).all() and 0 < speed <= 0.05
        calls.append("set_gripper" if point is None else "move_to_pose")
        stage_log.append(name)
        return dict(status="success")

    program = SimpleNamespace(goal=goal, calls=public.PATHS[goal])
    ctx = SimpleNamespace(obs={"instruction": instruction}, call=locate, adapter=SimpleNamespace(stage=stage))
    assert libero_operations.execute(ctx, program) == "uncertain"
    assert tuple(calls) == program.calls
    if goal == "drawer_store_close":
        assert stage_log.index("release") < stage_log.index("push")


def test_opening_requires_observed_displacement_before_payload_grasp():
    log = []
    instr = "open the top drawer of the cabinet and put the bowl in it"

    def stage(name, *args):
        log.append(name)
        return dict(status="success")

    ctx = SimpleNamespace(obs={"instruction": instr}, adapter=SimpleNamespace(stage=stage))
    ctx.call = lambda *a, **k: dict(
        status="success", position=[0, 0.125, 1.089], frame="world", direction=[0, -1, 0]
    )
    assert public.execute(ctx, "drawer_open_store") == "uncertain"
    assert "pull" in log and "transport" not in log and "descend" not in log


def test_clearance_must_describe_the_exact_bowl_and_support():
    text = "close the bottom drawer of the cabinet"
    target = drawers.binding("libero_classic/libero_90/22")
    move = drawers._identity(target, "shut")
    clear = dict(
        operator="clear_access", object="akita_black_bowl_1_main", container="worktop", relation="on"
    )
    assert drawers.agrees([clear, move], text, "drawer_close")
    assert not drawers.agrees([clear, move], text, "drawer_change")
    for key in clear:
        assert not drawers.agrees([dict(clear, **{key: "incorrect"}), move], text, "drawer_close")


def test_control_errors_are_not_reclassified_as_uncertain_observations():
    def stage(*args):
        raise ValueError("backend failure")

    ctx = SimpleNamespace(
        obs={"instruction": "close the bottom drawer of the cabinet"}, adapter=SimpleNamespace(stage=stage)
    )
    ctx.call = lambda *a, **k: dict(
        status="success", frame="world", position=[0, 0.08, 0.94], direction=[0, 1, 0]
    )
    with pytest.raises(ValueError, match="backend failure"):
        public.execute(ctx, "drawer_close")


def _sampled_path(**changes):
    from alpha_gym.data_engine.privileged.evaluate import _servo_path

    path = dict(
        joint_waypoints=np.zeros((9, 7)).tolist(),
        gripper_width_m=[0.045] * 9,
        hold_interval=[3, 6],
        contact_waypoints=[1],
        servo_waypoints=[1, 2, 3, 5, 6, 8],
    )
    return _servo_path({**path, **changes})


def test_servo_keeps_full_witness_and_applies_the_wide_grasp_only_while_holding():
    points, closed, servo = _sampled_path(servo_steps=[12, 20, 10, 50, 10, 25])
    assert points.shape == (9, 7)
    assert np.flatnonzero(closed).tolist() == [3, 4, 5]
    assert servo == {1, 2, 3, 5, 6, 8}


@pytest.mark.parametrize(
    "changes",
    [
        {"gripper_width_m": [0.0] * 8},
        {"gripper_width_m": [np.nan] * 9},
        {"joint_waypoints": [[0.0] * 6] * 9},
        {"joint_waypoints": [[np.inf] * 7] * 9},
        {"hold_interval": [False, 6]},
        {"hold_interval": [3, 6.0]},
        {"hold_interval": [3, 9]},
        {"hold_interval": [3, 3]},
        {"servo_steps": [40] * 5},
        {"servo_steps": [True] * 6},
        {"servo_steps": [0] * 6},
        {"servo_steps": [81] * 6},
        {"servo_steps": [12] * 6, "servo_waypoints": None},
        {"servo_waypoints": [True, 2, 3, 5, 6, 8]},
        {"servo_waypoints": [1.0, 2, 3, 5, 6, 8]},
        {"servo_waypoints": [1, 2, 3, 5, 6, 8, 9]},
        {"servo_waypoints": [1, 2, 3, 5, 6, 8, 8]},
        {"servo_waypoints": [1, 3, 2, 5, 6, 8]},
        *[
            {"servo_waypoints": [i for i in (1, 2, 3, 5, 6, 8) if i != missing]}
            for missing in (1, 2, 3, 5, 6, 8)
        ],
    ],
)
def test_reject_corrupt_controls_or_dropped_boundary(changes):
    with pytest.raises(ValueError):
        _sampled_path(**changes)
