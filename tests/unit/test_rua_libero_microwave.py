"""The two microwave domains share no instructions, goals, or evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_microwave as public
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.symbolic import SearchStats, search
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import libero_microwave as private
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

CLOSE = "libero_classic/libero_90/33"
OPEN = "libero_classic/libero_90/35"
LOAD = "libero_classic/libero_10/9"
CONFLICT = "libero_pro/libero_10_object/9"

CASES = [
    (CLOSE, "microwave_push", None),
    (OPEN, "microwave_pull", None),
    (LOAD, "microwave_load", "yellow and white mug"),
    (CONFLICT + "@language", "microwave_load", "red mug"),
    ("libero_pro/libero_10_task/9", "microwave_load", "white mug"),
    ("libero_pro/libero_10_lan/9", "microwave_load", "yellow and white mug"),
    ("libero_pro/libero_10_swap/9", "microwave_load", "yellow and white mug"),
]


@pytest.mark.parametrize("ref,goal,cup", CASES)
def test_language_bddl_and_public_program_agree(ref, goal, cup):
    instruction = registered(ref)["instruction"]
    env = ref.split("/")[0]
    assert public_goal(instruction, env) == goal
    intent = private.binding(ref)
    assert intent == public.Intent(goal, cup)
    family, profiles = bindings(ref)
    assert family == "microwave" and len(profiles) == 2
    for p in profiles:
        (program,) = programs(goal, p, registry(env, p), {})
        assert program.calls == public.PATHS[goal]
    expected = list(private.identities(intent))

    def allowed(moves):
        return refinements(dict(goal=goal, selected=0, alternatives=[dict(moves=moves)]), instruction)

    assert allowed(expected)
    assert not allowed(expected[:-1])
    assert not allowed([*expected[:-1], dict(expected[-1], object="stove")])
    assert not allowed([dict(private.CLEAR, object="another_mug"), *expected])
    assert bool(allowed([private.CLEAR, *expected])) == (
        goal != "microwave_pull" and cup != "yellow and white mug"
    )
    if cup:
        assert not allowed(expected[::-1]) and not allowed(expected[1:])
        assert not allowed([dict(expected[0], container="tray"), expected[1]])
        assert cup in " ".join(plan(instruction))
    else:
        assert "handle" in " ".join(plan(instruction))


def test_incompatible_and_cross_benchmark_tasks_remain_separate():
    assert private.binding(CONFLICT) is None
    assert bindings(CONFLICT)[1] == []
    assert public.requested("close the microwave door") is None
    assert public.requested("press the stop button on the microwave") is None
    assert public_goal("close the microwave door", "robocasa365") == "microwave_closed"
    assert public_goal("press the stop button on the microwave", "robocasa365") == "microwave_off"


def test_blocked_chamber_must_be_cleared_before_loading_and_closing():
    problem = private._problem(public.Intent("microwave_load", "white mug"), blocked=True)
    routes = search(problem, lambda op, prefix: [op.name], stats=SearchStats())
    ((route, choices),) = routes
    assert route == choices == ("clear_access", "load_mug", "push_door")
    assert not search(
        problem, lambda op, prefix: [] if op.name == "clear_access" else [op.name], stats=SearchStats()
    )


def _landmarks(side, theta):
    origin = np.array([-0.03, 0.34, 0.92])
    pivot = origin + [-0.1725 * side, -0.088 * side, 0.096]
    handle = public.Hinge(origin, side, pivot, theta).point(theta, 0.2375, -0.054, 0.0)

    def seen(point, **extra):
        return dict(status="success", frame="world", position=point.tolist(), **extra)

    return [seen(origin, direction=[0.0, side, 0.0]), seen(handle), seen(np.array([0.01, 0.0, 0.9]))]


@pytest.mark.parametrize("ref,goal,cup", CASES)
def test_servo_sequence_and_tracking_uncertainty(ref, goal, cup):
    text = registered(ref)["instruction"]
    items = _landmarks(-1.0, 0.0) if ref == OPEN else _landmarks(1.0, -1.73)
    calls = []

    def locate(name, query):
        calls.append(name)
        return items[(*public.QUERIES, cup).index(query)]

    def stage(phase, pos, q, grip, ticks, speed):
        assert np.isclose(np.linalg.norm(q), 1.0) and 0 < ticks <= 60
        if pos is not None:
            assert np.isfinite(pos).all() and 0 < speed <= 0.05
        calls.append("set_gripper" if pos is None else "move_to_pose")
        return dict(status="success", measurements=dict(gripper_width_m=width))

    ctx = SimpleNamespace(obs=dict(instruction=text), call=locate, adapter=SimpleNamespace(stage=stage))
    width = 0.012
    assert public.execute(ctx, goal) == "uncertain" and tuple(calls) == public.PATHS[goal]
    calls.clear()
    width = 0.0
    if goal != "microwave_push":
        assert public.execute(ctx, goal) == "uncertain" and len(calls) < len(public.PATHS[goal])
        calls.clear()
    items[1]["position"] = items[0]["position"]
    assert public.execute(ctx, goal) == "uncertain" and calls == ["locate", "locate"]


def test_spurious_handle_and_closed_door_do_not_authorize_push():
    housing, handle, _ = _landmarks(1.0, 0.0)
    with pytest.raises(ValueError, match="door_not_open"):
        public.estimate(housing, handle, opening=False)
    for direction in ([1, 0, 0], [0, np.nan, 0], None):
        with pytest.raises(ValueError, match="ambiguous_housing"):
            public.estimate(dict(housing, direction=direction), handle, opening=True)
    with pytest.raises(ValueError, match="handle_outside_arc"):
        public.estimate(housing, dict(handle, position=[-0.4, 0.5, 1.016]), opening=False)
