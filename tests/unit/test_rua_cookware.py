"""Verify every supported cookware instruction against its native signed conjunction."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_cookware as public
from alpha_gym.data_engine.harness.adapters import libero_operations
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import cookware
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

REFS = [
    *(f"libero_classic/libero_90/{n}" for n in (18, 19, 21, 38, 40, 41, 42, 45)),
    "libero_classic/libero_10/2",
    "libero_classic/libero_10/8",
    *(f"libero_pro/libero_10_{variant}/{n}" for variant in ("swap", "object", "lan") for n in (2, 8)),
    "libero_pro/libero_10_task/2",
]


@pytest.mark.parametrize("ref", REFS)
def test_program_requires_exact_power_condition_and_distinct_pots(ref):
    task = registered(ref)
    text = task["instruction"]
    target = cookware.binding(ref)
    assert target is not None
    goal = target.intent.goal
    assert public_goal(text, task["environment"]) == goal
    family, profiles = bindings(ref)
    assert family == "cookware" and set(profiles) == {"robot_rgbd", "benchmark_rgb"}
    for profile in profiles:
        (program,) = programs(goal, profile, registry(task["environment"], profile), {})
        assert program.calls == public.PATHS[goal]
    assert target.intent.support in plan(text)[0]
    problem = cookware._problem(target)
    powered = ("activated", "burner")
    assert (powered in problem.initial) == target.preserve
    assert (powered in problem.goal) == (target.preserve or target.turn)
    moves = [target.motion(i) for i in range(len(target.objects))]
    if target.turn:
        moves.insert(0, dict(operator="stove_on", handle=target.fixture + "_button"))

    def permits(items):
        return refinements(dict(goal=goal, alternatives=[dict(moves=items)], selected=0), text)

    assert permits(moves)
    assert not permits(moves[1:])
    assert not permits([*moves[:-1], dict(moves[-1], container="wrong_target")])
    assert not permits([*moves[:-1], dict(moves[-1], slot=True)])
    assert not permits([*moves[:-1], dict(moves[-1], relation="by")])
    if len(moves) > 1:
        assert not permits(moves[::-1])
        assert not permits([moves[0], moves[0]])


def test_reject_upstream_left_instruction_with_right_pot_goal():
    ref = "libero_pro/libero_10_task/8"
    assert "left moka pot" in registered(ref)["instruction"]
    assert cookware.binding(ref) is None and not bindings(ref)[1]


@pytest.mark.parametrize("ref", REFS)
def test_public_calls_observe_the_declared_plan_and_only_native_can_succeed(ref):
    text = registered(ref)["instruction"]
    intent = public.requested(text)
    calls = []
    phases = []

    def locate(name, *, query):
        calls.append(name)
        pos = {
            "left moka pot": [-0.2, -0.18, 0.966],
            "right moka pot": [-0.04, 0.26, 0.966],
            "stove knob": [0.035, 0.03, 0.905],
            "two level shelf": [0, -0.26, 1.127],
        }.get(query, [-0.02, -0.25, 0.899])
        return dict(
            status="success",
            position=pos,
            direction=[0, -1, 0] if query == public.SHELF else [1, 0, 0],
            frame="world",
        )

    def stage(name, point, hand, state, budget, speed):
        assert 0 < budget <= 60 and np.linalg.norm(hand) == pytest.approx(1.0)
        calls.append("set_gripper" if point is None else "move_to_pose")
        phases.append(name)
        return {"status": "success"}

    ctx = SimpleNamespace(obs={"instruction": text}, call=locate, adapter=SimpleNamespace(stage=stage))
    program = SimpleNamespace(goal=intent.goal, calls=public.PATHS[intent.goal])
    assert libero_operations.execute(ctx, program) == "uncertain"
    assert tuple(calls) == program.calls
    if intent.goal == "burner_start_place":
        assert phases.index("turn") < phases.index("release") < phases.index("grasp")
    assert phases.count("grasp") == len(intent.items)


def test_duplicate_pot_observations_abort_before_grasp():
    def locate(name, *, query):
        return dict(status="success", position=[0, 0, 1], frame="world", direction=[1, 0, 0])

    ctx = SimpleNamespace(obs={"instruction": "put both moka pots on the stove"}, call=locate)
    assert public.execute(ctx, "burner_pair") == "uncertain"


@pytest.mark.parametrize(
    "instruction",
    [
        "put both moka pots on the shelf",
        "turn off the stove and put the pan on it",
        "turn on the stove and put both moka pots on it then remove them",
    ],
)
def test_unsupported_conjunction_never_drops_a_clause(instruction):
    assert public.requested(instruction) is None


def test_steep_root_grasp_retains_the_handle_slope_and_excludes_shelf():
    for ref in REFS:
        target = cookware.binding(ref)
        if target.intent.items != (public.PAN,):
            continue
        grips = list(cookware._variants(target, "place0"))
        steep = [(offset, tilt) for offset, tilt, _ in grips if tilt > 0.7]
        assert bool(steep) == (target.intent.support != public.SHELF)
        for (_, y, z), _ in steep:
            assert 0.11 < y < 0.13
            assert abs(z - 0.041 - (y - 0.163) * 0.22) < 0.005
