"""Validate order, nested payload contacts and retention feedback without a simulator."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_stack as public
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import stack
from alpha_gym.data_engine.privileged.libero_planner import _Panda
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

LEFT = "libero_classic/libero_90/63"
RIGHT = "libero_classic/libero_90/64"


@pytest.mark.parametrize("ref,upper", [(LEFT, 1), (RIGHT, 2)])
def test_both_bowls_are_moved_together_after_nesting(ref, upper):
    pair = stack.binding(ref)
    assert pair.upper == f"akita_black_bowl_{upper}" and pair.lower == f"akita_black_bowl_{3 - upper}"
    text = registered(ref)["instruction"]
    goal = public_goal(text, "libero_classic")
    assert goal == "nest_and_serve"
    family, profiles = bindings(ref)
    assert family == "bowl_stack" and len(profiles) == 2
    for profile in profiles:
        (program,) = programs(goal, profile, registry("libero_classic", profile), {})
        assert program.calls == public.PATH
    assert all(name in plan(text)[1] for name in public.requested(text))
    moves = list(pair.motions())
    assert refinements(dict(goal=goal, selected=0, alternatives=[dict(moves=moves)]), text)
    for bad in (
        moves[::-1],
        moves[1:],
        [moves[0], dict(moves[1], companion=moves[1]["object"])],
        [moves[0], dict(moves[1], container="rack")],
    ):
        assert not stack.agrees(bad, text)
    assert not stack.agrees(moves, registered(RIGHT if ref == LEFT else LEFT)["instruction"])
    p = stack._problem()
    assert not p.operators[1].requires <= p.initial


def _scene(contacts):
    arm = object.__new__(_Panda)
    arm.names = ["table", "top", "base", "gripper0_leftfinger", "gripper0_finger_joint2_tip", "elbow"]
    arm.fingers = {3, 4}
    arm.arm = {3, 4, 5}
    arm.model = SimpleNamespace(geom_bodyid=np.arange(len(arm.names)))
    arm.travel = lambda *a, **kw: True
    arm.data = SimpleNamespace(
        contact=[SimpleNamespace(geom1=a, geom2=b, dist=d) for a, b, d in contacts], ncon=len(contacts)
    )
    return arm


def test_pinch_requires_mutual_contact_and_both_sides():
    contacts = [(1, 2, -0.00005), (1, 3, 0), (2, 4, 0)]

    def pinch(pairs):
        return _scene(pairs).pinch(None, None, (1, 2), 0.004)

    assert pinch(contacts)
    for i in range(3):
        assert not pinch(contacts[:i] + contacts[i + 1 :])
    assert not pinch([contacts[0], contacts[1], (1, 4, 0)])
    assert not _scene(contacts)._collision((1, 2), True)
    for obstacle in ((0, 1, -0.003), (2, 0, -0.003), (5, 1, 0), (5, 0, 0), (1, 2, -0.004)):
        assert _scene([*contacts, obstacle])._collision((1, 2), True)
    assert _scene([(3, 1, 0), (1, 4, 0)]).pinch(None, None, 1, 0.002)


@pytest.mark.parametrize("width", [0.0, 0.008])
def test_no_false_success_or_empty_grasp_transport(width):
    calls = []
    points = {
        "left serving bowl": [-0.12, -0.14, 0.435],
        "right serving bowl": [-0.1, 0.05, 0.435],
        "tray": [0.01, 0.26, 0.437],
    }

    def locate(name, query):
        calls.append(name)
        return dict(status="success", frame="world", position=points[query])

    def stage(phase, pos, *args):
        calls.append("set_gripper" if pos is None else "move_to_pose")
        return dict(status="success", measurements=dict(gripper_width_m=width))

    ctx = SimpleNamespace(
        obs=dict(instruction=registered(LEFT)["instruction"]),
        call=locate,
        adapter=SimpleNamespace(stage=stage),
    )
    assert public.execute(ctx) == "uncertain"
    assert tuple(calls) == (public.PATH if width else public.PATH[:7])
    points["left serving bowl"] = points["right serving bowl"]
    calls.clear()
    assert public.execute(ctx) == "uncertain" and calls == ["locate"] * 3
