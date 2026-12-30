"""Round items in the back compartment use distinct rim grasps from books."""

from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.harness.adapters import libero_caddy as public
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import caddy
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered


@pytest.mark.parametrize(
    "suffix,name", [("object/5@language", "black_bowl_1"), ("task/5", "white_yellow_mug_1")]
)
def test_caddy_independent_binding_and_closed_loop_approach(suffix, name):
    ref = "libero_pro/libero_10_" + suffix
    instruction = registered(ref)["instruction"]
    query = public.vessel(instruction)
    assert query in plan(instruction)[0] and not public.requested(instruction)
    assert caddy.vessel_binding(ref) == name
    goal = public_goal(instruction, "libero_pro")
    assert goal == "stow_vessel"
    move = dict(
        operator="carry", object=name + "_main", relation="inside", container=caddy.BACK, compartment="back"
    )

    def allowed(value):
        return refinements(dict(goal=goal, selected=0, alternatives=[dict(moves=[value])]), instruction)

    assert allowed(move)
    for wrong in (
        dict(container="left"),
        dict(object="black_book_1_main"),
        dict(compartment="front"),
        dict(relation="on"),
    ):
        assert not allowed({**move, **wrong})
    family, profiles = bindings(ref)
    assert family == "desk_caddy" and len(profiles) == 2
    for prof in profiles:
        (program,) = programs(goal, prof, registry("libero_pro", prof), {})
        assert program.calls == public.PATH
    calls = []

    def locate(name, query):
        calls.append(name)
        pos = [-0.4, -0.14, 0.887] if query == "desk caddy" else [-0.1, 0, 0.885]
        return dict(status="success", frame="world", position=pos)

    def stage(phase, point, *rest):
        calls.append("set_gripper" if point is None else "move_to_pose")
        return dict(status="success", measurements=dict(gripper_width_m=width))

    ctx = SimpleNamespace(
        obs=dict(instruction=instruction), call=locate, adapter=SimpleNamespace(stage=stage)
    )
    width = 0.008
    assert public.stow_vessel(ctx) == "uncertain" and tuple(calls) == public.PATH
    calls.clear()
    width = 0.0
    assert public.stow_vessel(ctx) == "uncertain" and tuple(calls) == public.PATH[:6]


def test_missing_book_is_not_a_bowl_label():
    raw = "libero_pro/libero_10_object/5"
    assert caddy.binding(raw) is None and caddy.vessel_binding(raw) is None
    assert bindings(raw) == (None, [])
    assert not public.vessel(registered(raw)["instruction"])
