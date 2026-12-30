"""A new operator must match language, the independent goal and the current observation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import groceries, libero_landmarks, libero_stove
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged.groceries import binding
from alpha_gym.data_engine.privileged.stove import binding as burner
from alpha_gym.data_engine.rua.context import V2, annotate
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

KNOBS = (
    "libero_classic/libero_goal/7",
    *(f"libero_classic/libero_90/{n}" for n in (20, 39, 44)),
    *(f"libero_pro/libero_goal_{variant}/7" for variant in ("lan", "swap", "task", "object")),
)
TRAYS = tuple(f"libero_classic/libero_90/{n}" for n in (55, 56, 57, 58, 59, 61, 62))


@pytest.mark.parametrize("ref", (*KNOBS, *TRAYS))
def test_upstream_effect_match(ref):
    item = registered(ref)
    instruction = item["instruction"]
    goal = public_goal(instruction, item["environment"])
    family, profiles = bindings(ref)
    if ref in KNOBS:
        assert family == "stove_switch" and goal == burner(ref)[0]
        moves = [dict(operator=goal)]
    else:
        assert family == "tray_transfer" and goal == "tray"
        names, container = binding(ref)
        moves = [dict(operator="carry", relation="inside", object=names[0], container=container)]
    teacher = dict(goal=goal, alternatives=[dict(moves=moves)], selected=0)
    assert refinements(teacher, instruction)[0]["effect"] == goal
    assert set(profiles) == {"robot_rgbd", "benchmark_rgb"}
    for profile in profiles:
        specs = registry(item["environment"], profile)
        (program,) = programs(goal, profile, specs, {})
        assert program.calls == (libero_stove.PATH if ref in KNOBS else groceries.PATH)
    moves[0].update(operator="stove_off" if goal == "stove_on" else "stove_on")
    assert not refinements(teacher, instruction)


@pytest.mark.parametrize(
    "task", ("libero_90/21", "libero_90/45", "libero_10/2", "libero_90/60", "libero_90/63")
)
def test_never_drop_a_conjunct_or_change_an_object(task):
    ref = "libero_classic/" + task
    instruction = registered(ref)["instruction"]
    assert not groceries.requested(instruction)
    assert not libero_stove.requested(instruction)
    assert not burner(ref) and not binding(ref)
    assert bindings(ref)[0] not in {"stove_switch", "tray_transfer"}


def test_wrong_container_is_not_a_witness():
    instruction = "pick up the butter and put it in the tray"
    move = dict(operator="carry", relation="inside", object="butter_1_main", container="basket_1_main")
    assert not refinements(dict(goal="tray", alternatives=[dict(moves=[move])], selected=0), instruction)
    with pytest.raises(ValueError, match="tray"):
        groceries.trajectory(
            "butter", dict(position=[0, 0, 0.43]), dict(position=[0.23, 0.2, 0.43], height_m=0.15), tray=True
        )


def test_only_observed_geometry_drives_a_turn():
    stages = []

    def stage(*args):
        stages.append(args)
        return {"status": "success"}

    visible = dict(status="success", position=[-0.41, 0.22, 0.905], direction=[1, 0, 0])
    ctx = SimpleNamespace(
        obs={"instruction": "turn on the stove"},
        call=lambda name, query: visible,
        adapter=SimpleNamespace(stage=stage),
    )
    # The controller must not self-certify the effect from a reached pose.
    assert libero_stove.turn(ctx, "stove_on") == "uncertain"
    assert [s[0] for s in stages] == ["approach", "descend", "squeeze", *(["turn"] * 4)]
    initial = stages[0][1]
    stages.clear()
    visible["position"][1] += 0.042
    assert libero_stove.turn(ctx, "stove_on") == "uncertain"
    np.testing.assert_allclose(stages[0][1] - initial, [0, 0.042, 0])
    stages.clear()
    visible.update(status="uncertain")
    assert libero_stove.turn(ctx, "stove_on") == "uncertain" and not stages


@pytest.mark.parametrize("query", ("tray", "stove knob"))
def test_no_visibility_no_motion(query):
    assert libero_landmarks.locate({"rgb": np.zeros((128, 128, 3), "u1")}, query)["status"] != "success"
    assert libero_landmarks.locate({"rgb": np.zeros((127, 128, 3), "u1")}, query)["status"] != "success"


def test_turn_annotation_uses_the_previous_measurement():
    text = "turn off the stove"
    current = dict(tool="move_to_pose", arguments=dict(position=[-0.21, 0.3, 1.0], grip="open"))
    prior = dict(
        action=dict(tool="locate", arguments=dict(query="stove knob")),
        receipt=dict(status="success", direction=[0, 1, 0]),
    )
    label = annotate(text, [current], prior)
    assert "stove is off" in label["plan"][-1] and label["evidence"]["direction"] == [0, 1, 0]
    assert label["plan"] != annotate(text, [current], prior, version=V2)["plan"]


def test_book_controller_requires_a_matching_bddl_target():
    from alpha_gym.data_engine.harness.adapters import libero_caddy
    from alpha_gym.data_engine.privileged.caddy import binding as compartment

    for ref in ("libero_pro/libero_10_lan/5", "libero_classic/libero_90/73"):
        item = registered(ref)
        assert compartment(ref) == libero_caddy.requested(item["instruction"])
        family, profiles = bindings(ref)
        assert family == "book_insertion"
        for profile in profiles:
            (prog,) = programs("stow_book", profile, registry(item["environment"], profile), {})
            assert prog.calls == libero_caddy.PATH
    swapped = "libero_pro/libero_10_object/5"
    assert libero_caddy.requested(registered(swapped)["instruction"]) == "back"
    assert compartment(swapped) is None and bindings(swapped) == (None, [])


def test_book_path_tracks_the_observed_compartment_and_pinching_axis():
    from alpha_gym.data_engine.harness.adapters.libero_caddy import trajectory

    book = dict(position=[0, 0, 0.87], direction=[0, 1, 0])
    caddy = dict(position=[0.1, 0.12, 0.8])
    left = trajectory(book, caddy, "left")
    right = trajectory(book, caddy, "right")
    assert left[0][2] == 0 and left[6][1][1] < right[6][1][1]
    for axis in (None, [0, 0], [0, 0, 0], [0, float("nan"), 0], [0, 0, 1]):
        with pytest.raises(ValueError, match="upright"):
            trajectory(dict(book, direction=axis), caddy, "back")
    with pytest.raises(ValueError, match="upright"):
        trajectory(book, {"position": [float("inf"), 0, 0.8]}, "front")
