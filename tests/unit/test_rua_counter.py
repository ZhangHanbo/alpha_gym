"""Cross-check every grounded counter effect against the public observation path."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_counter as counter
from alpha_gym.data_engine.harness.adapters import libero_spatial
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged.counter import _crowded_burner, _placement, binding
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

CLASSIC = [f"libero_classic/libero_90/{i}" for i in (10, 15, 16, 17, 25, 27, 31, 36, 37, 43, 60)]
GOALS = [
    f"{edition}/{suite}/{number}"
    for edition, suite in (
        ("libero_classic", "libero_goal"),
        *(("libero_pro", f"libero_goal_{k}") for k in ("object", "task", "lan", "swap")),
    )
    for number in (1, 2, 4, 6, 9)
]


@pytest.mark.parametrize("ref", CLASSIC + GOALS + ["libero_pro/libero_goal_task/8"])
def test_exact_counter_transfer(ref):
    task = registered(ref)
    text = task["instruction"]
    obj, site, relation, intent = binding(ref)
    assert intent == counter.requested(text)
    family, profiles = bindings(ref)
    assert family == "counter_transfer" == public_goal(text, task["environment"])
    assert set(profiles) == {"robot_rgbd", "benchmark_rgb"}
    for profile in profiles:
        (program,) = programs(family, profile, registry(task["environment"], profile), {})
        assert program.calls == counter.PATH
    carry = dict(operator="carry", object=obj + "_main", container=site, relation=relation)
    teacher = dict(goal=family, selected=0, alternatives=[dict(moves=[carry])])
    assert refinements(teacher, text)[0]["effect"] == family
    for key, value in (("relation", "different"), ("container", "other"), ("object", "other_main")):
        teacher["alternatives"][0]["moves"] = [{**carry, key: value}]
        assert not refinements(teacher, text)
    teacher["alternatives"][0]["moves"] = [carry, carry]
    assert not refinements(teacher, text)


@pytest.mark.parametrize(
    "rack,expected",
    [
        ((-0.251, -0.175, 1.137), True),
        ((-0.251, -0.175, 0.936), False),
        ((-0.250, 0.175, 1.137), False),
        ((0.251, -0.175, 1.137), False),
    ],
)
def test_rack_clearance_uses_relative_geometry_and_preserves_site(rack, expected):
    site = "flat_stove_1_cook_region"
    model = SimpleNamespace(
        nsite=2,
        site=lambda name: SimpleNamespace(
            id=0 if name == site else 1, name=site if name == 0 else "wine_rack_1_top_region"
        ),
    )
    stove = [-0.125, -0.235, 0.905]
    data = SimpleNamespace(site_xpos=np.array([stove, rack]))
    arm = SimpleNamespace(model=model, data=data)
    crowded = _crowded_burner(arm, site)
    assert crowded is expected
    target = _placement(arm, site, "counter bowl", "burner surface", crowded=crowded)
    assert np.all(np.abs((target - stove)[:2]) < 0.075)
    assert (target[1] < stove[1]) == expected
    np.testing.assert_array_equal(data.site_xpos[0], stove)


@pytest.mark.parametrize(
    "text",
    [
        "push the plate to the front of the stove",
        "put the plate on the stove and close the drawer",
        "put the bowl on the bowl",
        "put a lamp on the rack",
    ],
)
def test_unsupported_intents_do_not_move(text):
    assert not counter.requested(text)
    assert counter.place(SimpleNamespace(obs={"instruction": text})) == "unsupported"


def test_pixel_geometry_and_slip():
    source = dict(status="success", frame="world", position=[0.0, 0.1, 0.9], radius_m=0.046)
    anchor = dict(status="success", frame="world", position=[-0.15, -0.1, 0.91])
    path = counter.trajectory("counter bowl", "burner surface", source, anchor)
    np.testing.assert_allclose(path[1][1], [0.0, 0.147, 0.93])
    assert path[4][1][2] >= 1.23
    for bad in [
        dict(frame="base"),
        dict(position=[1, np.nan, 0.9]),
        dict(radius_m=0.2),
        dict(position=anchor["position"]),
    ]:
        with pytest.raises(ValueError):
            counter.trajectory("counter bowl", "burner surface", {**source, **bad}, anchor)
    phases = []

    def stage(phase, *args):
        phases.append(phase)
        return dict(status="success", measurements={"gripper_width_m": 0.0})

    ctx = SimpleNamespace(
        obs={"instruction": "put the bowl on the stove"},
        adapter=SimpleNamespace(stage=stage),
        call=lambda tool, query: source if query == "counter bowl" else anchor,
    )
    assert counter.place(ctx) == "uncertain"
    assert phases == ["approach", "descend", "pinch", "lift"]


@pytest.mark.parametrize(
    "text,name",
    [
        ("Put the black bowl at the back on the plate.", "rear black bowl"),
        ("put the black bowl at the front on the plate", "front black bowl"),
        ("put the middle black bowl on the plate", "middle black bowl"),
        ("place the bowl on top of the plate", "counter bowl"),
        ("put the black bowl on the plate", "counter bowl"),
        ("put the black bowl in the drawer", None),
        ("put the black bowl next to the plate on the plate", None),
        ("open the drawer and put the bowl on the plate", None),
    ],
)
def test_isolated_bowl_request(text, name):
    assert counter.plate_source(text) == name


def test_three_bowl_order_is_consistent_across_views():
    candidates = [(np.array([x, 0.11, 0.945]), 0.051, 21) for x in [0.1, -0.16, -0.02]]
    for key, x in (("front", 0.10), ("back", -0.16), ("middle", -0.02)):
        point, *_ = libero_spatial._rank(key, None, None, 0.90, candidates)
        assert point[0] == x
    with pytest.raises(ValueError, match="ambiguous_bowl_order"):
        libero_spatial._rank("front", None, None, 0.90, candidates[:2])
