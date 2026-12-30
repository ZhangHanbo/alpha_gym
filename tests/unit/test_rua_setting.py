"""Every table-setting clause must survive perception, planning and supervision."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_setting as table
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import setting
from alpha_gym.data_engine.privileged.setting import binding
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered

CLASSIC = [f"libero_classic/libero_90/{i}" for i in (34, *range(65, 73), 76, 84, 85)]
PAIRS = [
    f"{edition}/{suite}/{number}"
    for edition, suite in (
        ("libero_classic", "libero_10"),
        *(("libero_pro", f"libero_10_{k}") for k in ("object", "task", "lan", "swap")),
    )
    for number in (4, 6)
    if not (number == 6 and suite.endswith("object"))
]


@pytest.mark.parametrize("ref", CLASSIC + PAIRS)
def test_bddl_and_accepted_conjunction(ref):
    entry = registered(ref)
    instruction = entry["instruction"]
    placements = binding(ref)
    goal = public_goal(instruction, entry["environment"])
    assert goal == ("set_pair" if ref in PAIRS else "set_table")
    assert len(placements) == (2 if ref in PAIRS else 1)
    assert len(plan(instruction)) == 1 + 2 * len(placements)
    family, profiles = bindings(ref)
    assert family == "place_setting"
    assert set(profiles) == {"robot_rgbd", "benchmark_rgb"}
    for profile in profiles:
        (program,) = programs(goal, profile, registry(entry["environment"], profile), {})
        assert program.calls == table.PATHS[goal]
    moves = [
        dict(operator="carry", relation="on", object=obj + "_main", container=site, destination=dest)
        for obj, site, dest in reversed(placements)
    ]
    teacher = dict(goal=goal, selected=0, alternatives=[dict(moves=moves)])
    assert refinements(teacher, instruction)[0]["effect"] == goal
    moves[0]["container"] = "plate_42"
    assert not refinements(teacher, instruction)
    moves.pop(0)
    assert not refinements(teacher, instruction)


def test_changed_objects_in_pro_without_updated_language_are_unbound():
    ref = "libero_pro/libero_10_object/6"
    assert not binding(ref)
    assert bindings(ref) == (None, [])
    assert not table.requested("put the white mug on the left plate and turn on the stove")
    assert not table.requested("put the white mug on the left plate and put the white mug on the right plate")


def test_reacquire_after_retreat_instead_of_blind_transfer():
    instruction = registered(PAIRS[0])["instruction"]
    calls = []
    stages = []

    def locate(tool, query):
        calls.append((query, len(stages)))
        if query == "yellow and white mug":
            return {"status": "uncertain"}
        return dict(
            status="success", position=[0.01, 0.2 if "plate" in query else -0.12, 0.44], frame="world"
        )

    def stage(name, point, quat, *args):
        stages.append(name)
        assert np.linalg.norm(quat) == pytest.approx(1.0)
        return dict(status="success", measurements={"gripper_width_m": 0.01})

    ctx = SimpleNamespace(obs={"instruction": instruction}, call=locate, adapter=SimpleNamespace(stage=stage))
    assert table.serve(ctx) == "uncertain"
    assert calls[-1] == ("yellow and white mug", 9)
    assert stages[-1] == "retreat" and stages.count("pinch") == 1
    assert calls[:2] == [("left dessert plate", 0), ("right dessert plate", 0)]


def test_incompatible_supports_do_not_produce_a_motion():
    obs = dict(position=[0, 0, 0.435], frame="world")
    for xyz in ([0, 0, 0.44], [0.1, 0.2, 0.89], [0.2, np.nan, 0.44]):
        with pytest.raises(ValueError):
            table.trajectory("white mug", "dessert plate", obs, dict(obs, position=xyz))


@pytest.mark.parametrize("number", (76, 85))
def test_desk_target_leaves_space_for_the_attached_cup(monkeypatch, number):
    (assignment,) = binding(f"libero_classic/libero_90/{number}")
    name, _, label = assignment
    assert label == "right of the caddy"
    _, offsets, _, center, _ = setting._GRIPS[name]
    site = np.array([-0.40, 0.15, 0.867])
    cup = np.array([-0.11, 0.01, 0.885])
    arm = SimpleNamespace(
        model=SimpleNamespace(body=lambda _: SimpleNamespace(id=0), site=lambda _: SimpleNamespace(id=0)),
        data=SimpleNamespace(xpos=[cup.copy()], site_xpos=[site.copy()]),
    )

    def check_path(_, link, grip, rotation, target, turn, cruise, gap, *, via):
        assert link == 0
        assert cruise - grip[2] > 0.16 and via[2] > cruise
        assert target[1] > site[1] + 0.05
        landed = target + turn @ rotation.T @ (cup + [0, center, 0] - grip)
        assert np.all(np.abs(landed[:2] - site[:2]) < 0.05)
        assert landed[1] > site[1] + 0.02
        return {"operator": "carry"}

    monkeypatch.setattr(setting, "transfer", check_path)
    assert setting._sample(arm, assignment, offsets[0], 0.0, 0.0, 0.17)["container"] == assignment[1]
    np.testing.assert_array_equal(arm.data.xpos[0], cup)
    np.testing.assert_array_equal(arm.data.site_xpos[0], site)


def test_leave_clearance_for_the_tall_mug_before_the_second_release():
    src = dict(position=[-0.09, 0.10, 0.45], frame="world")
    plate = dict(position=[0.15, 0.0, 0.44], frame="world")
    mug, carton = table.requested(registered("libero_pro/libero_10_task/6")["instruction"])
    first = table.trajectory(*mug, src, plate, tall_pair=True)
    second = table.trajectory(*carton, src, plate, tall_pair=True)
    ordinary = table.trajectory(*carton, src, plate)
    assert first[-1][1][1] < first[-3][1][1]
    assert second[-3][0] == "lower"
    x, y, z = second[-3][1]
    assert 0.10 < x < 0.20 and 0.05 < y < 0.15
    assert ordinary[-3][1][2] + 0.09 < z < second[-4][1][2]
    with pytest.raises(ValueError, match="incompatible"):
        table.trajectory("pudding pack", "left of the plate", src, plate, tall_pair=True)
