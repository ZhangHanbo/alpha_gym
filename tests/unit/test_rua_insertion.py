"""Bowl access through an observed top opening, including reversed cabinets."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero_insertion as insert
from alpha_gym.data_engine.harness.adapters import libero_landmarks
from alpha_gym.data_engine.harness.adapters.libero import Libero
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.privileged import libero_planner as planner
from alpha_gym.data_engine.rua.context import V6, annotate, matches_annotation
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.tasks.catalog import registered


def handle(y, sign=-1):
    return dict(
        frame="world",
        status="success",
        position=[0.03, y, 1.089],
        direction=[0.0, float(sign), 0.0],
        descriptor_distance=12.0,
    )


@pytest.mark.parametrize(
    "task",
    [
        "libero_classic/libero_goal/3",
        "libero_classic/libero_90/2",
        "libero_classic/libero_90/29",
        "libero_pro/libero_goal_lan/3",
        "libero_pro/libero_goal_object/3",
        "libero_pro/libero_goal_swap/3",
    ],
)
def test_insertion_profiles_share_only_instruction_and_public_calls(task):
    text = registered(task)["instruction"]
    env = task.partition("/")[0]
    assert public_goal(text, env) == "inside"
    assert bindings(task) == ("dish_inside", ["robot_rgbd", "benchmark_rgb"])
    for profile in ("benchmark_rgb", "robot_rgbd"):
        (program,) = programs("inside", profile, registry(env, profile), {})
        assert program.calls == ("open", "carry") and program.profile == profile


def scene(extended, flush, bowl=None, after=None):
    receipts = [
        ("extended top drawer", extended),
        ("flush top drawer", flush),
        (
            "counter bowl",
            bowl or dict(frame="world", status="success", position=[0.01, -0.04, 0.898], radius_m=0.047),
        ),
        ("extended top drawer", after),
    ]

    def call(tool, *, query):
        expected, value = receipts.pop(0)
        assert tool == "locate" and query == expected and value is not None
        return value

    obs = dict(
        instruction="Put the black bowl in the top drawer of the cabinet.",
        cameras={"agentview": {"rgb": np.zeros((128, 128, 3), dtype=np.uint8)}},
    )
    return Libero(SimpleNamespace(tick=0, call=call, profile="benchmark_rgb", obs=obs))


def test_extended_mirrored_drawer_requires_no_pull_and_consumes_access_once():
    adapter = scene(handle(0.06, 1), dict(status="uncertain"))
    trajectory = []

    def run(hand, stages):
        trajectory.extend(stages)
        return dict(status="uncertain")

    adapter._run = run
    result = adapter.open(object="top drawer")
    assert result == dict(status="success", opening="already_open")

    def carry():
        return adapter.carry(object="bowl", target="open top drawer")

    assert carry()["status"] == "uncertain"
    poses = {name: p for name, p, *_ in trajectory}
    assert poses["lower"][1] < -0.04 and poses["descend"][1] > 0.06
    assert carry()["reason"] == "drawer_measurement_required"


def test_stale_access_and_conflicting_images_require_new_measurement():
    missing = dict(status="uncertain")
    for extended, flush in [
        (handle(0.06, 1), handle(-0.14)),
        (missing, missing),
        (dict(handle(0.06), descriptor_distance=float("nan")), missing),
    ]:
        adapter = scene(extended, flush)
        assert insert.prepare(adapter)["status"] == "uncertain"
        assert adapter.access is None
    adapter = scene(handle(-0.04), missing)
    assert insert.prepare(adapter)["status"] == "success"
    adapter.ctx.tick += 1
    assert insert.insert(adapter)["reason"] == "drawer_measurement_required"


@pytest.mark.parametrize(
    "changed",
    [
        dict(status="uncertain"),
        handle(-0.069),
        handle(-0.02, 1),
        dict(handle(-0.02), position=[0.101, -0.02, 1.089]),
    ],
)
def test_unverified_pull_never_authorizes_transfer(monkeypatch, changed):
    monkeypatch.setattr(insert.drawers, "_open", lambda *a, **kw: "success")
    adapter = scene(dict(status="uncertain"), handle(-0.14), after=changed)
    assert insert.prepare(adapter)["status"] == "uncertain"
    assert adapter.access is None


def test_partial_slide_tracked_along_original_axis(monkeypatch):
    monkeypatch.setattr(insert.drawers, "_open", lambda *a, **kw: "success")
    adapter = scene(
        dict(status="uncertain"), handle(-0.14), after=dict(handle(-0.02), descriptor_distance=31.0)
    )
    reply = insert.prepare(adapter)
    assert reply["status"] == "success"
    np.testing.assert_allclose(reply["displacement_m"], [0.0, 0.12, 0.0])


def test_yellow_front_requires_current_surface_and_seam():
    model = libero_landmarks._filters("flush top drawer")[0][0]
    fixed = libero_landmarks._point((38, 66), model["height"], model["plane"])
    rgb = np.zeros((128, 128, 3), np.uint8)
    with pytest.raises(ValueError, match="drawer_floor"):
        insert._yellow_lip(rgb, fixed)
    rgb[58:75, 30:58] = [172, 144, 91]
    with pytest.raises(ValueError, match="drawer_lip"):
        insert._yellow_lip(rgb, fixed)
    rgb[58:75, 61:64] = [172, 144, 91]
    lip = insert._yellow_lip(rgb, fixed)
    assert 0.115 < lip[1] - fixed[1] < 0.14
    with pytest.raises(ValueError, match="128px"):
        insert._yellow_lip(rgb[:64], fixed)


def test_insertion_labels_only_use_visible_access_evidence():
    text = "Put the black bowl in the top drawer of the cabinet."
    access = dict(tool="open", arguments=dict(object="top drawer"))
    place = dict(tool="carry", arguments=dict(object="bowl", target="open top drawer"))
    previous = dict(action=access, receipt=dict(status="success", opening="already_open"))
    new = annotate(text, [place], previous)
    assert "already open" in new["rationale"]
    assert new["evidence"]["opening"] == "already_open"
    old = annotate(text, [place], previous, version=V6)
    assert old["plan"] != new["plan"] and matches_annotation(old, text, [place], previous)
    assert not matches_annotation(dict(new, source=V6), text, [place], previous)
    assert "before pulling" in annotate(text, [access], None)["rationale"]


@pytest.mark.parametrize("radius", [0.047, 0.071])
def test_private_rim_excludes_body_sides_visual_mesh_and_neighbours(radius):
    center = np.array([0.18, -0.23, 0.9])
    offsets = np.array(
        [
            [0, radius, 0.04],
            [-radius, 0, 0.039],
            [0, 0, -0.01],
            [0, 0, 0.3],
            [0, 0, 0.2],
        ]
    )
    arm = SimpleNamespace(
        model=SimpleNamespace(geom_bodyid=np.array([0, 0, 0, 0, 1]), geom_contype=np.array([1, 1, 1, 0, 1])),
        data=SimpleNamespace(geom_xpos=center + offsets, xpos=center[None]),
    )
    r, height = planner._rim_geometry(arm, 0)
    assert (r, height) == pytest.approx((radius, 0.0395))
    options = list(
        planner._insertion_angles(reversed_slide=False, large=r > planner._WIDE_RIM_M, paired=False)
    )
    assert (options[0][1] == 0) == (radius < 0.06)
    assert any(pitch > 0 for yaw, pitch in options)
    mirrored = planner._insertion_angles(reversed_slide=True, large=False, paired=False)
    assert all(np.cos(yaw) < 0 and pitch < 0 for yaw, pitch in mirrored)
