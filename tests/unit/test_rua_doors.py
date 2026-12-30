"""Door and faucet refinements bind to the requested fixture and fail closed."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged.kitchen_doors import TASKS
from alpha_gym.data_engine.rua.context import plan
from alpha_gym.data_engine.rua.coverage import bindings

CASES = [
    ("CloseOven", "Close the oven door.", [0.53, 0.57, -0.25], 1.15),
    ("CloseDishwasher", "Close the dishwasher door.", [0.46, -0.56, -0.6], 0.55),
    ("CloseMicrowave", "Close the microwave door.", [0.405, 0.36, 0.88], -1.45),
    ("TurnOffSinkFaucet", "Turn off the sink faucet.", [0.7, -0.16, 0.26], 0.46),
]


@pytest.mark.parametrize("task,text,pivot,angle", CASES)
def test_independent_contact_program(task, text, pivot, angle):
    goal, joint, fixture = TASKS[task]
    assert public_goal(text, "robocasa365") == goal
    family, profiles = bindings("robocasa365/" + task)
    assert family == goal and "robot_rgbd" in profiles
    assert len(plan(text)) == 3
    for profile in profiles:
        (program,) = programs(goal, profile, registry("robocasa365", profile), {})
        calls = []

        def call(tool, **args):
            calls.append(tool)
            if tool == "locate":
                assert args["query"] == doors.QUERIES[goal]
                return dict(status="success", frame="robot_base", position=pivot, angle_rad=angle)
            assert np.isfinite(args["position"]).all() and 1 <= args["steps"] <= 80 and args["closed"]
            return dict(status="success")

        assert doors.close(SimpleNamespace(call=call), goal) == "uncertain"
        assert tuple(calls) == program.calls
    witness = dict(operator="sweep_hinge", object="body_" + joint, fixture=fixture)
    teacher = dict(goal=goal, selected=0, alternatives=[dict(moves=[witness])])
    assert refinements(teacher, text)[0]["effect"] == goal
    witness["fixture"] = "other"
    assert not refinements(teacher, text)
    witness.update(fixture=fixture, object="cabinet_latch")
    assert not refinements(teacher, text)


@pytest.mark.parametrize("task,text,pivot,angle", CASES)
def test_no_motion_with_absent_or_untrusted_measurement(task, text, pivot, angle):
    goal = TASKS[task][0]
    obs = dict(cameras={}, instruction=text, proprioception={})
    ctx = SimpleNamespace(obs=obs, env_id="robocasa365", profile="robot_rgbd")
    adapter = Mobile(ctx)

    def call(tool, **args):
        assert tool == "locate"
        return adapter.execute(tool, **args)

    ctx.call = call
    assert doors.close(ctx, goal) == "uncertain"
    assert doors.locate(obs, "unrelated")["status"] == "refused"
    obs["cameras"] = {"robot0_agentview_" + s: dict(frame="world") for s in ("left", "right")}
    assert doors.close(ctx, goal) == "unsupported"
    ctx.call = lambda tool, **args: dict(status="success", frame="world", position=pivot, angle_rad=angle)
    assert doors.close(ctx, goal) == "refused"


@pytest.mark.parametrize("task,text,pivot,angle", CASES)
def test_native_discovery_includes_typed_geometric_witness(task, text, pivot, angle, monkeypatch):
    from alpha_gym.data_engine.planning.tamp import plan as search
    from alpha_gym.data_engine.privileged import kitchen_doors as teacher

    effect, joint, fixture = TASKS[task]
    monkeypatch.delenv("ALPHA_GYM_PDDLSTREAM_ROOT", raising=False)
    env = SimpleNamespace(case=SimpleNamespace(env_id="robocasa365", task_id=task))
    move = dict(operator="sweep_hinge", fixture=fixture, object="door_" + joint)
    monkeypatch.setattr(teacher, "candidates", lambda context, world, goal: [dict(moves=[move])])
    result = search(env, {"instruction": text}, {})
    assert result["goal"] == effect
    assert result["refinement"][0]["effect"] == effect
    assert "sweep_hinge" in str(result["symbolic"])


def test_stalled_hand_aborts_sweep():
    calls = []

    def call(tool, **kwargs):
        calls.append(tool)
        if tool == "locate":
            return dict(status="success", frame="robot_base", position=[0.41, 0.31, 0.89], angle_rad=-1.5)
        return dict(status="failed", reason="pose_not_reached", position_error_m=0.45, rotation_error_rad=0.2)

    assert doors.close(SimpleNamespace(call=call), "microwave_closed") == "failed"
    assert calls == ["locate", "move_to_pose"]


def test_mirror_the_base_side_and_handle_invalid_pose():
    left = list(doors.sweep("oven_closed", [0.54, 0.58, -0.26], 1.15))
    right = list(doors.sweep("oven_closed", [0.54, -0.58, -0.26], 1.15))
    assert len(left) == len(right) == 12
    for l, r in zip(left, right, strict=True):
        np.testing.assert_allclose(np.asarray(l[0]) * [1, -1, 1], r[0])
    with pytest.raises(ValueError, match="invalid_hinge"):
        next(doors.sweep("oven_closed", [np.nan, 0.58, -0.26], 1.15))
    with pytest.raises(ValueError):
        doors._lever(np.zeros((120, 3)))
    with pytest.raises(ValueError):
        doors._lower(np.zeros((200, 3)), "oven_closed")
    with pytest.raises(ValueError):
        doors._microwave(np.zeros((200, 3)))


@pytest.mark.parametrize("angle", [-1.535, 0.78, float("nan"), 6.9, True, "1"])
def test_public_fixture_angle_is_scoped_to_a_camera_fit(angle):
    from alpha_gym.data_engine.rua.schema import _receipt

    reply = dict(
        status="success",
        method="fixture_surface_v1",
        frame="robot_base",
        position=[0.47, 0.38, 0.88],
        angle_rad=angle,
    )
    if angle in (-1.535, 0.78):
        _receipt("robocasa365", reply, 0)
    else:
        with pytest.raises(ValueError):
            _receipt("robocasa365", reply, 0)
    for override in (dict(frame="world"), dict(method="state"), dict(qpos=[1.2])):
        with pytest.raises(ValueError):
            _receipt("robocasa365", reply | override, 0)
    with pytest.raises(ValueError):
        _receipt("libero_classic", reply, 0)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("oven", [False, True])
def test_panel_reconstruction_uses_sloped_outline_and_fascia(oven, side):
    from alpha_gym.data_engine.harness.adapters.kitchen_panels import lower_panel

    angle, height, half, thickness = (1.154, -0.24, 0.36, 0.02) if oven else (0.61, -0.585, 0.293, 0.022)
    pivot = np.array([0.50, side * 0.60, height])
    rng = np.random.default_rng(3)
    along = rng.uniform(0.12 if oven else 0.32, 0.44 if oven else 0.72, 5000)
    lateral = rng.uniform(-half, half, len(along))
    normal = rng.normal(thickness, 0.0006, len(along))
    panel = pivot + np.column_stack(
        (
            normal * np.cos(angle) - along * np.sin(angle),
            lateral,
            normal * np.sin(angle) + along * np.cos(angle),
        )
    )
    wall = rng.uniform([-0.5, -1, -0.7], [0.9, 1, 0.5], (3000, 3))
    if oven:
        with pytest.raises(ValueError, match="fascia"):
            lower_panel(panel, oven=True)
        fascia = rng.uniform([0.509, 0.28, 0.20], [0.511, 0.80, 0.23], (200, 3))
        fascia[:, 1] *= side
        panel = np.vstack((panel, fascia))
    point, fitted = lower_panel(np.vstack((panel, wall)), oven=oven)
    np.testing.assert_allclose(point, pivot, atol=0.022)
    assert abs(fitted - angle) < 0.025


@pytest.mark.parametrize("oven", [False, True])
def test_tiny_or_degenerate_panel_does_not_authorize_contact(oven):
    from alpha_gym.data_engine.harness.adapters.kitchen_panels import lower_panel

    for cloud in (np.empty((0, 3)), np.tile([0.1, 0.4, -0.1], (100, 1))):
        with pytest.raises(ValueError, match="not_visible|insufficient"):
            lower_panel(cloud, oven=oven)
