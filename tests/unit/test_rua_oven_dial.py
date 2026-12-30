"""Countertop controls require the exact knob, a signed turn and current visual evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.robocasa365 import dataset_horizon
from alpha_gym.data_engine.harness.adapters import kitchen_doors, kitchen_oven_fit
from alpha_gym.data_engine.harness.adapters import kitchen_oven_dial as dial
from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_doors as teacher
from alpha_gym.data_engine.privileged import kitchen_oven_dial as expert
from alpha_gym.data_engine.rua.context import annotate
from alpha_gym.data_engine.rua.schema import _receipt

TIMER = "Turn on the toaster oven by setting the timer."
UP = "Increase the toaster oven temperature."
DOWN = "Decrease the toaster oven temperature."


def measurement(**changes):
    return dict(
        dict(
            position=[0.35, -0.123, 0.42],
            frame="robot_base",
            status="success",
            angle_rad=-0.54,
            pitch=0.0,
            method="counter_dial_rgbd_v1",
        ),
        **changes,
    )


@pytest.mark.parametrize(
    "text,task,sign",
    [
        (TIMER, "TurnOnToasterOven", 1),
        (UP, "AdjustToasterOvenTemperature", 1),
        (DOWN, "AdjustToasterOvenTemperature", -1),
    ],
)
def test_matching_effect_uses_both_a_signed_angle_and_the_right_joint(monkeypatch, text, task, sign):
    goal, suffix, fixture = expert.TASKS[task]
    assert public_goal(text, "robocasa365") == goal
    assert dial.direction(text) == sign
    assert kitchen_doors.request(text + " Open the door.") is None
    phases = list(dial.route([0.44, -0.29, 0.42], 0.0, -1.57, sign * 1.1))
    assert sum(p.steps for p in phases) + 4 * 8 <= dataset_horizon(task)
    for profile in ("robot_rgbd", "benchmark_rgb"):
        proposed = list(programs(goal, profile, registry("robocasa365", profile, {}), {}))
        if profile in kitchen_doors.PROFILES[goal]:
            assert [p.calls for p in proposed] == [dial.PATH]
        else:
            assert not proposed
    move = dict(
        operator="turn_knob",
        fixture=fixture,
        object="toaster_oven_unit_" + suffix,
        geometry=dict(predicted_angles=[p.joint_position for p in phases]),
        controls=[dict(name=p.name, closed=p.closed, hold=p.hold) for p in phases],
    )
    monkeypatch.setattr(teacher, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(
        case=SimpleNamespace(task_id=task, env_id="robocasa365"), observe=lambda: dict(instruction=text)
    )
    result = plan(env, dict(instruction=text), {})
    assert result["refinement"][0]["effect"] == goal
    assert "turn_knob" in str(result["symbolic"])
    assert not refinements(result, DOWN if text == UP else UP)
    move["object"] = "toaster_oven_unit_knob_function_joint"
    assert not refinements(result, text)
    move["object"] = "toaster_oven_unit_" + suffix
    move["geometry"]["predicted_angles"][-1] = 0.0
    assert not refinements(result, text)
    assert not expert.consistent(dict(move, controls=[]), goal, text)
    label = annotate(text, [dict(tool="locate", arguments={"query": dial.QUERIES[goal]})], None)
    assert dial.QUERIES[goal] in label["plan"][0] and "requested dial" in label["rationale"]


@pytest.mark.parametrize("angle", [-1.51, -0.61, 0, 0.53, 1.43])
def test_fin_angle_follows_visible_points_and_ignores_rear_panel(angle):
    center = np.array([0.37, -0.2, 0.45])
    t = np.linspace(-0.019, 0.019, 31)
    fin = center + np.column_stack((np.full_like(t, -0.006), t * np.sin(angle), t * np.cos(angle)))
    background = center + np.column_stack((np.full_like(t, 0.008), t, -t))
    value = kitchen_oven_fit._fin(np.concatenate([fin, background]), center, 0.0)
    assert abs(np.sin(value - angle)) < 1.0e-8
    for cloud in (background, fin[:4], np.repeat(fin[15:16], 20, 0)):
        with pytest.raises(ValueError):
            kitchen_oven_fit._fin(cloud, center, 0.0)


def test_control_bank_and_blank_inputs_fail_closed():
    votes, controls = kitchen_oven_fit._bank()
    assert votes.shape == (len(controls), 256, 3)
    assert controls.shape[1:] == (3, 8)
    assert np.isfinite(controls).all()
    with pytest.raises(ValueError):
        dial.locate(dial.TIMER, cloud=np.zeros((300, 3)))
    with pytest.raises(ValueError):
        dial.locate(dial.TIMER, views=[np.zeros((256, 256, 3), np.uint8)] * 2)
    with pytest.raises(ValueError):
        dial.locate(dial.HEAT, views=[np.ones((256, 256, 3), np.uint8)] * 2)
    with pytest.raises(ValueError):
        dial.direction("Turn on the toaster.")


@pytest.mark.parametrize(
    "updates",
    [
        dict(frame="world"),
        dict(seed=2),
        dict(pitch=True),
        dict(angle_rad=np.nan),
        dict(position=[0.4, 0.32, float("inf")]),
        dict(position=[0.41, -0.1]),
        dict(pitch=0.6),
        dict(status="failed"),
    ],
)
def test_numeric_receipts_may_not_contain_private_state(updates):
    _receipt("robocasa365", measurement(), 0)
    with pytest.raises(ValueError):
        _receipt("robocasa365", measurement(**updates), 0)
    with pytest.raises(ValueError):
        _receipt("libero_classic", measurement(), 0)


def test_chassis_motion_needs_the_immediately_preceding_measurement(monkeypatch):
    applied = []
    ctx = SimpleNamespace(
        profile="robot_rgbd", env_id="robocasa365", obs=dict(instruction=TIMER), step=applied.append
    )
    adapter = Mobile(ctx)
    monkeypatch.setattr(kitchen_doors, "locate", lambda *args, **kwargs: measurement())
    dx, dy = dial.translation(measurement()["position"])

    def find():
        adapter.execute("locate", query=dial.QUERIES[dial.TIMER])

    def go(x=dx):
        return adapter.execute("move_base", dx=x, dy=dy, dyaw=0.0)["status"]

    assert go() == "refused"
    find()
    assert go(dx - 0.010) == "refused" and go() == "refused"
    find()
    adapter.execute("locate", query="unregistered")
    assert go() == "refused" and not applied
    find()
    assert go() == "success" and len(applied) == 16
    assert go() == "refused" and len(applied) == 16


@pytest.mark.parametrize(
    "displaced,angle,width,expected",
    [(0.05, -0.54, 0.02, 3), (0.0, 0.69, 0.02, 3), (0.0, -0.54, 0.0, 8), (0.0, -0.54, 0.018, 14)],
)
def test_reobserve_and_grip_before_any_rotation(displaced, angle, width, expected):
    calls = []

    def perform(tool, **kwargs):
        calls.append(tool)
        if tool == "locate":
            if len(calls) == 1:
                return measurement()
            dx, dy = dial.translation(measurement()["position"])
            return measurement(position=[0.35 - dx + displaced, -0.123 - dy, 0.42], angle_rad=angle)
        return dict(status="success", gripper_width_m=width)

    ctx = SimpleNamespace(obs=dict(instruction=UP), call=perform)
    assert dial.perform(ctx, dial.HEAT) == "uncertain"
    assert tuple(calls) == dial.PATH[:expected]
