"""Public observation, motion and TAMP contracts for articulated countertop appliances."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.adapters import kitchen_mechanism as control
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_doors as mobile
from alpha_gym.data_engine.privileged import kitchen_mechanism as teacher
from alpha_gym.data_engine.rua.context import annotate
from alpha_gym.data_engine.rua.schema import _receipt


def instruction(goal):
    return next(k.capitalize() + "." for k, v in control.INSTRUCTIONS.items() if v == goal)


def measurement(goal):
    angle, yaw, span = {
        control.KETTLE: (1.42, -0.77, 0.088),
        control.MIXER: (1.571, 0.0, 0.287),
        control.TOASTER: (0.0, 0.0, 0.05),
    }[goal]
    return dict(
        status="success",
        method=control.METHOD,
        frame="robot_base",
        position=[0.38, -0.13, 0.40],
        angle_rad=angle,
        axis_yaw_rad=yaw,
        span_m=span,
    )


@pytest.mark.parametrize("task", list(teacher.TASKS))
def test_refinement_requires_same_instruction_and_complete_stroke(monkeypatch, task):
    goal, suffix, fixture = teacher.TASKS[task]
    text = instruction(goal)
    assert public_goal(text, "robocasa365") == goal
    assert doors.request(text + " Drop the cup.") is None
    specs = registry("robocasa365", "robot_rgbd", {})
    assert next(programs(goal, "robot_rgbd", specs, {})).goal == goal
    rgb = registry("robocasa365", "benchmark_rgb", {})
    assert next(programs(goal, "benchmark_rgb", rgb, {})).calls == doors.path(goal)
    assert not list(
        programs(goal, "benchmark_rgb", {k: v for k, v in rgb.items() if k != "move_to_pose"}, {})
    )
    phases = list(control.route(goal, measurement(goal)))
    joint = [p.joint_position for p in phases]
    assert all(d >= 0 if goal == control.TOASTER else d <= 0 for d in np.diff(joint))
    move = dict(
        operator=teacher.operator(goal),
        object=fixture + "_main_group_" + suffix,
        fixture=fixture,
        controls=[dict(name=p.name, closed=p.closed, hold=p.hold) for p in phases],
    )
    monkeypatch.setattr(mobile, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(task_id=task, env_id="robocasa365"))
    result = plan(env, dict(instruction=text), {})
    assert result["refinement"][0]["effect"] == goal
    assert teacher.operator(goal) in str(result["symbolic"])
    assert not refinements(result, "Open the oven door.")
    for change in (
        dict(object="microwave_" + suffix),
        dict(base_retreat_m=0.0),
        dict(base_delta_m=[0.0, 0.0]),
        dict(operator="press_control"),
    ):
        assert not teacher.consistent(dict(move, **change), goal)
    move["controls"][-2]["hold"] = False
    assert not refinements(result, text)


@pytest.mark.parametrize("goal", list(control.FIXTURES))
def test_measured_contact_cannot_certify_task_or_carry_private_labels(goal):
    calls = []
    fix = measurement(goal)

    def call(tool, **kwargs):
        calls.append(dict(tool=tool, arguments=kwargs))
        return fix if tool == "locate" else dict(status="success")

    assert doors.close(SimpleNamespace(call=call), goal) == "uncertain"
    assert tuple(c["tool"] for c in calls) == doors.path(goal)
    assert [k for k, c in enumerate(calls) if c["arguments"].get("settle")] == [len(calls) - 2]
    text = instruction(goal)
    previous = dict(action=calls[-2], receipt=dict(status="success"))
    label = annotate(text, [calls[-1]], previous)
    assert "after the push" in label["rationale"]
    assert control.QUERIES[goal] in " ".join(label["plan"])
    assert fix == measurement(goal)
    _receipt("robocasa365", fix, 24)
    obs = dict(instruction=text)
    assert doors.locate(obs, "oven door handle")["status"] == "refused"
    assert doors.locate(obs, control.QUERIES[goal], profile="benchmark_rgb")["status"] == "unsupported"
    with pytest.raises(ValueError):
        _receipt("libero", fix, 24)
    for bad in [
        dict(fix, fixture="sim"),
        dict(fix, frame="world"),
        dict(fix, axis_yaw_rad=True),
        dict(fix, position=[0.39, 0.6, 0.46]),
        dict(fix, span_m=np.nan),
        dict(fix, angle_rad=2.4),
        dict(fix, position=[0.4, 0.0, {"qpos": 0}]),
    ]:
        assert control.perform(None, goal, bad) == "refused"
        with pytest.raises(ValueError):
            _receipt("robocasa365", bad, 24)
    other = next(k for k in control.QUERIES if k != goal)
    assert control.perform(None, other, fix) == "refused"

    def blocked(*args, **kwargs):
        return dict(status="failed", reason="pose_not_reached", position_error_m=0.09, rotation_error_rad=0.0)

    assert control.perform(SimpleNamespace(call=blocked), goal, fix) == "failed"


@pytest.mark.parametrize("goal", list(control.FIXTURES))
def test_register_fresh_views_and_reject_ambiguous_scene(goal):
    votes, rows = control._bank(control.FIXTURES[goal])
    height, _, _, _, separation, depth, thickness, _ = rows[0]
    point = np.array([0.41 if goal == control.TOASTER else 0.38, 0.10, 0.223 + height])
    assert separation == 0
    cloud = votes[0] + point
    target = point + [-depth * 0.6, 0.0, thickness + 0.006] if goal == control.TOASTER else point
    shift = np.array([0.04, -0.32, 0.0])
    for delta in (np.zeros(3), shift):
        measured = control.locate(cloud + delta, goal)
        np.testing.assert_allclose(measured["position"], target + delta, atol=0.004)
    with pytest.raises(ValueError, match="ambiguous_mechanism"):
        control.locate(np.concatenate([cloud, cloud + shift]), goal)
    with pytest.raises(ValueError, match="appliance_not_visible"):
        control.locate(np.zeros((180, 3)), goal)


def test_dual_lever_needs_single_loaded_bank_and_upstream_order():
    left = np.tile([0.09, 0.08, 0.105], (8, 1))
    right = left * [1, -1, 1]
    assert control._slot(left, np.zeros(3), 0.08, 0.065) == 0.065
    assert control._slot(right, np.zeros(3), 0.08, 0.065) == -0.065
    for ambiguous in (left[:1], np.vstack([left, right]), right * [1, 0, 1]):
        with pytest.raises(ValueError, match="ambiguous_loaded_slot"):
            control._slot(ambiguous, np.zeros(3), 0.08, 0.065)
    fixture = SimpleNamespace(
        get_state=lambda env: {0: {}, 1: {}},
        check_slot_contact=lambda e, n, i: i == 1,
        _joint_names={"lever_0": "other", "lever_1": "selected"},
    )
    model = SimpleNamespace(njnt=2, joint=lambda i: SimpleNamespace(name=["selected", "other"][i]))
    assert teacher._joint(SimpleNamespace(toaster=fixture), model, control.TOASTER) == 0
