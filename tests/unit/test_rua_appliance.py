"""Contract, geometric matching and negative checks for push-button controls."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_appliance as control
from alpha_gym.data_engine.harness.adapters import kitchen_control_fit as vision
from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_appliance as teacher
from alpha_gym.data_engine.privileged import kitchen_doors as mobile
from alpha_gym.data_engine.rua.context import annotate
from alpha_gym.data_engine.rua.schema import _receipt


def instruction(goal):
    return next(k.capitalize() + "." for k, v in control.INSTRUCTIONS.items() if v == goal)


def measurement(goal):
    position, angle = {
        control.KETTLE: ([0.35, -0.04, 0.44], 0.0),
        control.COFFEE: ([0.46, 0.05, 0.53], -math.pi / 2),
        control.BLENDER: ([0.5, 0.1, 0.35], -0.52),
    }[goal]
    return dict(
        method=control.METHOD, frame="robot_base", position=position.copy(), angle_rad=angle, status="success"
    )


@pytest.mark.parametrize("task", list(teacher.TASKS))
def test_bind_contact_to_requested_control(monkeypatch, task):
    goal, suffix, fixture = teacher.TASKS[task]
    text = instruction(goal)
    assert public_goal(text, "robocasa365") == goal
    assert doors.request(text + " Afterwards, do another task.") is None
    profile = "robot_rgbd"
    specs = registry("robocasa365", profile, {})
    assert next(programs(goal, profile, specs, {})).goal == goal
    rgb = registry("robocasa365", "benchmark_rgb", {})
    assert next(programs(goal, "benchmark_rgb", rgb, {})).calls == doors.path(goal)
    assert not list(programs(goal, "benchmark_rgb", {k: v for k, v in rgb.items() if k != "locate"}, {}))
    fix = measurement(goal)
    phases = list(control._touch(goal, fix["position"], fix["angle_rad"]))
    move = dict(
        operator="press_control",
        object=fixture + "_main_group_" + suffix,
        fixture=fixture,
        controls=[dict(name=p.name, closed=p.closed, hold=p.hold) for p in phases],
    )
    if goal == control.BLENDER:
        move["base_retreat_m"] = control.RETREATS * control.RETREAT
    monkeypatch.setattr(mobile, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(task_id=task, env_id="robocasa365"))
    result = plan(env, dict(instruction=text), {})
    assert result["refinement"][0]["effect"] == goal
    assert "press_control" in str(result["symbolic"])
    assert not refinements(result, "Open the oven door.")
    assert not teacher.consistent(dict(move, object="microwave_group_" + suffix), goal)
    assert not teacher.consistent(dict(move, fixture="switch"), goal)
    assert not teacher.consistent(dict(move, operator="pull_handle"), goal)
    assert not teacher.consistent(dict(move, base_retreat_m=0.0), goal)
    move["controls"][3]["hold"] = False
    assert not refinements(result, text)


@pytest.mark.parametrize("goal", list(control.FIXTURES))
def test_reobserve_after_motion_and_never_certify_with_pose(goal):
    fix = measurement(goal)
    requested = []

    def call(tool, **args):
        requested.append(dict(tool=tool, arguments=args))
        return fix if tool == "locate" else dict(status="success")

    assert doors.close(SimpleNamespace(call=call), goal) == "uncertain"
    assert tuple(r["tool"] for r in requested) == doors.path(goal)
    if goal == control.BLENDER:
        assert requested[3]["tool"] == "locate"
    (press,) = [r for r in requested if r["arguments"].get("settle")]
    label = annotate(instruction(goal), [press], None)
    assert "press" in label["rationale"].lower()
    assert control.QUERIES[goal] in " ".join(label["plan"])
    assert all(c["arguments"].get("steps", 0) <= 80 for c in requested)
    _receipt("robocasa365", fix, 24)
    for bad in [
        dict(fix, fixture="sim"),
        dict(fix, angle_rad=np.nan),
        dict(fix, frame="world"),
        dict(fix, position=[True, 0.0, 0.0]),
        dict(fix, position=[0.55, 0.6, 0.46]),
    ]:
        with pytest.raises(ValueError):
            _receipt("robocasa365", bad, 24)


def test_missing_view_or_blocked_approach_stops_without_pressing():
    goal = control.COFFEE
    obs = dict(instruction=instruction(goal), cameras={})
    assert doors.locate(obs, control.QUERIES[goal])["status"] == "uncertain"
    assert doors.locate(obs, control.QUERIES[control.BLENDER])["status"] == "refused"
    assert doors.locate(obs, control.QUERIES[goal], profile="benchmark_rgb")["status"] == "unsupported"

    def blocked(tool, **args):
        if tool == "locate":
            return measurement(goal)
        assert not args["settle"]
        return dict(status="failed", reason="pose_not_reached", position_error_m=0.11, rotation_error_rad=0.2)

    assert control.perform(SimpleNamespace(call=blocked), goal) == "failed"

    def stop(tool, **args):
        assert tool == "move_base"
        return dict(status="refused")

    assert control.perform(SimpleNamespace(call=stop), control.BLENDER) == "refused"


@pytest.mark.parametrize("goal", list(control.FIXTURES))
def test_surface_votes_follow_translation_and_reject_duplicate_controls(goal):
    appliance = control.FIXTURES[goal]
    votes, heights, pitches = vision._bank(appliance)
    x = {control.KETTLE: 0.36, control.COFFEE: 0.39, control.BLENDER: 0.52}[goal]
    target = np.array([x, 0.1, 0.223 + heights[0]])
    cloud = votes[0] + target
    position, pitch = vision.estimate(cloud, appliance)
    np.testing.assert_allclose(position, target, atol=0.004)
    assert pitch == pytest.approx(max(-math.pi / 2, pitches[0]))
    shift = np.array([0.04, -0.32, 0.0])
    moved = cloud + shift
    np.testing.assert_allclose(vision.estimate(moved, appliance)[0], target + shift, atol=0.004)
    with pytest.raises(ValueError, match="ambiguous_control"):
        vision.estimate(np.concatenate([cloud, moved]), appliance)
    with pytest.raises(ValueError, match="appliance_not_visible"):
        vision.estimate(np.zeros((180, 3)), appliance)
