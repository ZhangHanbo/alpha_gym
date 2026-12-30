"""Bottom hinge direction, depth-only perception and causal pull controls."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.robocasa365 import dataset_horizon
from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.adapters import kitchen_pull as pull
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan as search
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.privileged import kitchen_doors as teacher
from alpha_gym.data_engine.rua.context import annotate, check_public, plan
from alpha_gym.data_engine.rua.coverage import bindings

TASKS = ["OpenDishwasher", "OpenOven"]


def _sheet(x, low, high, *, width=0.19):
    return np.array(
        [
            [x, y, z]
            for y in np.linspace(0.45 - width / 2, 0.45 + width / 2, 22)
            for z in np.linspace(low, high, 12)
        ]
    )


def measurement(goal):
    return pull.estimate(np.vstack((_sheet(0.31, 0.10, 0.13), _sheet(0.36, 0.055, 0.17))), goal)


@pytest.mark.parametrize("task", TASKS)
def test_open_is_a_distinct_grasp_operator(monkeypatch, task):
    goal, joint, fixture = teacher.TASKS[task]
    language = f"Open the {fixture} door."
    assert public_goal(language, "robocasa365") == goal
    assert "pinch" in " ".join(plan(language))
    family, profiles = bindings("robocasa365/" + task)
    assert family == goal and "robot_rgbd" in profiles
    move = dict(operator="pull_handle", fixture=fixture, object="instance_" + joint)
    monkeypatch.setattr(teacher, "candidates", lambda *a: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(env_id="robocasa365", task_id=task))
    planned = search(env, dict(instruction=language), {})
    assert planned["refinement"][0]["effect"] == goal
    assert "panel_open" in str(planned["symbolic"]) and "pull_handle" in str(planned["symbolic"])
    assert not refinements(planned, language.replace("Open", "Close"))
    move["operator"] = "sweep_hinge"
    assert not refinements(planned, language)


@pytest.mark.parametrize("goal", pull.GOALS)
def test_public_program_closes_and_releases_at_contact_only(goal):
    receipt = measurement(goal)
    (program,) = programs(goal, "robot_rgbd", registry("robocasa365", "robot_rgbd"), {})
    commands = []

    def call(name, **args):
        commands.append((name, args))
        if name == "locate":
            assert args["query"] == doors.QUERIES[goal]
            return receipt
        return dict(
            status="success", position=args["position"], gripper_width_m=0.024 if args["closed"] else 0.08
        )

    assert doors.close(SimpleNamespace(call=call), goal) == "uncertain"
    assert tuple(x[0] for x in commands) == program.calls
    moves = [a for _, a in commands[1:]]
    assert all(0 < a["steps"] <= 80 and np.isfinite(a["position"]).all() for a in moves)
    assert not moves[2]["closed"] and moves[3]["closed"]
    assert moves[2]["position"] == moves[3]["position"]
    assert moves[4]["position"][0] < moves[3]["position"][0]
    assert [a["closed"] for a in moves if a["settle"]] == ([True, False] if goal == "oven_open" else [True])
    task = next(name for name, spec in teacher.TASKS.items() if spec[0] == goal)
    assert sum(a["steps"] for a in moves) <= dataset_horizon(task)
    assert sum(s.steps for s in pull.arc(goal, receipt["pivot"], receipt["position"])) <= dataset_horizon(
        task
    )


@pytest.mark.parametrize("goal", pull.GOALS)
@pytest.mark.parametrize("feedback", [{}, {"gripper_width_m": 0.0}, {"gripper_width_m": 0.079}])
def test_pull_requires_measured_contact_width(goal, feedback):
    commands = []

    def call(name, **args):
        if name == "locate":
            return measurement(goal)
        commands.append(args)
        return dict(status="success", position=args["position"], **feedback)

    assert doors.close(SimpleNamespace(call=call), goal) == "uncertain"
    assert len(commands) == 4
    assert commands[-1]["closed"] and commands[-1]["settle"]


def test_no_motion_on_untrusted_or_ambiguous_observations():
    for cloud in (
        _sheet(0.31, 0.04, 0.18),
        _sheet(0.31, 0.10, 0.12),
        np.vstack((_sheet(0.31, 0.10, 0.12, width=0.045), _sheet(0.36, 0.04, 0.15))),
    ):
        with pytest.raises(ValueError):
            pull.estimate(cloud, "oven_open")
    obs = dict(
        instruction="Open the oven door.",
        cameras={"robot0_agentview_" + s: {"rgb": None} for s in ["left", "right"]},
    )
    assert doors.locate(obs, "oven door handle")["status"] == "unsupported"
    assert doors.locate(obs, "dishwasher door handle")["status"] == "refused"
    assert pull.perform(None, "oven_open", dict(method="unexpected")) == "refused"


def test_side_is_observed_and_ambiguous_doors_are_refused():
    one = np.vstack((_sheet(0.31, 0.10, 0.13), _sheet(0.36, 0.055, 0.17)))
    other = one * [1, -1, 1]
    left = pull.estimate(one, "oven_open")
    right = pull.estimate(other, "oven_open")
    for key in ("position", "pivot"):
        assert right[key] == pytest.approx(np.asarray(left[key]) * [1, -1, 1])
    with pytest.raises(ValueError, match="ambiguous_handle"):
        pull.estimate(np.concatenate((one, other)), "oven_open")


def test_last_press_respects_the_rotated_panel_surface():
    axis = [0.425, 0.55, -0.298]
    handle = [0.374, 0.418, 0.139]
    motions = list(pull.arc("oven_open", axis, handle, stop=1.15))
    approach, press = motions[-2:]
    assert press.name == "push" and approach.position[:2] == press.position[:2]
    assert 0 < approach.position[2] - press.position[2] <= 0.030
    assert press.position[2] > axis[2] + 0.1


def test_handle_receipts_are_scoped_to_a_robot_frame_measurement():
    from alpha_gym.data_engine.rua.schema import _receipt

    reply = measurement("oven_open")
    _receipt("robocasa365", reply, 0)
    for override in (
        dict(frame="world"),
        dict(method="state"),
        dict(pivot=[0.4, 0.5]),
        dict(pivot=[0.0, 0.45, -0.3]),
        dict(position=[0.33, 0.45, float("nan")]),
        dict(extra={"qpos": [0.9]}),
        dict(pivot=[True, 0.45, -0.3]),
        dict(status="failed"),
    ):
        with pytest.raises(ValueError):
            _receipt("robocasa365", reply | override, 0)
    with pytest.raises(ValueError):
        _receipt("libero_pro", reply, 0)


@pytest.mark.parametrize("width", [0.003, 0.078, float("nan")])
def test_missed_handle_must_stop_before_pulling(width):
    steps = []

    def missed(name, **args):
        steps.append(args)
        return dict(status="success", gripper_width_m=width)

    assert (
        pull.perform(SimpleNamespace(call=missed), "dishwasher_open", measurement("dishwasher_open"))
        == "uncertain"
    )
    assert len(steps) == 4 and steps[-1]["settle"]


def test_stop_if_hand_loses_the_path():
    calls = []

    def blocked(name, **args):
        calls.append(name)
        return dict(status="failed", reason="pose_not_reached", position_error_m=0.22, rotation_error_rad=0.0)

    assert pull.perform(SimpleNamespace(call=blocked), "oven_open", measurement("oven_open")) == "failed"
    assert calls == ["move_to_pose"]


def test_annotations_include_only_prior_measured_gripper_feedback():
    previous = dict(
        action=dict(tool="move_to_pose", arguments={}),
        receipt=dict(
            status="failed",
            reason="pose_not_reached",
            position_error_m=0.015,
            gripper_width_m=0.035,
            unrelated_field=12,
        ),
    )
    call = dict(tool="move_to_pose", arguments=dict(closed=True, pitch=-1.7))
    label = annotate("Open the oven door.", [call], previous)
    check_public(label, "robot_rgbd")
    assert label["evidence"]["gripper_width_m"] == 0.035
    assert "unrelated_field" not in str(label)
    assert "stopped short" in label["rationale"] and "hinge" in label["rationale"]
