"""Temperature motion, direction binding, public evidence and private flow checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.datasets.verify import quality
from alpha_gym.data_engine.harness.adapters import kitchen_doors as doors
from alpha_gym.data_engine.harness.adapters import kitchen_temperature as lever
from alpha_gym.data_engine.harness.adapters.mobile_kitchen import servo
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_doors as mobile
from alpha_gym.data_engine.privileged import kitchen_temperature as teacher
from alpha_gym.data_engine.rua import teacher as teacher_archive
from alpha_gym.data_engine.rua.context import annotate
from alpha_gym.data_engine.rua.schema import _receipt
from alpha_gym.data_engine.util import append, digest, write

TASK = "AdjustWaterTemperature"


def reading():
    stem = np.array([0.71, -0.12, 0.26])
    pts = np.tile(stem + [-0.01, -0.04, 0.0], (24, 1))
    pts[:, 2] += np.linspace(0.015, 0.073, len(pts))
    return lever.locate(pts, stem, "hot")


@pytest.mark.parametrize("text,desired", list(lever.INSTRUCTIONS.items()))
def test_witness_and_public_actions_agree_on_temperature(monkeypatch, text, desired):
    text = text.capitalize() + "."
    assert public_goal(text, "robocasa365") == lever.GOAL
    assert doors.request(text + " Shut the faucet off.") is None
    assert teacher.direction(text, -0.27 if desired == "hot" else 0.24) == desired
    assert teacher.direction(text, 0.24 if desired == "hot" else -0.27) is None
    specs = registry("robocasa365", "robot_rgbd", {})
    assert next(programs(lever.GOAL, "robot_rgbd", specs, {})).calls == doors.path(lever.GOAL)
    assert not list(programs(lever.GOAL, "benchmark_rgb", specs, {}))
    assert not list(
        programs(lever.GOAL, "robot_rgbd", {k: v for k, v in specs.items() if k != "move_to_pose"}, {})
    )
    move = dict(
        operator="sweep_hinge", fixture="mixer", object="sink_left_group_handle_temp_joint", direction=desired
    )
    monkeypatch.setattr(mobile, "candidates", lambda *args: [dict(moves=[move])])
    obs = dict(instruction=text)
    env = SimpleNamespace(case=SimpleNamespace(env_id="robocasa365", task_id=TASK), observe=lambda: obs)
    result = plan(env, obs, {})
    assert result["refinement"][0]["effect"] == lever.GOAL
    assert "activated flow" in str(result["symbolic"])
    other = "hot" if desired == "cold" else "cold"
    move["direction"] = other
    assert not refinements(result, text)
    calls = []

    def call(tool, **args):
        calls.append(dict(tool=tool, arguments=args))
        return reading() if tool == "locate" else dict(status="success")

    ctx = SimpleNamespace(obs=obs, call=call)
    assert doors.close(ctx, lever.GOAL) == "uncertain"
    assert len(calls) == 1 + len(lever.offsets(desired))
    assert all((c["arguments"]["roll"] > 0) == (desired == "hot") for c in calls[1:])
    first = annotate(text, calls[:1], None)
    assert desired in first["plan"][-1] and "running" in first["plan"][-1]
    assert "position" not in first["evidence"]
    previous = dict(action=calls[0], receipt=reading())
    second = annotate(text, calls[1:2], previous)
    assert second["evidence"]["position"] == reading()["position"]


def test_lever_measurements_are_profile_limited_and_contain_no_native_angle():
    r = reading()
    _receipt("robocasa365", r, 0)
    with pytest.raises(ValueError):
        _receipt("libero", r, 0)
    for bad in (
        dict(r, position=[0.70, 0.0, True]),
        dict(r, frame="world"),
        dict(r, angle_rad=0.32),
        dict(r, position=[0.70, 0.0, np.nan]),
        dict(r, position=[0.70, 0.0, 0.9]),
        dict(r, water_on=True),
    ):
        assert not lever.valid(bad)
        with pytest.raises(ValueError):
            _receipt("robocasa365", bad, 0)
    with pytest.raises(ValueError):
        lever.locate(np.zeros((11, 3)), np.zeros(3), "hot")
    i = next(iter(lever.INSTRUCTIONS))
    assert doors.locate(dict(instruction=i), lever.QUERY, profile="benchmark_rgb")["status"] == "unsupported"


@pytest.mark.parametrize("angle", [True, 4.5, np.nan, np.inf, None])
def test_invalid_roll_rejected_before_reading_robot_state(angle):
    r = servo(None, position=[0.5, 0.0, 0.3], yaw=0, pitch=0, closed=True, steps=5, roll=angle)
    assert r["status"] == "refused"


def test_pose_miss_stops_the_sweep():
    calls = []

    def blocked(tool, **kwargs):
        calls.append(tool)
        return dict(status="failed", reason="pose_not_reached", position_error_m=0.091, rotation_error_rad=0)

    ctx = SimpleNamespace(obs=dict(instruction=next(iter(lever.INSTRUCTIONS))), call=blocked)
    assert lever.perform(ctx, reading()) == "failed"
    assert calls == ["move_to_pose"]


@pytest.mark.parametrize(
    "flow,ok",
    [([True, True, True], True), ([True, False, True], False), ([False, True], False), ([True, 1], False)],
)
def test_training_quality_rejects_flow_loss_even_if_restored(tmp_path, flow, ok):
    write(tmp_path / "metadata.json", dict(row=dict(task_ref=f"robocasa365/{TASK}")))
    (tmp_path / "public").mkdir()
    for name in ("calls", "receipts"):
        (tmp_path / "public" / f"{name}.jsonl").touch()
    (tmp_path / "private").mkdir()
    for i, on in enumerate(flow):
        append(tmp_path / "private/world.jsonl", dict(step=i, world=dict(water_on=on)))
    assert quality(tmp_path) is ok


@pytest.mark.parametrize("loss", [None, 0, 1, 2])
def test_teacher_rechecks_flow_at_reset_and_each_action(tmp_path, monkeypatch, loss):
    states = [dict(step=t, world=dict(water_on=t != loss), proprioception=[t]) for t in range(3)]
    monkeypatch.setattr(teacher_archive, "_states", lambda _: iter(states))
    path = tmp_path / "0"
    path.mkdir()
    for t in range(2):
        append(path / "dispatch.jsonl", dict(step=t, action=[0.0], phase="stroke"))
        # Keep the checksums correct even when an exporter lies about flow.
        append(
            path / "confirmed.jsonl",
            dict(
                step=t + 1,
                state_digest=digest(states[t + 1]["world"]),
                success=t == 1,
                native_success=t == 1,
                flow_preserved=True,
                terminated=t == 1,
                truncated=False,
            ),
        )
    trial = dict(steps=2, reset=digest(states[0]["world"]), success=True, terminated=True, truncated=False)
    stream = teacher_archive._transition_stream(tmp_path, 0, trial, temperature=True)
    if loss is not None:
        with pytest.raises(ValueError, match="flow confirmation"):
            list(stream)
    else:
        assert [r["input"]["proprioception"] for r in stream] == [[0], [1]]
