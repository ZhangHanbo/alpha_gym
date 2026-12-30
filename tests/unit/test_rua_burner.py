"""Native wrist commands, public visual grounding and signed manipulation checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.robocasa365 import dataset_horizon
from alpha_gym.data_engine.harness.adapters import kitchen_burner as knob
from alpha_gym.data_engine.harness.adapters import kitchen_knobs as vision
from alpha_gym.data_engine.harness.adapters.kitchen_doors import path
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import plan, refinements
from alpha_gym.data_engine.privileged import kitchen_doors as teacher
from alpha_gym.data_engine.rua.context import annotate
from alpha_gym.data_engine.rua.schema import _receipt

TEXT = "Turn on the rear left burner of the stove."


def test_match_wide_panel_excludes_timer_and_thermostat():
    y = np.array([0.244, 0.146, 0.048, -0.203, -0.301, -0.399])
    row = np.array([[0.165, v, 0.133, 0.035] for v in y])
    for name, index in zip(vision.BURNERS, (0, 1, 4, 5), strict=True):
        assert vision._match(row[::-1], name)[1] == pytest.approx(y[index])
    # One occluded control can be inferred from five mutually consistent
    # positions. It must still be seen directly after repositioning.
    assert vision._match(np.delete(row, 1, axis=0), "rear left")[1] == pytest.approx(y[1])
    with pytest.raises(ValueError):
        vision._match(row[:3], "front left")
    with pytest.raises(ValueError):
        vision._match(np.vstack([row[:3], row[:3]]), "rear left")


def test_ignore_display_and_nonrobot_views():
    x, y = np.meshgrid(np.linspace(-0.016, 0.016, 8), np.linspace(0.09, 0.13, 8))
    face = np.stack([np.full_like(x, 0.194), x, y], axis=-1).reshape(-1, 3)
    assert not list(vision._components(face))
    with pytest.raises(ValueError, match="onboard"):
        vision._front({"frame": "world"}, {}, False)
    bad = dict(frame="robot_base", depth=np.ones((8, 8)), rgb=np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError, match="unaligned_depth"):
        vision._front(dict(bad, depth_valid=np.ones((8, 8), float)), {}, True)


@pytest.mark.parametrize("y", [-0.51, -0.3, 0.12, 0.512])
def test_quantized_chassis_clearance_fits_horizon(y):
    dx, dy = knob.translation([0.16, y, 0.10])
    legs = knob.displacements(dx, dy)
    np.testing.assert_allclose(np.sum(legs, axis=0), [dx, dy])
    assert abs(y - dy + 0.30) <= 0.042
    commands = list(knob.actions(dx, dy))
    for j, leg in enumerate(legs):
        section = np.asarray(commands[8 * j : 8 * j + 8])
        assert np.all(section[:, 11] == 1)
        assert not np.any(section[4:, :11])
        assert not np.any(section[:, :7])
        np.testing.assert_allclose(section[0, 7:9], 0.75 * np.sign(leg))
    phases = list(knob.route([0.57, y - dy, 0.10]))
    assert len(phases) + 3 == len(path(knob.ON))
    assert sum(t.steps for t in phases) + len(commands) <= dataset_horizon("TurnOnStove")
    assert [p.yaw for p in phases if p.name == "turn"] == list(knob.TURN)
    assert all(p.closed for p in phases[4:])


def test_refuse_unregistered_lateral_action():
    ctx = SimpleNamespace(obs={"instruction": TEXT}, step=lambda _: pytest.fail("unexpected motion"))
    assert knob.reposition(ctx, dx=-0.3, dy=0.1, dyaw=0.0)["status"] == "refused"
    assert knob.reposition(ctx, dx=-0.334, dy=0.0, dyaw=0.1)["status"] == "refused"


def test_only_same_burner_receives_credit(monkeypatch):
    goal = public_goal(TEXT, "robocasa365")
    assert goal == knob.ON
    assert knob.burner("Turn off the rear left burner of the stove.") is None
    specs = registry("robocasa365", "robot_rgbd", {})
    assert next(programs(goal, "robot_rgbd", specs, {})).goal == goal
    move = dict(
        operator="turn_knob",
        fixture="burner",
        object="unit_knob_rear_left_joint",
        controls=[dict(name="turn")],
    )
    monkeypatch.setattr(teacher, "candidates", lambda *args: [dict(moves=[move])])
    env = SimpleNamespace(case=SimpleNamespace(task_id="TurnOnStove", env_id="robocasa365"))
    result = plan(env, dict(instruction=TEXT), {})
    assert result["refinement"][0]["effect"] == goal
    assert "turn_knob" in str(result["symbolic"])
    assert not refinements(result, TEXT.replace("left", "right"))
    move["controls"] = [dict(name="grasp")]
    assert not refinements(result, TEXT)


@pytest.mark.parametrize("lateral, width, stop", [(-0.23, 0.04, 3), (-0.30, 0.001, 8), (-0.30, 0.042, 14)])
def test_confirm_fresh_measurement_and_never_self_certify(lateral, width, stop):
    requests = []

    def call(tool, **args):
        requests.append(tool)
        if tool == "locate":
            p = [0.20, -0.30, 0.10] if args["query"] == knob.ROW else [0.534, lateral, 0.10]
            return dict(status="success", position=p, frame="robot_base")
        return dict(status="success", gripper_width_m=width)

    assert knob.perform(SimpleNamespace(call=call)) == "uncertain"
    assert tuple(requests) == knob.PATH[:stop]


def test_public_control_label_and_receipt_are_bounded():
    reading = dict(
        status="success", frame="robot_base", method="burner_knob_v1", position=[0.163, 0.2, 0.105]
    )
    _receipt("robocasa365", reading, 0)
    for extra in ({"joint": "rear_left"}, {"frame": "world"}, {"position": [0.163, np.nan, 0.1]}):
        with pytest.raises(ValueError):
            _receipt("robocasa365", {**reading, **extra}, 0)
    label = annotate(
        TEXT,
        [dict(tool="move_base", arguments=dict(dx=-0.4175, dy=0.501, dyaw=0.0))],
        dict(action=dict(tool="locate", arguments=dict(query=knob.ROW)), receipt=reading),
    )
    assert "rear left burner" in label["plan"][0]
    assert label["evidence"]["position"] == reading["position"]
    assert "shoulder" in label["rationale"]


def test_split_bank_requires_full_visible_symmetric_layout():
    y = 0.40 - 0.10 * np.array([0, 1, 2, 3, 5, 6, 7, 8])
    bank = np.array([[0.17, t, 0.16, 0.043] for t in y])
    for name, index in zip((*vision.BURNERS, *vision.CENTRAL[:2]), (0, 1, 6, 7, 2, 5), strict=True):
        assert vision._even_bank(bank[::-1], name)[1] == pytest.approx(y[index])
    with pytest.raises(ValueError):
        vision._even_bank(bank, "center")
    with pytest.raises(ValueError):
        vision._even_bank(bank[1:], "front center")
    bank[:, 1] = 0.35 - 0.10 * np.arange(8)
    with pytest.raises(ValueError):
        vision._even_bank(bank, "rear center")
    bank[-1, 0] += 0.04
    with pytest.raises(ValueError):
        vision._even_bank(bank, "front right")
    assert knob.burner("Turn on the front center burner of the stove.") == "front center"


def test_high_rear_bank_uses_no_chassis_motion():
    calls = []
    target = [0.79, -0.254, 0.424]

    def dispatch(tool, **args):
        calls.append(tool)
        if tool == "locate":
            return dict(status="success", position=target, frame="robot_base")
        return dict(status="success", gripper_width_m=0.04)

    assert knob.perform(SimpleNamespace(call=dispatch)) == "uncertain"
    assert calls == ["locate", *knob.PATH[3:]]
    phases = list(knob.route(target))
    assert phases[2].pitch < -1.5
    assert sum(p.steps for p in phases) <= dataset_horizon("TurnOnStove")


def test_no_extra_channels_in_rgb_and_consistent_visibility(monkeypatch):
    from alpha_gym.data_engine.harness.adapters import kitchen_knob_rgb as rgb

    cams = {
        "robot0_agentview_" + side: dict(rgb=np.zeros((256, 256, 3), np.uint8)) for side in ("left", "right")
    }
    private = {"wrist": dict(depth=np.ones((2, 2)))}
    obs = dict(cameras=cams, instruction=TEXT)
    assert knob.locate(obs, knob.ROW, profile="benchmark_rgb")["status"] == "uncertain"
    monkeypatch.setattr(rgb, "estimate", lambda *a, **kw: np.array([0.16, -0.21, 0.106]))
    result = knob.locate(obs, knob.ROW, profile="benchmark_rgb")
    assert result["method"] == "stereo_dial_v1"
    _receipt("robocasa365", result, 0)
    leaked = knob.locate(dict(obs, cameras={**cams, **private}), knob.ROW, profile="benchmark_rgb")
    assert leaked["status"] == "uncertain"
    with pytest.raises(ValueError, match="incomplete"):
        rgb._row([np.zeros((256, 256), np.float32)] * 2, "front right")
    with pytest.raises(ValueError, match="approach"):
        rgb._aligned([], None)
    assert not list(vision._components(np.zeros((3600, 3))))


def test_replay_both_frozen_burner_labels_but_reject_edited_evidence():
    from alpha_gym.data_engine.rua.context import ANNOTATION, V5, matches_annotation

    calls = [dict(tool="locate", arguments=dict(query=knob.ROW))]
    initial = annotate(TEXT, calls, None, version=V5)
    current = annotate(TEXT, calls, None)
    assert current["source"] == ANNOTATION and ANNOTATION != V5
    assert initial["plan"][1] == "Reposition the base and locate the same knob again."
    assert (
        current["plan"][1]
        == "For a low control, reposition and reobserve. For a high bank, reach under the cabinet."
    )
    for target in (initial, current, dict(current, source=V5)):
        assert matches_annotation(target, TEXT, calls, None)
        assert not matches_annotation(dict(target, rationale="different"), TEXT, calls, None)
        assert not matches_annotation(dict(target, evidence={"status": "success"}), TEXT, calls, None)
        assert not matches_annotation(dict(target, plan=target["plan"] + ["done"]), TEXT, calls, None)
    assert not matches_annotation(dict(initial, source=ANNOTATION), TEXT, calls, None)
