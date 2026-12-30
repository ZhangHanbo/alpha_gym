"""Controller and observation boundary tests for the RoboCasa press task."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_microwave as key
from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.planning.tamp import refinements
from alpha_gym.data_engine.rua.coverage import bindings

TASK = "robocasa365/TurnOffMicrowave"
INSTRUCTION = "Press the stop button on the microwave."


@pytest.mark.parametrize("profile,path", [("benchmark_rgb", key.RGB_PATH), ("robot_rgbd", key.DEPTH_PATH)])
def test_declared_and_actual_tool_calls_agree(profile, path):
    family, profiles = bindings(TASK)
    assert family == "microwave_stop" and profile in profiles
    goal = public_goal(INSTRUCTION, "robocasa365")
    (program,) = programs(goal, profile, registry("robocasa365", profile), {})
    assert program.calls == path
    calls = []

    def run(tool, **params):
        calls.append((tool, params))
        return dict(status="success", position=[0.34, -0.24, 0.53])

    assert key.press(SimpleNamespace(profile=profile, call=run)) == "uncertain"
    assert tuple(tool for tool, _ in calls) == path
    if profile == "benchmark_rgb":
        assert [p["query"] for name, p in calls if name == "locate"] == [key.ESTIMATE, key.WRIST, key.QUERY]
        assert calls[1][1]["position"][1] - calls[3][1]["position"][1] == pytest.approx(0.09)
    assert calls[-2][1]["settle"] and calls[-1][1]["position"][0] < 0.19
    teacher = dict(
        goal=goal,
        selected=0,
        alternatives=[dict(moves=[dict(operator="press_stop", object="mw_stop_button")])],
    )
    assert refinements(teacher, INSTRUCTION)
    teacher["alternatives"][0]["moves"][0]["operator"] = "press_start"
    assert not refinements(teacher, INSTRUCTION)


def cameras():
    return {
        name: dict(rgb=np.zeros((256, 256, 3), "u1"))
        for name in ("robot0_agentview_right", "robot0_agentview_left", "robot0_eye_in_hand")
    }


def test_unobserved_stop_key_has_no_motion_and_rgb_rejects_depth():
    pytest.importorskip("cv2")
    ctx = SimpleNamespace(
        env_id="robocasa365", profile="benchmark_rgb", obs=dict(cameras=cameras(), instruction=INSTRUCTION)
    )
    adapter = Mobile(ctx)

    def call(name, **params):
        assert name == "locate"
        return adapter.execute(name, **params)

    ctx.call = call
    assert key.press(ctx) == "uncertain"
    ctx.obs["cameras"]["robot0_eye_in_hand"]["depth"] = np.ones((256, 256))
    assert key.press(ctx) == "unsupported"


def test_range_uses_local_depth_instead_of_a_nearby_object():
    depth = (0.34 - key.ORIGIN[0]) / key._rays(-1)[:, :, 0]
    c = dict(depth=depth, depth_valid=np.ones_like(depth, bool))
    assert key._range(c, 128, 128) == pytest.approx(0.338)
    # Split all 49 samples into two disjoint surfaces. Neither group
    # reaches the 28 inliers required for a range estimate.
    depth[125:132, 125:132] += 0.1 * (np.indices((7, 7)).sum(axis=0) % 2)
    with pytest.raises(ValueError, match="discontinuity"):
        key._range(c, 128, 128)
    c["depth_valid"][:] = False
    with pytest.raises(ValueError, match="missing_panel_depth"):
        key._range(c, 128, 128)


def test_failed_read_clears_all_panel_state(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    ray = np.array([0.34, -0.22, 0.54]) - key.ORIGIN
    monkeypatch.setattr(key, "_right", lambda views: (0.9, ray, 0.34, 0, 0))
    p = key.Panel()
    obs = dict(
        cameras=cameras(),
        proprioception=dict(
            end_effector_position_relative=[0.1, -0.2, 0.5],
            end_effector_rotation_relative=[0.0, 0.0, 0.0, 1.0],
        ),
    )
    assert p.locate(obs, key.ESTIMATE)["status"] == "success"
    assert p.locate(obs, key.WRIST)["status"] == "success"
    assert p.locate(obs, key.QUERY)["reason"] == "insufficient_wrist_baseline"
    assert p.locate(obs, key.QUERY)["reason"] == "panel_not_located"
    p.locate(obs, key.ESTIMATE)
    obs["proprioception"]["end_effector_position_relative"] = [np.inf, 0, 0]
    assert p.locate(obs, key.WRIST)["reason"] == "wrist_pose_missing"
    assert p.locate(obs, key.WRIST)["reason"] == "panel_not_located"
    p.locate(obs, key.ESTIMATE)
    assert p.locate({}, key.QUERY)["status"] == "unsupported"
    assert p.search is p.first is None


def test_active_rgb_recovers_a_plane_without_depth_or_per_episode_extrinsics():
    cv2 = pytest.importorskip("cv2")
    # Render a textured vertical surface from two physical wrist positions.
    # Neither surface range nor physical camera positions are passed as labels.
    target = np.array([0.35, -0.29, 0.53])
    ray = target - key.ORIGIN
    r = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    row, col = np.indices((256, 256))
    xy = np.stack([col - 127.5, row - 127.5], -1) / 166.81285
    texture = np.random.default_rng(76).standard_normal((512, 512)).astype("f4")
    texture = cv2.GaussianBlur(texture, (7, 7), 1.6)
    views = []
    for dy in (0.045, -0.045):
        center = target + [-0.24, dy, -0.012]
        uv = (256 + (xy * 0.24 - [dy, -0.012]) * 670).astype("f4")
        image = cv2.remap(texture, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        views.append((center, r, image))
    hit, score = key._triangulate(views, ray, 0.32)
    assert np.linalg.norm(hit - target) < 0.003 and score > 0.9
    with pytest.raises(ValueError, match="ambiguous"):
        key._triangulate([(p, r, np.zeros_like(im)) for p, r, im in views], ray, 0.32)
