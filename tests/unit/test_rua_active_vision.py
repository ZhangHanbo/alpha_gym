"""Adversarial observation and calibration checks with no simulator dependency."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym import resolve_case
from alpha_gym.data_engine.cases import validate
from alpha_gym.data_engine.harness.adapters import grocery_wrist, kitchen_rgb
from alpha_gym.data_engine.harness.adapters.groceries import trajectory
from alpha_gym.data_engine.harness.adapters.mobile import Mobile
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.tasks.bindings import bind_task, camera_case
from alpha_gym.data_engine.tasks.production import production_row


def test_render_projection_is_bound_to_original_scene():
    row = production_row("robocasa365/CloseDrawer", 602)
    case = validate(row)
    for profile in ("benchmark_rgb", "state_only", "robot_rgbd"):
        item = camera_case(case, profile)
        assert item.seed == case.seed and item.protocol_id is None and item.split == "pretrain"
        assert item.options["layout_id"] == case.options["layout_id"]
        assert item.options["style_id"] == case.options["style_id"]
        assert item.options.get("camera_depths", True) == (profile == "robot_rgbd")
        assert (item.options.get("cameras") == []) == (profile == "state_only")
        env = SimpleNamespace(case=item)
        assert bind_task(env, row, sensor_profile=profile) is env
        with pytest.raises(ValueError, match="does not match"):
            bind_task(env, production_row("robocasa365/CloseDrawer", 603), sensor_profile=profile)
    with pytest.raises(ValueError, match="pretraining"):
        camera_case(resolve_case("robocasa365", task="OpenDrawer", split="target", seed=12), "state_only")


def camera_fixture():
    image = np.zeros((128, 128, 3), dtype="u1")
    y, x = np.indices(image.shape[:2])
    image[(x - 64) ** 2 + (y - 63) ** 2 <= 6**2] = [75, 72, 79]
    return dict(
        cameras=dict(robot0_eye_in_hand=dict(rgb=image)),
        proprioception=dict(
            robot0_eef_pos=np.array([-0.17, -0.16, 0.782]), robot0_eef_quat=np.array([1.0, 0.0, 0.0, 0.0])
        ),
    )


def test_wrist_projection_is_equivariant_and_does_not_guess_when_occluded():
    obs = camera_fixture()
    p = grocery_wrist.lid(obs, 0.439)["position"]
    assert np.allclose(p, [-0.12, -0.16, 0.439], atol=0.003)
    obs["proprioception"]["robot0_eef_pos"][0] += 0.055
    assert np.isclose(grocery_wrist.lid(obs, 0.439)["position"][0], p[0] + 0.055)
    view = obs["cameras"]["robot0_eye_in_hand"]
    view["depth"] = np.full((128, 128), 0.82)
    with pytest.raises(ValueError, match="depth"):
        grocery_wrist.lid(obs, 0.439)
    del view["depth"]
    view["rgb"] += np.roll(view["rgb"], 30, axis=1)
    with pytest.raises(ValueError, match="ambiguous"):
        grocery_wrist.lid(obs, 0.439)
    view["rgb"][:] = 0
    with pytest.raises(ValueError, match="ambiguous"):
        grocery_wrist.lid(obs, 0.439)


def test_near_cylinder_tilt_has_unit_rotation_and_preserves_jaw_axis():
    from scipy.spatial.transform import Rotation

    target = dict(position=[0.001, 0.26, 0.439], height_m=0.139)
    near, _ = trajectory("alphabet soup", dict(position=[-0.26, -0.154, 0.439]), target)
    far, _ = trajectory("alphabet soup", dict(position=[-0.101, -0.13, 0.439]), target)
    assert np.isclose(np.linalg.norm(near), 1.0) and near != far
    assert np.allclose(Rotation.from_quat(np.roll(near, -1)).apply([0.0, 1.0, 0.0]), [0.0, -1.0, 0.0])


def test_rgb_kitchen_refuses_blank_or_mixed_modalities_before_motion():
    ctx = SimpleNamespace(env_id="robocasa365", profile="benchmark_rgb")
    cameras = {
        "robot0_agentview_" + s: dict(rgb=np.zeros((256, 256, 3), dtype="u1")) for s in ("left", "right")
    }
    ctx.obs = dict(cameras=cameras, instruction="Close the right drawer.")
    adapter = Mobile(ctx)
    assert "close" in registry(ctx.env_id, ctx.profile)
    assert "back_project" not in registry(ctx.env_id, ctx.profile)
    assert adapter.execute("locate")["status"] == "uncertain"
    cameras["robot0_agentview_left"]["depth"] = object()
    assert adapter.execute("locate")["status"] == "unsupported"
    with pytest.raises(ValueError):
        kitchen_rgb.images(cameras)


def test_projected_orange_lid_uses_pixels_and_rejects_absence():
    rgb = np.zeros((256, 256, 3), np.uint8)
    assert not kitchen_rgb.jars([rgb, rgb])
    for side in (1, -1):
        plane = kitchen_rgb._plane(side, 0.339)
        visible = ((plane[:, :, 0] - 0.32) ** 2 + (plane[:, :, 1] + 0.06) ** 2) < 0.021**2
        view = rgb.copy()
        view[visible] = [233, 82, 0]
        detections = list(kitchen_rgb._centers(view, side))
        assert len(detections) == 1
        assert np.linalg.norm(detections[0] - [0.32, -0.06]) < 0.006
