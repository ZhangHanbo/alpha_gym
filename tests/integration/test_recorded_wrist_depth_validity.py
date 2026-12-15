"""Keep the recorded wrist image and validate clipping independently of native rasterization."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.franka_dual_pnp import FrankaDualPnPEnv
from alpha_gym.benchmarks.franka_dual_pnp_compose.render import _scene_from_row, restore_frame
from alpha_gym.benchmarks.franka_dual_pnp_compose.rollout import composition_sim_config


@pytest.fixture
def wrist():
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/recorded_wrist_near_clip_depth.json").read_text()
    )
    arrays = {key: np.asarray([value]) for key, value in fixture["state"].items()}
    with FrankaDualPnPEnv(
        scene=_scene_from_row(fixture).runtime_scene, config=composition_sim_config()
    ) as env:
        restore_frame(env, arrays, 0)
        for index, name in enumerate(("left", "right")):
            np.testing.assert_array_equal(env.robot_state(name).qpos, arrays["arm_qpos"][0, index])
        yield env, fixture
        assert env.world.control_step == fixture["state"]["control_step"]
        assert env.world.physics_step == fixture["state"]["physics_step"]


def _expected(world, fixture):
    # Two otherwise identical PyBullet 3.2.7 builds on Apple Silicon reproduce
    # distinct results with Clang -ffp-contract=on and =off. Use an independent
    # view-matrix probe, so the image or invalid-pixel count under test cannot
    # select its own expected result. The original fixture uses =off arithmetic.
    if (platform.system(), platform.machine()) == ("Darwin", "arm64"):
        view = world.p.computeViewMatrix([1, 2, 3], [0, 0, 0], [0, 1, 0])
        if view[12:14] == (2**-25, -(2**-24)):
            return "9e6c1de5c04f895afb79f3f2b6fbdd43f47b4e12aa3664b46f801a54f5fd3c25", 0, 60016
    return fixture["original_rgb_sha256"], 76032, 49244


def test_recorded_wrist_rgb_matches_exact_renderer_output(wrist):
    env, fixture = wrist
    expected_rgb, _, _ = _expected(env.world, fixture)
    frame = env.world.render(fixture["camera"])
    assert hashlib.sha256(frame.rgb.tobytes()).hexdigest() == expected_rgb


def test_recorded_wrist_depth_and_calibration(wrist):
    env, fixture = wrist
    _, invalid, valid = _expected(env.world, fixture)
    camera = fixture["camera"]
    frame = env.world.render(camera)
    assert np.isfinite(frame.depth_m).all()
    assert np.isfinite(frame.extrinsics_world_from_camera).all()
    assert frame.depth_valid is not None and frame.depth_valid.dtype == np.bool_
    assert not frame.depth_valid.all()
    np.testing.assert_array_equal(frame.depth_m[~frame.depth_valid], env.config.wrist_camera_far_m)
    assert env.world.last_render_diagnostics[camera]["native_invalid_depth_pixels"] == invalid
    assert frame.depth_valid.sum() == valid


def test_wrist_masks_invalid_z_samples_inside_the_lens_without_altering_rgb(wrist, monkeypatch):
    env, fixture = wrist
    camera = fixture["camera"]
    world = env.world
    native = world.p.getCameraImage
    inject = False

    def render(width, height, **kwargs):
        width, height, rgba, _, segmentation = native(width, height, **kwargs)
        z = np.full((height, width), 0.5, dtype=np.float32)
        if inject:
            cy, cx = height // 2, width // 2
            z[cy - 8 : cy + 8, cx - 8 : cx + 8] = np.tile([np.nan, np.inf, -0.1, 1.1], 4)
        return width, height, rgba, z, segmentation

    monkeypatch.setattr(world.p, "getCameraImage", render)
    reference = world.render(camera)
    inject = True
    frame = world.render(camera)
    np.testing.assert_array_equal(frame.rgb, reference.rgb)
    assert world.last_render_diagnostics[camera]["native_invalid_depth_pixels"] == 16 * 16
    cy, cx = np.array(frame.depth_valid.shape) // 2
    center = np.s_[cy - 4 : cy + 4, cx - 4 : cx + 4]
    assert reference.depth_valid[center].all()
    assert not frame.depth_valid[center].any()
    assert frame.depth_valid.any()
    assert np.isfinite(frame.depth_m).all()
    np.testing.assert_array_equal(frame.depth_m[~frame.depth_valid], env.config.wrist_camera_far_m)
    np.testing.assert_array_equal(frame.depth_m[frame.depth_valid], reference.depth_m[frame.depth_valid])
