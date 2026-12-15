"""Render a movable view alongside the native environment cameras."""

import os

import numpy as np
import pytest

from alpha_gym.envs import make_env


def _check_view(env):
    assert env.viewer_camera
    home = env.render_view()
    moved = env.render_view(0.2, -0.3, 1.75)
    assert home["rgb"].shape == moved["rgb"].shape == (480, 640, 3)
    assert home["rgb"].std() > 1
    assert not np.array_equal(home["rgb"], moved["rgb"])
    np.testing.assert_array_equal(env.render_view()["rgb"], home["rgb"])
    for frame in (home, moved):
        np.testing.assert_allclose(frame["extrinsics"][:3, 2], (0, 0, -1))
        np.testing.assert_allclose(frame["extrinsics"][:3, 0], (1, 0, 0))
    change = moved["extrinsics"][:3, 3] - home["extrinsics"][:3, 3]
    assert change[0] > 0 and change[1] < 0 and change[2] == pytest.approx(0)
    assert moved["intrinsics"][0, 0] == pytest.approx(home["intrinsics"][0, 0] * 1.75)
    for invalid in ((2, 0, 1), (0, np.nan, 1), (0, 0, 0.5), (True, 0, 1)):
        with pytest.raises(ValueError, match="Viewer pan"):
            env.render_view(*invalid)


@pytest.mark.parametrize(
    ("env_id", "task"),
    [
        ("playground.franka", "free_play"),
        ("playground.franka", "block_transfer"),
        ("playground.franka", "composition"),
        ("playground.flexiv", "free_play"),
        ("playground.flexiv", "t08"),
    ],
)
def test_pybullet_overhead_view_leaves_the_episode_and_policy_cameras_unchanged(env_id, task):
    pytest.importorskip("pybullet")
    with make_env(env_id, task=task, cameras=("base_0_rgb",)) as env:
        assert not env.viewer_camera
        observation, _ = env.reset()
        runtime = env._backend._ready_runtime()
        world = getattr(runtime, "world", runtime)
        clock = world.control_step, world.physics_step
        policy_image = observation["cameras"]["base_0_rgb"]["rgb"]
        names = env.camera_names
        _check_view(env)
        assert env.camera_names == names
        np.testing.assert_array_equal(runtime.render("base_0_rgb").rgb, policy_image)
        assert (world.control_step, world.physics_step) == clock


@pytest.mark.skipif(
    os.environ.get("ALPHA_GYM_TEST_LIBERO_PRO") != "1",
    reason="Set ALPHA_GYM_TEST_LIBERO_PRO=1 in the standalone LIBERO-Pro runtime.",
)
def test_libero_overhead_view_leaves_the_episode_and_policy_cameras_unchanged():
    from alpha_gym.envs._libero_pro import _render_frame

    with make_env("benchmark.libero_pro", task="libero_goal_swap/0", instance=0) as env:
        env.reset(seed=0)
        native = env._backend._native
        sim = native.sim
        clock = float(sim.data.time)
        _render_frame(native, "agentview", 128, 128, False)  # Warm up the renderer.
        before = _render_frame(native, "agentview", 128, 128, False)
        camera = sim._render_context_offscreen.cam
        camera_id, camera_type = camera.fixedcamid, camera.type
        _check_view(env)
        assert (camera.fixedcamid, camera.type) == (camera_id, camera_type)
        assert env.camera_names == ("agentview", "robot0_eye_in_hand")
        after = _render_frame(native, "agentview", 128, 128, False)
        np.testing.assert_array_equal(before["rgb"], after["rgb"])
        assert float(sim.data.time) == clock
