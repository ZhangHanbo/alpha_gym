"""Opt-in test using the pinned standalone LIBERO-Pro runtime."""

import os
from pathlib import Path

import numpy as np
import pytest

from alpha_gym.envs import list_tasks, make_env
from alpha_gym.envs._libero_pro import _load_init_table

pytestmark = pytest.mark.skipif(
    os.environ.get("ALPHA_GYM_TEST_LIBERO_PRO") != "1",
    reason="Set ALPHA_GYM_TEST_LIBERO_PRO=1 in the standalone LIBERO-Pro runtime.",
)


def test_libero_pro_native_reset_step_and_rgbd():
    env_id = "benchmark.libero_pro"
    tasks = list_tasks(env_id)
    assert len(tasks) == 160
    assert "libero_goal_swap/0" in tasks and "libero_10_task/9" in tasks
    with make_env(
        env_id,
        task="libero_goal_swap/0",
        instance=0,
        cameras=("agentview",),
        camera_width=64,
        camera_height=48,
        camera_depths=True,
    ) as env:
        observation, info = env.reset(seed=1)
        assert observation["instruction"] == "open the middle layer of the drawer"
        assert info["control_step"] == 0 and info["instance"] == 0 and info["horizon"] == 300
        assert info["success"] is False
        assert info["libero_revision"] == "47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a"
        assert info["robosuite_revision"] == "a498b087d4bc5a3981e3d27030d09bc537a537f3"
        for camera in env.camera_names:
            frame = env.render(camera)
            assert frame["rgb"].shape == (48, 64, 3) and frame["rgb"].std() > 1
            assert frame["depth"].shape == (48, 64)
            assert np.isfinite(frame["depth"]).all() and (frame["depth"] > 0).all()
            assert frame["intrinsics"].shape == (3, 3) and frame["extrinsics"].shape == (4, 4)

        start = observation["proprioception"]["robot0_eef_pos"]
        action = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        moved, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(reward) and not terminated and not truncated
        assert info["control_step"] == 1 and info["success"] is False
        assert not np.allclose(moved["proprioception"]["robot0_eef_pos"], start)
        repeated, _ = env.reset(seed=1)
        np.testing.assert_allclose(repeated["proprioception"]["robot0_eef_pos"], start, atol=1e-8)


def test_libero_pro_native_object_swap_action_parity():
    from libero import get_libero_path
    from libero.benchmark import get_benchmark_dict
    from libero.envs.env_wrapper import ControlEnv

    suite = get_benchmark_dict()["libero_object_swap"]()
    task = suite.get_task(0)
    init_file = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    native = ControlEnv(
        bddl_file_name=suite.get_task_bddl_file_path(0),
        horizon=285,
        hard_reset=False,
        use_camera_obs=False,
        has_offscreen_renderer=False,
    )
    actions = np.array([[0.0, 0.0, 0.1, 0.0, 0.0, 0.0, -1.0], [0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0]])
    try:
        native.seed(71)
        native.reset()
        native.set_init_state(_load_init_table(init_file)[2])
        for _ in range(5):
            initial, _, _, _ = native.step(np.zeros(7))
        expected = [native.step(action) for action in actions]
    finally:
        native.close()

    with make_env("benchmark.libero_pro", task="libero_object_swap/0", instance=2) as env:
        observed, info = env.reset(seed=71)
        assert info["horizon"] == 280 and info["instance"] == 2
        np.testing.assert_allclose(
            observed["proprioception"]["robot0_eef_pos"],
            initial["robot0_eef_pos"],
            atol=1e-9,
        )
        for action, (raw, reward, done, _) in zip(actions, expected, strict=True):
            observed, actual_reward, terminated, truncated, info = env.step(action)
            assert actual_reward == reward and terminated == bool(done) and not truncated
            assert info["success"] == bool(done)
            for key, value in observed["proprioception"].items():
                np.testing.assert_allclose(value, raw[key], atol=1e-9)
