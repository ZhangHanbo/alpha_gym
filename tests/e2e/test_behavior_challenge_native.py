"""Opt-in smoke against a dedicated official BEHAVIOR-1K native server."""

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("ALPHA_GYM_TEST_BEHAVIOR_NATIVE") != "1",
        reason="Set ALPHA_GYM_TEST_BEHAVIOR_NATIVE=1 and ALPHA_GYM_BEHAVIOR_NATIVE_ENDPOINT",
    ),
]


def test_official_r1pro_reset_step_and_onboard_camera():
    from alpha_gym.envs import make_env

    env = make_env(
        "benchmark.behavior_1k",
        task="turning_on_radio",
        split="public_test",
        instance=10,
        endpoint=os.environ["ALPHA_GYM_BEHAVIOR_NATIVE_ENDPOINT"],
        timeout=300,
    )
    try:
        observation, info = env.reset(seed=0)
        assert info["control_step"] == 0 and info["native_instance"] == 311
        assert info["horizon"] > 1
        assert info["physics_step"] == 0 and info["sim_time"] == 0.0
        assert info["reward_available"] is False
        assert set(observation) == {"instruction", "proprioception", "cameras"}
        assert observation["proprioception"].shape == (61,)
        for name, size in (("head", 720), ("left_wrist", 480), ("right_wrist", 480)):
            camera = env.render(name)
            assert camera["frame"] == "base"
            assert camera["rgb"].shape == (size, size, 3)
            assert camera["depth"].shape == (size, size)
            assert np.ptp(camera["rgb"]) > 0
        observation, info = env.reset(seed=0)
        assert info["control_step"] == 0
        proprioception = observation["proprioception"]
        action = np.zeros(23, dtype=np.float32)
        action[0] = 0.1
        action[3:7] = proprioception[53:57]
        action[7:14] = proprioception[3:10]
        action[14] = 1.0
        action[15:22] = proprioception[28:35]
        action[22] = 1.0
        _, reward, terminated, truncated, info = env.step(action)
        assert not terminated and not truncated and info["control_step"] == 1
        assert info["physics_step"] > 0 and info["sim_time"] > 0
        assert reward == 0.0 and info["reward_available"] is False
        assert "native_metrics" not in info
    finally:
        env.close()
