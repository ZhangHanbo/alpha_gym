"""Opt in from the RoboCasa Python runtime with ALPHA_GYM_TEST_ROBOCASA365=1."""

import os

import numpy as np
import pytest

import alpha_gym as gym
from alpha_gym.data_engine.cases import example, validate
from alpha_gym.data_engine.execution.public import Context
from alpha_gym.data_engine.harness.contracts import EpisodeEnd
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.privileged.mobile import candidates
from alpha_gym.data_engine.privileged.state import sensors, state

pytestmark = pytest.mark.skipif(
    os.getenv("ALPHA_GYM_TEST_ROBOCASA365") != "1",
    reason="Requires RoboCasa365 assets and offscreen rendering",
)


@pytest.mark.parametrize("pilot,tool", [(7, "close"), (8, "carry")])
@pytest.mark.parametrize("index", range(4))
def test_native_drawer_task(pilot, tool, index):
    case = validate(example(pilot, index))
    calls = []
    completed = False
    profile = "robot_rgbd"

    def send(event):
        nonlocal completed
        if event[0] == "begin":
            calls.append(event[1])
        if event[0] == "step":
            obs, _, terminated, truncated, info = env.step(event[2])
            if terminated or truncated:
                assert info["success"] and terminated and not truncated
                completed = True
            return dict(obs=sensors(env, obs, profile)[0], end=terminated or truncated)

    with gym.make_env(case) as env:
        obs = sensors(env, env.reset()[0], profile)[0]
        ctx = Context(send, obs, env_id=case.env_id, profile=profile, models={}, horizon=750)
        goal = public_goal(obs["instruction"], case.env_id)
        original = state(env)
        witnesses = candidates(env, original, goal)
        after = state(env)
        assert after["time"] == original["time"]
        for key in ("qpos", "qvel", "ctrl", "xpos"):
            np.testing.assert_array_equal(after[key], original[key])
        assert 1 <= len(witnesses) <= 3
        for witness in witnesses:
            move = witness["moves"][0]
            assert move["operator"] == ("push" if pilot == 7 else "carry")
            assert np.shape(move["joint_waypoints"]) == (len(move["waypoints"]), 7)
            if pilot == 7:
                assert move["slide_positions_m"][-1] == pytest.approx(-0.005)
            else:
                assert 0.003 < move["geometry"]["width_m"] < 0.077
        program = next(programs(goal, profile, ctx.specs, {}))
        assert program.calls == (tool,)
        with pytest.raises(EpisodeEnd):
            status = ctx.run(program)
            pytest.fail(f"Tool exited before native success: {status}")
        assert completed
        assert [c["tool"] for c in calls if c["caller"] == "agent"] == [tool]
        assert all(c["parent_call_id"] == calls[0]["call_id"] for c in calls[1:])
