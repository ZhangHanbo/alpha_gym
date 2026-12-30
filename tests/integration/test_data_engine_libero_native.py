"""Run with ALPHA_GYM_TEST_LIBERO_{CLASSIC,PRO}=1 in the matching pinned runtime."""

import os

import numpy as np
import pytest

from alpha_gym import make_env
from alpha_gym.data_engine.cases import example, validate
from alpha_gym.data_engine.execution.public import Context
from alpha_gym.data_engine.harness.adapters.libero import PLATE_PATH
from alpha_gym.data_engine.harness.contracts import EpisodeEnd
from alpha_gym.data_engine.planning.regression import programs, public_goal
from alpha_gym.data_engine.privileged.libero import audit, mask
from alpha_gym.data_engine.privileged.libero_planner import candidates
from alpha_gym.data_engine.privileged.state import sensors, state


@pytest.mark.parametrize(
    "edition,pilot",
    [
        pytest.param(
            edition,
            pilot,
            marks=pytest.mark.skipif(
                os.getenv(f"ALPHA_GYM_TEST_LIBERO_{edition.upper()}") != "1",
                reason=f"Requires the isolated LIBERO {edition} interpreter",
            ),
        )
        for edition, pilots in (("classic", (3, 4)), ("pro", (5, 6)))
        for pilot in pilots
    ],
)
@pytest.mark.parametrize("profile", ["benchmark_rgb", "robot_rgbd"])
def test_native_libero_pilot(edition, pilot, profile):
    case = validate(example(pilot, 0))
    calls = []
    completion: list[tuple[bool, bool, bool]] = []

    def send(event):
        if event[0] == "begin":
            calls.append(event[1])
        if event[0] == "step":
            obs, _, terminated, truncated, info = env.step(event[2])
            if terminated or truncated:
                completion.append((terminated, truncated, info["success"]))
            return dict(obs=sensors(env, obs, profile)[0], end=terminated or truncated)

    with make_env(case) as env:
        raw, info = env.reset()
        assert info["init_mode"] == "seeded"
        report = audit(env)
        assert report["safe"] and report["frozen_states_checked"] == (6500 if edition == "classic" else 8000)
        tool, query = ("open", "middle drawer") if pilot in (3, 5) else ("carry", "bowl")
        obs = sensors(env, raw, profile)[0]
        camera = obs["cameras"]["agentview"]
        assert ("depth" in camera) == (profile == "robot_rgbd")
        initial = state(env)
        plans = candidates(env)
        assert len(plans) == 3
        assert [plan["cost"] for plan in plans] == sorted(plan["cost"] for plan in plans)
        for plan in plans:
            assert not plan["dynamics_verified"] and plan["samples"] > 0
            assert plan["moves"][-1]["operator"] == tool
            if pilot == 5:
                assert plan["moves"][0]["operator"] == "clear"
            for move in plan["moves"]:
                assert move["grasp"] == "bilateral_contacts"
                points = np.asarray(move["joint_waypoints"])
                assert np.isfinite(points).all() and points.shape[1] == 7
                assert len(points) == len(move["gripper_width_m"])
        current = state(env)
        for key in ("qpos", "qvel", "ctrl", "time"):
            np.testing.assert_array_equal(initial[key], current[key])
        truth = mask(env, "agentview", query)
        assert truth.shape == camera["rgb"].shape[:2] and truth.any()
        assert audit(env) == report
        ctx = Context(send, obs, env_id=case.env_id, profile=profile, models={}, horizon=300)
        goal = public_goal(obs["instruction"], case.env_id)
        program = next(programs(goal, profile, ctx.specs, {}))
        assert program.calls == (("open",) if tool == "open" else PLATE_PATH)
        with pytest.raises(EpisodeEnd):
            outcome = ctx.run(program)
            pytest.fail(f"Tool ended without native success: {outcome}")
        assert completion == [(True, False, True)]
        issued = [c["tool"] for c in calls if c["caller"] == "agent"]
        if tool == "open":
            assert issued == ["open"]
            assert all(c["parent_call_id"] == calls[0]["call_id"] for c in calls[1:])
        else:
            # These fixed resets need no clearance detour. Native success
            # ends the episode on release, before the planned retreat.
            assert issued == [
                "locate",
                "locate",
                "move_to_pose",
                "move_to_pose",
                "set_gripper",
                "move_to_pose",
                "move_to_pose",
                "move_to_pose",
                "set_gripper",
            ]
            assert all(c["parent_call_id"] is None for c in calls)
            assert [c["arguments"]["query"] for c in calls[:2]] == ["counter bowl", "counter plate"]
        assert not audit(env)["safe"]
        env.reset()
        assert audit(env) == report
