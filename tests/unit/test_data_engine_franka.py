"""Franka public tool isolation and opt-in end-to-end native execution."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

import alpha_gym as gym
from alpha_gym.data_engine.harness.adapters.franka import ATOMIC_PATH, Franka, carry_arguments
from alpha_gym.data_engine.harness.adapters.franka_vision import locate
from alpha_gym.data_engine.harness.contracts import EpisodeEnd


def test_goal_arguments_are_public_and_ordered():
    instruction = (
        "move every green block to the left target zone, then move every red block to the right target zone."
    )
    clauses = carry_arguments(instruction)["clauses"]
    assert clauses == [
        dict(selector="every", color="green", count="all", target="left"),
        dict(selector="every", color="red", count="all", target="right"),
    ]


def test_unrecognized_clause_refuses_before_motion():
    ctx = SimpleNamespace(
        obs={"instruction": "move any 1 green blocks to the left target zone, then move two."}
    )
    assert Franka(ctx).execute("carry")["status"] == "unsupported"


def test_rgb_only_regrounds_without_depth_or_scene_truth():
    pytest.importorskip("pybullet")
    estimates = []
    for replica in (0, 1):
        case = gym.resolve_case("dual_franka", task="composition/train_atomic_18", instance=replica)
        with gym.make_env(case) as env:
            obs, _ = env.reset()
            rgb = env.render("base_0_rgb")["rgb"]
            scene = locate({"rgb": rgb}, "benchmark_rgb")
            assert scene["status"] == "success" and "left" in scene["pads"]
            assert scene == locate(
                {
                    "rgb": rgb,
                    "intrinsics": object(),
                    "depth": object(),
                    "segmentation": object(),
                    "extrinsics": object(),
                },
                "benchmark_rgb",
            )
            assert locate({"rgb": rgb}, "robot_rgbd")["status"] == "unsupported"
            estimates.append(scene["blocks"])
            ctx = SimpleNamespace(obs={"proprioception": obs["proprioception"]}, tick=0)
            franka = Franka(ctx)
            plan = franka.execute(
                "plan_motion", source=scene["blocks"][0], target=scene["pads"]["left"], arm="left"
            )
            assert plan["status"] == "success"
            ctx.tick += 1
            assert franka.execute("execute_trajectory", plan_id=plan["plan_id"])["reason"] == "stale_plan"
    assert estimates[0] and estimates[0] != estimates[1]


@pytest.mark.skipif(
    os.environ.get("ALPHA_GYM_FRANKA_PILOT") != "1",
    reason="Set ALPHA_GYM_FRANKA_PILOT=1 to exercise native multi-block dynamics",
)
@pytest.mark.parametrize(
    "task, replica, atomic",
    [("atomic_18", 0, False), ("any_00", 1, False), ("pair_00", 3, False), ("any_00", 0, True)],
)
@pytest.mark.parametrize("profile", ["benchmark_rgb", "robot_rgbd"])
def test_native_tool_program(profile, task, replica, atomic):
    pytest.importorskip("pybullet")
    case = gym.resolve_case("dual_franka", task=f"composition/train_{task}", instance=replica)
    with gym.make_env(case) as env:

        class Cameras:
            def __getitem__(self, name):
                frame = env.render(name)
                return frame if profile == "robot_rgbd" else {"rgb": frame["rgb"]}

        def publish(obs):
            ctx.obs = {
                "instruction": obs["instruction"],
                "proprioception": obs["proprioception"],
                "cameras": Cameras(),
            }

        def step(action):
            assert len(action) == 18
            obs, _, terminated, truncated, info = env.step(action)
            ctx.tick += 1
            publish(obs)
            if terminated or truncated:
                assert info["success"] and info["program"]["ordered_coverage_complete"]
                raise EpisodeEnd

        ctx = SimpleNamespace(profile=profile, tick=0, step=step)
        publish(env.reset()[0])
        adapter = Franka(ctx)
        ctx.call = adapter.execute
        with pytest.raises(EpisodeEnd):
            if atomic:
                adapter.run_atomic()
            else:
                ctx.call("carry")


def test_franka_geometric_search_does_not_step_or_mutate_reset():
    pytest.importorskip("pybullet")
    from alpha_gym.data_engine.privileged.franka import candidates
    from alpha_gym.data_engine.privileged.state import state
    from alpha_gym.data_engine.util import digest

    case = gym.resolve_case("dual_franka", task="composition/train_atomic_18", instance=3)
    with gym.make_env(case) as env:
        env.reset()
        before = digest(state(env))
        plans = candidates(env)
        assert digest(state(env)) == before
        assert len(plans) == 3 and len({tuple(p["moves"][-1]["target"]) for p in plans}) == 3
        for plan in plans:
            relay, final = plan["moves"]
            assert relay["object"] == final["object"] and relay["arm"] != final["arm"]
            assert relay["target"] == final["source"]
            assert not plan["dynamics_verified"]
            assert np.asarray(final["joint_waypoints"]).shape[1] == 7


def test_agent_selects_shorter_plan_from_public_candidates(monkeypatch):
    from alpha_gym.data_engine.execution.public import Context
    from alpha_gym.data_engine.planning.regression import programs

    green = dict(color="green", xy=[-0.37, 0.3], size=0.054, yaw=0.3)
    other = dict(green, xy=[-0.09, 0.15])
    blocks = [green, other, dict(green, color="red", xy=[-0.34, 0.29])]
    obs = dict(instruction="move any 1 green blocks to the left target zone.")
    events: list[tuple] = []
    ctx = Context(events.append, obs, env_id="dual_franka", profile="benchmark_rgb", models={}, horizon=20000)
    model = ctx.adapter

    def plan(source, target, arm):
        assert arm == "left"
        assert source in (green, other)
        pos = [0.05] * 7 if source == other else [0.9] * 7
        return dict(status="success", start=[[0] * 8] * 2, pick=[pos], place=[pos], plan_id=str(source["xy"]))

    def locate_once():
        return dict(status="success", blocks=blocks, pads=dict(left=[-0.4, -0.3]))

    def execute(plan_id):
        assert plan_id == str(other["xy"])
        blocks.append(dict(other, xy=[-0.31, -0.355]))
        return dict(status="success")

    monkeypatch.setattr(model, "plan_motion", plan)
    monkeypatch.setattr(model, "locate", locate_once)
    monkeypatch.setattr(model, "execute_trajectory", execute)
    program = next(p for p in programs("placed", ctx.profile, ctx.specs, {}) if p.calls == ATOMIC_PATH)
    assert ctx.run(program) == "success"
    calls = [event[1] for event in events if event[0] == "begin"]
    agents = [c["tool"] for c in calls if c["caller"] == "agent"]
    assert agents == [ATOMIC_PATH[0], ATOMIC_PATH[1], *ATOMIC_PATH[1:]]
    assert calls[-1]["tool"] == "locate" and calls[-1]["parent_call_id"] == calls[-2]["call_id"]
