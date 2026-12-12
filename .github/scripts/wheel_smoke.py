"""Exercise the installed wheel from an isolated Python process."""

import importlib.util
import json
import sys
from importlib.resources import files
from pathlib import Path
from subprocess import run

import numpy as np

import alpha_gym
from alpha_gym.benchmarks import list_tasks, make
from alpha_gym.simulations.obs_utils import backend_qpos

source_root = Path(__file__).resolve().parents[2]
assert not Path(alpha_gym.__file__).resolve().is_relative_to(source_root)
assert len(list_tasks()) == 2
for name in (
    "mani_skill",
    "sapien",
    "gymnasium",
    "torch",
    "imageio",
    "grpc",
    "isaacsim",
):
    assert importlib.util.find_spec(name) is None, name

assert "benchmark.libero_pro" in alpha_gym.list_envs()
assert "benchmark.behavior_1k" in alpha_gym.list_envs()
assert "free_play" in alpha_gym.list_tasks("playground.franka")

replay_package = "alpha_gym.simulations.maniskill_replay"
scene = files(replay_package).joinpath("uplook_scenes", "demo_scene.json")
assert len(json.loads(scene.read_text(encoding="utf-8"))["object_ids"]) == 8
run([sys.executable, "-I", "-m", f"{replay_package}.worker", "--help"], check=True)
run([Path(sys.executable).with_name("alpha-gym-franka-dual-pnp-video"), "--help"], check=True)
run([Path(sys.executable).with_name("alpha-gym-flexiv-rearrange"), "--help"], check=True)

for task_id in list_tasks():
    _, env = make(task_id, sim_kwargs_override={"seed": 42, "max_episode_steps": 3})
    try:
        observation = env.reset(seed=42)
        assert len(env.runtime.robot_names) == 2
        assert backend_qpos(env, observation).shape == (14,)
        initial = env.get_state()
        action = np.zeros(env.embodiment.controller_layout.action_dim)
        for index in range(3):
            assert env.step(action)[3] == (index == 2)
        env.set_state(initial)
        assert env.step(action)[3] is False
        image = env.render(camera="base_0_rgb")
        assert image.ndim == 3 and image.shape[2] == 3 and image.std() > 1
        print(f"PASS {task_id}: reset, step, horizon, restore, both arms, RGB")
    finally:
        env.close()
