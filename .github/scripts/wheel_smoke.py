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
from alpha_gym.control.schema import TRAJECTORY_SCHEMA
from alpha_gym.dashboard.server import STATIC_ASSETS, ReplayServer
from alpha_gym.evaluation.qualification import verify
from alpha_gym.recording.export import load_episode
from alpha_gym.recording.verify import verify_take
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

assert TRAJECTORY_SCHEMA["properties"]["waypoints"]["maxItems"] > 0
assert callable(verify_take) and callable(load_episode)
assert importlib.util.find_spec("tools") is None
assert verify()["qualification"]["resets"] == 1320
for tool in (
    "alpha-gym-verify",
    "alpha-gym-export",
    "alpha-gym-dashboard",
    "alpha-gym-franka-eval",
    "alpha-gym-benchmark",
    "alpha-gym-index-mobile",
):
    run([Path(sys.executable).with_name(tool), "--help"], check=True)
catalog = run(
    [Path(sys.executable).with_name("alpha-gym-rollout"), "--list-envs"],
    check=True,
    capture_output=True,
)
assert json.loads(catalog.stdout) == list(alpha_gym.list_envs())
assert len(alpha_gym.list_benchmarks()) == 5
for name, count in {
    "libero_classic": 130,
    "libero_pro": 160,
    "behavior_1k": 100,
    "robocasa365": 365,
    "franka_dual_pnp_compose/v1": 24,
}.items():
    tasks = alpha_gym.list_tasks(name)
    assert len(tasks) == count
    item = alpha_gym.resolve_case(name, task=tasks[0])
    assert alpha_gym.Case.from_record(item.record()) == item
with ReplayServer(0) as dashboard:
    assert set(dashboard.assets) == {name for name, _ in STATIC_ASSETS.values()}
    assert b"Load task" in dashboard.assets["index.html"][1]
    assert dashboard.assets["styles/simulator.css"][1]
    assert dashboard.assets["simulator.js"][1]
assert "free_play" in alpha_gym.list_tasks("playground.franka")
with alpha_gym.make_env("playground.franka", task="free_play") as shared:
    _, info = shared.reset(seed=42)
    assert info["control_step"] == 0
    from alpha_gym.simulations.pybullet.action import hold_action

    _, _, _, _, info = shared.step(hold_action().values)
    assert info["control_step"] == 1
    assert shared.render()["rgb"].std() > 1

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
