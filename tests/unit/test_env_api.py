"""The shared facade is usable without any simulator installed."""

import numpy as np
import pytest

from alpha_gym import list_envs, list_tasks, make_env, register_playground_preset
from alpha_gym.envs import ActionSpec, Env


class CounterBackend:
    action_spec = ActionSpec("counter.v1", (2,), "float32", "joint")
    camera_names = ("head",)
    default_camera = "head"

    def __init__(self):
        self.ticks = 0
        self.closes = 0

    def _observation(self):
        return {"instruction": None, "proprioception": np.array([self.ticks]), "cameras": {}}

    def reset(self, *, seed=None):
        self.ticks = 0
        return self._observation(), {"seed": seed}

    def step(self, action):
        assert action.dtype == np.dtype("float32")
        self.ticks += 1
        return self._observation(), 0, self.ticks == 2, False, {"control_step": self.ticks}

    def render(self, camera):
        assert camera == "head"
        return {"rgb": np.full((1, 1, 3), self.ticks, np.uint8)}

    def close(self):
        self.closes += 1


def test_lifecycle_and_native_action_dtype():
    backend = CounterBackend()
    with Env(backend, "playground.franka", "counter") as env:
        with pytest.raises(RuntimeError, match="Reset"):
            env.step([0, 0])
        obs, info = env.reset(seed=0)
        assert obs["cameras"] == {}
        assert info == {"success": None, "seed": 0, "env_id": "playground.franka", "task_id": "counter"}
        for action in ([0], [np.nan, 0], [1e100, 0], ["0", "0"]):
            with pytest.raises(ValueError):
                env.step(action)
        assert backend.ticks == 0
        with pytest.raises(ValueError, match="Unknown camera"):
            env.render("wrong")
        assert env.render()["rgb"].max() == 0
        assert env.step([0, 0])[2:4] == (False, False)
        assert env.step([0, 0])[2:4] == (True, False)
        assert env.render("head")["rgb"].max() == 2
        with pytest.raises(RuntimeError, match="ended"):
            env.step([0, 0])
        env.reset()
        assert backend.ticks == 0
    env.close()
    assert backend.closes == 1
    with pytest.raises(RuntimeError, match="closed"):
        env.reset()


def test_preset_registration_and_custom_goal(monkeypatch):
    monkeypatch.setattr("alpha_gym.envs._PRESETS", {})
    task = "test_custom_counter"
    register_playground_preset(
        "playground.franka", task, CounterBackend, goal=lambda backend, obs, info: info["control_step"] == 1
    )
    assert task in list_tasks("playground.franka")
    with pytest.raises(ValueError, match="already registered"):
        register_playground_preset("playground.franka", task, CounterBackend)
    with make_env("playground.franka", task=task) as env:
        env.reset()
        _, _, terminated, truncated, info = env.step([0, 0])
        assert (terminated, truncated, info["success"], info["task_id"]) == (True, False, True, task)


def test_catalog_keeps_native_benchmarks_opt_in():
    from alpha_gym.benchmarks import list_tasks as legacy_list_tasks

    assert set(list_envs()) == {
        "playground.franka",
        "playground.flexiv",
        "playground.autolife",
        "benchmark.libero_pro",
        "benchmark.behavior_1k",
    }
    assert len(legacy_list_tasks()) == 2
    with pytest.raises(ValueError, match="explicit task"):
        make_env("benchmark.libero_pro")
