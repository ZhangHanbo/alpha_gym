"""Exercise Classic and the common public API without requiring native packages."""

import numpy as np
import pytest

from alpha_gym import StepRejectedError, describe, make_env, preflight
from alpha_gym.envs import Env
from alpha_gym.envs import _libero as classic
from alpha_gym.envs.cases import Case


def test_distinct_catalog_and_no_native_reset(monkeypatch):
    assert describe("benchmark.libero")["embodiment"] != describe("benchmark.libero_pro")["embodiment"]
    assert preflight("playground.franka", task="block_transfer")["checked"] == "catalog"
    monkeypatch.setattr(classic, "_runtime", lambda *_: pytest.fail("should reject before simulator import"))
    for task in ("libero_goal_swap/0", "libero_spatial/-1", "libero_spatial/00"):
        with pytest.raises(ValueError, match="suite/index"):
            make_env("benchmark.libero", task=task, instance=0)
    with pytest.raises(ValueError, match="instance"):
        preflight("benchmark.libero", task="libero_spatial/0")
    case = Case(
        "benchmark.libero", "libero_spatial/0", {"instance": 0, "config_root": "/host", "source_root": "/src"}
    )
    assert case.record()["options"] == {"instance": 0}


def test_classic_observation_is_read_only_and_rejected_actions_never_tick(monkeypatch):
    class Native:
        calls = 0

        def step(self, _action):
            self.calls += 1
            return {}, 0, False, {}

        def check_success(self):
            return False

        def close(self):
            pass

    backend = classic.ClassicLibero({"suite": "libero_spatial"}, None, None, "test")
    backend.native = Native()
    backend.tick = 0
    backend.horizon = 1
    monkeypatch.setattr(backend, "_observation", lambda: {"proprioception": np.array([backend.tick])})
    monkeypatch.setattr(backend, "reset", lambda **_: (backend._observation(), {}))
    with Env(backend, "benchmark.libero", "libero_spatial/0") as env:
        assert env.describe()["action_spec"]["contract"] == "libero.normalized_delta7/v1"
        with pytest.raises(RuntimeError, match="Reset"):
            env.observe()
        env.reset(seed=0)
        env.observe()["proprioception"][0] = 17
        assert env.observe()["proprioception"][0] == 0
        for bad in ([0] * 8, [1.001] * 7, [np.nan] * 7):
            with pytest.raises(StepRejectedError):
                env.step(bad)
        assert backend.native.calls == 0
        _, _, terminated, truncated, info = env.step([0] * 7)
        assert not terminated and truncated and not info["success"]
        assert env.observe()["proprioception"][0] == backend.native.calls == 1
        with pytest.raises(RuntimeError, match="ended"):
            env.step([0] * 7)
