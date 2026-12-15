"""The shared facade is usable without any simulator installed."""

import numpy as np
import pytest

from alpha_gym import (
    StepRejectedError,
    StepUncertainError,
    list_envs,
    list_tasks,
    make_env,
    register_playground_preset,
)
from alpha_gym.envs import ActionSpec, Env, EnvCapabilities, reset_identity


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
            with pytest.raises(StepRejectedError):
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


def test_optional_capabilities_are_reported_after_reset_and_preserve_legacy_viewers():
    class Backend(CounterBackend):
        viewer_camera = True

        def render_view(self, pan_x, pan_y, zoom):
            return self.render("head")

    with Env(Backend(), "playground.franka", "counter") as env:
        assert env.capabilities == EnvCapabilities()
        env.reset()
        assert env.capabilities == EnvCapabilities(viewer_camera=True)
        assert env.viewer_camera and env.render_view()["rgb"].max() == 0
    assert env.capabilities == EnvCapabilities()


@pytest.mark.parametrize("reset_required", [False, True])
def test_explicit_step_rejection_preserves_the_confirmed_prefix(monkeypatch, reset_required):
    backend = CounterBackend()
    normal_step = backend.step

    def reject_negative_action(action):
        if action[0] < 0:
            raise StepRejectedError("Controller refused this action", reset_required=reset_required)
        return normal_step(action)

    monkeypatch.setattr(backend, "step", reject_negative_action)
    with Env(backend, "playground.franka", "counter") as env:
        env.reset()
        with pytest.raises(StepRejectedError, match="Controller refused") as rejected:
            env.step([-1, 0])
        assert rejected.value.reset_required is reset_required
        assert backend.ticks == 0
        if reset_required:
            with pytest.raises(RuntimeError, match="Reset"):
                env.step([0, 0])
            env.reset()
        assert env.step([0, 0])[-1]["control_step"] == 1


def test_step_readback_failure_requires_reset_even_when_it_is_a_value_error(monkeypatch):
    backend = CounterBackend()
    normal_step = backend.step

    def fail_after_advancing(action):
        normal_step(action)
        raise ValueError("Camera unavailable after physics tick")

    monkeypatch.setattr(backend, "step", fail_after_advancing)
    with Env(backend, "playground.franka", "counter") as env:
        env.reset()
        with pytest.raises(StepUncertainError, match="Camera unavailable") as uncertain:
            env.step([0, 0])
        assert isinstance(uncertain.value.__cause__, ValueError)
        assert backend.ticks == 1
        with pytest.raises(RuntimeError, match="Reset"):
            env.step([0, 0])
        assert backend.ticks == 1
        monkeypatch.setattr(backend, "step", normal_step)
        env.reset()
        assert env.step([0, 0])[-1]["control_step"] == 1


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
        "dual_franka",
        "dual_flexiv",
        "autolife",
        "libero_classic",
        "libero_pro",
        "robocasa365",
        "behavior_1k",
    }
    assert set(list_envs(legacy=True)) == {
        "playground.franka",
        "playground.flexiv",
        "playground.autolife",
        "benchmark.libero",
        "benchmark.libero_pro",
        "benchmark.behavior_1k",
        "benchmark.robocasa365",
    }
    assert len(legacy_list_tasks()) == 2
    with pytest.raises(ValueError, match="explicit task"):
        make_env("benchmark.libero_pro")


def test_reset_identity_preserves_case_and_revision_without_machine_local_metadata():
    native_info = {
        "env_id": "benchmark.robocasa365",
        "task_id": "OpenDrawer",
        "split": "pretrain",
        "seed": None,
        "reset_sha256": "native reset hash",
        "identity": {"robocasa": {"commit": "source revision", "source_root": "/host-a/source"}},
        "boot_id": "worker boot",
        "remote_lease_seconds": 30.0,
    }
    identity = reset_identity(native_info)
    assert identity == {
        "env_id": "benchmark.robocasa365",
        "task_id": "OpenDrawer",
        "split": "pretrain",
        "seed": None,
        "reset_sha256": "native reset hash",
        "identity": {"robocasa": {"commit": "source revision"}},
    }
    assert reset_identity({**native_info, "boot_id": "next worker"}) == identity


def test_reset_identity_ignores_only_worker_reset_count():
    audit = {"reset_index": 4, "status": "reset_state_verified", "robot_field_max_errors": {"q": 0}}
    identity = reset_identity({"reset_audit": audit})
    assert audit["reset_index"] == 4
    audit["reset_index"] += 1
    assert reset_identity({"reset_audit": audit}) == identity
    audit["robot_field_max_errors"]["q"] = 1
    assert reset_identity({"reset_audit": audit}) != identity


def test_explicit_preset_module_loaded_in_each_fresh_interpreter(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    module = tmp_path / "custom_preset.py"
    module.write_text(
        "from alpha_gym import list_tasks, register_playground_preset\n"
        'list_tasks("playground.franka")\n'
        'register_playground_preset("playground.franka", "operator_case", lambda: None)\n'
    )
    environment = {
        **os.environ,
        "ALPHA_GYM_PRESET_MODULES": "custom_preset, custom_preset",
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(Path(__file__).parents[2])]),
    }
    for command in (
        'assert "operator_case" in list_tasks("playground.franka")',
        'assert make_env("playground.franka", task="operator_case").task_id == "operator_case"',
    ):
        subprocess.run(
            [sys.executable, "-c", f"from alpha_gym import list_tasks, make_env\n{command}"],
            check=True,
            env=environment,
            cwd=tmp_path,
        )
