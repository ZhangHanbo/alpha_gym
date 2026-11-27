"""Replay wrapper contracts without constructing a simulator or renderer."""

import importlib
import json
import subprocess
import sys
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

PACKAGE = "alpha_gym.simulations.maniskill_replay"


@pytest.fixture
def wrappers():
    pytest.importorskip("mani_skill")
    pytest.importorskip("sapien")
    pytest.importorskip("torch")
    return SimpleNamespace(
        fetch=importlib.import_module(f"{PACKAGE}.maniskill_env"),
        table=importlib.import_module(f"{PACKAGE}.table_env"),
        uplook=importlib.import_module(f"{PACKAGE}.uplook_env"),
    )


def test_package_import_does_not_load_optional_simulators():
    script = (
        f"import sys; import {PACKAGE}; "
        "assert not {'mani_skill', 'sapien', 'torch', 'gymnasium'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-B", "-c", script], check=True)


@pytest.mark.parametrize("limit", [None, 17, -1])
def test_episode_limit_preserves_gym_limits_or_bypasses_them(wrappers, monkeypatch, limit):
    gym_make = Mock(return_value=object())
    native_make = Mock(return_value=object())
    monkeypatch.setattr(wrappers.fetch.gym, "make", gym_make)
    monkeypatch.setattr(wrappers.fetch, "make_maniskill_env", native_make)

    result = wrappers.fetch._make_maniskill_env("Example-v1", limit, control_mode="pd_joint_pos")
    if limit == -1:
        native_make.assert_called_once_with("Example-v1", control_mode="pd_joint_pos")
        gym_make.assert_not_called()
        assert result is native_make.return_value
    else:
        gym_make.assert_called_once_with("Example-v1", max_episode_steps=limit, control_mode="pd_joint_pos")
        native_make.assert_not_called()
        assert result is gym_make.return_value


def test_tabletop_uses_same_unlimited_horizon_contract(wrappers, monkeypatch):
    controllers = {
        "arm": SimpleNamespace(action_space=SimpleNamespace(shape=(7,))),
        "gripper": SimpleNamespace(action_space=SimpleNamespace(shape=(1,))),
    }
    native = SimpleNamespace(
        unwrapped=SimpleNamespace(agent=SimpleNamespace(controller=SimpleNamespace(controllers=controllers))),
        reset=Mock(return_value=({"initial": True}, {})),
    )
    make = Mock(return_value=native)
    monkeypatch.setattr(wrappers.table, "_make_maniskill_env", make)
    env = wrappers.table.TableEnv(max_episode_steps=-1)
    assert make.call_args.args == ("PickCube-v1",)
    assert make.call_args.kwargs["max_episode_steps"] == -1
    assert env.action_dim == 8
    assert env.obs == {"initial": True}


def test_fetch_manual_step_updates_observation_and_returns_scalar_flags(wrappers):
    env = wrappers.fetch.ManiSkillEnv.__new__(wrappers.fetch.ManiSkillEnv)
    env._bg_thread = None
    env._env_lock = RLock()
    env._lock = RLock()
    observation = {"agent": {"qpos": np.arange(13)}}
    native_step = Mock(return_value=(observation, np.float32(2), np.bool_(False), np.bool_(True), {}))
    env.env = SimpleNamespace(step=native_step)
    action = np.zeros(13)

    result = env.step(action)
    assert native_step.call_args.args[0] is action
    assert env.obs is observation
    assert env._last_step is result
    assert result[1:4] == (2.0, False, True)
    assert [type(value) for value in result[1:4]] == [float, bool, bool]

    env._bg_thread = object()
    with pytest.raises(RuntimeError, match="background stepping"):
        env.step(action)
    assert native_step.call_count == 1


@pytest.mark.parametrize("auto_step", [False, True])
def test_fetch_constructor_selects_one_stepper_and_forwards_scene_options(wrappers, monkeypatch, auto_step):
    native = SimpleNamespace(
        unwrapped=SimpleNamespace(agent=SimpleNamespace(controller=SimpleNamespace(controllers={}))),
        reset=Mock(return_value=({"initial": True}, {})),
    )
    make = Mock(return_value=native)
    thread = Mock()
    monkeypatch.setattr(wrappers.fetch, "_make_maniskill_env", make)
    monkeypatch.setattr(wrappers.fetch.threading, "Thread", thread)
    monkeypatch.setattr(wrappers.fetch.ManiSkillEnv, "_init_qpos_world_offset", lambda self: None)

    env = wrappers.fetch.ManiSkillEnv(
        "ReplicaCAD_SceneManipulation-v1",
        auto_step=auto_step,
        reconfiguration_freq=0,
        build_config_idxs=0,
        render_shader_pack="minimal",
        max_episode_steps=-1,
    )
    assert make.call_args.kwargs["max_episode_steps"] == -1
    assert make.call_args.kwargs["reconfiguration_freq"] == 0
    assert make.call_args.kwargs["build_config_idxs"] == 0
    assert make.call_args.kwargs["human_render_camera_configs"] == {"shader_pack": "minimal"}
    assert env._running is auto_step
    if auto_step:
        thread.assert_called_once()
        thread.return_value.start.assert_called_once()
    else:
        thread.assert_not_called()
        assert env._bg_thread is None


def test_uplook_forwards_episode_limit_when_building_scene(wrappers, monkeypatch):
    controllers = {
        "arm": SimpleNamespace(action_space=SimpleNamespace(shape=(7,))),
        "gripper": SimpleNamespace(action_space=SimpleNamespace(shape=(1,))),
    }
    native = SimpleNamespace(
        unwrapped=SimpleNamespace(agent=SimpleNamespace(controller=SimpleNamespace(controllers=controllers))),
        reset=Mock(return_value=({"initial": True}, {})),
    )
    make = Mock(return_value=native)
    monkeypatch.setattr(wrappers.uplook, "_make_maniskill_env", make)
    env = wrappers.uplook.UplookEnv(max_episode_steps=-1)
    env._make_env(["test_cube"])
    assert make.call_args.args == ("UplookTable-v1",)
    assert make.call_args.kwargs["max_episode_steps"] == -1
    assert make.call_args.kwargs["object_ids"] == ["test_cube"]
    assert env.action_dim == 8


@pytest.mark.parametrize("layout", ["state", "agent"])
@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_joint_observation_supports_flat_and_state_dict_observations(wrappers, layout, tensor, batched):
    positions = np.arange(13, dtype=np.float32)
    value = positions[np.newaxis] if batched else positions
    if tensor:
        value = wrappers.fetch.torch.from_numpy(value)
    observation = {"state": value} if layout == "state" else {"agent": {"qpos": value}}
    np.testing.assert_array_equal(wrappers.fetch.ManiSkillEnv._joint_observation(observation), positions)


def _fake_uplook_native(monkeypatch, module, env):
    actions = []
    reset = Mock(return_value=({"reset": True}, {}))
    place = Mock()
    poses = [[0.1, 0.2, 0.03, 1.0, 0.0, 0.0, 0.0]]

    def step(action):
        actions.append(action.copy())
        return {"step": len(actions)}, 0.0, False, False, {}

    def make(object_ids):
        env.action_dim = 8
        env.action_slices = {"arm": slice(0, 7), "gripper": slice(7, 8)}
        env.env = SimpleNamespace(reset=reset, step=step)
        env._task = SimpleNamespace(get_object_poses=lambda: poses, _place_objects_randomly=place)

    monkeypatch.setattr(env, "_make_env", make)
    monkeypatch.setattr(env, "get_arm_joint_positions", lambda: np.linspace(-0.3, 0.3, 7))
    monkeypatch.setattr(module, "_get_ycb_ids", lambda: ["test_cube"])
    return SimpleNamespace(actions=actions, reset=reset, place=place, poses=poses)


@pytest.mark.parametrize("hold", [False, True])
def test_uplook_settling_holds_reset_pose_when_requested(wrappers, monkeypatch, hold):
    env = wrappers.uplook.UplookEnv(n_objects=1, max_episode_steps=-1)
    native = _fake_uplook_native(monkeypatch, wrappers.uplook, env)
    record = env.setup_scene(seed=42, hold_arm_pose=hold)

    assert native.reset.call_args.kwargs["seed"] == (42 if hold else None)
    expected = np.r_[np.linspace(-0.3, 0.3, 7), 1.0] if hold else np.zeros(8)
    assert len(native.actions) == 30
    for action in native.actions:
        np.testing.assert_allclose(action, expected, atol=1e-7)
    assert record.seed == 42
    assert record.object_ids == ["test_cube"]
    assert record.final_poses == native.poses
    assert env.obs == {"step": 30}


def test_scene_storage_uses_writable_default_and_bundled_fallback(wrappers, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    env = wrappers.uplook.UplookEnv()
    native = _fake_uplook_native(monkeypatch, wrappers.uplook, env)
    assert env.scene_dir == Path("outputs/uplook_scenes")
    assert "demo_scene" in env.list_scenes()
    record = env.load_scene("demo_scene")
    assert record.seed == 42
    native.place.assert_called_once_with({"poses": record.final_poses})
    assert not env.scene_dir.exists()

    record.seed = 123
    saved = env.save_scene("demo_scene")
    assert saved == Path("outputs/uplook_scenes/demo_scene.json")
    assert json.loads(saved.read_text())["seed"] == 123
    assert env.load_scene("demo_scene").seed == 123
    assert env.list_scenes().count("demo_scene") == 1
    bundled = wrappers.uplook._bundled_scenes().joinpath("demo_scene.json")
    assert json.loads(bundled.read_text())["seed"] == 42


def test_scene_storage_accepts_custom_directory(wrappers, tmp_path):
    env = wrappers.uplook.UplookEnv(scene_dir=tmp_path / "my scenes")
    env._record = wrappers.uplook.SceneRecord(seed=3, object_ids=[], final_poses=[])
    saved = env.save_scene("trial_1-a")
    assert saved.parent == tmp_path / "my scenes"
    assert "trial_1-a" in env.list_scenes()


@pytest.mark.parametrize("name", ["", "..", "../escape", "/tmp/escape", "a/b", "a\\b", "a.json", "C:drive"])
def test_scene_storage_rejects_paths_before_access(wrappers, tmp_path, name):
    env = wrappers.uplook.UplookEnv(scene_dir=tmp_path / "scenes")
    env._record = wrappers.uplook.SceneRecord(seed=0, object_ids=[])
    for operation in (env.load_scene, env.save_scene):
        with pytest.raises(ValueError, match="Scene names"):
            operation(name)
    assert not env.scene_dir.exists()
