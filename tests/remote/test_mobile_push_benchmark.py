"""Exercise the ported archive and benchmark without importing Isaac or OmniGibson."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from alpha_gym import benchmarks
from alpha_gym.benchmarks import mobile_push, success_registry
from alpha_gym.benchmarks.evaluation.runner import run_one
from alpha_gym.benchmarks.mobile_push.evaluation import check_terminal_success
from alpha_gym.remote.mapping import to_wire
from alpha_gym.remote.runtime import RemoteRuntimeV2
from alpha_gym.simulations import runtime_registry
from alpha_gym.simulations.isaac.mobile_push.archive import sha256
from alpha_gym.simulations.isaac.mobile_push.config import load_paths
from alpha_gym.simulations.isaac.mobile_push.contract import (
    ACTION_CONTRACT,
    ACTION_DIM,
    DOF_NAMES,
    ROBOT_NAME,
    TASK_ID,
)
from alpha_gym.simulations.isaac.mobile_push.evaluation.config import load_stable_goal_config
from alpha_gym.simulations.isaac.mobile_push.evaluation.stability import TerminalStabilityMonitor
from alpha_gym.simulations.isaac.mobile_push.rooms import rooms_scene_config
from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import ArchivedTaskCatalog
from alpha_gym.simulations.isaac.omnigibson_scene import OmniGibsonScene
from alpha_gym.simulations.runtime_v2 import RuntimeContractError, StepResult


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


@pytest.fixture
def frozen_archive(tmp_path):
    archive = tmp_path / "archive"
    robot = tmp_path / "robot"
    config_file = tmp_path / "paths.yaml"
    config_file.write_text(
        "schema_version: 1\npaths:\n  archive_root: archive\n  autolife_sim_root: robot\n"
        "  behavior_deps_root: behavior\n",
        encoding="utf-8",
    )
    robot_file = robot / "src/asset/usd/autolife/autolife.usd"
    robot_file.parent.mkdir(parents=True)
    robot_file.write_text("fixture original robot", encoding="utf-8")
    robot_ref = {
        "path_key": "autolife_sim_root",
        "relative_path": robot_file.relative_to(robot).as_posix(),
        "sha256": sha256(robot_file),
    }
    groups = {}
    layouts = (
        ("same_room", "kitchen", ["kitchen_0"], [1, 2, 3]),
        ("cross_room", "house", ["kitchen_0", "hall_0"], [3, 4, 3]),
    )
    for kind, scene_model, rooms, position in layouts:
        template = archive / "templates" / kind
        template.mkdir(parents=True)
        root = "/World/autolife"
        (template / "robot.yaml").write_text(
            f"initialization:\n  root_prim_path: {root}\n  ground_clearance_m: 0.002\n"
            "  physics_steps_after_import: 0\n",
            encoding="utf-8",
        )
        _write_json(template / "template.json", {"room_instances": rooms})
        state = {
            "root_link": {"pos": position, "ori": [0, 0, 0, 1], "lin_vel": [0, 0, 0], "ang_vel": [0, 0, 0]},
            "joint_pos": [0],
            "joint_vel": [0],
        }
        scene = {
            "init_info": {"args": {"scene_model": scene_model, "load_room_instances": rooms}},
            "objects_info": {"init_info": {"chair": {}, "cabinet": {}}},
            "state": {"registry": {"object_registry": {"chair": state, "cabinet": state}}},
        }
        _write_json(template / "goal.json", scene)
        folder = archive / "tasks" / kind
        _write_json(folder / "initial.json", scene)
        _write_json(
            folder / "robot.json",
            {
                "root_prim_path": root,
                "asset_kind": "original_usd_no_derived_gripper",
                "gripper_dofs_preserved": True,
                "dof_names": list(DOF_NAMES),
                "asset_root_pose": {"position_world_m": position, "orientation_xyzw": [0, 0, 0, 1]},
                "asset_reference": robot_ref,
                "initialization_config": f"../../templates/{kind}/robot.yaml",
            },
        )
        task_id = f"{kind}_fixture_a"
        _write_json(
            folder / "task.json",
            {
                "task_group_id": task_id,
                "task_type": kind,
                "data_status": "data_frozen",
                "evaluation_ready": False,
                "target_objects": ["chair"],
                "auxiliary_movable_objects": ["cabinet"],
                "goal_checked_objects": ["chair", "cabinet"],
                "final_goal_check": {
                    "scope": "terminal_state",
                    "all_objects_simultaneous": True,
                    "pose_components": "position_xyz_and_quaternion",
                    "check_joint_positions": False,
                    "position_tolerance_m": None,
                    "orientation_tolerance_rad": None,
                },
                "scene_model": scene_model,
                "template_id": kind,
                "room_instances": rooms,
                "initial_scene": "initial.json",
                "goal_scene": f"../../templates/{kind}/goal.json",
                "template": f"../../templates/{kind}/template.json",
                "robot_initial_state": "robot.json",
            },
        )
        groups[kind] = [{"task_group_id": task_id, "task_type": kind, "task": f"tasks/{kind}/task.json"}]
    _write_json(
        archive / "checksums.json",
        {"files": {path.relative_to(archive).as_posix(): sha256(path) for path in archive.rglob("*.*")}},
    )
    _write_json(
        archive / "manifest.json",
        {
            "dataset_version": "v1",
            "task_groups": groups,
            "task_group_counts": dict.fromkeys(groups, 1),
            "evaluation_ready": False,
        },
    )
    return load_paths(config_file)


def test_catalog_keeps_identifiers_rooms_and_input_integrity(frozen_archive):
    catalog = ArchivedTaskCatalog(frozen_archive)
    tasks = catalog.select(("same_room", "cross_room", "same_room_fixture_a"))
    assert [entry["task_group_id"] for entry in tasks] == ["same_room_fixture_a", "cross_room_fixture_a"]
    task = catalog.load("tasks/cross_room/task.json")
    assert task.spec.room_instances == ("kitchen_0", "hall_0")
    assert len(task.robot_state["dof_names"]) == 36
    task.assert_files_unchanged()
    with pytest.raises(ValueError, match="not evaluation-ready"):
        catalog.load(task.spec.task_group_id, require_evaluation_ready=True)
    task.spec.initial_state_path.write_text(json.dumps(task.initial_scene) + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Selected frozen task input changed"):
        catalog.load(task.spec.task_group_id)


def test_stability_requires_all_objects_to_remain_still_for_a_full_window(frozen_archive):
    task = ArchivedTaskCatalog(frozen_archive).load("same_room_fixture_a")
    config = load_stable_goal_config()
    assert config.position_tolerance_m == 0.10 and config.orientation_tolerance_deg == 10.0
    monitor = TerminalStabilityMonitor(task.metadata, task.goal_scene, config)
    scene = copy.deepcopy(task.goal_scene)
    for index in range(10):
        assert not monitor.update(scene, index / 10)["task_success"]
    assert monitor.update(scene, 1.0)["task_success"]
    cabinet = scene["state"]["registry"]["object_registry"]["cabinet"]
    cabinet["joint_vel"] = [0.02]
    report = monitor.update(scene, 1.1)
    assert report["all_objects_at_goal"] and not report["task_success"]
    assert "joint_speed_exceeded" in report["stability"]["objects"]["cabinet"]["reasons"]


def test_archive_layouts_share_one_scene_runtime_and_rebuild_only_its_stage(frozen_archive):
    catalog = ArchivedTaskCatalog(frozen_archive)
    same_room = catalog.load("same_room_fixture_a")
    cross_room = catalog.load("cross_room_fixture_a")
    configurations = [
        rooms_scene_config(
            task.spec.scene_model, list(task.spec.room_instances), str(task.spec.initial_state_path)
        )
        for task in (same_room, cross_room)
    ]
    events = []
    sim = SimpleNamespace(scenes=[], stop=lambda: events.append("stop"))

    def environment(*, configs):
        sim.scenes.append(configs)
        return SimpleNamespace(config=configs)

    def clear():
        events.append("clear")
        sim.scenes.clear()

    runtime = OmniGibsonScene(
        frozen_archive.paths["behavior_deps_root"],
        og=SimpleNamespace(sim=sim, Environment=environment, clear=clear),
    )
    sim.scenes.append("external stage")
    with pytest.raises(ValueError, match="dedicated empty simulator stage"):
        runtime.load_scene(configurations[0])
    assert sim.scenes == ["external stage"]
    sim.scenes.clear()

    runtime.load_scene(configurations[0])
    first_environment = runtime.env
    assert first_environment.config["scene"]["scene_model"] == "kitchen"
    assert first_environment.config["scene"]["load_room_instances"] == ["kitchen_0"]
    assert first_environment.config["scene"]["scene_file"] == str(same_room.spec.initial_state_path)
    runtime.load_scene(configurations[1])
    assert runtime.env is not first_environment
    assert runtime.env.config["scene"]["scene_model"] == "house"
    assert runtime.env.config["scene"]["load_room_instances"] == ["kitchen_0", "hall_0"]
    assert runtime.env.config["scene"]["scene_file"] == str(cross_room.spec.initial_state_path)
    assert sim.scenes == [configurations[1]]

    runtime.close()
    runtime.close()
    assert events.count("clear") == 2
    assert not sim.scenes


def _descriptor(task, *, horizon=100):
    manifest = task.archive_root / "manifest.json"
    return {
        "backend": "isaacsim",
        "scene": TASK_ID,
        "instance_id": task.spec.task_group_id,
        "archive_sha256": task.file_hashes[str(manifest)],
        "checksums_sha256": task.file_hashes[str(task.archive_root / "checksums.json")],
        "robot_names": (ROBOT_NAME,),
        "entity_names": ("chair", "cabinet"),
        "action": {"contract": ACTION_CONTRACT, "frame": "joint", "dim": ACTION_DIM},
        "joint_names": {ROBOT_NAME: DOF_NAMES},
        "horizon": horizon,
        "control_dt": 1 / 30,
    }


def test_registered_factory_preserves_standard_api_and_rejects_wrong_server(frozen_archive, monkeypatch):
    monkeypatch.setattr(benchmarks, "_REGISTRY", dict(benchmarks.REGISTRY))
    monkeypatch.setattr(runtime_registry, "_REGISTRY", dict(runtime_registry.REGISTRY))
    monkeypatch.setattr(success_registry, "REGISTRY", dict(success_registry.REGISTRY))
    monkeypatch.setitem(mobile_push.EMBODIMENTS, ROBOT_NAME, mobile_push._autolife_spec)
    mobile_push.register_mobile_push()
    mobile_push.register_mobile_push()
    task = ArchivedTaskCatalog(frozen_archive).load("same_room_fixture_a")
    descriptor = _descriptor(task)
    runtime = RemoteRuntimeV2.__new__(RemoteRuntimeV2)
    observation = {"qpos": np.zeros(len(DOF_NAMES))}
    runtime.client = Mock(descriptor=descriptor)
    runtime.client.reset.return_value = {"observation": observation}
    runtime.client.step.return_value = {"result": to_wire(StepResult(observation, 0.0, False, False, {}))}
    monkeypatch.setattr("alpha_gym.remote.connect", lambda *_args, **_kwargs: runtime)

    settings = {
        "endpoint": "127.0.0.1:50051",
        "instance_id": descriptor["instance_id"],
        "archive_sha256": descriptor["archive_sha256"],
        "max_episode_steps": descriptor["horizon"],
    }
    spec, env = benchmarks.make(TASK_ID, sim_kwargs_override=settings)
    try:
        assert spec.sim_backend == "isaacsim"
        assert env.reset(seed=0)["qpos"].shape == (36,)
        assert env.step(np.zeros(ACTION_DIM))[1:4] == (0.0, False, False)
        assert runtime.client.step.call_args.kwargs == {"contract": ACTION_CONTRACT, "frame": "joint"}
        with pytest.raises(RuntimeContractError, match="requires 72"):
            env.step(np.zeros(36))
        _, raw = benchmarks.make_runtime(TASK_ID, **settings)
        assert raw is env.runtime
    finally:
        env.close()
    assert runtime.client.close.call_count == 1
    with pytest.raises(RuntimeContractError, match="unexpected instance_id"):
        benchmarks.make_runtime(TASK_ID, **{**settings, "instance_id": "different_task"})
    runtime.client.channel.close.assert_called_once()
    assert runtime.client.close.call_count == 1
    assert run_one(TASK_ID, episodes=1, policy_factory=Mock()).status == "unsupported"


def test_terminal_window_uses_standard_steps_and_matches_source_monitor(frozen_archive):
    task = ArchivedTaskCatalog(frozen_archive).load("same_room_fixture_a")
    observation = {
        "sim_time_s": 1 / 30,
        "evaluation_state": task.goal_scene["state"],
        "executed_action": np.zeros(ACTION_DIM),
    }
    runtime = RemoteRuntimeV2.__new__(RemoteRuntimeV2)
    runtime.client = Mock(descriptor=_descriptor(task), control_step=1)
    runtime.client.payload = {"result": to_wire(StepResult(observation, 0.0, False, False, {}))}

    def advance(values, *, contract, frame):
        np.testing.assert_array_equal(values, observation["executed_action"])
        assert (contract, frame) == (ACTION_CONTRACT, "joint")
        runtime.client.control_step += 1
        obs = {**observation, "sim_time_s": runtime.client.control_step / 30}
        return {"result": to_wire(StepResult(obs, 0.0, False, False, {}))}

    runtime.client.step.side_effect = advance
    with pytest.raises(ValueError, match="not ready for formal evaluation"):
        check_terminal_success(runtime, task)
    runtime.client.step.assert_not_called()
    report = check_terminal_success(runtime, task, require_evaluation_ready=False, record_history=True)
    assert report["task_success"] is True
    assert report["terminal_check"]["simulation_steps"] == 30
    samples = report.pop("terminal_history")["samples"]
    del report["terminal_check"]
    monitor = TerminalStabilityMonitor(task.metadata, task.goal_scene, load_stable_goal_config())
    for sample in samples:
        expected = monitor.update(sample["state"], sample["sim_time_s"])
    assert report == expected
