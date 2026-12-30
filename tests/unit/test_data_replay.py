"""Regression tests for Data Engine replay, independent of any installed recordings."""

from __future__ import annotations

import runpy
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym import make_env
from alpha_gym.core.contracts import reset_identity
from alpha_gym.dashboard.data_replay import ReplayManager
from alpha_gym.dashboard.data_replay_worker import _Comparison, replay
from alpha_gym.dashboard.replay_env_catalog import EnvRuntime
from alpha_gym.data_engine.cases import example, validate
from alpha_gym.data_engine.execution.observations import CAMERAS
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import programs
from alpha_gym.data_engine.privileged.state import sensors, state
from alpha_gym.data_engine.recording import Recorder
from alpha_gym.data_engine.util import digest, write

ROOT = Path(__file__).resolve().parents[2]


def _terminal(manager, job):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        result = manager.status(job)
        if result["status"] not in ("starting", "running", "paused"):
            return result
        sleep(0.02)
    pytest.fail(f"Replay did not finish: {manager.status(job)}")


def test_runtime_failure_and_remote_refusal_are_separate_from_live(tmp_path):
    runtime = EnvRuntime(ROOT, benchmark_python="/missing/python")
    manager = ReplayManager(runtime)
    try:
        with pytest.raises(ValueError, match="sealed"):
            manager.start(tmp_path)
        write(tmp_path / "result.json", dict(steps=1, digest="a" * 64))
        for index, message in ((9, "local"), (0, "Python")):
            write(
                tmp_path / "metadata.json",
                dict(schema="alpha_gym.tamp/v1", row=example(index, 0)),
            )
            job = manager.start(tmp_path)["id"]
            snapshot = _terminal(manager, job)
            assert snapshot["status"] == "error" and snapshot["step"] == -1
            assert message in snapshot["error"]
            with pytest.raises(ValueError):
                manager.frame(job, 0, "head")
    finally:
        manager.close()
    with pytest.raises(RuntimeError, match="unavailable"):
        manager.start(tmp_path)


def test_first_discrepancy_and_global_maximum_are_independent():
    check = _Comparison()
    check.compare(0, "state", [1.0], np.array([1.00001]))
    assert check.first is None and check.maximum == pytest.approx(1e-5)
    check.compare(1, "effects", {"success": False}, {"success": True})
    check.compare(2, "state", [3.0], np.array([4.0]))
    assert check.first == {"step": 1, "field": "effects.success", "error": None}
    assert check.maximum == 1


def test_kitchen_replay_checks_both_frames_without_revealing_global_position(monkeypatch):
    from alpha_gym.data_engine.evaluation import replay as worker

    name = "robocasa365"
    env = SimpleNamespace(case=SimpleNamespace(env_id=name), camera_names=CAMERAS[name])
    pose = dict(
        base_position=[1, -5, 2],
        base_rotation=[0, 0, 1, 0],
        gripper_qpos=[0.03, 0.03],
        end_effector_position_relative=[0.4, 0, 0.3],
        end_effector_rotation_relative=[0, 0, 0, 1],
    )
    cameras = {key: {"rgb": np.zeros((1, 1, 3), dtype=np.uint8)} for key in env.camera_names}
    observation = dict(instruction="Close", cameras=cameras, proprioception=pose)
    actual = {"qpos": [1, 2, 3]}
    monkeypatch.setattr(worker, "state", lambda _: actual)
    worlds = iter([dict(step=0, world=actual), dict(step=1, world={"qpos": [1, 2, 4]})])
    check = _Comparison()
    public = worker._measure(env, observation, worlds, check, 0)
    assert check.first is None and check.maximum == 0
    assert pose["base_position"] == [1, -5, 2]
    assert public["base_position"].tolist() == [0, 0, 0]
    assert public["base_rotation"].tolist() == [0, 0, 0, 1]
    changed = _Comparison()
    faulty = {name: value.tolist() for name, value in public.items()}
    faulty["gripper_qpos"] = [0, 0]
    changed.compare(0, "proprioception", faulty, public)
    assert changed.first["field"] == "proprioception.gripper_qpos"
    worker._measure(env, observation, worlds, check, 1)
    assert check.first == dict(step=1, field="private_world", error=None)
    with pytest.raises(ValueError, match="clock"):
        worker._measure(env, observation, worlds, check, 2)


def _record(root, *, drift=False):
    """A two-step, unsuccessful but sealed episode. No privileged planner is required."""
    pytest.importorskip("pybullet")
    row = example(0, 0)
    profile = "benchmark_rgb"
    write(root / "metadata.json", dict(schema="alpha_gym.tamp/v1", row=row, profile=profile, phase="pilot"))
    with make_env(validate(row)) as env:
        raw, info = env.reset()
        world = state(env, info)
        initial = digest(world)
        write(root / "audit.json", dict(physical_digest=initial, safe=True))
        rec = Recorder(root, profile, env.action_spec)
        if not drift:
            write(rec.private / "reset.json", reset_identity(info))
        specs = registry("dual_franka", profile)
        program = asdict(next(programs("placed", profile, specs, {})))
        write(rec.public / "program.json", program)
        write(
            rec.public / "tools.json",
            dict(
                contract=env.action_spec.contract,
                tools=[asdict(spec) for spec in specs.values()],
                providers={},
            ),
        )
        obs, cal = sensors(env, raw, profile)
        rec.observe(obs, cal, world, info)
        rec.begin(
            dict(
                call_id="root",
                parent_call_id=None,
                caller="agent",
                tool="carry",
                start_step=0,
                observation_step=0,
            )
        )
        positions = obs["proprioception"].reshape(2, 8)
        command = np.column_stack([positions, [20, 20]]).ravel()
        for i in range(2):
            raw, reward, terminated, truncated, info = env.step(rec.command("root", command))
            obs, cal = sensors(env, raw, profile)
            if drift:
                obs["proprioception"][0] += i + 1
            rec.observe(obs, cal, state(env, info), info)
            rec.confirm(info, reward, terminated, truncated)
        rec.end(dict(call_id="root", steps_executed=2, end_step=2, result=dict(status="failed")))
        return rec.seal(
            dict(
                case=row["id"],
                reset=initial,
                qualified=True,
                profile=profile,
                program=digest(program),
                phase="pilot",
                success=False,
            )
        )["digest"]


@pytest.mark.requires_pybullet
def test_standalone_viewer_works_with_a_release_predating_shared_replay(tmp_path, monkeypatch):
    sealed = _record(tmp_path)
    monkeypatch.setitem(sys.modules, "alpha_gym.data_engine.evaluation.replay", None)
    worker = runpy.run_path(str(ROOT / "alpha_gym/dashboard/data_replay_worker.py"))
    frames = list(worker["replay"](tmp_path, sealed))
    assert [frame["step"] for frame in frames] == [0, 1, 2]
    assert all(frame["divergence"] is None and frame["maxError"] == 0 for frame in frames)
    assert all(set(frame["images"]) == set(CAMERAS["dual_franka"]) for frame in frames)


@pytest.mark.requires_pybullet
def test_native_replay_preserves_all_camera_frames_and_restarts(tmp_path):
    _record(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    runtime = EnvRuntime(ROOT, benchmark_python=sys.executable)
    manager = ReplayManager(runtime)
    try:
        old = manager.start(tmp_path)["id"]
        assert manager.command(old, "pause")["status"] == "paused"
        with pytest.raises(RuntimeError, match="active"):
            manager.start(tmp_path)
        job = manager.command(old, "restart")["id"]
        with pytest.raises(ValueError, match="Unknown"):
            manager.stop(old)
        assert manager.command(job, "pause")["status"] == "paused"
        manager.command(job, "resume")
        result = _terminal(manager, job)
        assert result["status"] == "complete", result
        assert result["step"] == result["steps"] == 2
        assert result["maxError"] == 0 and result["divergence"] is None
        for step in (2, 0, 1):
            for camera in CAMERAS["dual_franka"]:
                assert manager.frame(job, step, camera).startswith(b"\xff\xd8")
        for step, camera in ((0, "../anything"), (3, "base_0_rgb"), (-1, "base_0_rgb")):
            with pytest.raises(ValueError):
                manager.frame(job, step, camera)
        assert manager.stop(job)["status"] == "cancelled"
        with pytest.raises(ValueError):
            manager.frame(job, 0, "base_0_rgb")
    finally:
        manager.close()
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.requires_pybullet
def test_native_replay_reports_first_drift_and_verifies_artifacts(tmp_path):
    recorded = _record(tmp_path, drift=True)
    results = list(replay(tmp_path, recorded))
    assert results[0]["divergence"] is None
    assert results[-1]["divergence"] == {"step": 1, "field": "proprioception", "error": pytest.approx(1)}
    assert results[-1]["maxError"] == pytest.approx(2)
    with pytest.raises(ValueError, match="changed"):
        list(replay(tmp_path, "wrong"))
    (tmp_path / "public/actions.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        list(replay(tmp_path, recorded))
