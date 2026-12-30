"""Public turns, host-only evidence and immutable experiment boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine import DataEngine
from alpha_gym.data_engine.cli import main
from alpha_gym.data_engine.datasets.verify import _verify_provider
from alpha_gym.data_engine.execution.decisions import PublicSession, bind
from alpha_gym.data_engine.execution.host import attempt
from alpha_gym.data_engine.execution.observations import CAMERAS, KITCHEN
from alpha_gym.data_engine.execution.public import Context
from alpha_gym.data_engine.failures import comparable, failure_index
from alpha_gym.data_engine.harness.contracts import EpisodeEnd
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.privileged.state import sensors
from alpha_gym.data_engine.recording import arrays
from alpha_gym.data_engine.util import encode, read, write
from tests.unit.test_data_engine import RGB, _inputs, _trace


def test_cli_and_split_integrity(tmp_path):
    config = tmp_path / "training.yaml"
    config.write_text(
        f"root: {tmp_path}\nenvironment: libero_classic\nfamilies: [libero_goal/2]\n"
        "holdout: [libero_classic/libero_goal/2]\nscenes_per_task: 30\n"
    )
    assert main(["generate", "--config", str(config)]) == 0
    cases = read(tmp_path / "cases.json")
    engine = DataEngine.from_config(config)
    assert len(cases["records"]) == 30
    assert {r["role"] for r in cases["records"]} == {"test_task"}
    with pytest.raises(FileExistsError):
        main(["generate", "--config", str(config)])
    with pytest.raises(ValueError, match="training tasks"):
        engine.search(cases)
    with pytest.raises(ValueError, match="transfer"):
        attempt(cases["records"][0], tmp_path / "blocked", lock="arbitrary.json")
    assert not (tmp_path / "blocked").exists()
    with pytest.raises(ValueError, match="split option"):
        engine.generate_cases(cases["tasks"], 30, holdouts=[])
    with pytest.raises(ValueError, match="Unknown collection"):
        DataEngine(dict(holdouts=[]))


def test_config_search_requires_complete_selected_manifest(tmp_path):
    engine = DataEngine({"root": tmp_path})
    selected = engine.generate_tasks("libero_classic", ["libero_goal/0"])
    with pytest.raises(ValueError, match="16 validation"):
        engine.search(engine.generate_cases(selected, 23))
    cases = engine.generate_cases(selected, 30)
    cases["records"][5]["role"] = "production"
    with pytest.raises(ValueError, match="manifest"):
        engine.search(cases)
    assert not (tmp_path / "search").exists()


def test_call_sequence_hidden_substitution_and_history():
    def run(secret):
        observed, _ = sensors(*_inputs(secret), RGB)
        events = []
        ctx = Context(
            events.append,
            observed,
            env_id="libero_classic",
            profile=RGB,
            models={},
            horizon=50,
            record_turns=True,
        )
        session = PublicSession(ctx)
        observed_copy = session.observe()
        observed_copy["cameras"]["agentview"]["rgb"][:] = 11
        assert not session.observe()["cameras"]["agentview"]["rgb"].any()
        results = session.act(
            [
                dict(tool="vector_math", arguments=dict(op="add", a=[1, 0, 2], b=[5, 5, 5])),
                dict(tool="vector_math", arguments=dict(op="subtract", a="$0.result.value", b=[0, 1, 2])),
                dict(tool="open", arguments=dict(object="not a drawer")),
                dict(tool="native_step", arguments=dict(action=[0] * 7)),
            ]
        )
        assert len(results) == 3 and results[-1]["status"] == "unsupported"
        assert np.array_equal(results[1]["value"], [6, 4, 5])
        assert ctx.tick == 0
        assert [x[0] for x in events].count("decision") == 1
        assert [x[0] for x in events].count("begin") == 3
        session.finish()
        with pytest.raises(EpisodeEnd):
            session.act([dict(tool="observe", arguments={})])
        return encode(events)

    assert run(1) == run(123)


def test_reference_requires_valid_current_receipt():
    earlier = [(1, dict(status="success", value=np.array([3, 4])))]
    assert bind("$0.result.value.0", earlier, 1) == 3
    for ref, tick in [
        ("$0.result.value", 2),
        ("$1.result.value", 1),
        ("$0.result.actions", 1),
        ("$0.secret", 1),
    ]:
        with pytest.raises(ValueError):
            bind(ref, earlier, tick)


def test_mobile_cameras_and_measurements_relative_to_robot():
    pytest.importorskip("scipy")
    env = SimpleNamespace(case=SimpleNamespace(env_id="robocasa365"), camera_names=CAMERAS["robocasa365"])

    def observe(x):
        prop = {name: np.zeros(dim) for name, dim in KITCHEN.items()}
        prop.update(base_position=np.array([x, 0, 0]), base_rotation=np.array([0.0, 0.0, 0.0, 1.0]))
        pose = np.eye(4)
        pose[0, 3] = x + 1
        camera = dict(
            frame="world",
            extrinsics=pose,
            depth=np.ones((3, 3)),
            intrinsics=np.eye(3),
            rgb=np.zeros((3, 3, 3), dtype=np.uint8),
        )
        raw = dict(instruction="close", proprioception=prop, cameras=dict.fromkeys(env.camera_names, camera))
        obs, _ = sensors(env, raw, "robot_rgbd")
        assert all(v["frame"] == "robot_base" for v in obs["cameras"].values())
        assert pose[0, 3] == x + 1
        return encode(obs)

    assert observe(0) == observe(42)


def test_segmenter_provenance_must_match_public_data(tmp_path):
    image = np.zeros((4, 4, 3), np.uint8)
    frame = arrays(tmp_path / "frame.npz", dict(camera=image))
    artifact = tmp_path / "model.npz"
    registry_hash = "a" * 64
    for changed in (False, True):
        arrays(artifact, dict(image=image + int(changed), prompt="object"))
        args = (
            tmp_path,
            dict(frame=frame),
            dict(tool="segment", arguments=dict(camera="camera", prompt="object")),
            dict(model_digest=registry_hash, scores=[]),
            dict(segment=registry_hash),
            artifact,
        )
        if not changed:
            _verify_provider(*args)
        else:
            with pytest.raises(ValueError, match="public observation"):
                _verify_provider(*args)


def test_comparisons_require_equal_history_until_first_different_action():
    x = [("same", "observe"), ("state_after_observe", "pick")]
    assert comparable(x, [x[0], ("state_after_observe", "carry")])
    assert not comparable(x, [x[0], ("changed", "carry")])
    assert not comparable(x, x)
    assert not comparable(x, x[:1])


def test_index_does_not_label_timeouts_as_robot_error(tmp_path):
    _trace(tmp_path / "trace", interrupted=True)
    write(tmp_path / "trace/failure.json", dict(reason="timeout"))
    [event] = failure_index([tmp_path / "trace"])["records"]
    assert event["category"] == "uncertain_dispatch"
    assert not event["replayable"]


def test_tools_apply_actual_platform_profiles():
    assert "open" not in registry("libero_classic", RGB, toolset="atomic")
    assert "open" in registry("libero_classic", RGB)
    assert "back_project" not in registry("libero_classic", RGB)
    assert "press" not in registry("behavior_1k", "robot_rgbd")
    assert "locate" not in registry("libero_classic", RGB, toolset="minimal")


def test_publication_fails_closed_for_diagnostics(tmp_path):
    root = tmp_path / "examples"
    _trace(root / "diagnostic")
    out = tmp_path / "published"
    engine = DataEngine({"profile": RGB})
    with pytest.raises(ValueError, match="independent teacher"):
        engine.export(root, publish=True, output=out)
    with pytest.raises(ValueError, match="production episodes"):
        engine.export(root, publish=True, teacher_roots=[root], output=out)
    with pytest.raises(ValueError, match="Diagnostics"):
        engine.export(root, publish=True, diagnostic=True, output=out)
    assert not out.exists()
    path = tmp_path / "readiness.json"
    assert main(["readiness", str(root), "--require-all", "--output", str(path)]) == 1
    assert read(path)["ready"] == 0


def test_unsupported_frozen_task_is_visible_in_metrics(tmp_path):
    from alpha_gym.data_engine.engine import _blocked_case
    from alpha_gym.data_engine.evaluation.metrics import _attempt

    engine = DataEngine()
    tasks = engine.generate_tasks("libero_classic", ["libero_goal/0"])
    row = engine.generate_cases(tasks, 32)["records"][-1]
    trial = _blocked_case(tmp_path, row, RGB, "skills", False, False)
    assert _blocked_case(tmp_path, row, RGB, "skills", False, True) == trial
    item, _ = _attempt(tmp_path / "episodes" / row["id"])
    assert item["status"] == "unsupported" and not item["success"]


def test_lazy_render_is_measured_once_and_does_not_mutate_camera_cache():
    from collections import defaultdict

    from alpha_gym.data_engine.execution.host import _step_sensors

    env, raw = _inputs(99)
    camera = env.camera_names[0]
    frame = raw["cameras"].pop(camera)
    calls = []
    env.render = lambda key: calls.append(key) or frame
    timings = defaultdict(list)
    obs, _ = _step_sensors(env, raw, RGB, timings)
    assert calls == [camera] and camera not in raw["cameras"]
    assert len(timings["render"]) == len(timings["projection"]) == 1
    raw["cameras"][camera] = frame
    assert encode(obs) == encode(_step_sensors(env, raw, RGB, timings)[0])
    assert calls == [camera] and len(timings["projection"]) == 2


def test_simulator_worker_respects_explicit_blas_limits(monkeypatch):
    import os
    import sys

    from alpha_gym.simulations.pool import threads

    calls = []
    monkeypatch.setitem(
        sys.modules, "threadpoolctl", SimpleNamespace(threadpool_limits=lambda **kw: calls.append(kw))
    )
    monkeypatch.setattr(threads, "_limiter", None)
    for name in threads._BLAS_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    threads.configure_worker()
    assert not calls and os.getenv("OPENBLAS_NUM_THREADS") == "3"
    for name in threads._BLAS_VARS:
        monkeypatch.delenv(name)
    threads.configure_worker()
    assert calls == [dict(limits=1, user_api="blas")]
    assert all(os.getenv(name) == "1" for name in threads._BLAS_VARS)


def test_preference_does_not_copy_unmatched_sensor_buffers(tmp_path):
    from alpha_gym.data_engine.datasets.export import export

    source = tmp_path / "single"
    _trace(source)
    out = tmp_path / "pairs"
    report = export([source], out, "preference", RGB, diagnostic=True)
    assert report["samples"] == report["episodes"] == 0
    assert not list(out.glob("sample-*"))


@pytest.mark.parametrize("blocked", [False, True])
def test_storage_failure_blocks_dispatch(tmp_path, monkeypatch, blocked):
    from alpha_gym.core.contracts import ActionSpec
    from alpha_gym.data_engine.recording import blocks, trace

    rec = trace.TraceRecorder(tmp_path, RGB, ActionSpec("osc", (7,), "float64", "world"), block_rgb=blocked)
    rec.stack.append("move")

    def disk_full(*args):
        raise OSError("write failed")

    if blocked:
        monkeypatch.setattr(blocks, "stage", disk_full)
    else:
        monkeypatch.setattr(trace, "save_frame", disk_full)
    obs, calibration = sensors(*_inputs(66), RGB)
    rec.observe(obs, calibration, {}, {})
    with pytest.raises(OSError, match="write failed"):
        rec.command("move", np.zeros(7))
    with pytest.raises(OSError, match="write failed"):
        rec.close()
    assert not (rec.private / "dispatch.jsonl").exists()


def test_disk_pressure_pauses_before_journaling_an_action(tmp_path, monkeypatch):
    import errno

    from alpha_gym.core.contracts import ActionSpec
    from alpha_gym.data_engine.recording import trace

    rec = trace.TraceRecorder(tmp_path, RGB, ActionSpec("osc", (7,), "float64", "world"))
    rec.stack.append("move")
    waits = []
    free = iter([0, 0, trace._RESERVE * 2])
    monkeypatch.setattr(trace.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(free)))
    monkeypatch.setattr(trace.time, "sleep", waits.append)
    monkeypatch.setattr(trace, "_SPACE_TIMEOUT", 0.0)
    with pytest.raises(OSError) as error:
        rec.command("move", np.zeros(7))
    assert error.value.errno == errno.ENOSPC
    assert not (rec.private / "dispatch.jsonl").exists()
    monkeypatch.setattr(trace, "_SPACE_TIMEOUT", 5.0)
    rec.command("move", np.zeros(7))
    assert len(waits) == 1
    with pytest.raises(RuntimeError, match="unresolved"):
        rec.command("move", np.zeros(7))
    assert len((rec.private / "dispatch.jsonl").read_text().splitlines()) == 1
    rec.close()
