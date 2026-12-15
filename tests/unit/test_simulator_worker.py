"""The unified viewer never owns robot motion or implicitly starts a journal."""

from multiprocessing import Pipe
from threading import Thread

import pytest

from alpha_gym.control.native import CommandError
from tools import replay_env_worker, replay_take

from .test_replay_preview_worker import PreviewEnv
from .test_replay_recording_worker import RecordingEnv

FIRST = "1" * 32
SECOND = "2" * 32
NATIVE = {"action": "native", "values": [0.0] * 7}


def _binding(session):
    status = session.metadata()
    return {
        "episodeId": status["episodeId"],
        "expectedStep": status["step"],
        "takeId": (status["recording"] or {}).get("id"),
    }


@pytest.fixture
def simulator(tmp_path, monkeypatch):
    env = PreviewEnv()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *a, **kw: env)
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    config = {"viewer_enabled": True, "recording_root": str(tmp_path), "require_binding": True, "seed": 7}
    session = replay_env_worker.EnvSession("benchmark.libero_pro", "suite/0", config)
    try:
        yield session
    finally:
        session.close()


def test_free_control_then_reset_binds_new_episode_and_exact_frame(simulator, tmp_path):
    scene = simulator
    assert scene.env.reset_count == 1
    status = scene.metadata()
    assert "preview" not in status
    assert status["recordingAvailable"] and not status["recordingReady"]
    before = _binding(scene)
    with pytest.raises(CommandError, match="camera"):
        scene.command({**NATIVE, "binding": before})
    assert scene.render_jpeg() and scene.metadata()["recordingReady"]
    scene.command({**NATIVE, "binding": before})
    assert len(scene.env.steps) == 1
    assert not scene.metadata()["recordingReady"]
    assert scene.metadata()["recordingNeedsReset"]
    with pytest.raises(CommandError):
        scene.command({"action": "record_begin", "takeId": FIRST, "binding": _binding(scene)})
    scene.command({"action": "reset"})
    assert scene.env.reset_count == 2
    scene.command({"action": "camera_view", "panX": -0.25, "panY": 0.1, "zoom": 1.8})
    initial = scene.render_jpeg()
    with pytest.raises(CommandError):
        scene.command({"action": "record_begin", "takeId": FIRST, "binding": before})
    assert not list(tmp_path.iterdir())
    scene.command({"action": "record_begin", "takeId": FIRST, "binding": _binding(scene)})
    active = scene.metadata()
    assert active["recording"]["createdAt"] > 0
    assert not active["recordingReady"] and active["lastRecording"] is None
    assert scene.env.reset_count == 2
    assert (tmp_path / FIRST / "frames" / "00000001.jpg").read_bytes() == initial
    scene.command({**NATIVE, "binding": _binding(scene)})
    scene.command({"action": "record_save"})
    saved = scene.metadata()
    assert saved["recording"] is None and saved["lastRecording"]["id"] == FIRST
    assert saved["lastRecording"]["steps"] == 1 and saved["lastRecording"]["state"] == "saved"
    frozen = replay_take.load_take(tmp_path, FIRST)
    scene.command({**NATIVE, "binding": _binding(scene)})
    scene.render_jpeg()
    assert scene.metadata()["step"] == 2
    assert frozen == replay_take.load_take(tmp_path, FIRST)


def test_zero_step_save_requires_reset_but_allows_manual_control(simulator, tmp_path):
    scene = simulator
    scene.render_jpeg()
    scene.command({"action": "record_begin", "takeId": FIRST, "binding": _binding(scene)})
    scene.command({"action": "record_save"})
    assert scene.metadata()["lastRecording"]["steps"] == 0
    assert not scene.metadata()["recordingReady"]
    assert scene.metadata()["recordingNeedsReset"]
    with pytest.raises(CommandError):
        scene.command({"action": "record_begin", "takeId": SECOND, "binding": _binding(scene)})
    assert not (tmp_path / SECOND).exists()
    scene.command({**NATIVE, "binding": _binding(scene)})
    scene.command({"action": "reset"})
    scene.render_jpeg()
    assert scene.metadata()["recordingReady"]
    assert scene.metadata()["lastRecording"]["id"] == FIRST
    scene.command({"action": "record_begin", "takeId": SECOND, "binding": _binding(scene)})
    assert scene.metadata()["recording"]["id"] == SECOND
    assert scene.env.reset_count == 2


def test_retry_camera_keeps_same_unrecorded_episode(simulator, tmp_path):
    scene = simulator
    before = _binding(scene)
    scene.env.camera_down = True
    scene.command({"action": "camera", "camera": "main"})
    assert scene.try_render_jpeg() is None
    assert scene.metadata()["cameraError"]
    assert not scene.metadata()["recordingReady"]
    assert not scene.metadata()["recordingNeedsReset"]
    with pytest.raises(CommandError):
        scene.command({"action": "record_begin", "takeId": FIRST, "binding": before})
    scene.env.camera_down = False
    scene.command({"action": "camera_retry"})
    frame = scene.render_jpeg()
    assert frame and scene.metadata()["recordingReady"]
    assert before == _binding(scene)
    assert scene.env.reset_count == 1 and not scene.env.steps
    assert not list(tmp_path.iterdir())


def test_agent_timeout_finalizes_partial_and_returns_receipt(tmp_path, monkeypatch):
    env = RecordingEnv()
    env.fail = True
    env.release.set()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *a, **kw: env)
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    parent, child = Pipe()
    config = {"viewer_enabled": True, "recording_root": str(tmp_path)}
    worker = Thread(
        target=replay_env_worker._run_worker,
        args=(child, "playground.autolife", "free_play", config),
    )
    worker.start()
    try:
        assert parent.poll(5) and parent.recv()[4]["recordingReady"]
        parent.send({"action": "record_begin", "takeId": FIRST})
        assert parent.poll(5) and parent.recv()[4]["recording"]["id"] == FIRST
        parent.send(
            {
                "action": "agent_skill",
                "skill": "run_trajectory",
                "arguments": {"waypoints": [{"ticks": 2}]},
                "requestId": "drive",
                "runId": "agent",
            }
        )
        while parent.poll(5):
            reply = parent.recv()
            if reply[0] != "busy":
                break
        else:
            pytest.fail("Worker did not finish the uncertain step.")
        assert reply[0] == "ended" and reply[-1]["result"]["status"] == "blocked"
        assert reply[4]["recording"] is None and reply[4]["lastRecording"]["state"] == "partial"
        assert replay_take.load_take(tmp_path, FIRST)["timeline"][0]["status"] == "uncertain"
    finally:
        parent.send(None)
        worker.join(5)
        parent.close()
        assert not worker.is_alive()
