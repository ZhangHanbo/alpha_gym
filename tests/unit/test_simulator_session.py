"""The browser, session and shared worker agree on the exact scene a recording starts from."""

from multiprocessing import get_context
from queue import Queue
from types import SimpleNamespace

import pytest

from tools import replay_take
from tools.session import LiveError, LiveManager

from .test_replay_agent_session import PROFILE, _wait
from .test_replay_recording_worker import _managed_worker


@pytest.fixture
def simulator(tmp_path):
    context = get_context("spawn")
    entered, released = context.Event(), context.Event()
    released.set()
    runs = Queue()
    launches = []

    def launch(_, args):
        launches.append(args[-1])
        return context.Process(target=_managed_worker, args=(*args, entered, released))

    def runner(_, run):
        runs.put(run.instruction)
        return "Done.", None

    runtime = SimpleNamespace(
        profiles=lambda: [{"id": PROFILE}],
        validate=lambda *_: {"seed": 17, "options": {}},
        launch=launch,
    )
    manager = LiveManager(env_runtime=runtime, recording_root=tmp_path, agent_runner=runner)
    try:
        session = manager.create(PROFILE, task_id="free_play")["id"]

        def ready():
            return _wait(manager, session, lambda status: status["state"] == "ready")

        def send(status, action, **fields):
            payload = {
                "action": action,
                "episodeId": status["episodeId"],
                "controlToken": status["controlToken"],
                "expectedStep": status["step"],
                "frameVersion": status["frameVersion"],
            }
            return manager.command(session, {**payload, **fields})

        yield SimpleNamespace(
            manager=manager, session=session, ready=ready, send=send, runs=runs, launches=launches
        )
    finally:
        manager.close()


def test_free_control_reset_record_and_save_in_a_single_session(simulator, tmp_path):
    sim = simulator
    loaded = sim.ready()
    assert loaded["recordingReady"] and not loaded["recordingNeedsReset"]
    assert "workspace" not in loaded and "preview" not in loaded
    assert loaded["step"] == 0 and sim.launches[0]["viewer_enabled"]
    assert not {"preview", "record", "initial_take_id"}.intersection(sim.launches[0])
    sim.send(loaded, "move", forward=1)
    moved = sim.ready()
    assert moved["step"] == 1 and moved["recordingNeedsReset"]
    assert not moved["recordingReady"] and not list(tmp_path.iterdir())

    with pytest.raises(LiveError, match="Reset"):
        sim.send(moved, "record_begin")
    with pytest.raises(LiveError, match="current task image"):
        sim.send(moved, "record_begin", reset=True, frameVersion=loaded["frameVersion"])
    with pytest.raises(LiveError, match="instruction"):
        sim.send(moved, "record_begin", reset=True, instruction=" ")
    assert sim.ready()["episodeId"] == loaded["episodeId"]

    # The reset receipt alone must never authorize a take or an agent launch.
    resetting = sim.send(moved, "record_begin", reset=True, instruction="Hold here")
    assert resetting["state"] == "busy" and resetting["frameVersion"] == 0
    assert "frameStep" not in resetting
    fresh = sim.ready()
    assert fresh["controlToken"] == resetting["controlToken"] != loaded["controlToken"]
    assert fresh["episodeId"] != moved["episodeId"]
    assert fresh["frameVersion"] > moved["frameVersion"] and fresh["frameStep"] == fresh["step"] == 0
    assert sim.runs.empty() and not list(tmp_path.iterdir())
    with pytest.raises(LiveError) as stale:
        sim.manager.frame(sim.session, version=moved["frameVersion"])
    assert stale.value.status == 409

    for field, value in (
        ("episodeId", loaded["episodeId"]),
        ("controlToken", loaded["controlToken"]),
        ("expectedStep", 1),
        ("expectedStep", False),
        ("frameVersion", moved["frameVersion"]),
    ):
        with pytest.raises(LiveError) as stale:
            sim.send(fresh, "record_begin", **{field: value})
        assert stale.value.status == 409
    with pytest.raises(LiveError) as unbound:
        sim.manager.command(sim.session, {"action": "record_begin", "frameVersion": fresh["frameVersion"]})
    assert unbound.value.status == 409
    assert not list(tmp_path.iterdir())

    displayed = sim.manager.frame(sim.session, version=fresh["frameVersion"])
    sim.send(fresh, "record_begin", reset=False, instruction="Hold here")
    assert sim.runs.get(timeout=5) == "Hold here"
    started = _wait(sim.manager, sim.session, lambda status: status["agent"]["owner"] == "manual")
    assert started["episodeId"] == fresh["episodeId"] and started["step"] == 0
    take_id = started["recording"]["id"]
    assert (tmp_path / take_id / "frames" / "00000001.jpg").read_bytes() == displayed
    with pytest.raises(LiveError, match="Control changed"):
        sim.send(fresh, "record_begin", reset=True)
    sim.send(started, "native", values=started["holdAction"])
    recording = sim.ready()
    assert recording["recording"]["steps"] == recording["step"] == 1
    sim.send(recording, "record_save")
    saved = sim.ready()
    assert saved["episodeId"] == fresh["episodeId"]
    assert saved["recording"] is None and saved["lastRecording"]["id"] == take_id
    assert saved["recordingNeedsReset"] and not sim.manager.active_take_ids()
    before = replay_take.load_take(tmp_path, take_id)
    assert before["identity"]["verifiedReset"]["seed"] == 17
    with pytest.raises(LiveError, match="Control changed"):
        sim.send(recording, "move", forward=1)
    sim.send(saved, "move", forward=1)
    later = sim.ready()
    assert later["step"] == 2 and later["lastRecording"] == saved["lastRecording"]
    assert replay_take.load_take(tmp_path, take_id) == before
    assert len(sim.launches) == 1


def test_saving_zero_steps_still_requires_reset_and_never_reopens_the_old_take(simulator, tmp_path):
    sim = simulator
    loaded = sim.ready()
    sim.send(loaded, "camera", camera="wrist")
    viewed = sim.ready()
    assert loaded["episodeId"] == viewed["episodeId"]
    assert viewed["step"] == 0 and viewed["frameVersion"] > loaded["frameVersion"]
    with pytest.raises(LiveError, match="current task image"):
        sim.send(loaded, "record_begin")
    sim.send(viewed, "record_begin")
    started = sim.ready()
    assert started["episodeId"] == loaded["episodeId"]
    sim.send(started, "record_save")
    saved = sim.ready()
    assert saved["recordingNeedsReset"] and not saved["recordingReady"]
    first = saved["lastRecording"]
    assert first["steps"] == 0
    assert replay_take.load_take(tmp_path, first["id"])["frames"][0]["camera"] == "wrist"
    with pytest.raises(LiveError, match="Reset"):
        sim.send(saved, "record_begin")
    sim.send(saved, "record_begin", reset=True)
    initial = sim.ready()
    assert initial["recordingReady"] and initial["episodeId"] != saved["episodeId"]
    assert initial["lastRecording"] == first
    sim.send(initial, "record_begin")
    second = sim.ready()
    assert second["recording"]["id"] != first["id"]
    sim.send(second, "reset")
    assert sim.ready()["lastRecording"]["reason"] == "reset"
    assert len(sim.launches) == 1 and sim.runs.empty()


def test_old_record_start_uses_one_reset_and_returns_old_status(simulator, tmp_path):
    sim = simulator
    loaded = sim.ready()
    sim.send(loaded, "move", forward=1)
    moved = sim.ready()
    sim.send(moved, "record_start")
    started = sim.ready()
    assert started["episodeId"] != loaded["episodeId"]
    assert started["step"] == 0 and started["workspace"] == "record"
    take_id = started["recording"]["id"]
    sim.send(started, "record_save")
    saved = sim.ready()
    assert saved["recording"] == saved["lastRecording"]
    assert saved["recording"]["state"] == "saved"
    assert replay_take.load_take(tmp_path, take_id)["frames"][0]["step"] == 0
    assert len(sim.launches) == 1
