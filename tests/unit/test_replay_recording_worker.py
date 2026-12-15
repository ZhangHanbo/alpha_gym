import json
from itertools import count
from multiprocessing import Pipe
from threading import Event, Thread
from time import monotonic

import numpy as np
import pytest

from alpha_gym.envs import ActionSpec, StepRejectedError
from tools import replay_env_worker
from tools.replay_env_controls import AUTOLIFE, DOF_NAMES
from tools.replay_take import load_take

TAKE_ID = "d" * 32


def _autolife_base_quaternion(yaw):
    cos_half, sin_half = np.cos(yaw / 2), np.sin(yaw / 2)
    return [
        0.5 * (cos_half - sin_half),
        0.5 * (cos_half + sin_half),
        0.5 * (sin_half - cos_half),
        0.5 * (cos_half + sin_half),
    ]


class RecordingEnv:
    action_spec = ActionSpec(AUTOLIFE, (len(DOF_NAMES) * 2,), "float64", "joint")
    camera_names = ("main", "wrist")
    default_camera = "main"

    def __init__(self):
        self.enter = Event()
        self.release = Event()
        self.fail = False
        self.reject = False
        self.rendered = []
        self.rendering = Event()
        self.render_release = Event()
        self.block_render_at = None
        self.fail_render_at = None

    def _observe(self):
        # The asset-root frame is rotated counterclockwise by 90 degrees and
        # translated, so local and world translations are distinct.
        qx, qy, heading = self.positions[:3]
        yaw = np.pi / 2 + heading
        base = [2 - qy, 3 + qx, 0, *_autolife_base_quaternion(yaw)]
        return {
            "instruction": "Drive",
            "proprioception": {"qpos": self.positions.copy(), "base_pose_wxyz": base},
        }

    def reset(self, *, seed):
        self.positions = np.r_[0, 0, np.pi / 2, np.full(len(DOF_NAMES) - 3, 0.125)]
        self.steps = []
        return self._observe(), {"seed": seed, "control_step": 0, "instance_id": "fixture"}

    def step(self, values):
        self.enter.set()
        assert self.release.wait(5)
        if self.fail:
            raise TimeoutError("Step receipt timed out")
        if self.reject:
            raise StepRejectedError("Position rejected before step")
        self.steps.append(values.copy())
        self.positions = values[: len(DOF_NAMES)].copy()
        return (
            self._observe(),
            0.0,
            False,
            False,
            {
                "control_step": len(self.steps),
                "executed_action": values.copy(),
            },
        )

    def render(self, camera):
        self.rendered.append((camera, len(self.steps)))
        if len(self.steps) == self.fail_render_at:
            raise RuntimeError("Camera service unavailable")
        if len(self.steps) == self.block_render_at:
            self.rendering.set()
            assert self.render_release.wait(5)
        return {"rgb": np.zeros((3, 3, 3), dtype=np.uint8)}

    def simulation_geometry(self):
        return {"frame": "world", "objects": {"box": {"poseWxyz": [1, 2, 3, 1, 0, 0, 0]}}}

    def close(self):
        pass


@pytest.fixture
def worker(tmp_path, monkeypatch):
    env = RecordingEnv()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    parent, child = Pipe()
    thread = Thread(
        target=replay_env_worker._run_worker,
        args=(
            child,
            "playground.autolife",
            "free_play",
            {"recording_root": str(tmp_path), "initial_take_id": TAKE_ID, "seed": 7},
        ),
    )
    thread.start()
    try:
        assert parent.poll(6)
        initial = parent.recv()
        assert initial[0] == "ready" and initial[4]["recording"]["state"] == "recording"
        assert initial[4]["frameStep"] == 0 and initial[4]["frameCamera"] == "main"
        yield env, parent
    finally:
        env.release.set()
        env.render_release.set()
        parent.send(None)
        deadline = monotonic() + 6
        while thread.is_alive() and monotonic() < deadline:
            if parent.poll(0.05):
                try:
                    parent.recv()
                except EOFError:
                    break
        thread.join(0.5)
        parent.close()
        assert not thread.is_alive()


def _complete(parent, request_id):
    while parent.poll(6):
        reply = parent.recv()
        assert reply[0] != "error", reply[2]
        if reply[-1]["kind"] == "complete":
            assert reply[-1]["requestId"] == request_id
            return reply
    pytest.fail("The requested worker operation did not complete.")


def test_pause_drains_one_step_and_journals_keyboard_takeover(tmp_path, worker):
    env, parent = worker
    trajectory = {"waypoints": [{"ticks": 2, "base": {"forward_m": 0.02}}]}
    parent.send(
        {
            "action": "agent_skill",
            "skill": "run_trajectory",
            "arguments": trajectory,
            "requestId": "drive",
            "runId": "agent-run",
        }
    )
    assert env.enter.wait(5)
    parent.send({"action": "cancel_agent", "requestId": "drive"})
    env.release.set()
    paused = _complete(parent, "drive")
    assert paused[-1]["result"]["status"] == "paused"
    assert paused[-1]["result"]["steps"] == 1
    np.testing.assert_allclose(env.steps[0][:3], [0, 0.01, np.pi / 2], atol=1e-10)
    np.testing.assert_array_equal(env.steps[0][3 : len(DOF_NAMES)], np.full(len(DOF_NAMES) - 3, 0.125))
    np.testing.assert_array_equal(env.steps[0][len(DOF_NAMES) :], np.zeros(len(DOF_NAMES)))

    parent.send({"action": "move", "turn": 1, "requestId": "manual"})
    assert _complete(parent, "manual")[4]["episode"]["controlStep"] == 2
    parent.send({"action": "agent_observe", "camera": "wrist", "requestId": "observe"})
    assert _complete(parent, "observe")[-1]["frameStep"] == 2
    parent.send({"action": "record_save", "requestId": "save"})
    assert _complete(parent, "save")[4]["recording"]["state"] == "saved"

    saved = load_take(tmp_path, TAKE_ID)
    assert saved["identity"]["verifiedReset"] == {"seed": 7, "instance_id": "fixture"}
    assert [step["source"] for step in saved["timeline"]] == ["agent", "keyboard"]
    assert [(frame["camera"], frame["step"]) for frame in saved["frames"]] == [
        ("main", 0),
        ("main", 1),
        ("main", 2),
        ("wrist", 2),
    ]
    records = [json.loads(line) for line in (tmp_path / TAKE_ID / "steps.jsonl").read_text().splitlines()]
    assert [entry["kind"] for entry in records[:3]] == ["reset", "trajectory", "intent"]
    assert records[1]["runId"] == "agent-run"
    assert records[1]["waypoints"] == trajectory["waypoints"]
    commands = [entry for entry in records if entry["kind"] == "intent"]
    for entry, values in zip(commands, env.steps, strict=True):
        assert entry["action"]["dtype"] == "float64"
        np.testing.assert_array_equal(entry["action"]["values"], values)
    assert commands[0]["runId"] == "agent-run"


def test_uncertain_step_preserves_take_and_requires_reset(tmp_path, worker):
    env, parent = worker
    env.fail = True
    env.release.set()
    parent.send({"action": "move", "forward": 1, "requestId": "lost"})
    failed = _complete(parent, "lost")
    assert failed[0] == "ended" and failed[4]["episode"]["resetRequired"]
    assert failed[4]["recording"]["state"] == "partial"
    parent.send({"action": "move", "forward": 1, "requestId": "rejected"})
    assert "Reset" in _complete(parent, "rejected")[-1]["error"]

    saved = load_take(tmp_path, TAKE_ID)
    assert saved["steps"] == 0 and saved["timeline"][0]["status"] == "uncertain"
    assert [frame["step"] for frame in saved["frames"]] == [0]
    parent.send({"action": "reset", "requestId": "reset"})
    assert _complete(parent, "reset")[0] == "ready"


def test_rejected_step_preserves_active_take_and_next_confirmed_index(tmp_path, worker):
    env, parent = worker
    env.reject = True
    env.release.set()
    parent.send({"action": "move", "forward": 1, "requestId": "rejected"})
    rejected = _complete(parent, "rejected")
    assert rejected[0] == "ready" and rejected[4]["recording"]["state"] == "recording"
    assert rejected[-1]["error"] == "Position rejected before step"
    assert not env.steps

    env.reject = False
    parent.send({"action": "move", "forward": 1, "requestId": "accepted"})
    assert _complete(parent, "accepted")[4]["recording"]["steps"] == 1
    saved = load_take(tmp_path, TAKE_ID, active_ids={TAKE_ID})
    assert saved["steps"] == 1
    assert [(row["status"], row["step"]) for row in saved["timeline"]] == [("rejected", 0), ("committed", 1)]


@pytest.mark.parametrize("camera_available", (True, False))
def test_save_captures_the_paused_step_when_the_camera_is_available(tmp_path, worker, camera_available):
    env, parent = worker
    parent.send(
        {
            "action": "agent_skill",
            "skill": "run_trajectory",
            "arguments": {"waypoints": [{"ticks": 3}]},
            "requestId": "hold",
            "runId": "agent-run",
        }
    )
    assert env.enter.wait(5)
    parent.send({"action": "cancel_agent", "requestId": "hold"})
    if not camera_available:
        env.fail_render_at = 1
    env.release.set()
    assert _complete(parent, "hold")[-1]["result"]["status"] == "paused"

    parent.send({"action": "record_save", "requestId": "save"})
    reply = _complete(parent, "save")
    assert reply[4]["recording"]["state"] == "saved"
    assert (reply[1] is not None) is camera_available
    if camera_available:
        assert reply[-1]["frameStep"] == 1
    else:
        assert "unavailable" in reply[4]["cameraError"]
    saved = load_take(tmp_path, TAKE_ID)
    assert saved["steps"] == 1
    assert [frame["step"] for frame in saved["frames"]] == ([0, 1] if camera_available else [0])


def test_autolife_trajectory_uses_measured_base_heading_and_exposes_an_image(worker):
    env, parent = worker
    env.release.set()
    parent.send(
        {
            "action": "agent_skill",
            "skill": "run_trajectory",
            "arguments": {"waypoints": [{"ticks": 8, "base": {"forward_m": 0.05, "yaw_rad": 0.175}}]},
            "requestId": "pose",
            "runId": "agent-run",
        }
    )
    reply = _complete(parent, "pose")
    result = reply[-1]["result"]
    assert result["status"] == "completed"
    pose = result["observation"]["proprioception"]["base_pose_wxyz"]
    np.testing.assert_allclose(pose[:2], [1.95, 3], atol=0.004)
    np.testing.assert_allclose(pose[3:7], _autolife_base_quaternion(np.pi + 0.175))

    frames = list(env.rendered)
    parent.send({"action": "agent_observe", "requestId": "observe"})
    observed = _complete(parent, "observe")
    assert observed[1] is not None and env.rendered == frames
    planning = observed[-1]["result"]
    assert planning["observation"] == result["observation"]
    assert planning["trajectoryControls"]
    assert planning["privilegedSimulation"]["objects"]["box"]["poseWxyz"][:3] == [1, 2, 3]


def test_invalid_waypoint_does_not_run_or_record_partial_plan(tmp_path, worker):
    env, parent = worker
    parent.send(
        {
            "action": "agent_skill",
            "skill": "run_trajectory",
            "arguments": {"waypoints": [{"ticks": 1}, {"ticks": 0}]},
            "requestId": "invalid",
            "runId": "agent-run",
        }
    )
    reply = _complete(parent, "invalid")
    assert reply[0] == "ready"
    assert reply[-1]["result"]["status"] == "invalid"
    assert reply[-1]["result"]["steps"] == 0
    assert not env.enter.is_set()
    records = (tmp_path / TAKE_ID / "steps.jsonl").read_text().splitlines()
    assert [json.loads(entry)["kind"] for entry in records] == ["reset"]


def test_pause_during_render_publishes_confirmed_frame_without_another_tick(tmp_path, worker, monkeypatch):
    env, parent = worker
    env.release.set()
    env.block_render_at = 2
    simulated_clock = count()
    monkeypatch.setattr(replay_env_worker, "monotonic", lambda: next(simulated_clock))
    parent.send(
        {
            "action": "agent_skill",
            "skill": "run_trajectory",
            "arguments": {"waypoints": [{"ticks": 3}]},
            "requestId": "hold",
            "runId": "agent-run",
        }
    )
    deadline = monotonic() + 5
    while not env.rendering.is_set() and monotonic() < deadline:
        if parent.poll(0.05):
            update = parent.recv()
            assert update[0] == "busy" and update[-1]["kind"] == "progress"
    assert env.rendering.is_set()
    parent.send({"action": "cancel_agent", "requestId": "hold"})
    env.render_release.set()

    frames = []
    while parent.poll(5):
        reply = parent.recv()
        assert reply[0] != "error", reply[2]
        event = reply[-1]
        if reply[1] is not None:
            frames.append(event["frameStep"])
        if event["kind"] == "complete":
            assert event["result"]["status"] == "paused"
            break
    else:
        pytest.fail("The worker did not complete the paused operation.")

    assert frames == [2] and len(env.steps) == 2
    saved = load_take(tmp_path, TAKE_ID, active_ids=(TAKE_ID,))
    assert [frame["step"] for frame in saved["frames"]] == [0, 2]


def test_resume_keeps_absolute_target_after_manual_correction_and_refreshes_camera(tmp_path, worker):
    env, parent = worker
    env.block_render_at = 1
    run = {"action": "agent_skill", "skill": "run_trajectory", "runId": "drive"}
    parent.send(
        {
            **run,
            "arguments": {"waypoints": [{"ticks": 5, "base": {"forward_m": 0.05}}]},
            "requestId": "before",
        }
    )
    assert env.enter.wait(5)
    parent.send({"action": "cancel_agent", "requestId": "before"})
    env.release.set()
    # A blocked JPEG cannot delay the handoff receipt.
    paused = _complete(parent, "before")
    assert paused[-1]["result"]["resumable"]
    assert env.rendering.wait(3)
    assert len(env.steps) == 1
    env.render_release.set()
    assert parent.poll(3)
    refreshed = parent.recv()
    assert refreshed[-1]["kind"] == "refresh"
    assert refreshed[-1]["frameStep"] == 1
    parent.send({"action": "move", "forward": 1, "requestId": "manual"})
    assert _complete(parent, "manual")[4]["step"] == 2
    assert env.positions[1] == pytest.approx(0.035)

    parent.send({**run, "resume": True, "requestId": "after"})
    outcome = _complete(parent, "after")[-1]["result"]
    assert outcome["status"] == "completed"
    assert outcome["steps"] == 4
    assert outcome["tracking"]["executedTicks"] == 5
    assert outcome["tracking"]["waypoints"][0]["step"] == 6
    assert env.positions[1] == pytest.approx(0.05)
    parent.send({"action": "record_save", "requestId": "save"})
    _complete(parent, "save")
    parent.send({"action": "move", "forward": 1, "requestId": "late"})
    assert "Start a take" in _complete(parent, "late")[-1]["error"]
    assert len(env.steps) == 6
    saved = load_take(tmp_path, TAKE_ID)
    assert [row["source"] for row in saved["timeline"]] == ["agent", "keyboard"] + ["agent"] * 4


def _managed_worker(connection, profile, task, config, entered, released):
    # Real worker and journal in a child process, with only the simulator replaced.
    from tools import replay_take

    replay_take._launch_video = lambda _: None
    env = RecordingEnv()
    env.enter, env.release = entered, released
    replay_env_worker.make_env = lambda *args, **kwargs: env
    replay_env_worker._run_worker(connection, profile, task, config)


def test_manager_resumes_without_second_planner_invocation(tmp_path):
    from multiprocessing import get_context
    from time import sleep
    from types import SimpleNamespace

    from tools.replay_sim import LiveError, LiveManager

    context = get_context("spawn")
    entered, released = context.Event(), context.Event()
    profile = "playground.autolife"
    runtime = SimpleNamespace(
        profiles=lambda: [{"id": profile}],
        validate=lambda *_: {"options": {}},
        launch=lambda _, args: context.Process(target=_managed_worker, args=(*args, entered, released)),
    )
    planner_runs = []

    def planner(session_id, run):
        planner_runs.append(run.id)

        def tool(name, **arguments):
            return manager.agent_api(
                session_id, f"Bearer {run.token}", {"action": "tool", "name": name, "arguments": arguments}
            )

        tool("observe")
        try:
            tool("run_trajectory", waypoints=[{"ticks": 5, "base": {"forward_m": 0.05}}])
        except LiveError as interrupted:
            assert interrupted.status == 409
        return None, None

    manager = LiveManager(env_runtime=runtime, recording_root=tmp_path, agent_runner=planner)
    session = manager.create(profile, task_id="free_play", record=True)["id"]

    def wait_ready():
        deadline = monotonic() + 6
        while monotonic() < deadline:
            status = manager.status(session)
            if status["state"] == "ready":
                return status
            sleep(0.01)
        pytest.fail(f"Expected a ready manager, received {status}")

    def send(action, status, **fields):
        return manager.command(session, {"action": action, "controlToken": status["controlToken"], **fields})

    try:
        initial = wait_ready()
        running = send("agent_instruction", initial, instruction="Drive forward 5 cm.")
        assert entered.wait(5)
        send("agent_takeover", running)
        released.set()
        paused = wait_ready()
        assert paused["agent"]["owner"] == "manual"
        assert paused["agent"]["canResume"] and paused["step"] == 1
        with pytest.raises(LiveError, match="Control changed"):
            send("move", initial, forward=1, expectedStep=paused["step"])
        send("move", paused, forward=1, expectedStep=paused["step"])
        corrected = wait_ready()
        assert corrected["step"] == 2
        send("agent_resume", corrected)
        finished = wait_ready()
        assert len(planner_runs) == 1
        assert finished["step"] == 6 and finished["agent"]["owner"] == "manual"
        assert not finished["agent"]["canResume"]
        result = finished["agent"]["result"]
        assert result["status"] == "completed"
        assert result["tracking"]["waypoints"][0]["measured"][1] == pytest.approx(0.05)
        send("record_save", finished)
        saved = wait_ready()
        assert saved["recording"]["state"] == "saved"
        first = load_take(tmp_path, saved["recording"]["id"])
        assert [s["source"] for s in first["timeline"]] == ["agent", "keyboard"] + ["agent"] * 4
        send("record_start", saved)
        next_take = wait_ready()
        assert next_take["step"] == 0 and next_take["recording"]["id"] != saved["recording"]["id"]
        with pytest.raises(LiveError, match="Control changed"):
            send("move", initial, forward=1, expectedStep=0)
        assert manager.status(session)["step"] == 0
    finally:
        released.set()
        manager.close()
