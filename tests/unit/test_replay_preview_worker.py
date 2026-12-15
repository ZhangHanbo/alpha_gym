"""Task previews share the reset scene and the first recorded frame."""

from multiprocessing import Pipe
from threading import Event, Thread

import numpy as np
import pytest

from alpha_gym.envs import ActionSpec
from tools import replay_env_worker, replay_take
from tools.replay_env_controls import AUTOLIFE, DOF_NAMES, LIBERO, CommandError
from tools.replay_env_worker import HOME_VIEW, TASK_VIEW_CAMERA

TAKE_ID = "e" * 32


class PreviewEnv:
    action_spec = ActionSpec(LIBERO, (7,), "float64", "world")
    camera_names = ("main", "wrist")
    default_camera = "main"
    viewer_camera = True

    def __init__(self):
        self.reset_count = 0
        self.steps = []
        self.views = []
        self.renders = []
        self.camera_down = False

    def observation(self):
        return {"instruction": "Place the cube", "proprioception": {}}

    def reset(self, *, seed):
        self.reset_count += 1
        self.steps.clear()
        return self.observation(), {"control_step": 0, "seed": seed}

    def step(self, values):
        self.steps.append(values.copy())
        return self.observation(), 0.0, False, False, {"control_step": len(self.steps)}

    def render_view(self, pan_x, pan_y, zoom):
        self.views.append((pan_x, pan_y, zoom))
        return {"rgb": np.full((8, 10, 3), int(50 * zoom + 25 * (pan_x + pan_y)), dtype=np.uint8)}

    def render(self, camera):
        self.renders.append(camera)
        if self.camera_down:
            raise RuntimeError("Camera service is unavailable.")
        return {"rgb": np.full((8, 10, 3), 128, dtype=np.uint8)}

    def close(self):
        pass


def open_preview(env, tmp_path, monkeypatch):
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    return replay_env_worker.EnvSession(
        "benchmark.libero_pro", "suite/0", {"preview": True, "recording_root": str(tmp_path), "seed": 7}
    )


def test_preview_motion_is_rejected_and_promotion_saves_the_exact_view(tmp_path, monkeypatch):
    env = PreviewEnv()
    session = open_preview(env, tmp_path, monkeypatch)
    try:
        assert session.metadata()["preview"]
        assert not session.metadata()["previewReady"]
        assert session.metadata()["camera"] == TASK_VIEW_CAMERA
        assert session.metadata()["viewer"] == {"mode": "native", "view": HOME_VIEW}
        initial = session.render_jpeg()
        assert session.metadata()["previewReady"]
        assert session.metadata()["episode"]["controlStep"] == 0
        assert session.agent_observation()["cameras"] == [TASK_VIEW_CAMERA, *env.camera_names]
        for action in ("native", "move", "evaluate", "record_start"):
            with pytest.raises(CommandError, match="record|preview"):
                session.command({"action": action, "takeId": TAKE_ID})

        session.command({"action": "camera_view", "panX": 0.2, "panY": -0.1, "zoom": 2})
        assert not session.metadata()["previewReady"]
        with pytest.raises(CommandError, match="task preview"):
            session.command({"action": "record_begin", "takeId": TAKE_ID})
        panned = session.render_jpeg()
        assert panned != initial
        assert env.views == [(0.0, 0.0, 1.0), (0.2, -0.1, 2)]
        assert env.steps == [] and env.reset_count == 1 and not list(tmp_path.iterdir())

        session.command({"action": "record_begin", "takeId": TAKE_ID})
        assert session.recording and not session.metadata()["preview"]
        take = replay_take.load_take(tmp_path, TAKE_ID, active_ids=(TAKE_ID,))
        assert take["initial"]["control_step"] == 0
        assert [(frame["camera"], frame["step"]) for frame in take["frames"]] == [(TASK_VIEW_CAMERA, 0)]
        assert (tmp_path / TAKE_ID / "frames" / "00000001.jpg").read_bytes() == panned
        assert env.reset_count == 1

        session.command({"action": "native", "values": [0.0] * 7})
        assert session.metadata()["episode"]["controlStep"] == 1
        session.command({"action": "reset"})
        assert session.metadata()["preview"]
        assert session.metadata()["viewer"]["view"] == HOME_VIEW
        reopened = session.render_jpeg()
        assert reopened == initial
        assert env.reset_count == 2
        saved = replay_take.load_take(tmp_path, TAKE_ID)
        assert saved["steps"] == 1 and saved["state"] == "saved"
    finally:
        session.close()


@pytest.mark.parametrize(
    ("cameras", "default", "mode", "selected"),
    [
        (("main", "topdown_rgb"), "main", "fixed", "topdown_rgb"),
        (("main", "wrist"), "main", "onboard", "main"),
    ],
)
def test_fixed_camera_retry_preserves_reset_scene(tmp_path, monkeypatch, cameras, default, mode, selected):
    env = PreviewEnv()
    env.viewer_camera = False
    env.camera_names = cameras
    env.default_camera = default
    env.camera_down = True
    session = open_preview(env, tmp_path, monkeypatch)
    try:
        assert session.metadata()["viewer"]["mode"] == mode
        assert session.render_jpeg() is None
        assert session.metadata()["cameraError"]
        assert session.metadata()["camera"] == selected
        assert not session.metadata()["previewReady"]
        with pytest.raises(CommandError, match="task preview"):
            session.command({"action": "record_begin", "takeId": TAKE_ID})
        with pytest.raises(CommandError, match="fixed viewpoint"):
            session.command({"action": "camera_view", **HOME_VIEW})
        assert not list(tmp_path.iterdir())

        env.camera_down = False
        session.command({"action": "camera_retry"})
        assert session.render_jpeg().startswith(b"\xff\xd8")
        assert session.metadata()["previewReady"]
        assert "cameraError" not in session.metadata()
        assert env.reset_count == 1 and env.renders == [selected, selected] and env.steps == []
    finally:
        session.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_camera_updates_coalesce_at_the_agent_tick_boundary(tmp_path, monkeypatch, cancel):
    entered = Event()
    release = Event()

    class AgentEnv(PreviewEnv):
        action_spec = ActionSpec(AUTOLIFE, (len(DOF_NAMES) * 2,), "float64", "joint")

        def observation(self):
            return {"proprioception": {"qpos": np.zeros(len(DOF_NAMES))}}

        def step(self, values):
            entered.set()
            assert release.wait(5)
            return super().step(values)

    env = AgentEnv()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(replay_take, "_launch_video", lambda _: None)
    parent, child = Pipe()
    worker = Thread(
        target=replay_env_worker._run_worker,
        args=(child, "playground.autolife", "free_play", {"preview": True, "recording_root": str(tmp_path)}),
    )
    worker.start()
    try:
        assert parent.poll(5)
        assert parent.recv()[4]["previewReady"]
        parent.send({"action": "record_begin", "takeId": TAKE_ID})
        assert parent.poll(5)
        assert parent.recv()[4]["recording"]["state"] == "recording"
        parent.send(
            {
                "action": "agent_skill",
                "skill": "run_trajectory",
                "arguments": {"waypoints": [{"ticks": 2 if cancel else 1}]},
                "requestId": "agent-request",
                "runId": "agent-run",
            }
        )
        assert entered.wait(5)
        parent.send({"action": "camera_view", **HOME_VIEW, "panX": -0.2})
        parent.send({"action": "camera_view", **HOME_VIEW, "panX": 0.4})
        if cancel:
            parent.send({"action": "cancel_agent", "requestId": "agent-request"})
        release.set()

        updated = None
        while parent.poll(5):
            reply = parent.recv()
            assert reply[0] != "error", reply[2]
            if reply[1] is not None:
                updated = reply
            if reply[0] == "ready":
                break
        else:
            pytest.fail("The paused camera commands did not finish.")
        assert updated is not None
        assert updated[4]["viewer"]["view"] == {**HOME_VIEW, "panX": 0.4}
        assert updated[-1]["frameStep"] == 1
        assert reply[-1]["result"]["status"] == ("paused" if cancel else "completed")
        assert env.views == [(0.0, 0.0, 1.0), (0.4, 0.0, 1.0)]
        assert env.reset_count == 1 and len(env.steps) == 1
    finally:
        release.set()
        parent.send(None)
        worker.join(5)
        parent.close()
        assert not worker.is_alive()
