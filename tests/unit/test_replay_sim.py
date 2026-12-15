import os
import signal
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import sqrt
from multiprocessing import Pipe, get_context
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alpha_gym.simulations.maniskill_replay import worker
from alpha_gym.simulations.maniskill_replay.worker import _LiveRobot
from tools.replay_benchmarks import BenchmarkSession
from tools.replay_sim import LiveError, LiveManager, _validate_command


def _test_worker(connection, profile, seed, control_mode):
    connection.send(("ready", b"initial frame", None))
    with connection:
        while (command := connection.recv()) is not None:
            if command["action"] == "reset":
                connection.send(("ready", b"initial frame", None))
            else:
                connection.send(("ended", b"final frame", None))


def _test_benchmark_worker(connection, profile, seed, control_mode, task_id):
    assert (profile, seed, control_mode, task_id) == ("test-dual", 0, "ee", "second")
    with connection:
        connection.send(("ready", b"initial frame", None, {"taskId": task_id, "success": False}))
        command = connection.recv()
        assert command == {"action": "move", "forward": 0, "turn": 0, "ee": [0, 0, 1], "arm": "right"}
        connection.send(("ended", b"final frame", None, {"taskId": task_id, "success": True}))
        assert connection.recv() is None


def _delayed_remote_worker(connection, profile, task_id, options, state, entered, release, closed):
    with connection:
        if state in {"ready", "busy"}:
            connection.send(("ready", None, None))
        if state == "busy":
            assert connection.recv() == {"action": "reset"}
        entered.set()
        assert release.wait(timeout=5)
        assert connection.recv() is None
    closed.set()


def _failing_worker(connection, profile, seed, control_mode):
    if profile == "uplook":
        connection.send(("error", None, "YCB setup is incomplete."))
    connection.close()
    if profile == "fetch":
        os.kill(os.getpid(), signal.SIGTERM)
    os._exit(23)


def _disconnecting_worker(connection, profile, seed, control_mode):
    connection.close()
    sleep(5)


def _wait_for_state(manager, session_id, state):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        status = manager.status(session_id)
        if status["state"] == state:
            return status
        sleep(0.01)
    pytest.fail(f"Expected {state}, got {status}.")


def test_live_session_keeps_final_frame_and_accepts_reset():
    manager = LiveManager(worker=_test_worker)
    try:
        assert [profile["id"] for profile in manager.profiles()] == ["tabletop", "uplook", "fetch"]
        created = manager.create("tabletop")
        session_id = created["id"]
        assert created["state"] == "starting"
        assert _wait_for_state(manager, session_id, "ready")["frameVersion"] == 1

        with pytest.raises(LiveError) as conflict:
            manager.create("fetch")
        assert conflict.value.status == 409
        with pytest.raises(LiveError) as invalid:
            manager.command(session_id, {"action": "base", "motion": "forward"})
        assert invalid.value.status == 400

        gripper = {"action": "gripper", "open": False}
        assert manager.command(session_id, gripper)["state"] == "busy"
        assert _wait_for_state(manager, session_id, "ended")["frameVersion"] == 2
        assert manager.frame(session_id) == b"final frame"
        with pytest.raises(LiveError) as ended:
            manager.command(session_id, gripper)
        assert ended.value.status == 409

        assert manager.command(session_id, {"action": "reset"})["state"] == "busy"
        assert _wait_for_state(manager, session_id, "ready")["frameVersion"] == 3
        assert manager.frame(session_id) == b"initial frame"
        manager.delete(session_id)
        with pytest.raises(LiveError) as gone:
            manager.status(session_id)
        assert gone.value.status == 404
    finally:
        manager.close()


def test_live_worker_is_reaped_when_no_requests_arrive():
    manager = LiveManager(idle_timeout=0.5, worker=_test_worker)
    try:
        manager.create("tabletop")
        deadline = monotonic() + 5
        while True:
            try:
                manager.create("tabletop")
                break
            except LiveError as error:
                assert error.status == 409 and monotonic() < deadline
                sleep(0.02)
    finally:
        manager.close()


@pytest.mark.parametrize("state", ["starting", "busy"])
def test_live_remote_stop_drains_active_rpc_before_allowing_next_start(state):
    context = get_context("spawn")
    entered, release, closed = context.Event(), context.Event(), context.Event()
    profile = {"id": "playground.autolife", "remote": True}
    runtime = SimpleNamespace(
        profiles=lambda: [profile],
        validate=lambda *_: {},
        launch=lambda _worker, args: context.Process(
            target=_delayed_remote_worker, args=(*args, state, entered, release, closed)
        ),
    )
    manager = LiveManager(worker=_test_worker, env_runtime=runtime)
    try:
        session_id = manager.create(profile["id"], task_id="free_play")["id"]
        if state == "busy":
            ready = _wait_for_state(manager, session_id, "ready")
            manager.command(session_id, {"action": "reset", "controlToken": ready["controlToken"]})
        assert entered.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            stopping = executor.submit(manager.delete, session_id)
            try:
                stopping.result(timeout=1)
                assert manager.releasing
                with pytest.raises(LiveError, match="releasing") as conflict:
                    manager.create("tabletop")
                assert conflict.value.status == 409
                assert not closed.is_set()
            finally:
                release.set()
        assert closed.wait(timeout=5)
        deadline = monotonic() + 5
        while True:
            try:
                manager.create("tabletop")
                break
            except LiveError as conflict:
                assert conflict.status == 409 and monotonic() < deadline
                sleep(0.01)
    finally:
        release.set()
        manager.close()


def test_ready_local_stop_keeps_session_requests_responsive_until_release(tmp_path):
    context = get_context("spawn")
    entered, release, closed = context.Event(), context.Event(), context.Event()
    profile_id = "playground.franka"
    runtime = SimpleNamespace(
        profiles=lambda: [{"id": profile_id}],
        validate=lambda *_: {},
        launch=lambda _worker, args: context.Process(
            target=_delayed_remote_worker,
            args=(*args, "ready", entered, release, closed),
        ),
    )
    manager = LiveManager(env_runtime=runtime, recording_root=tmp_path)
    try:
        session_id = manager.create(profile_id, task_id="free_play")["id"]
        assert entered.wait(timeout=5)
        _wait_for_state(manager, session_id, "ready")
        with ThreadPoolExecutor(max_workers=2) as executor:
            stopping = executor.submit(manager.delete, session_id)
            try:
                deadline = monotonic() + 2
                while executor.submit(manager.current).result(timeout=0.5) is not None:
                    assert monotonic() < deadline
                    sleep(0.01)
                assert not stopping.done()
                with pytest.raises(LiveError, match="releasing"):
                    manager.create("tabletop")
            finally:
                release.set()
            stopping.result(timeout=5)
        assert closed.is_set()
        manager.create("tabletop")
    finally:
        release.set()
        manager.close()


def test_benchmark_session_selects_task_and_routes_arm_commands_and_progress():
    profile = {
        "id": "test-dual",
        "base": False,
        "joint": False,
        "ee": True,
        "arms": ["left", "right"],
        "tasks": [{"id": "first"}, {"id": "second"}],
    }
    runtime = SimpleNamespace(
        profiles=lambda: [profile],
        launch=lambda _worker, args: get_context("spawn").Process(target=_test_benchmark_worker, args=args),
    )
    manager = LiveManager(benchmark_runtime=runtime)
    try:
        assert manager.profiles()[-1] == profile
        for options in ({}, {"task_id": "other"}, {"task_id": "second", "control_mode": "joint"}):
            with pytest.raises(LiveError) as invalid:
                manager.create("test-dual", **options)
            assert invalid.value.status == 400

        session_id = manager.create("test-dual", task_id="second")["id"]
        ready = _wait_for_state(manager, session_id, "ready")
        assert ready["task"] == {"taskId": "second", "success": False}
        command = {"action": "move", "ee": [0, 0, 1], "arm": "right"}
        with pytest.raises(LiveError) as invalid:
            manager.command(session_id, {**command, "arm": "third"})
        assert invalid.value.status == 400
        assert manager.command(session_id, command)["state"] == "busy"
        assert _wait_for_state(manager, session_id, "ended")["task"]["success"] is True
        assert manager.frame(session_id) == b"final frame"
    finally:
        manager.close()


@pytest.mark.parametrize(
    ("native_success", "safety_violation", "steps"),
    [(False, False, 4), (True, False, 1), (False, True, 1)],
)
def test_franka_dashboard_respects_native_episode_outcome(native_success, safety_violation, steps):
    np = pytest.importorskip("numpy")
    result = SimpleNamespace(
        terminated=native_success or safety_violation,
        truncated=False,
        info={
            "success": native_success,
            "safety_violation": safety_violation,
            "supervisor": {"accepted": True},
        },
    )
    session = BenchmarkSession.__new__(BenchmarkSession)
    session.np = np
    session.runtime = SimpleNamespace(step=Mock(return_value=result), task_succeeded=lambda _task: True)
    session.is_flexiv = session.is_composition = False
    session.grippers = {"left": 1.0}
    session._goals = [(object(), "Place the block")]
    session._active_goal = 0
    session._action = Mock()
    session.success = False

    session.command({"action": "gripper", "open": False})

    assert session.runtime.step.call_count == steps
    assert session.ended is result.terminated
    assert session.success is native_success
    if safety_violation:
        assert "safety violation" in session.notice
    else:
        assert session.objectives == [{"label": "Place the block", "done": native_success}]


@pytest.mark.parametrize(
    ("profile", "expected"),
    (
        ("tabletop", "before the first camera frame: exit status 23"),
        ("uplook", "YCB setup is incomplete."),
        ("fetch", "before the first camera frame: SIGTERM (signal 15)"),
    ),
)
def test_live_worker_reports_startup_failure(profile, expected):
    manager = LiveManager(worker=_failing_worker)
    try:
        session_id = manager.create(profile)["id"]
        status = _wait_for_state(manager, session_id, "error")
        assert status["frameVersion"] == 0
        assert expected in status["error"]
    finally:
        manager.close()


def test_live_worker_reports_closed_connection_while_process_is_alive():
    manager = LiveManager(worker=_disconnecting_worker)
    try:
        session_id = manager.create("tabletop")["id"]
        status = _wait_for_state(manager, session_id, "error")
        assert "before the first camera frame: worker connection closed" in status["error"]
        assert manager._session.process.is_alive()
    finally:
        manager.close()


def test_live_worker_launch_logs_original_exception(caplog):
    def fail_launch(worker, arguments):
        raise OSError("simulator launcher was removed")

    manager = LiveManager(launcher=fail_launch)
    try:
        with pytest.raises(LiveError) as failure:
            manager.create("tabletop")
        assert failure.value.status == 503
        assert "simulator launcher was removed" in caplog.text
    finally:
        manager.close()


def test_live_session_routes_translation_commands_only_in_ee_mode():
    manager = LiveManager(worker=_test_worker)
    try:
        assert all(profile["ee"] for profile in manager.profiles())
        translation = {"action": "ee", "axis": "y", "direction": -1}
        joint_session = manager.create("tabletop")["id"]
        _wait_for_state(manager, joint_session, "ready")
        with pytest.raises(LiveError) as invalid:
            manager.command(joint_session, translation)
        assert invalid.value.status == 400
        manager.delete(joint_session)

        ee_session = manager.create("tabletop", control_mode="ee")["id"]
        _wait_for_state(manager, ee_session, "ready")
        for command in (
            {"action": "joint", "joint": 4, "direction": 1},
            {"action": "ee", "axis": "roll", "direction": 1},
            {"action": "ee", "axis": "x", "direction": True},
        ):
            with pytest.raises(LiveError) as invalid:
                manager.command(ee_session, command)
            assert invalid.value.status == 400
        assert manager.command(ee_session, translation)["state"] == "busy"
        assert _wait_for_state(manager, ee_session, "ended")["frameVersion"] == 2
    finally:
        manager.close()


def test_move_validation_checks_mode_and_allows_gripper_only():
    chord = {"action": "move", "forward": 1, "turn": -1, "ee": [1, 0, -1], "gripper": False}
    assert _validate_command(chord, "fetch", "ee") == chord
    gripper = {"action": "move", "forward": 0, "turn": 0, "gripper": False}
    assert _validate_command(gripper, "tabletop", "ee") == gripper
    for payload, profile, mode in (
        (chord, "fetch", "joint"),
        (chord, "tabletop", "ee"),
        ({"action": "move", "ee": [0, 0, 0]}, "fetch", "ee"),
        ({"action": "move", "forward": True}, "fetch", "joint"),
        ({"action": "move", "joint": 4}, "fetch", "joint"),
        ({"action": "move", "gripper": 0}, "fetch", "joint"),
    ):
        with pytest.raises(LiveError) as invalid:
            _validate_command(payload, profile, mode)
        assert invalid.value.status == 400


@pytest.mark.parametrize(
    ("command", "velocity", "arm", "gripper"),
    (
        ({"action": "base", "motion": "left"}, (0, 0.25), 0, -1),
        (
            {"action": "move", "forward": 1, "turn": 1, "joint": 1, "direction": 1, "gripper": True},
            (0.3 / sqrt(2), 0.25 / sqrt(2)),
            0.05,
            1,
        ),
    ),
)
def test_fetch_base_commands_finish_with_zero_velocity(command, velocity, arm, gripper):
    np = pytest.importorskip("numpy")
    robot = _LiveRobot.__new__(_LiveRobot)
    robot.np = np
    robot.profile = "fetch"
    robot.arm_target = np.zeros(7)
    robot.arm_low = -np.ones(7)
    robot.arm_high = np.ones(7)
    robot.gripper_target = -1.0
    steps = []
    camera_steps = []
    robot.follow_camera = SimpleNamespace(advance=lambda: camera_steps.append(len(steps)))

    def step(action):
        steps.append(action.copy())
        return None, 0, False, False, {}

    robot.env = SimpleNamespace(
        action_slices={"arm": slice(0, 7), "gripper": slice(7, 8), "base": slice(11, 13)},
        env=SimpleNamespace(action_space=SimpleNamespace(shape=(13,))),
        step=step,
    )
    robot.command(command)
    assert len(steps) == 5
    assert camera_steps == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(steps[0][11:], velocity)
    np.testing.assert_array_equal(steps[-1][11:], [0, 0])
    assert all(action[0] == pytest.approx(arm) and action[7] == gripper for action in steps)


def test_fetch_renders_the_third_person_camera_as_rgb_bytes():
    np = pytest.importorskip("numpy")
    robot = _LiveRobot.__new__(_LiveRobot)
    robot.np = np
    robot.profile = "fetch"

    def render():
        return np.full((1, 12, 16, 3), 0.5, dtype=np.float32)

    robot.follow_camera = SimpleNamespace(render=render)
    rgb = robot.get_rgb()
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, np.full((12, 16, 3), 127, dtype=np.uint8))


@pytest.mark.parametrize("fail", [False, True])
def test_packaged_worker_streams_jpeg_and_closes_robot(monkeypatch, fail):
    import numpy as np
    from PIL import Image

    closed = []

    class FakeRobot:
        def __init__(self, profile, seed, control_mode):
            assert (profile, seed, control_mode) == ("tabletop", 42, "joint")
            self.ended = False
            self.task_success = False

        def get_rgb(self):
            return np.full((12, 16, 3), 127, dtype=np.uint8)

        def command(self, command):
            if fail:
                raise RuntimeError("test simulator error")
            self.ended = command["action"] != "reset"
            self.task_success = self.ended

        def close(self):
            closed.append(True)

    monkeypatch.setattr(worker, "_LiveRobot", FakeRobot)

    def expect_frame(connection, expected):
        assert connection.poll(5)
        state, jpeg, error, task = connection.recv()
        assert state == expected
        assert error is None
        assert task["taskId"] == "PickCube-v1"
        assert task["success"] is (expected == "ended")
        with Image.open(BytesIO(jpeg)) as frame:
            assert frame.format == "JPEG"
            assert frame.size == (16, 12)

    parent, child = Pipe()
    with parent, child:
        thread = Thread(target=worker._run_worker, args=(child, "tabletop", 42), daemon=True)
        thread.start()
        try:
            expect_frame(parent, "ready")
            parent.send({"action": "joint", "joint": 1, "direction": 1})
            if fail:
                assert parent.poll(5)
                state, frame, error = parent.recv()
                assert (state, frame) == ("error", None)
                assert "test simulator error" in error
            else:
                expect_frame(parent, "ended")
                parent.send({"action": "reset"})
                expect_frame(parent, "ready")
        finally:
            if not fail or thread.is_alive():
                try:
                    parent.send(None)
                except BrokenPipeError:
                    pass
            thread.join(5)
        assert not thread.is_alive()
        assert closed == [True]
