import os
import signal
from math import sqrt
from multiprocessing import get_context
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from tools.replay_sim import LiveError, LiveManager, _LiveRobot, _validate_command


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


def _failing_worker(connection, profile, seed, control_mode):
    if profile == "uplook":
        connection.send(("error", None, "YCB setup is incomplete."))
    connection.close()
    if profile == "fetch":
        os.kill(os.getpid(), signal.SIGTERM)
    os._exit(23)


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
        while manager._session is not None and monotonic() < deadline:
            sleep(0.02)
        manager.create("tabletop")
    finally:
        manager.close()


def test_benchmark_session_selects_task_and_routes_arm_commands_and_progress():
    profile = {
        "id": "test-dual", "base": False, "joint": False, "ee": True, "arms": ["left", "right"],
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


@pytest.mark.parametrize(("profile", "expected"), (
    ("tabletop", "before the first camera frame: exit status 23"),
    ("uplook", "YCB setup is incomplete."),
    ("fetch", "before the first camera frame: SIGTERM (signal 15)"),
))
def test_live_worker_reports_startup_failure(profile, expected):
    manager = LiveManager(worker=_failing_worker)
    try:
        session_id = manager.create(profile)["id"]
        status = _wait_for_state(manager, session_id, "error")
        assert status["frameVersion"] == 0
        assert expected in status["error"]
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


@pytest.mark.parametrize(("command", "velocity", "arm", "gripper"), (
    ({"action": "base", "motion": "left"}, (0, 0.25), 0, -1),
    (
        {"action": "move", "forward": 1, "turn": 1, "joint": 1, "direction": 1, "gripper": True},
        (0.3 / sqrt(2), 0.25 / sqrt(2)),
        0.05,
        1,
    ),
))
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
