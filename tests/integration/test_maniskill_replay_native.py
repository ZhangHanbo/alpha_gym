"""Opt-in acceptance against real ManiSkill physics, rendering, and worker processes.

Run with ``ALPHA_GYM_TEST_MANISKILL_REPLAY=1`` in the simulator environment.
Missing dependencies, assets, or a working renderer are failures when opted in.
"""

import io
import multiprocessing
import os
import sys
import traceback
from pathlib import Path
from time import monotonic, sleep

import pytest

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("ALPHA_GYM_TEST_MANISKILL_REPLAY") != "1",
        reason="Set ALPHA_GYM_TEST_MANISKILL_REPLAY=1 for real simulator acceptance.",
    ),
]

_TIMEOUT = 120
_REPOSITORY = Path(__file__).resolve().parents[2]


def _wait_for_ready(manager, session_id, previous_version=0):
    deadline = monotonic() + _TIMEOUT
    status = None
    while monotonic() < deadline:
        status = manager.status(session_id)
        assert status["state"] not in ("error", "ended"), status
        if status["state"] == "ready" and status["frameVersion"] > previous_version:
            return status
        sleep(0.02)
    pytest.fail(f"Native simulator did not produce a fresh frame: {status}")


def _assert_rgb(jpeg):
    import numpy as np
    from PIL import Image

    assert jpeg is not None
    with Image.open(io.BytesIO(jpeg)) as image:
        image.load()
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        rgb = np.asarray(image)
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert min(rgb.shape[:2]) >= 64
    assert rgb.dtype == np.uint8
    assert float(rgb.std()) > 1.0, "Renderer returned a constant or empty frame."


@pytest.mark.parametrize("profile", ["tabletop", "uplook", "fetch"])
@pytest.mark.parametrize("control_mode", ["joint", "ee"])
def test_native_packaged_session_controls_frames_reset_and_cleanup(profile, control_mode, monkeypatch):
    from tools.replay_runtime import SimulatorRuntime
    from tools.replay_sim import LiveError, LiveManager

    monkeypatch.delenv("RISEGYM_SIM_CHECKOUT", raising=False)
    runtime = SimulatorRuntime(_REPOSITORY, sys.executable)
    description = runtime.describe()
    assert description["error"] is None, description
    manager = LiveManager(launcher=runtime.launch, idle_timeout=_TIMEOUT + 30)
    child = None
    try:
        session_id = manager.create(profile, control_mode=control_mode, seed=42)["id"]
        child = manager._session.process.process
        status = _wait_for_ready(manager, session_id)
        _assert_rgb(manager.frame(session_id))

        movement = (
            {"action": "joint", "joint": 1, "direction": 1}
            if control_mode == "joint"
            else {"action": "ee", "axis": "z", "direction": 1}
        )
        commands = [movement, {"action": "gripper", "open": False}, {"action": "gripper", "open": True}]
        if profile == "fetch":
            commands.append({"action": "base", "motion": "forward"})
        commands.append({"action": "reset"})
        for command in commands:
            previous_version = status["frameVersion"]
            previous_frame = manager.frame(session_id)
            assert manager.command(session_id, command)["state"] == "busy"
            status = _wait_for_ready(manager, session_id, previous_version)
            current_frame = manager.frame(session_id)
            _assert_rgb(current_frame)
            if command["action"] in ("joint", "ee", "base"):
                assert current_frame != previous_frame, "Movement did not change the rendered scene."

        manager.delete(session_id)
        assert child.poll() is not None, "Deleting the session left its simulator process running."
        with pytest.raises(LiveError) as missing:
            manager.status(session_id)
        assert missing.value.status == 404
    finally:
        manager.close()
        if child is not None:
            assert child.poll() is not None, "Closing the manager left its simulator process running."


def _robot_probe(connection, probe):
    """Inspect native state in a disposable process, including on renderer failure."""
    robot = None
    result = None
    try:
        import numpy as np

        from alpha_gym.simulations.maniskill_replay.worker import _LiveRobot

        if probe == "fetch_stop":
            import sapien

            sapien.render.set_global_config(max_num_materials=512, max_num_textures=1024)
            robot = _LiveRobot("fetch", 42, "joint")
            native_step = robot.env.step
            base_actions = []

            def record_step(action):
                base_actions.append(np.array(action[robot.env.action_slices["base"]], copy=True))
                return native_step(action)

            robot.env.step = record_step
            initial_pose = np.asarray(robot.env.get_base_pose(), dtype=float)
            robot.command({"action": "base", "motion": "forward"})
            moving_pose = np.asarray(robot.env.get_base_pose(), dtype=float)
            assert any(np.linalg.norm(action) > 0 for action in base_actions)
            np.testing.assert_array_equal(base_actions[-1], np.zeros_like(base_actions[-1]))
            assert np.linalg.norm(moving_pose[:2] - initial_pose[:2]) > 1e-5

            for _ in range(5):
                robot.command({"action": "gripper", "open": True})
            stopped_pose = np.asarray(robot.env.get_base_pose(), dtype=float)
            for _ in range(5):
                robot.command({"action": "gripper", "open": True})
            settled_pose = np.asarray(robot.env.get_base_pose(), dtype=float)
            assert np.linalg.norm(settled_pose[:2] - stopped_pose[:2]) < 0.005
            yaw_delta = np.arctan2(
                np.sin(settled_pose[2] - stopped_pose[2]), np.cos(settled_pose[2] - stopped_pose[2])
            )
            assert abs(yaw_delta) < 0.02
            assert not robot.ended
        else:
            robot = _LiveRobot("uplook", 42, "ee")
            action = robot.env.build_action(arm=robot.arm_target, gripper=1.0)
            for index in range(225):
                assert not robot._step(action), f"Unlimited Uplook episode ended at step {index + 1}."
            rgb = robot.get_rgb()
            assert rgb.ndim == 3 and rgb.shape[2] == 3 and float(rgb.std()) > 1.0
            robot.command({"action": "reset"})
            assert not robot.ended
        result = {"ok": True}
    except Exception:
        result = {"ok": False, "error": traceback.format_exc()}
    finally:
        try:
            if robot is not None:
                robot.close()
        except Exception:
            result = {"ok": False, "error": traceback.format_exc()}
        try:
            connection.send(result)
        finally:
            connection.close()


@pytest.mark.parametrize("probe", ["fetch_stop", "uplook_unlimited"])
def test_native_robot_stopping_and_unlimited_exploration(probe):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_robot_probe, args=(child, probe), daemon=True)
    process.start()
    child.close()
    try:
        assert parent.poll(_TIMEOUT), f"Native {probe} probe timed out."
        try:
            result = parent.recv()
        except EOFError:
            pytest.fail(f"Native {probe} process exited without a result: {process.exitcode}.")
        assert result["ok"], result.get("error")
        process.join(timeout=5)
        assert not process.is_alive(), "Native probe did not exit after closing its environment."
        assert process.exitcode == 0
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
