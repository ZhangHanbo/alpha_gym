from multiprocessing import Pipe
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks.mobile_push.evaluation import TerminalCheckPreconditionError
from alpha_gym.envs import ActionSpec
from alpha_gym.simulations.isaac.behavior_challenge import ACTION_COMPONENTS
from alpha_gym.simulations.isaac.behavior_challenge.driver import _normalized_gripper_hold
from tools import replay_env_worker
from tools.replay_env_controls import (
    AUTOLIFE,
    BEHAVIOR,
    DOF_NAMES,
    FLEXIV,
    JOINT_POSITION,
    LIBERO,
    CommandError,
    NativeControls,
)


class _FakeEnv:
    action_spec = ActionSpec(LIBERO, (7,), "float64", "world")
    camera_names = ("main", "wrist")
    default_camera = "main"

    def __init__(self):
        self.closed = False
        self.steps = []
        self.rendered = []

    def reset(self, *, seed):
        self.steps.clear()
        return {"instruction": "Place the cube", "proprioception": {}}, {"control_step": 0}

    def step(self, values):
        self.steps.append(values.copy())
        return (
            {"instruction": "Place the cube", "proprioception": {}},
            1.0,
            True,
            False,
            {
                "control_step": 1,
                "success": True,
                "native_metrics": {"score": np.float64(1.0)},
            },
        )

    def render(self, camera):
        self.rendered.append(camera)
        return {"rgb": np.zeros((10, 10, 3), dtype=np.uint8)}

    def close(self):
        self.closed = True


def test_worker_round_trip_has_one_native_step_and_camera_does_not_step(monkeypatch):
    env = _FakeEnv()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    parent, child = Pipe()
    worker = Thread(target=replay_env_worker._run_worker, args=(child, "benchmark.libero_pro", "suite/0", {}))
    worker.start()
    try:
        assert parent.poll(6)
        state, jpeg, error, task, meta = parent.recv()
        assert state == "ready" and jpeg.startswith(b"\xff\xd8") and error is None
        assert task["instruction"] == "Place the cube"
        assert meta["episode"]["controlStep"] == 0
        assert meta["cameras"] == ["main", "wrist"]

        parent.send({"action": "native", "values": [False, 0, 0, 0, 0, 0, 0]})
        assert parent.poll(6)
        state, jpeg, error, task, meta = parent.recv()
        assert state == "ready" and jpeg is None and error is None and "numeric" in task["notice"]
        assert env.steps == []

        parent.send({"action": "move", "ee": [0, 1, 0], "gripper": False})
        assert parent.poll(6)
        state, jpeg, error, task, meta = parent.recv()
        assert state == "ended" and error is None and task["success"] is True
        assert meta["episode"]["nativeMetrics"] == {"score": 1.0}
        assert len(env.steps) == 1
        np.testing.assert_array_equal(env.steps[0], [0, 0.2, 0, 0, 0, 0, 1])

        parent.send({"action": "camera", "camera": "wrist"})
        assert parent.poll(6)
        state, jpeg, error, _, meta = parent.recv()
        assert state == "ended" and jpeg is not None and error is None
        assert meta["camera"] == "wrist" and env.rendered[-1] == "wrist"
        assert meta["episode"]["controlStep"] == 1 and len(env.steps) == 1

        parent.send({"action": "reset"})
        assert parent.poll(6)
        state, _, error, _, meta = parent.recv()
        assert state == "ready" and error is None and meta["episode"]["controlStep"] == 0
    finally:
        parent.send(None)
        worker.join(6)
        parent.close()
    assert not worker.is_alive() and env.closed


def test_autolife_unreachable_worker_reports_ssh_setup(monkeypatch):
    from alpha_gym.remote.client import RemoteError

    def unavailable(env_id, *, task, endpoint, reset_timeout):
        assert (env_id, task, endpoint, reset_timeout) == (
            "playground.autolife",
            "free_play",
            "127.0.0.1:55053",
            300.0,
        )
        raise RemoteError("UNAVAILABLE", "timed out before receiving SETTINGS frame")

    monkeypatch.setattr(replay_env_worker, "make_env", unavailable)
    with pytest.raises(RuntimeError, match=r"127\.0\.0\.1:55053.*SSH tunnel.*--keep-alive"):
        replay_env_worker.EnvSession(
            "playground.autolife", "free_play", {"options": {"endpoint": "127.0.0.1:55053"}}
        )


def test_autolife_camera_can_retry_without_reset_or_blocking_control(monkeypatch):
    from alpha_gym.remote.client import RemoteError

    class Autolife(_FakeEnv):
        action_spec = ActionSpec(AUTOLIFE, (2 * len(DOF_NAMES),), "float64", "joint")
        camera_names = ("main",)

        def reset(self, *, seed):
            self.steps.clear()
            return {"proprioception": {"qpos": np.zeros(len(DOF_NAMES))}}, {"control_step": 0}

        def step(self, values):
            self.steps.append(values.copy())
            observation = {"proprioception": {"qpos": values[: len(DOF_NAMES)]}}
            return observation, 0.0, False, False, {"control_step": len(self.steps)}

        def render(self, camera):
            if not self.steps:
                raise RemoteError("UNAVAILABLE", "CAMERA_FRAME_UNAVAILABLE: empty RGB")
            return super().render(camera)

    env = Autolife()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    session = replay_env_worker.EnvSession("playground.autolife", "free_play", {})
    try:
        assert session.render_jpeg() is None
        assert session.metadata()["camera"] is None and session.metadata()["cameraError"]
        session.command({"action": "move", "forward": 1})
        assert session.state == "ready"
        assert len(env.steps) == 1 and env.steps[0][0] > 0
        assert session.render_jpeg() is None
        session.command({"action": "camera", "camera": "main"})
        assert session.render_jpeg().startswith(b"\xff\xd8")
        assert session.metadata()["camera"] == "main" and "cameraError" not in session.metadata()
        assert session.metadata()["episode"]["controlStep"] == 1
    finally:
        session.close()


def test_franka_joint_nudge_starts_from_both_observed_arms():
    spec = ActionSpec(JOINT_POSITION, (18,), "float64", "joint")
    proprio = np.array([0.1] * 7 + [0.04] + [0.3] * 7 + [0.05])
    controls = NativeControls(spec.contract)
    controls.reset(proprio, {})
    moved = controls.move({"arm": "right", "joint": "right.joint_4", "direction": -1}, proprio, spec)
    np.testing.assert_allclose(
        moved, [0.1] * 7 + [0.04, 20.0] + [0.3] * 3 + [0.275] + [0.3] * 3 + [0.05, 20.0]
    )
    with pytest.raises(CommandError, match="selected arm"):
        controls.move({"arm": "left", "joint": "right.joint_4", "direction": -1}, proprio, spec)
    moved[7] = 0.0800001
    controls.accept(moved)
    assert controls.hold(proprio, spec)[7] == 0.08


def test_native_form_values_are_reshaped_to_the_declared_layout():
    spec = ActionSpec("custom", (2, 2), "float64", "joint")
    prepared = replay_env_worker._action_input([0, 1, 2, 3], spec)
    np.testing.assert_array_equal(prepared, [[0, 1], [2, 3]])


def test_flexiv_tcp_move_keeps_identity_rotation_and_preserves_other_gripper():
    spec = ActionSpec(FLEXIV, (20,), "float64", "ee")
    pose = [0, 0, 0, np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    proprio = {side: {"ee_pose_wxyz": pose, "gripper_width_m": 0.04} for side in ("left", "right")}
    controls = NativeControls(spec.contract)
    controls.reset(proprio, {})
    moved = controls.move({"arm": "left", "ee": [1, 0, 0], "gripper": False}, proprio, spec)
    np.testing.assert_allclose(moved[10:13], [0, -0.0125, 0], atol=1e-10)
    np.testing.assert_array_equal(moved[13:19], [1, 0, 0, 0, 1, 0])
    assert moved[-1] == 0 and 0 < moved[9] < 1


def test_autolife_base_moves_relative_to_heading_and_holds_other_positions():
    count = len(DOF_NAMES)
    spec = ActionSpec(AUTOLIFE, (count * 2,), "float64", "joint")
    proprio = {"qpos": np.r_[0.0, 0.0, np.pi / 2, np.ones(count - 3)]}
    controls = NativeControls(spec.contract)
    moved = controls.move({"forward": 1}, proprio, spec)
    np.testing.assert_allclose(moved[:2], [0.0, 0.025], atol=1e-10)
    np.testing.assert_array_equal(moved[3:count], np.ones(count - 3))
    np.testing.assert_array_equal(moved[count:], np.zeros(count))


def test_mobilepush_requires_native_hold_and_preserves_state_if_evaluation_cannot_start(monkeypatch):
    wanted_config = {"options": {}, "archive_config": "/archive/config.yaml"}
    archive_case = object()
    monkeypatch.setattr(replay_env_worker, "_load_archive", lambda *args: archive_case)

    class FakeMobilePush(_FakeEnv):
        action_spec = ActionSpec(AUTOLIFE, (2 * len(DOF_NAMES),), "float64", "joint")

        def reset(self, *, seed):
            observation, info = super().reset(seed=seed)
            observation["proprioception"]["qpos"] = np.zeros(len(DOF_NAMES))
            return observation, info

        def step(self, values):
            self.steps.append(values.copy())
            observation = {"proprioception": {"qpos": values[: len(DOF_NAMES)]}}
            return observation, 0.0, False, False, {"control_step": len(self.steps)}

        def evaluate_terminal(self, *, archived_task, require_evaluation_ready):
            assert archived_task is archive_case and not require_evaluation_ready
            if len(self.steps) == 1:
                raise TerminalCheckPreconditionError("Evaluation window needs another setup.")
            return {"task_success": True, "terminal_check": {"simulation_steps": 3}}

    env = FakeMobilePush()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    session = replay_env_worker.EnvSession("playground.autolife", "mobile_push", wanted_config)
    try:
        assert session.metadata()["canEvaluate"] is False
        with pytest.raises(CommandError, match="final native hold"):
            session.command({"action": "evaluate"})
        hold = {"action": "native", "values": session.metadata()["holdAction"]}
        session.command(hold)
        assert session.metadata()["canEvaluate"] is True
        with pytest.raises(CommandError, match="window"):
            session.command({"action": "evaluate"})
        assert session.state == "ready" and len(env.steps) == 1
        session.command(hold)
        session.command({"action": "evaluate"})
        assert session.state == "ended"
        assert session.metadata()["episode"]["controlStep"] == 5
        assert session.metadata()["canEvaluate"] is False
    finally:
        session.close()


def test_behavior_absolute_axes_and_gripper_calibration():
    robot = SimpleNamespace(
        _grasping_direction="lower",
        get_joint_positions=lambda: np.array([0.05, 0.05, 0.025, 0.025]),
        joint_lower_limits=np.zeros(4),
        joint_upper_limits=np.full(4, 0.05),
        gripper_control_idx={"left": [0, 1], "right": [2, 3]},
    )
    hold = _normalized_gripper_hold(robot)
    assert hold == {"left": 1.0, "right": 0.0}
    spec = ActionSpec(BEHAVIOR, (23,), "float32", "joint", ACTION_COMPONENTS)
    proprio = np.arange(61, dtype=float)
    controls = NativeControls(spec.contract)
    controls.reset(proprio, {"gripper_hold": hold})
    moved = controls.move({"forward": 1, "arm": "left", "gripper": False}, proprio, spec)
    np.testing.assert_array_equal(
        moved, np.r_[0.25, 0, 0, proprio[53:57], proprio[3:10], -1, proprio[28:35], 0]
    )
    controls.accept(moved)
    assert controls.hold(proprio, spec)[14] == -1


def test_autolife_arm_selector_excludes_opposite_side():
    spec = ActionSpec(AUTOLIFE, (2 * len(DOF_NAMES),), "float64", "joint")
    controls = NativeControls(spec.contract)
    named = {entry["id"]: entry.get("arm") for entry in controls.describe()["joints"]}
    assert named["Joint_Left_Gripper"] == "left"
    assert named["Joint_Right_Elbow"] == "right"
    assert named["Joint_Neck_Roll"] is None
    with pytest.raises(CommandError, match="selected arm"):
        controls.move(
            {"joint": "Joint_Right_Elbow", "direction": 1, "arm": "left"},
            {"qpos": np.zeros(len(DOF_NAMES))},
            spec,
        )


def test_robocasa_uses_the_native_encoder_for_axis_and_diagonal_commands(monkeypatch):
    from alpha_gym.control.native import ROBOCASA

    class Kitchen(_FakeEnv):
        action_spec = ActionSpec(ROBOCASA, (12,), "float32", "joint")
        mobile_control_spec = {"base_step_m": 0.012, "base_yaw_step_rad": 0.02}

        def encode_mobile_action(self, *, base_delta):
            self.delta = base_delta
            return np.r_[np.zeros(7), [0.4, 0.45, -0.2], 0, 1]

    kitchen = Kitchen()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: kitchen)
    session = replay_env_worker.EnvSession("benchmark.robocasa365", "OpenDrawer", {})
    try:
        session.command({"action": "move", "forward": 1, "strafe": 1, "turn": -1})
        expected = 0.012 / np.sqrt(2)
        np.testing.assert_allclose(kitchen.delta, [expected, expected, -0.02])
        np.testing.assert_allclose(kitchen.steps[0][7:], [0.4, 0.45, -0.2, 0, 1])
    finally:
        session.close()


def test_uncertain_remote_step_requests_a_new_client(monkeypatch):
    class RemoteFixture(_FakeEnv):
        def reset(self, *, seed):
            obs, info = super().reset(seed=seed)
            return obs, {**info, "boot_id": "station", "remote_lease_seconds": 60, "remote_reusable": True}

        def step(self, action):
            self.steps.append(action.copy())
            raise TimeoutError("deadline expired")

    env = RemoteFixture()
    monkeypatch.setattr(replay_env_worker, "make_env", lambda *args, **kwargs: env)
    session = replay_env_worker.EnvSession("benchmark.behavior_1k", "clean", {})
    try:
        with pytest.raises(CommandError, match="reconnect"):
            session.command({"action": "native", "values": [0.0] * 7})
        assert session.metadata()["recovery"] == "reconnect"
        with pytest.raises(CommandError, match="reconnect"):
            session.command({"action": "reset"})
        assert len(env.steps) == 1
    finally:
        session.close()


@pytest.mark.parametrize(
    ("profile", "task", "native_id", "expected"),
    [
        ("autolife", "free_play", "playground.autolife", {"reset_timeout": 300.0}),
        ("behavior_1k", "assembling_gift_baskets", "benchmark.behavior_1k", {}),
    ],
)
def test_portable_remote_case_keeps_adapter_specific_options(monkeypatch, profile, task, native_id, expected):
    from alpha_gym.dashboard.catalog import resolve

    case = resolve(profile, task, {})
    endpoint = "127.0.0.1:55053"
    captured = {}

    def launch(selected, **runtime):
        assert selected.record() == case.record()
        captured.update(runtime)
        return _FakeEnv()

    monkeypatch.setattr(replay_env_worker, "make_env", launch)
    config = {"case": case.record(), "options": {"endpoint": endpoint}, "seed": case.seed}
    session = replay_env_worker.EnvSession(native_id, task, config)
    try:
        assert captured == {"endpoint": endpoint, **expected}
    finally:
        session.close()
