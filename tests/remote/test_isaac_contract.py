"""CPU/WSL contract checks. EngineDouble is deliberately NOT an Isaac simulation."""

import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("grpc")

from alpha_gym.remote import Client, RemoteError, connect
from alpha_gym.remote.server import serve
from alpha_gym.simulations.isaac.adapter import IsaacFrankaProvider
from alpha_gym.simulations.isaac.contract import (
    CAMERA,
    CONTRACT,
    DUAL_CONTRACT,
    DUAL_ROBOTS,
    HEIGHT,
    HOME,
    PHYSICS_DT,
    WIDTH,
    camera_arrays,
    cube_position,
)
from alpha_gym.simulations.isaac.probe import run as run_probe
from alpha_gym.simulations.runtime_v2 import ActionCommand


class EngineDouble:
    """Only verifies adapter ordering/serialization; no physics or rendered images."""

    def __init__(self, broken_step=False, broken_idle=False):
        self.isaac_version = "engine-double-not-Isaac"
        self.owner = threading.get_ident()
        self.joint_limits = np.column_stack((np.full(7, -3.0), np.full(7, 3.0)))
        self.physics = 10  # Initialization may already have advanced the engine.
        self.q = HOME.copy()
        self.width = 0.08
        self.cube = cube_position(0)
        self.closed = False
        self.idled = threading.Event()
        self.broken_step = broken_step
        self.broken_idle = broken_idle

    def check(self):
        assert threading.get_ident() == self.owner

    def clock(self):
        self.check()
        return self.physics, self.physics * PHYSICS_DT

    def reset(self, position):
        self.check()
        self.cube = position.copy()
        self.q = HOME.copy()
        self.width = 0.08

    def apply(self, q, width):
        self.check()
        self.target = q.copy()
        self.width = width

    def step(self):
        self.check()
        self.physics += 2 if self.broken_step else 1
        self.q = self.target.copy()

    def state(self):
        self.check()
        return {
            "robot": {
                "qpos": self.q.copy(),
                "qvel": np.zeros(7),
                "ee_pose_wxyz": np.array([0.4, 0, 0.5, 1, 0, 0, 0]),
                "gripper_width_m": self.width,
            },
            "cube": {
                "pose_wxyz": np.r_[self.cube, [1, 0, 0, 0]],
                "linear_velocity": np.zeros(3),
                "angular_velocity": np.zeros(3),
            },
        }

    def capture(self):
        self.check()
        return {
            "rgb": np.full((HEIGHT, WIDTH, 3), 123, dtype=np.uint8),
            "depth_m": np.ones((HEIGHT, WIDTH), dtype=np.float32),
            "intrinsics": np.eye(3),
            "extrinsics_world_from_camera": np.eye(4),
        }

    def idle(self):
        self.check()
        if self.broken_idle:
            self.physics += 1
        self.idled.set()

    def close(self):
        self.check()
        self.closed = True


@contextmanager
def contract_server(*, provider_idle_guard=True, **engine_options):
    ready = threading.Event()
    stop = threading.Event()
    state = {"errors": []}

    def factory():
        state["engine"] = EngineDouble(**engine_options)
        return IsaacFrankaProvider(state["engine"], horizon=2)

    def report(port, _boot):
        state["endpoint"] = f"127.0.0.1:{port}"
        ready.set()

    def run():
        try:
            serve(
                factory,
                "127.0.0.1:0",
                ready=report,
                stop=stop,
                idle=lambda p: p.idle() if provider_idle_guard else p.engine.idle(),
            )
        except Exception as exc:
            state["errors"].append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert ready.wait(10)
        yield state
    finally:
        stop.set()
        thread.join(10)
        assert not thread.is_alive()
        assert state["engine"].closed


def test_engine_double_rpc_and_runtime_types():
    with contract_server() as server:
        with connect(server["endpoint"]) as runtime:
            assert server["engine"].idled.wait(5)
            assert runtime.client.descriptor["num_envs"] == 1
            runtime.reset(seed=12)
            initial = runtime.entity_state("cube").pose_wxyz.copy()
            initial_physics = runtime.client.physics_step
            assert initial_physics == 10
            runtime.reset(seed=12)
            np.testing.assert_array_equal(runtime.entity_state("cube").pose_wxyz, initial)
            runtime.reset(seed=13)
            assert not np.array_equal(runtime.entity_state("cube").pose_wxyz, initial)
            assert runtime.client.payload["contacts"] is None
            with pytest.raises(NotImplementedError, match="contact"):
                runtime.contacts()
            command = ActionCommand(np.r_[HOME + 0.01, 0.04], CONTRACT, "joint")
            result = runtime.step(command)
            assert result.reward == 0 and not result.terminated and not result.truncated
            assert result.info["task_success"] is None
            frame = runtime.render(CAMERA)
            assert frame.physics_step == initial_physics + 12
            assert frame.control_step == 1
            np.testing.assert_array_equal(runtime.robot_state("franka").qpos, command.values[:7])
            assert runtime.step(command).truncated
            with pytest.raises(RemoteError, match="EPISODE_FINISHED"):
                runtime.step(command)
            assert not runtime.client.failed
            runtime.reset(seed=0)
            assert runtime.client.control_step == 0
        assert not server["errors"]


def test_invalid_targets_never_step_engine():
    with contract_server() as server, Client(server["endpoint"]) as client:
        client.reset()
        for action in [np.r_[HOME, 0.09], np.r_[HOME + 7, 0.04]]:
            with pytest.raises(RemoteError, match="INVALID_ARGUMENT"):
                client.step(action, contract=CONTRACT, frame="joint")
        assert server["engine"].physics == 10
        assert client.control_step == 0 and not client.failed


def test_real_probe_rejects_engine_double(tmp_path):
    with contract_server() as server:
        report = run_probe(server["endpoint"], tmp_path, 8)
    assert not report["passed"]
    assert "not an engine double" in report["error"]
    assert "physics_validated" not in report


def test_extra_physics_steps_are_a_fault():
    with contract_server(broken_step=True) as server, Client(server["endpoint"]) as client:
        client.reset()
        with pytest.raises(RemoteError, match="INTERNAL"):
            client.step(np.r_[HOME, 0.04], contract=CONTRACT, frame="joint")
        assert client.failed


@pytest.mark.parametrize("provider_idle_guard", [True, False])
def test_idle_must_not_advance_actual_clock(provider_idle_guard):
    with contract_server(broken_idle=True, provider_idle_guard=provider_idle_guard) as server:
        assert server["engine"].idled.wait(5)
    assert len(server["errors"]) == 1
    assert "idle" in str(server["errors"][0]) and "advanced" in str(server["errors"][0])


@pytest.mark.parametrize("defect", ["stale", "no_stamp", "wrong_size", "no_depth", "bad_rgb"])
def test_camera_rejects_stale_or_unready_data(defect):
    frame = {
        "rendering_time": 2.0,
        "rgb": np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8),
        "distance_to_image_plane": np.ones((HEIGHT, WIDTH), dtype=np.float32),
    }
    if defect == "stale":
        frame["rendering_time"] = 1.5
    elif defect == "no_stamp":
        del frame["rendering_time"]
    elif defect == "wrong_size":
        frame["distance_to_image_plane"] = np.ones((1, 2), dtype=np.float32)
    elif defect == "no_depth":
        frame["distance_to_image_plane"][:] = np.inf
    else:
        frame["rgb"] = np.zeros((HEIGHT, WIDTH, 4), dtype=np.float32)
    with pytest.raises(RuntimeError):
        camera_arrays(frame, 2.0)


def test_metric_depth_invalid_pixels_and_copy():
    depth = np.full((HEIGHT, WIDTH), 2.5, dtype=np.float64)
    depth[0, :4] = [np.nan, np.inf, -1, 0]
    rgb, result = camera_arrays(
        {
            "rendering_time": 1.25,
            "rgb": np.full((HEIGHT, WIDTH, 4), 100, dtype=np.uint8),
            "distance_to_image_plane": depth,
        },
        1.25,
    )
    assert rgb.shape == (HEIGHT, WIDTH, 3)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[0, :4], 0)
    assert result[1, 1] == 2.5 and np.isfinite(result).all()
    depth[:] = 4
    assert result[1, 1] == 2.5


def test_integration_import_is_engine_free():
    root = Path(__file__).resolve().parents[2]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import alpha_gym.simulations.isaac.adapter
import alpha_gym.simulations.isaac.demo_scene
import alpha_gym.simulations.isaac.preflight
import alpha_gym.simulations.isaac.serve
import alpha_gym.simulations.isaac.probe
for name in ('isaacsim', 'omni', 'pxr', 'pybullet', 'alpha_gym.benchmarks', 'alpha_gym.simulations.pybullet'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(root)], check=True)


def test_preflight_reports_missing_rpc_dependency(monkeypatch):
    from alpha_gym.simulations.isaac import preflight

    original = preflight.importlib.util.find_spec
    monkeypatch.setattr(
        preflight.importlib.util, "find_spec", lambda name: None if name == "grpc" else original(name)
    )
    report = preflight.inspect_environment()
    assert "missing remote service dependency: grpcio" in report["blockers"]
    assert report["rpc_dependencies"]["grpcio"]["importable"] is False
    assert report["can_attempt_launch"] is False


class DualEngineDouble(EngineDouble):
    def __init__(self):
        super().__init__()
        self.joint_limits = np.stack([self.joint_limits, self.joint_limits])
        self.reset(cube_position(0))

    def reset(self, position):
        super().reset(position)
        self.q = np.tile(HOME, (2, 1))
        self.width = np.full(2, 0.08)

    def state(self):
        return {
            "robots": {
                name: {
                    "qpos": self.q[i].copy(),
                    "qvel": np.zeros(7),
                    "ee_pose_wxyz": np.array([0.4, i, 0.5, 1, 0, 0, 0]),
                    "gripper_width_m": float(self.width[i]),
                }
                for i, name in enumerate(DUAL_ROBOTS)
            },
            "cube": {
                "pose_wxyz": np.r_[self.cube, [1, 0, 0, 0]],
                "linear_velocity": np.zeros(3),
                "angular_velocity": np.zeros(3),
            },
        }


def test_dual_actions_share_one_physics_interval():
    engine = DualEngineDouble()
    provider = IsaacFrankaProvider(engine, dual=True)
    provider.reset(0)
    action = np.r_[HOME + 0.01, 0.06, HOME - 0.02, 0.04]
    result = provider.step(action, DUAL_CONTRACT, "joint")
    assert provider.describe()["action"]["dim"] == 16
    assert provider.describe()["action"]["arm_order"] == DUAL_ROBOTS
    assert provider.clock()[:2] == (1, 22)
    np.testing.assert_array_equal(result["robots"][DUAL_ROBOTS[0]].fields["qpos"], action[:7])
    np.testing.assert_array_equal(result["robots"][DUAL_ROBOTS[1]].fields["qpos"], action[8:15])


def test_invalid_right_arm_rejects_both_before_execution():
    engine = DualEngineDouble()
    provider = IsaacFrankaProvider(engine, dual=True)
    provider.reset(0)
    action = np.r_[HOME + 0.01, 0.06, HOME - 0.02, 0.09]
    with pytest.raises(ValueError, match="gripper"):
        provider.step(action, DUAL_CONTRACT, "joint")
    assert provider.clock()[:2] == (0, 10)
    assert not hasattr(engine, "target")


class PositionEngineDouble(DualEngineDouble):
    def __init__(self):
        super().__init__()
        self.max_velocities = np.full((2, 7), 2.0)
        self.forces = np.full(2, 20.0)
        self.applications = 0

    def apply(self, q, width, forces=None):
        super().apply(q, width)
        self.forces = forces.copy()
        self.applications += 1

    def actuator_properties(self):
        return {}

    def command_readback(self):
        return {
            "joint_targets": np.column_stack((self.target, self.width / 2, self.width / 2)),
            "finger_force_limits_n": np.repeat(self.forces[:, None], 2, axis=1),
        }


def test_explicit_position_matches_shared_reference_and_records_force():
    from alpha_gym.simulations.controllers import JointPositionController, JointTarget
    from alpha_gym.simulations.isaac.position import POSITION_CONTRACT, IsaacPositionProvider

    engine = PositionEngineDouble()
    provider = IsaacPositionProvider(engine, horizon=1)
    action = np.tile(np.r_[HOME + 0.3, 0.04, 8.0], (2, 1))
    result = provider.step(action.ravel(), POSITION_CONTRACT, "joint")["result"].fields
    assert provider.clock()[:2] == (1, 22) and engine.applications == 12
    assert result["truncated"]
    expected = JointPositionController().limit(
        JointTarget("position", action[0, :7], 0.04, 8.0),
        position=HOME,
        lower=np.full(7, -3.0),
        upper=np.full(7, 3.0),
        max_velocity=np.full(7, 2.0 * 0.82),
        dt=0.05,
    )
    motor = result["info"]["motor_command"].reshape(2, 9)
    np.testing.assert_allclose(motor[:, :7], np.tile(expected.values, (2, 1)), atol=1e-12)
    np.testing.assert_allclose(motor[:, 7], 0.076)
    np.testing.assert_array_equal(motor[:, 8], 8.0)
    with pytest.raises(ValueError, match="episode finished"):
        provider.step(action.ravel(), POSITION_CONTRACT, "joint")
    assert engine.applications == 12


def test_explicit_position_invalid_force_is_atomic_and_readback_faults():
    from alpha_gym.simulations.isaac.position import POSITION_CONTRACT, IsaacPositionProvider

    engine = PositionEngineDouble()
    provider = IsaacPositionProvider(engine)
    action = np.tile(np.r_[HOME, 0.08, 8.0], 2)
    action[-1] = 41
    with pytest.raises(ValueError, match="force"):
        provider.step(action, POSITION_CONTRACT, "joint")
    assert engine.applications == 0 and provider.clock()[1] == 10
    action[-1] = 8
    engine.command_readback = lambda: {
        "joint_targets": np.zeros((2, 9)),
        "finger_force_limits_n": np.zeros((2, 2)),
    }
    with pytest.raises(RuntimeError, match="readback"):
        provider.step(action, POSITION_CONTRACT, "joint")
