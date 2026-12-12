"""Exercise evaluation, observation filtering and transport without Isaac or its assets."""

import sys
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.simulations.isaac.behavior_challenge import CAMERAS, ROBOT, Case, native_action
from alpha_gym.simulations.isaac.behavior_challenge.driver import (
    OfficialEpisode,
    _observation,
    inspect_preflight,
)

CASE = Case("turning_on_radio", "public_test", 10)
SENSORS = {name: f"sensor_{name}" for name in ("left_wrist", "right_wrist", "head")}
INTRINSICS = {name: np.eye(3) for name in CAMERAS}


def raw_observation(step: int = 0) -> dict:
    raw = {
        f"{ROBOT}::proprio": np.full(61, step, dtype=np.float32),
        f"{ROBOT}::cam_rel_poses": np.array([[index, 0, 0, 0, 0, 0, 1] for index in range(3)]).ravel(),
        "robot_global_pose": np.ones(7),
        "object_state": {"target": np.ones(7)},
    }
    for sensor in SENSORS.values():
        raw[f"{sensor}::rgb"] = np.full((3, 4, 4), step, dtype=np.uint8)
        raw[f"{sensor}::depth_linear"] = np.full((3, 4), step + 1, dtype=np.float32)
        raw[f"{sensor}::seg_instance"] = np.zeros((3, 4), dtype=np.int32)
    return raw


@pytest.fixture
def episode():
    sim = SimpleNamespace(
        current_time_step_index=0,
        current_time=0.0,
        get_physics_dt=lambda: 1.0 / 120,
        get_sim_step_dt=lambda: 1.0 / 30,
    )
    action_indices = {
        "base": np.arange(0, 3),
        "trunk": np.arange(3, 7),
        "arm_left": np.arange(7, 14),
        "gripper_left": np.arange(14, 15),
        "arm_right": np.arange(15, 22),
        "gripper_right": np.arange(22, 23),
    }
    robot = SimpleNamespace(
        name=ROBOT,
        model="r1pro",
        action_dim=23,
        controller_action_idx=action_indices,
        gripper_control_idx={"left": np.array([0, 1]), "right": np.array([2, 3])},
        joint_lower_limits=np.zeros(4),
        joint_upper_limits=np.full(4, 0.05),
        get_joint_positions=lambda: np.full(4, 0.05),
        _grasping_direction="lower",
    )
    state = SimpleNamespace(
        env_accessor=SimpleNamespace(robot=robot, success=False),
        obs=None,
        metrics=[SimpleNamespace(aggregate=lambda: {"q_score": {"final": 1.0}})],
    )
    audit = SimpleNamespace(actions=[], resets=[], seeds=[], closes=[])

    def load_batch(ids):
        audit.resets.append(ids)
        sim.current_time_step_index += 25
        sim.current_time += 25 / 120
        state.obs = raw_observation()
        state.env_accessor.success = False

    def apply_actions(action, active):
        assert active == [0]
        assert action.dtype == np.float32
        audit.actions.append(action.copy())
        sim.current_time_step_index += 4
        sim.current_time += 1 / 30
        state.obs = raw_observation(len(audit.actions))
        state.env_accessor.success = np.any(action)
        return [state.env_accessor.success], [False], [{"privileged": "hidden"}]

    evaluator = SimpleNamespace(
        instance_eval_states=[state],
        env=SimpleNamespace(close=lambda: audit.closes.append("environment")),
        human_stats={"length": 20},
        robot_camera_names=SENSORS,
        load_batch=load_batch,
        _apply_actions=apply_actions,
    )
    result = OfficialEpisode(
        CASE,
        native_instance=311,
        evaluator=evaluator,
        og=SimpleNamespace(sim=sim, shutdown=lambda: audit.closes.append("engine")),
        torch=SimpleNamespace(float32=np.float32, as_tensor=np.asarray),
        utils=SimpleNamespace(
            CAMERA_INTRINSICS={"R1Pro": INTRINSICS},
            EVAL_TIMEOUT_MULTIPLIER=1.5,
            DEFAULT_EVAL_SEED=0,
            seed_everything=audit.seeds.append,
        ),
        instruction="Turn on the radio.",
        catalog_hash="0" * 64,
    )
    return result, audit


def test_projection_exposes_only_onboard_observations():
    raw = raw_observation()
    observation = _observation(raw, SENSORS, INTRINSICS, "Turn on the radio.")
    assert set(observation) == {"instruction", "proprioception", "cameras"}
    assert set(observation["cameras"]) == set(CAMERAS)
    frame = observation["cameras"]["head"]
    assert set(frame) == {"rgb", "depth", "intrinsics", "extrinsics", "frame"}
    assert frame["frame"] == "base"
    assert frame["rgb"].shape == (3, 4, 3)
    expected_extrinsics = np.diag([1, -1, -1, 1])
    expected_extrinsics[0, 3] = 2
    np.testing.assert_array_equal(frame["extrinsics"], expected_extrinsics)
    raw[f"{SENSORS['head']}::rgb"][:] = 42
    assert frame["rgb"].max() == 0


def test_native_clock_reset_terminal_metrics_and_cleanup(episode):
    world, audit = episode
    with pytest.raises(ValueError, match="seed 0"):
        world.reset(7)
    assert audit.resets == []
    _, info = world.reset()
    assert world.clock() == (0, 0, 0.0)
    assert info == {
        "task": "turning_on_radio",
        "split": "public_test",
        "instance": 10,
        "native_instance": 311,
        "horizon": 31,
        "configured_timeout_steps": 30,
        "success": None,
        "control_step": 0,
        "physics_step": 0,
        "sim_time": 0.0,
        "reward_available": False,
        "gripper_hold": {"left": 1.0, "right": 1.0},
    }
    with pytest.raises(ValueError, match="finite"):
        world.step(np.full(23, np.nan))
    assert audit.actions == []
    _, reward, terminated, truncated, info = world.step(np.zeros(23))
    assert (reward, terminated, truncated) == (0.0, False, False)
    assert info["success"] is False
    assert info["reward_available"] is False
    assert (info["control_step"], info["physics_step"], info["sim_time"]) == world.clock()
    assert world.clock() == pytest.approx((1, 4, 1 / 30))
    _, _, terminated, truncated, info = world.step(np.ones(23))
    assert terminated and not truncated
    assert info["native_metrics"] == {"q_score": {"final": 1.0}}
    with pytest.raises(RuntimeError, match="Reset"):
        world.step(np.ones(23))
    world.reset(0)
    assert world.clock() == (0, 0, 0.0)
    assert audit.resets == [{0: 311}, {0: 311}]
    world.close()
    world.close()
    assert audit.closes == ["environment", "engine"]


def test_native_timeout_preserves_partial_result(episode, monkeypatch):
    world, _ = episode
    apply = world.evaluator._apply_actions

    def timeout(action, active):
        current_steps = world.clock()[0]
        terminated, _, info = apply(action, active)
        return terminated, [current_steps >= 30], info

    monkeypatch.setattr(world.evaluator, "_apply_actions", timeout)
    world.evaluator.instance_eval_states[0].metrics[0].aggregate = lambda: {"q_score": {"final": 0.25}}
    _, reset_info = world.reset()
    assert reset_info["configured_timeout_steps"] == 30
    for _ in range(reset_info["configured_timeout_steps"]):
        _, _, terminated, truncated, info = world.step(np.zeros(23))
        assert not terminated and not truncated
        assert "native_metrics" not in info
    _, _, terminated, truncated, info = world.step(np.zeros(23))
    assert not terminated and truncated
    assert info["control_step"] == reset_info["horizon"] == 31
    assert info["success"] is False
    assert info["native_metrics"] == {"q_score": {"final": 0.25}}


def test_behavior_case_and_action_validation():
    assert Case("turning_on_radio", "train", 25).instance == 25
    with pytest.raises(ValueError, match="0 through 19"):
        Case("turning_on_radio", "public_test", 20)
    with pytest.raises(ValueError, match="split"):
        Case("turning_on_radio", "hidden_test", 0)
    with pytest.raises(ValueError, match="shape"):
        native_action(np.zeros((1, 23)))
    with pytest.raises(ValueError, match="float32"):
        native_action(np.full(23, 1e100))


def test_preflight_reports_missing_assets_without_loading_isaac(tmp_path, monkeypatch):
    from alpha_gym.simulations.isaac import preflight
    from alpha_gym.simulations.isaac.behavior_challenge import driver

    monkeypatch.setattr(preflight, "inspect_environment", lambda: {"blockers": ["missing engine"]})
    monkeypatch.setattr(driver.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(driver, "find_spec", lambda _name: object())

    def unavailable_checkout(_path):
        raise ValueError("checkout does not match the required pin")

    monkeypatch.setattr(driver, "_check_checkout", unavailable_checkout)
    report = inspect_preflight(source_root=tmp_path, data_root=tmp_path)
    assert report["can_attempt_launch"] is False
    assert "missing engine" in report["blockers"]
    assert "checkout does not match the required pin" in report["blockers"]
    assert any("B100_task_misc.csv" in blocker for blocker in report["blockers"])
    assert any("task.jsonl" in blocker for blocker in report["blockers"])


@pytest.fixture
def behavior_endpoint(episode):
    pytest.importorskip("grpc")
    from alpha_gym.remote.server import serve
    from alpha_gym.simulations.isaac.behavior_challenge.serve import BehaviorProvider

    world, _ = episode
    ready = Event()
    stop = Event()
    ports: list[int] = []

    def on_ready(port, _boot_id):
        ports.append(port)
        ready.set()

    thread = Thread(
        target=serve,
        args=(lambda: BehaviorProvider(world), "127.0.0.1:0"),
        kwargs={"ready": on_ready, "stop": stop},
        daemon=True,
    )
    thread.start()
    try:
        assert ready.wait(timeout=5)
        yield f"127.0.0.1:{ports[0]}", thread
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_remote_provider_with_public_client(episode, behavior_endpoint):
    from alpha_gym.envs import list_tasks, make_env
    from alpha_gym.remote import Client, RemoteError

    world, audit = episode
    endpoint, thread = behavior_endpoint
    env = None
    try:
        assert len(set(list_tasks("benchmark.behavior_1k"))) == 100
        mismatched_case = {**CASE.identity(), "instance": 11}
        with pytest.raises(ValueError, match="instance"):
            make_env("benchmark.behavior_1k", **mismatched_case, endpoint=endpoint)
        client = Client(endpoint, timeout=2)
        try:
            with pytest.raises(RemoteError, match="INVALID_ARGUMENT.*seed 0"):
                client.reset(seed=1)
        finally:
            client.channel.close()
        assert not audit.resets
        with make_env("benchmark.behavior_1k", **CASE.identity(), endpoint=endpoint, timeout=2):
            pass
        assert not audit.closes
        env = make_env("benchmark.behavior_1k", **CASE.identity(), endpoint=endpoint, timeout=2)
        assert env.action_spec.shape == (23,)
        observation, info = env.reset()
        assert (info["control_step"], info["physics_step"], info["sim_time"]) == (0, 0, 0.0)
        assert info["reward_available"] is False
        assert set(observation) == {"instruction", "proprioception", "cameras"}
        assert env.render("head")["rgb"].max() == 0
        before = world.clock()
        assert env.render("left_wrist")["frame"] == "base"
        assert world.clock() == before
        action = np.linspace(-0.85, 0.85, 23, dtype=np.float32)
        _, reward, terminated, truncated, info = env.step(action)
        assert len(audit.actions) == 1
        np.testing.assert_array_equal(audit.actions[0], action[None])
        assert (terminated, truncated, info["success"]) == (True, False, True)
        assert reward == 0.0 and info["reward_available"] is False
        assert (info["control_step"], info["physics_step"], info["sim_time"]) == world.clock()
        assert info["native_metrics"]["q_score"]["final"] == 1.0
        assert env.render("head")["rgb"].max() == 1
        env.close()
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        if env is not None:
            env.close()
    assert audit.closes == ["environment", "engine"]


def test_behavior_dashboard_worker_matches_case_and_keeps_terminal_cameras(episode, behavior_endpoint):
    from tools.replay_env_catalog import EnvRuntime
    from tools.replay_sim import LiveError, LiveManager

    endpoint, thread = behavior_endpoint
    _, audit = episode
    runtime = EnvRuntime(
        Path(__file__).resolve().parents[2], remote_python=sys.executable, behavior_endpoint=endpoint
    )
    manager = LiveManager(env_runtime=runtime)

    def settled(session):
        deadline = monotonic() + 15
        while monotonic() < deadline:
            status = manager.status(session)
            if status["state"] not in {"starting", "busy"}:
                return status
            sleep(0.02)
        pytest.fail(f"Worker did not settle: {status}")

    try:
        profile = "benchmark.behavior_1k"
        wrong = manager.create(profile, task_id=CASE.task, options={"split": CASE.split, "instance": 11})[
            "id"
        ]
        failed = settled(wrong)
        assert failed["state"] == "error" and "instance" in failed["error"]
        assert not audit.resets
        manager.delete(wrong)

        session = manager.create(profile, task_id=CASE.task, options={"split": CASE.split, "instance": 10})[
            "id"
        ]
        ready = settled(session)
        assert ready["state"] == "ready", ready
        assert len(ready["holdAction"]) == 23
        assert ready["holdAction"][14] == ready["holdAction"][22] == 1
        manager.command(session, {"action": "move", "forward": 1, "arm": "left"})
        ended = settled(session)
        assert ended["state"] == "ended" and ended["episode"]["success"] is True
        assert len(audit.actions) == 1 and audit.actions[0][0, 0] > 0
        assert audit.actions[0][0, 14] == audit.actions[0][0, 22] == 1
        with pytest.raises(LiveError) as conflict:
            manager.command(session, {"action": "native", "values": ready["holdAction"]})
        assert conflict.value.status == 409
        manager.command(session, {"action": "camera", "camera": "left_wrist"})
        viewed = settled(session)
        assert viewed["state"] == "ended" and viewed["camera"] == "left_wrist"
        assert viewed["episode"]["controlStep"] == 1 and len(audit.actions) == 1
        manager.command(session, {"action": "reset"})
        assert settled(session)["episode"]["controlStep"] == 0
        values = np.linspace(-0.5, 0.5, 23, dtype=np.float32)
        manager.command(session, {"action": "native", "values": values.tolist()})
        assert settled(session)["state"] == "ended"
        np.testing.assert_array_equal(audit.actions[-1], values[None])
        manager.delete(session)
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        manager.close()
