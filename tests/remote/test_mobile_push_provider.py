"""MobilePush contract tests over the real RemoteSim wire with a CPU engine double."""

import math
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("grpc")

from alpha_gym.remote import RemoteError, connect
from alpha_gym.remote.server import serve
from alpha_gym.simulations.isaac.autolife import BASE_LINK, FINGER_LINKS, WRISTS
from alpha_gym.simulations.isaac.mobile_push import provider
from alpha_gym.simulations.isaac.mobile_push.contract import (
    ACTION_CONTRACT,
    ACTION_DIM,
    DOF_NAMES,
    JOINT_COUNT,
    ROBOT_NAME,
)
from alpha_gym.simulations.isaac.omnigibson_scene import OmniGibsonScene
from alpha_gym.simulations.runtime_v2 import ActionCommand


def _task(
    *, instance_id="room_a", scene_model="room", rooms=("kitchen_0",), furniture_x=0.8, root_x=0.0, base_x=0.0
):
    root = Path("/mock/archive/v1")
    movable = {
        "pos": [furniture_x, 0.0, 0.2],
        "ori": [0.0, 0.0, 0.0, 1.0],
        "lin_vel": [0.0] * 3,
        "ang_vel": [0.0] * 3,
    }
    static = {"pos": [0.0] * 3, "ori": [0.0, 0.0, 0.0, 1.0]}
    state = {
        "registry": {
            "object_registry": {
                "chair": {"root_link": movable, "joint_pos": [0.4], "joint_vel": [0.0], "is_asleep": True},
                "floor": {"root_link": static},
            }
        }
    }
    positions = [base_x, *([0.0] * (JOINT_COUNT - 1))]
    robot = {
        "dof_names": list(DOF_NAMES),
        "root_prim_path": "/World/autolife",
        "asset_root_pose": {"position_world_m": [root_x, 0.0, 0.0], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
        "articulation_root_world_pose": {
            "position_world_m": [root_x, 0.0, 0.0],
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "root_linear_velocity_world_m_s": [0.0] * 3,
        "root_angular_velocity_world_rad_s": [0.0] * 3,
        "joint_positions_rad_or_m": positions,
        "joint_velocities_rad_or_m_s": [0.0] * JOINT_COUNT,
        "dof_limits_rad_or_m": [[-1.0, 1.0] for _ in DOF_NAMES],
        "position_targets_rad_or_m": positions,
        "velocity_targets_rad_or_m_s": [0.0] * JOINT_COUNT,
        "gains": {"stiffness": [1.0] * JOINT_COUNT, "damping": [0.0] * JOINT_COUNT},
        "usd_drives": [],
        "transient_effort_target_max_abs": 0.0,
    }
    return SimpleNamespace(
        archive_root=root,
        file_hashes={str(root / "manifest.json"): "1" * 64, str(root / "checksums.json"): "2" * 64},
        paths=SimpleNamespace(paths={"autolife_sim_root": Path("/mock/autolife")}),
        spec=SimpleNamespace(
            task_group_id=instance_id,
            scene_model=scene_model,
            room_instances=rooms,
            initial_state_path=root / instance_id / "initial.json",
        ),
        initial_scene={"state": state},
        metadata={"goal_checked_objects": ["chair"], "evaluation_ready": False},
        robot_state=robot,
        effective_robot_state=robot,
        robot_asset=Path("/mock/autolife/autolife.usd"),
        robot_height_adjustment=lambda: None,
        assert_files_unchanged=lambda: None,
    )


class EngineDouble:
    def __init__(self, *, bad_tick: bool, missing_velocity: bool):
        self._physics_view = self
        self.dof_names = DOF_NAMES
        self.body_names = [BASE_LINK, *WRISTS.values(), *FINGER_LINKS]
        self.og = SimpleNamespace(sim=self, Environment=self.load, clear=self.clear)
        self.scenes = []
        self.loads = 0
        self.clears = 0
        self.written = 0
        self.ticks = 0
        self.sleep_changes = []
        self.playing = False
        self.bad_tick = bad_tick
        self.missing_velocity = missing_velocity
        self.simulation_step_s = 0.04
        self.owner = threading.get_ident()

    def load(self, *, configs):
        assert threading.get_ident() == self.owner
        self.loads += 1
        self.current_time = 0.22
        self.current_time_step_index = 11
        self.scenes.append(configs)
        return SimpleNamespace(scene=self)

    def clear(self):
        assert threading.get_ident() == self.owner
        self.clears += 1
        self.scenes.clear()

    def restore_robot(self, snapshot):
        self.robot = deepcopy(snapshot)
        self.target = self._array(snapshot["position_targets_rad_or_m"])
        self.feedforward = self._array(snapshot["velocity_targets_rad_or_m_s"])
        self.positions = self._array(snapshot["joint_positions_rad_or_m"])

    def load_state(self, state, *, serialized):
        assert serialized is False
        self.state = deepcopy(state)

    def object_registry(self, key, name):
        assert key == "name" and name in self.state["registry"]["object_registry"]
        return SimpleNamespace(
            sleep=lambda: self.sleep_changes.append((name, True)),
            wake=lambda: self.sleep_changes.append((name, False)),
        )

    def dump_state(self, *, serialized):
        assert serialized is False
        return deepcopy(self.state)

    def get_link_transforms(self):
        poses = [[0.0] * 6 + [1.0] for _ in self.body_names]
        root_xy = self.robot["articulation_root_world_pose"]["position_world_m"][:2]
        poses[0][:2] = self.positions[0, :2] + root_xy
        yaw = float(self.positions[0, 2])
        poses[0][5:] = [math.sin(yaw / 2), math.cos(yaw / 2)]
        poses[1][1], poses[2][1] = 0.20, -0.20
        poses[-2][1], poses[-1][1] = -0.02, 0.02
        return [poses]

    def get_joint_positions(self):
        return self.positions.copy()

    def get_joint_velocities(self):
        return np.zeros_like(self.positions)

    def get_applied_actions(self):
        return SimpleNamespace(joint_positions=self.target.copy(), joint_velocities=self.feedforward.copy())

    def get_dof_limits(self):
        return [self.robot["dof_limits_rad_or_m"]]

    def get_joint_max_velocities(self):
        return np.ones((1, JOINT_COUNT)) * 0.5

    def get_physics_dt(self):
        return 0.02

    def get_sim_step_dt(self):
        return self.simulation_step_s

    def is_playing(self):
        return self.playing

    def play(self):
        self.playing = True

    def pause(self):
        self.playing = False

    def stop(self):
        self.pause()

    def _array(self, values):
        return np.asarray([values], dtype=np.float32)

    def set_joint_position_targets(self, values):
        assert self.playing
        self.target = values
        self.written += 1

    def set_joint_velocity_targets(self, values):
        assert self.playing
        self.feedforward = values
        self.written += 1

    def step(self):
        assert self.playing
        self.ticks += 1
        self.current_time += self.simulation_step_s
        self.current_time_step_index += 1 if self.bad_tick else 2
        self.positions = self.target / 2
        if self.missing_velocity:
            del self.state["registry"]["object_registry"]["chair"]["root_link"]["lin_vel"]

    def sync_physx_to_fabric(self):
        assert self.playing


@contextmanager
def _loopback(
    monkeypatch, *, task=None, bad_tick=False, missing_velocity=False, camera="none", keep_alive=False
):
    ready = threading.Event()
    stop = threading.Event()
    shared = {}
    task = task or _task()
    monkeypatch.setitem(
        sys.modules,
        "omnigibson.utils.python_utils",
        SimpleNamespace(recursively_convert_to_torch=lambda value: value),
    )

    def mount(og, asset, root, pose):
        assert asset == task.robot_asset
        assert root == task.robot_state["root_prim_path"]
        assert pose == task.robot_state["asset_root_pose"]
        return og.sim

    monkeypatch.setattr(provider, "add_original_robot", mount)
    monkeypatch.setattr(provider, "restore_robot", lambda _og, art, saved: art.restore_robot(saved))
    monkeypatch.setattr(provider, "robot_snapshot", lambda _og, art, _asset, _root: deepcopy(art.robot))

    def factory():
        engine = EngineDouble(bad_tick=bad_tick, missing_velocity=missing_velocity)
        shared["engine"] = engine
        scene = OmniGibsonScene(Path("/mock/behavior"), og=engine.og)
        return provider.MobilePushProvider(
            scene,
            task,
            horizon=2,
            camera=camera == "base",
            topdown=camera == "topdown",
            configure_drives=lambda *_: {"test": True},
        )

    def report(port, _boot):
        shared["endpoint"] = f"127.0.0.1:{port}"
        ready.set()

    def run():
        try:
            serve(factory, "127.0.0.1:0", ready=report, stop=stop, keep_alive=keep_alive)
        except Exception as exc:
            shared["error"] = exc
            ready.set()

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert ready.wait(10)
        assert "error" not in shared, shared.get("error")
        yield shared
    finally:
        stop.set()
        thread.join(10)
        assert not thread.is_alive()
        assert "error" not in shared, shared.get("error")
        assert shared["engine"].clears == shared["engine"].loads
        assert not shared["engine"].scenes


@pytest.mark.parametrize(
    ("instance_id", "scene_model", "rooms", "furniture_x", "root_x", "base_x"),
    (
        ("same_room_a", "family_room", ("kitchen_0",), 0.8, 0.0, 0.0),
        ("cross_room_b", "house", ("kitchen_1", "hall_0"), 1.6, 1.25, -0.25),
    ),
)
def test_mobile_push_remote_reset_step_and_hold(
    monkeypatch, instance_id, scene_model, rooms, furniture_x, root_x, base_x
):
    task = _task(
        instance_id=instance_id,
        scene_model=scene_model,
        rooms=rooms,
        furniture_x=furniture_x,
        root_x=root_x,
        base_x=base_x,
    )
    with _loopback(monkeypatch, task=task) as shared, connect(shared["endpoint"]) as runtime:
        engine = shared["engine"]
        descriptor = runtime.client.descriptor
        assert descriptor["instance_id"] == instance_id
        assert descriptor["scene_model"] == scene_model
        assert descriptor["room_instances"] == rooms
        assert engine.scenes[0]["scene"]["scene_file"] == str(task.spec.initial_state_path)
        assert engine.scenes[0]["scene"]["load_room_instances"] == list(rooms)
        assert descriptor["joint_names"] == {ROBOT_NAME: DOF_NAMES}
        assert descriptor["action"]["dim"] == ACTION_DIM
        assert descriptor["action"]["position_units"][:3] == ("m", "m", "rad")
        assert descriptor["action"]["velocity_units"][:3] == ("m/s", "m/s", "rad/s")
        assert descriptor["substeps_per_control"] == 2

        initial = runtime.reset(seed=4)
        assert initial["reset_audit"]["physics_steps_during_reset"] == 0
        assert engine.ticks == 0
        assert engine.sleep_changes == [("chair", True), ("floor", False)]
        assert initial["sim_time_s"] == 0
        assert initial["drive_profile"] == {"test": True}
        assert initial["base_pose_wxyz"][0] == root_x + base_x
        assert initial["wrist_poses_wxyz"]["left"][1] == pytest.approx(0.20)
        assert initial["wrist_poses_wxyz"]["right"][1] == pytest.approx(-0.20)
        assert runtime.entity_state("chair").pose_wxyz.tolist() == [furniture_x, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]
        assert runtime.robot_state(ROBOT_NAME).gripper_width_m == pytest.approx(0.04)

        values = np.zeros(ACTION_DIM)
        values[0] = values[JOINT_COUNT] = 0.125
        values[2], values[7], values[JOINT_COUNT + 7] = 0.25, 0.375, -0.125
        too_fast = values.copy()
        too_fast[JOINT_COUNT] = 1.0
        outside = values.copy()
        outside[0] = 2.0
        for bad_values in (outside, too_fast):
            with pytest.raises(RemoteError, match="INVALID_ARGUMENT.*native joint limit"):
                runtime.step(ActionCommand(bad_values, ACTION_CONTRACT, "joint"))
            assert runtime.client.control_step == 0
            assert engine.written == engine.ticks == 0
        result = runtime.step(ActionCommand(values, ACTION_CONTRACT, "joint"))
        assert result.observation["sim_time_s"] == pytest.approx(0.04)
        assert engine.ticks == 1
        assert result.observation["physics_step"] == 2
        assert result.observation["base_pose_wxyz"][0] == pytest.approx(root_x + 0.0625)
        assert result.observation["base_pose_wxyz"][3:] == pytest.approx(
            [math.cos(0.0625), 0.0, 0.0, math.sin(0.0625)]
        )
        assert runtime.robot_state(ROBOT_NAME).qpos[7] == pytest.approx(0.1875)
        assert runtime.robot_state(ROBOT_NAME).qvel[7] == 0.0
        assert result.observation["executed_action"].tolist() == values.tolist()
        assert result.observation["evaluation_state"] == initial["evaluation_state"]
        assert not result.truncated
        assert result.info["task_success"] is None
        repeat = runtime.step(ActionCommand(result.observation["executed_action"], ACTION_CONTRACT, "joint"))
        assert repeat.truncated and engine.written == engine.ticks == 2
        assert repeat.observation["physics_step"] == 4
        restored = runtime.reset(seed=81)
        assert restored["sim_time_s"] == 0 and engine.loads == engine.ticks == 2
        assert restored["base_pose_wxyz"].tolist() == initial["base_pose_wxyz"].tolist()
        assert restored["evaluation_state"] == initial["evaluation_state"]


def test_mobile_push_remote_faults_on_incorrect_native_step_count(monkeypatch):
    with _loopback(monkeypatch, bad_tick=True) as shared, connect(shared["endpoint"]) as runtime:
        runtime.reset()
        command = ActionCommand(np.zeros(ACTION_DIM), ACTION_CONTRACT, "joint")
        with pytest.raises(RemoteError, match="INTERNAL.*exactly one native control tick"):
            runtime.step(command)
        with pytest.raises(RemoteError, match="UNUSABLE"):
            runtime.reset()


def test_mobile_push_remote_faults_on_missing_dynamic_object_velocity(monkeypatch):
    with _loopback(monkeypatch, missing_velocity=True) as shared, connect(shared["endpoint"]) as runtime:
        runtime.reset()
        assert runtime.entity_state("floor").linear_velocity.tolist() == [0.0, 0.0, 0.0]
        command = ActionCommand(np.zeros(ACTION_DIM), ACTION_CONTRACT, "joint")
        with pytest.raises(RemoteError, match="INTERNAL.*Missing native root velocity for chair"):
            runtime.step(command)


def _mock_camera(monkeypatch, mode):
    from alpha_gym.simulations.isaac.mobile_push import camera

    created = []

    class CameraDouble:
        def __init__(self, scene, origin, *, topdown):
            assert topdown == (mode == "topdown")
            self.closed = False
            created.append(self)

        def capture(self, native_time):
            assert not self.closed
            return {
                "rgb": np.full((camera.CAMERA_HEIGHT, camera.CAMERA_WIDTH, 3), 17, dtype=np.uint8),
                "depth_m": None,
                "intrinsics": np.eye(3),
                "extrinsics_world_from_camera": np.eye(4),
            }

        def close(self):
            assert not self.closed
            self.closed = True

    monkeypatch.setattr(camera, "MobilePushCamera", CameraDouble)
    return created


@pytest.mark.parametrize(("mode", "name"), [("base", "base_0_rgb"), ("topdown", "topdown_rgb")])
def test_mobile_push_camera_rpc_is_read_only_and_closes_on_reset(monkeypatch, mode, name):
    from alpha_gym.simulations.isaac.mobile_push import camera

    created = _mock_camera(monkeypatch, mode)
    with _loopback(monkeypatch, camera=mode) as shared, connect(shared["endpoint"]) as runtime:
        client = runtime.client
        assert tuple(client.descriptor["cameras"]) == (name,)
        runtime.reset()
        for _ in range(2):
            frame = client.render(name).fields
            assert frame["name"] == name
            assert frame["control_step"] == frame["physics_step"] == 0
            assert frame["rgb"].shape == (camera.CAMERA_HEIGHT, camera.CAMERA_WIDTH, 3)
        assert shared["engine"].ticks == 0
        with pytest.raises(RemoteError, match="INVALID_ARGUMENT"):
            client.render("unlisted_camera")
        runtime.step(ActionCommand(np.zeros(ACTION_DIM), ACTION_CONTRACT, "joint"))
        frame = client.render(name).fields
        assert (frame["control_step"], frame["physics_step"]) == (1, 2)
        runtime.reset()
        assert len(created) == 2 and created[0].closed and not created[1].closed
    assert all(item.closed for item in created)


@pytest.mark.parametrize("advance_physics", [False, True])
def test_mobile_push_camera_failure_leaves_episode_usable_only_if_clock_unchanged(
    monkeypatch, advance_physics
):
    from alpha_gym.simulations.isaac.mobile_push.camera import MobilePushFrameUnavailable

    created = _mock_camera(monkeypatch, "topdown")
    with _loopback(monkeypatch, camera="topdown") as shared, connect(shared["endpoint"]) as runtime:
        runtime.reset()

        def missing_frame(_native_time):
            if advance_physics:
                shared["engine"].current_time_step_index += 1
            raise MobilePushFrameUnavailable("No fresh RGB")

        created[-1].capture = missing_frame
        command = ActionCommand(np.zeros(ACTION_DIM), ACTION_CONTRACT, "joint")
        if advance_physics:
            with pytest.raises(RemoteError, match="INTERNAL.*advanced physics"):
                runtime.client.render("topdown_rgb")
            with pytest.raises(RemoteError, match="FAULTED"):
                runtime.step(command)
        else:
            with pytest.raises(RemoteError, match="UNAVAILABLE: CAMERA_FRAME_UNAVAILABLE: No fresh RGB"):
                runtime.client.render("topdown_rgb")
            assert shared["engine"].ticks == 0
            runtime.step(command)
            assert shared["engine"].ticks == 1
            assert (runtime.client.control_step, runtime.client.physics_step) == (1, 2)


@pytest.mark.parametrize("available", ["ordinary", "replicator", "stale", "empty"])
def test_mobile_push_camera_uses_bounded_replicator_fallback_after_missing_rgb(monkeypatch, available):
    from alpha_gym.simulations.isaac.mobile_push import camera

    rgb = np.zeros((480, 640, 4), dtype=np.uint8)
    frame = {"rgb": np.empty(0, dtype=np.uint8), "rendering_time": 2.0}
    sensor = SimpleNamespace(
        generation=0,
        get_current_frame=lambda **_: frame,
        get_intrinsics_matrix=lambda: np.eye(3),
        get_view_matrix_ros=lambda: np.eye(4),
    )
    attempts = {"ordinary": 0, "replicator": 0}

    def render(kind):
        attempts[kind] += 1
        sensor.generation += 1
        if available == kind:
            frame["rgb"] = rgb
        if available == "stale" and kind == "replicator":
            frame.update(rgb=rgb, rendering_time=1.0)

    view = camera.MobilePushCamera.__new__(camera.MobilePushCamera)
    view.camera = sensor
    editing = False

    @contextmanager
    def editing_usd():
        nonlocal editing
        editing = True
        try:
            yield
        finally:
            editing = False

    def replicator_step(*, rt_subframes, pause_timeline, delta_time, wait_for_render):
        assert editing
        assert (rt_subframes, pause_timeline, delta_time, wait_for_render) == (1, True, 0.0, True)
        render("replicator")

    view.sim = SimpleNamespace(render=lambda: render("ordinary"), editing_usd=editing_usd)
    monkeypatch.setitem(
        sys.modules,
        "omni.replicator.core",
        SimpleNamespace(orchestrator=SimpleNamespace(step=replicator_step)),
    )
    if available in {"stale", "empty"}:
        with pytest.raises(camera.MobilePushFrameUnavailable, match="native physics time"):
            view.capture(2.0)
        assert attempts == {"ordinary": 16, "replicator": 4}
    else:
        sample = view.capture(2.0)
        assert sample["rgb"].shape == (480, 640, 3)
        assert not np.shares_memory(sample["rgb"], rgb)
        assert attempts == (
            {"ordinary": 3, "replicator": 0} if available == "ordinary" else {"ordinary": 16, "replicator": 1}
        )


def test_mobile_push_dashboard_converts_keyboard_to_native_targets(monkeypatch, tmp_path):
    from tools.replay_env_catalog import EnvRuntime
    from tools.replay_sim import LiveError, LiveManager
    from tools.replay_take import load_take

    _mock_camera(monkeypatch, "topdown")
    with _loopback(monkeypatch, camera="topdown", keep_alive=True) as shared:
        runtime = EnvRuntime(
            Path(__file__).resolve().parents[2],
            remote_python=sys.executable,
            autolife_endpoint=shared["endpoint"],
        )
        manager = LiveManager(env_runtime=runtime, recording_root=tmp_path)

        def settled(session):
            deadline = monotonic() + 15
            while monotonic() < deadline:
                status = manager.status(session)
                if status["state"] not in {"starting", "busy"}:
                    return status
                sleep(0.02)
            pytest.fail(f"Worker did not settle: {status}")

        try:
            with pytest.raises(LiveError, match="instance_id") as error:
                manager.create(
                    "playground.autolife",
                    task_id="mobile_push",
                    options={"instance_id": "another_room", "archive_sha256": "1" * 64},
                )
            assert error.value.status == 409
            assert shared["engine"].ticks == 0

            session = manager.create("playground.autolife", task_id="mobile_push")["id"]
            ready = settled(session)
            assert ready["state"] == "ready", ready
            assert ready["remoteReusable"] is True
            assert ready["camera"] == "topdown_rgb"
            assert ready["viewer"]["mode"] == "fixed" and ready["recordingReady"]
            assert ready["recording"] is None and not list(tmp_path.iterdir())
            assert manager.frame(session).startswith(b"\xff\xd8")
            assert len(ready["holdAction"]) == 2 * JOINT_COUNT
            assert ready["episode"]["success"] is None
            engine = shared["engine"]
            manager.command(
                session,
                {"action": "move", "controlToken": ready["controlToken"], "expectedStep": 0, "forward": 1},
            )
            stepped = settled(session)
            assert stepped["episode"]["controlStep"] == 1
            assert stepped["remoteLeaseSeconds"] == ready["remoteLeaseSeconds"] == 60
            assert engine.ticks == 1
            assert engine.positions[0, 0] > 0
            manager.command(
                session,
                {
                    "action": "native",
                    "controlToken": stepped["controlToken"],
                    "expectedStep": 1,
                    "values": stepped["holdAction"],
                },
            )
            ended = settled(session)
            assert ended["state"] == "ended" and ended["episode"]["truncated"]
            assert engine.ticks == 2
            manager.command(session, {"action": "reset", "controlToken": ended["controlToken"]})
            assert settled(session)["episode"]["controlStep"] == 0
            assert engine.ticks == 2
            assert not list(tmp_path.iterdir())
            manager.delete(session)
            deadline = monotonic() + 10
            while manager.releasing and monotonic() < deadline:
                sleep(0.02)
            assert not manager.releasing

            next_session = manager.create("autolife", task_id="free_play")["id"]
            reopened = settled(next_session)
            assert reopened["state"] == "ready", reopened
            assert reopened["remoteReusable"] is True
            assert reopened["episode"]["controlStep"] == 0
            assert manager.frame(next_session).startswith(b"\xff\xd8")

            def send(status, action, **fields):
                manager.command(
                    next_session,
                    {
                        "action": action,
                        "controlToken": status["controlToken"],
                        "expectedStep": status["step"],
                        "episodeId": status["episodeId"],
                        "frameVersion": status["frameVersion"],
                        **fields,
                    },
                )
                return settled(next_session)

            moved = send(reopened, "move", forward=1)
            assert moved["recordingNeedsReset"] and engine.ticks == 3
            fresh = send(moved, "record_begin", reset=True)
            assert fresh["episodeId"] != moved["episodeId"] and fresh["step"] == fresh["frameStep"] == 0
            assert fresh["recordingReady"] and not list(tmp_path.iterdir())
            displayed = manager.frame(next_session, version=fresh["frameVersion"])
            recording = send(fresh, "record_begin")
            assert recording["episodeId"] == fresh["episodeId"]
            assert shared["engine"] is engine and engine.ticks == 3
            take_id = recording["recording"]["id"]
            assert (tmp_path / take_id / "frames" / "00000001.jpg").read_bytes() == displayed
            captured = send(recording, "move", forward=1)
            saved = send(captured, "record_save")
            assert saved["recording"] is None and saved["lastRecording"]["id"] == take_id
            assert saved["step"] == 1 and engine.ticks == 4
            final = send(saved, "native", values=saved["holdAction"])
            assert final["state"] == "ended" and engine.ticks == 5
            take = load_take(tmp_path, take_id)
            assert take["identity"]["case"]["env_id"] == "autolife"
            assert take["steps"] == 1 and take["timeline"][0]["source"] == "keyboard"
            manager.delete(next_session)
        finally:
            manager.close()


@pytest.mark.parametrize("preset", ["free_play", "mobile_push"])
def test_replay_take_ignores_worker_reset_counter_only(monkeypatch, tmp_path, preset):
    from alpha_gym.recording.verify import verify_take
    from tools.replay_env_worker import EnvSession
    from tools.replay_take import export_take

    with _loopback(monkeypatch, keep_alive=True) as shared:
        runtime = {"endpoint": shared["endpoint"]}
        options = {} if preset == "free_play" else {"instance_id": "room_a", "archive_sha256": "1" * 64}
        take_id = "c" * 32
        session = EnvSession(
            "playground.autolife",
            preset,
            {
                "options": {**runtime, **options},
                "recording_identity": {"options": options},
                "recording_root": str(tmp_path),
                "initial_take_id": take_id,
            },
        )
        try:
            session.step({"action": "native", "values": session.metadata()["holdAction"]})
            session.save_recording("saved")
        finally:
            session.close()
        bundle = tmp_path / "take.zip"
        export_take(tmp_path, take_id, bundle)
        assert verify_take(bundle, runtime_options=runtime) == {
            "matched": True,
            "partial": False,
            "verifiedSteps": 1,
        }
