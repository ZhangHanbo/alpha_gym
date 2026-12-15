"""Compare the playground facade with the real PyBullet control paths."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.benchmarks import make_runtime
from alpha_gym.envs import EnvCapabilities, StepRejectedError, make_env
from alpha_gym.envs.rollout import Case
from alpha_gym.simulations.controllers import JointTarget, joint_command
from alpha_gym.simulations.pybullet.action import hold_action
from alpha_gym.simulations.pybullet.flexiv_umi_action import hold_umi_action
from alpha_gym.simulations.runtime_v2 import CameraFrame, RuntimeContractError, StepResult


def _franka_hold(runtime, mode):
    if mode == "cartesian":
        return hold_action()
    return joint_command(
        {
            name: JointTarget(
                mode,
                state.qpos if mode == "position" else np.zeros_like(state.qpos),
                state.gripper_width_m,
                20.0,
            )
            for name in runtime.robot_names
            for state in (runtime.robot_state(name),)
        }
    )


def _check_clock(info, reference):
    assert (info["control_step"], info["physics_step"]) == (
        reference["control_step"],
        reference["physics_step"],
    )


@pytest.mark.parametrize(
    ("env_id", "hold", "invalid", "message"),
    [
        ("playground.franka", hold_action, np.r_[2.0, np.zeros(13)], "translation delta"),
        ("playground.flexiv", hold_umi_action, np.zeros(20), "rotation-6D"),
    ],
)
def test_native_decoder_rejection_allows_a_corrected_action(env_id, hold, invalid, message):
    pytest.importorskip("pybullet")
    with make_env(env_id) as env:
        env.reset(seed=0)
        with pytest.raises(StepRejectedError, match=message):
            env.step(invalid)
        assert env.step(hold().values)[-1]["control_step"] == 1


@pytest.mark.parametrize("mode", ["cartesian", "position", "velocity"])
def test_franka_block_transfer_matches_native_actions(mode):
    pytest.importorskip("pybullet")
    _, runtime = make_runtime("object_centric.franka_dual_pnp_v1", seed=2, max_episode_steps=2)
    with (
        runtime,
        make_env(
            "playground.franka",
            task="block_transfer",
            control_mode=mode,
            max_episode_steps=2,
            cameras=("base_0_rgb",),
        ) as env,
    ):
        raw = runtime.reset(seed=2)
        observation, info = env.reset(seed=2)
        action = _franka_hold(runtime, mode)
        assert env.action_spec.contract == action.contract
        assert env.action_spec.frame == action.frame
        assert env.action_spec.shape == action.values.shape
        assert observation["instruction"] == raw["policy"]["language"]
        np.testing.assert_array_equal(observation["proprioception"], raw["policy"]["proprio"])
        assert observation["cameras"].keys() == {"base_0_rgb"}
        frame, native_frame = env.render(), runtime.render()
        assert frame["rgb"] is observation["cameras"]["base_0_rgb"]["rgb"]
        np.testing.assert_array_equal(frame["rgb"], native_frame.rgb)
        assert frame["frame"] == "world"
        np.testing.assert_array_equal(
            frame["extrinsics"], native_frame.extrinsics_world_from_camera @ np.diag([1, -1, -1, 1])
        )
        _check_clock(info, raw["debug"])

        for _ in range(2):
            reference = runtime.step(action)
            obs, reward, terminated, truncated, info = env.step(action.values)
            assert (reward, terminated, truncated, info["success"]) == (
                reference.reward,
                reference.terminated,
                reference.truncated,
                reference.info["success"],
            )
            np.testing.assert_array_equal(obs["proprioception"], reference.observation["policy"]["proprio"])
            _check_clock(info, reference.observation["debug"])
        assert truncated
        with pytest.raises(RuntimeError, match="ended"):
            env.step(action.values)


def test_franka_free_play_permits_manipulation_and_rebuilds_the_seeded_scene():
    pytest.importorskip("pybullet")
    with make_env("playground.franka") as env:
        obs, info = env.reset(seed=0)
        assert env.capabilities == EnvCapabilities(
            viewer_camera=True, robot_state=True, simulation_geometry=True, pose_path=True
        )
        world = env._backend._ready_runtime().world
        first_rgb = env.render()["rgb"]
        assert obs["instruction"] is None
        assert info["success"] is None
        monitor = env._backend._ready_runtime().supervisor.collisions
        assert all(
            monitor.contact_is_allowed(arm, obj) for arm in world.robot_names for obj in world.object_names
        )
        assert not any(monitor.contact_is_allowed(arm, "table") for arm in world.robot_names)
        _, _, _, _, step_info = env.step(hold_action().values)
        assert step_info["success"] is None
        assert step_info["reward_available"] is False

        env.reset()
        np.testing.assert_array_equal(env.render()["rgb"], first_rgb)
        _, reseeded_info = env.reset(seed=10)
        assert reseeded_info["seed"] == 10
        assert world._closed
        assert env._backend._ready_runtime().world is not world
        assert not np.array_equal(env.render()["rgb"], first_rgb)
        env.reset(seed=0)
        np.testing.assert_array_equal(env.render()["rgb"], first_rgb)


def test_franka_pose_check_preserves_state_and_reset_geometry():
    pytest.importorskip("pybullet")
    with make_env("playground.franka", task="block_transfer") as env:
        _, info = env.reset(seed=0)
        assert env.capabilities.configured_transfer and env.capabilities.reset_task_geometry
        geometry = env.reset_task_geometry()
        planning = env.simulation_geometry()
        assert planning["frame"] == "world" and planning["controlDtS"] > 0
        assert planning["goal"]["object"] == geometry["object_name"]
        np.testing.assert_array_equal(planning["goal"]["targetPositionM"], geometry["target_position"])
        target = planning["objects"][geometry["object_name"]]
        np.testing.assert_array_equal(target["poseWxyz"], geometry["object_pose_wxyz"])
        assert target["sizeM"] == geometry["object_size_m"]
        assert len(planning["objects"]) == 9
        before = {arm: env.robot_state(arm) for arm in ("left", "right")}
        pose = before["right"]["ee_pose_wxyz"]
        result = env.check_pose_path("right", pose[:3], pose[3:], start_pose_wxyz=pose)
        assert info["control_step"] == 0 and result["feasible"]
        other_pose = before["left"]["ee_pose_wxyz"].copy()
        other_pose[0] -= 0.01
        result = env.check_pose_path(
            "right",
            pose[:3],
            pose[3:],
            start_pose_wxyz=pose,
            other_pose_wxyz=other_pose,
        )
        assert result["feasible"]
        with pytest.raises(ValueError, match="idle-arm world pose"):
            env.check_pose_path("right", pose[:3], pose[3:], other_pose_wxyz=np.zeros(7))
        for arm, state in before.items():
            np.testing.assert_array_equal(env.robot_state(arm)["qpos"], state["qpos"])
        assert env.reset_task_geometry() == geometry
        _, _, _, _, stepped = env.step(hold_action().values)
        assert stepped["control_step"] == 1
        assert env.simulation_geometry()["goal"]["requiresHandover"]
        with pytest.raises(ValueError, match="fresh"):
            env.reset_task_geometry()


def test_franka_composition_uses_autonomous_program_and_frozen_replica():
    pytest.importorskip("pybullet")
    from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_episode_plans
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv
    from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene

    expected = next(
        plan for plan in build_episode_plans(train_replicas=2) if plan.episode_id == "train_pair_00_r01"
    )
    scene = make_composition_scene(expected.scene_seed, domain=expected.scene_domain)
    case = Case("playground.franka", "composition", {"task_id": expected.task_id, "replica_index": 1})
    with (
        CompositionProgramEnv(
            scene=scene, program=expected.program, instruction=expected.task_name_en
        ) as runtime,
        case.open() as env,
    ):
        raw = runtime.reset()
        obs, info = env.reset()
        assert obs.keys() == {"instruction", "proprioception", "cameras"}
        assert obs["instruction"] == expected.task_name_en
        assert obs["cameras"] == {}
        assert info["task_id"] == "composition" and not env.capabilities.configured_transfer
        assert info["seed"] == expected.scene_seed
        assert (info["program_id"], info["replica_index"]) == (expected.task_id, 1)
        assert info["success"] is False
        np.testing.assert_array_equal(obs["proprioception"], raw["policy"]["proprio"])
        action = _franka_hold(runtime, "position")
        reference = runtime.step(action)
        obs, reward, terminated, truncated, info = env.step(action.values)
        assert (reward, terminated, truncated) == (
            reference.reward,
            reference.terminated,
            reference.truncated,
        )
        assert info["program"] == reference.info["program"]
        np.testing.assert_array_equal(obs["proprioception"], reference.observation["policy"]["proprio"])
        _check_clock(info, reference.observation["debug"])

    with pytest.raises(ValueError, match="control_mode"):
        make_env("playground.franka", task="composition", control_mode="cartesian")


def test_flexiv_t08_matches_native_actions_clocks_and_rendering():
    pytest.importorskip("pybullet")
    _, runtime = make_runtime("long_horizon.flexiv_rearrange_v1", max_episode_steps=2)
    with runtime, make_env("playground.flexiv", task="t08", max_episode_steps=2) as env:
        raw = runtime.reset(seed=1)
        obs, info = env.reset(seed=1)
        assert obs["instruction"].startswith("Place the plate")
        assert obs["cameras"] == {}
        assert info["seed_modifies_layout"] is False
        _check_clock(info, raw)
        assert env.action_spec.shape == (20,)
        assert env.action_spec.components[0] == "right.dx"
        assert "topdown_rgb" in env.camera_names
        np.testing.assert_array_equal(env.render("topdown_rgb")["rgb"], runtime.render("topdown_rgb").rgb)

        with pytest.raises(RuntimeContractError, match="degenerate"):
            env.step(np.zeros(20))
        action = hold_umi_action()
        for _ in range(2):
            reference = runtime.step(action)
            obs, reward, terminated, truncated, info = env.step(action.values)
            assert (reward, terminated, truncated) == (
                reference.reward,
                reference.terminated,
                reference.truncated,
            )
            assert info["goal_predicates"] == reference.info["goal_predicates"]
            assert info["success"] is reference.info["success"]
            _check_clock(info, reference.observation)
            for arm, state in reference.observation["robots"].items():
                np.testing.assert_array_equal(obs["proprioception"][arm]["qpos"], state.qpos)


def test_flexiv_free_play_does_not_report_task_success():
    pytest.importorskip("pybullet")
    with make_env("playground.flexiv") as env:
        obs, info = env.reset()
        assert obs["instruction"] is None
        assert info["success"] is None
        _, reward, terminated, truncated, info = env.step(hold_umi_action().values)
        assert (reward, terminated, truncated) == (0.0, False, False)
        assert info["reward_available"] is False
        assert info["success"] is None


def test_autolife_validates_remote_identity_and_does_not_infer_success(monkeypatch):
    pytest.importorskip("grpc")
    import alpha_gym.remote as remote
    from alpha_gym.benchmarks.mobile_push import evaluation
    from alpha_gym.simulations.isaac.autolife import ACTION_CONTRACT, DOF_NAMES, JOINT_COUNT

    calls = []
    connection_options = []
    digest = "a" * 64
    descriptor = {
        "scene": "mobile.mobile_push_v1",
        "backend": "isaacsim",
        "instance_id": "instance_1",
        "archive_sha256": digest,
        "evaluation_ready": False,
        "robot_names": ("autolife",),
        "joint_names": {"autolife": DOF_NAMES},
        "action": {"contract": ACTION_CONTRACT, "frame": "joint", "dim": 72},
        "control_dt": 0.05,
        "cameras": {"topdown_rgb": {}},
        "horizon": 3600,
        "capabilities": {"close_releases_episode": True},
    }

    class Runtime:
        entity_names = ("table",)

        def __init__(self):
            self.client = SimpleNamespace(
                descriptor=descriptor,
                episode_id="",
                channel=SimpleNamespace(close=lambda: calls.append("channel")),
            )

        def reset(self, *, seed):
            self.client.episode_id = "episode"
            calls.append(("reset", seed))
            return self._observation(0)

        def _observation(self, step):
            return {
                "qpos": np.zeros(JOINT_COUNT),
                "qvel": np.zeros(JOINT_COUNT),
                "base_pose_wxyz": np.zeros(7),
                "wrist_poses_wxyz": {},
                "evaluation_state": {"privileged": True},
                "control_step": step,
                "physics_step": 4 * step,
                "action_limits": {
                    "position": [[-1.0, 1.0]] * JOINT_COUNT,
                    "velocity_abs": [None] * JOINT_COUNT,
                },
                "instance_id": "instance_1",
                "archive_sha256": digest,
                "reset_audit": {"status": "reset_state_verified"},
            }

        def step(self, command):
            calls.append(("step", command.contract))
            return StepResult(self._observation(1), 0.0, False, False, {"task_success": None})

        def render(self, camera):
            calls.append(("render", camera))
            return CameraFrame(camera, np.zeros((4, 5, 3), dtype=np.uint8), None, np.eye(3), np.eye(4), 0, 0)

        def entity_state(self, name):
            assert name == "table"
            return SimpleNamespace(name=name, pose_wxyz=np.array([0, 1, 0, 1, 0, 0, 0]))

        def close(self):
            calls.append("episode")

    def connect_fixture(endpoint, **kwargs):
        connection_options.append((endpoint, kwargs))
        return Runtime()

    monkeypatch.setattr(remote, "connect", connect_fixture)
    task = object()

    def evaluate(runtime, archived_task, *, require_evaluation_ready):
        assert runtime.client.episode_id == "episode"
        assert archived_task is task
        assert require_evaluation_ready
        return {"task_success": True, "task_success_evaluated": True}

    monkeypatch.setattr(evaluation, "check_terminal_success", evaluate)
    with pytest.raises(RuntimeContractError, match="instance"):
        make_env(
            "playground.autolife",
            task="mobile_push",
            endpoint="test",
            instance_id="wrong",
            archive_sha256=digest,
        )
    assert calls == ["channel"]
    calls.clear()
    with make_env(
        "playground.autolife",
        task="mobile_push",
        endpoint="test",
        instance_id="instance_1",
        archive_sha256=digest,
        timeout=8.0,
        reset_timeout=300.0,
    ) as env:
        assert env.action_spec.low is None
        assert env.default_camera == "topdown_rgb"
        obs, info = env.reset(seed=0)
        assert obs["instruction"].startswith("Rearrange")
        assert env.capabilities.terminal_evaluation and env.capabilities.simulation_geometry
        assert not env.capabilities.viewer_camera
        assert "evaluation_state" not in obs
        assert obs["cameras"] == {}
        planning = env.simulation_geometry()
        assert planning["frame"] == "world" and planning["controlDtS"] == 0.05
        np.testing.assert_array_equal(planning["objects"]["table"]["poseWxyz"], [0, 1, 0, 1, 0, 0, 0])
        assert calls == [("reset", 0)]
        assert info["evaluation_ready"] is False
        assert info["remote_reusable"] is True
        assert info["success"] is None
        assert env.action_spec.low[0] == -1
        assert np.isneginf(env.action_spec.low[-1])
        assert env.render()["rgb"].shape == (4, 5, 3)
        _, reward, terminated, truncated, info = env.step(np.zeros(72))
        assert (reward, terminated, truncated, info["success"]) == (0.0, False, False, None)
        assert info["reward_available"] is False
        assert info["physics_step"] == 4
        assert env.evaluate_terminal(archived_task=task, require_evaluation_ready=True)["task_success"]
        with pytest.raises(RuntimeError, match="ended"):
            env.step(np.zeros(72))
    assert calls == [("reset", 0), ("render", "topdown_rgb"), ("step", ACTION_CONTRACT), "episode"]
    assert connection_options[-1] == ("test", {"timeout": 8.0, "reset_timeout": 300.0})

    del descriptor["capabilities"]
    with make_env("playground.autolife", endpoint="test") as env:
        obs, info = env.reset()
        assert obs["instruction"] is None
        assert not env.capabilities.terminal_evaluation
        assert info["success"] is None
        assert info["remote_reusable"] is False
        with pytest.raises(NotImplementedError, match="Free play"):
            env.evaluate_terminal(archived_task=task)


def test_frozen_replica_rejects_inconsistent_launch_and_reset_seeds():
    pytest.importorskip("pybullet")
    options = {"task": "composition", "task_id": "train_pair_00", "replica_index": 1}
    with make_env("playground.franka", **options) as env:
        _, original = env.reset()
        with pytest.raises(ValueError, match="frozen"):
            env.reset(seed=0)
        assert env.reset()[1]["seed"] == original["seed"]
    with pytest.raises(ValueError, match="frozen"):
        make_env("playground.franka", **options, seed=0)


def test_transfer_identity_tracks_direction_and_alias_invokes_configured_backend(monkeypatch):
    pytest.importorskip("pybullet")
    from functools import partial

    from alpha_gym.envs import register_playground_preset, reset_identity

    monkeypatch.setattr("alpha_gym.envs._PRESETS", {})
    transfer = partial(make_env, "playground.franka", task="block_transfer", direction="right_to_left")
    register_playground_preset("playground.franka", "deliver_to_left", transfer)
    with make_env("playground.franka", task="block_transfer") as env:
        forward = reset_identity(env.reset(seed=0)[1])
    with transfer() as env:
        reverse = reset_identity(env.reset(seed=0)[1])
        geometry = env.reset_task_geometry()
    assert forward != reverse
    assert reverse["direction"] == "right_to_left"
    assert reverse["object_name"] == geometry["object_name"]
    assert reverse["target_position"] == geometry["target_position"]

    class InterruptAtFirstTick(Exception):
        pass

    def stop_at_first_tick(command, parameters, apply):
        raise InterruptAtFirstTick

    with make_env("playground.franka", task="deliver_to_left") as env:
        env.reset(seed=0)
        assert env.capabilities.configured_transfer
        with pytest.raises(InterruptAtFirstTick):
            env.run_configured_transfer(stop_at_first_tick, lambda phase: None)
