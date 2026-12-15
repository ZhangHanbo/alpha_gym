import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym import list_tasks, make_env
from alpha_gym.envs import _robocasa365 as wrapper


class FakeKitchen:
    def __init__(self):
        sim = SimpleNamespace(
            data=SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2)),
            model=SimpleNamespace(body_pos=np.zeros(3), body_quat=np.ones(4), geom_size=np.ones(3)),
        )
        self.unwrapped = SimpleNamespace(env=SimpleNamespace(sim=sim, control_freq=20))
        self.actions = []
        self.closed = False

    def reset(self, *, seed):
        self.unwrapped.env.sim.data.qpos[0] = seed
        raw = {f"state.{key}": np.zeros(2) for key in wrapper._PROPRIO}
        raw["annotation.human.task_description"] = "Open the drawer."
        raw.update({f"video.{name}": np.zeros((2, 2, 3), dtype=np.uint8) for name in wrapper._CAMERAS})
        raw.update({f"video.{name}_depth": np.ones((2, 2, 1)) for name in wrapper._CAMERAS})
        self.raw = raw
        self.actions.clear()
        return raw, {}

    def step(self, action):
        self.actions.append(action)
        return self.raw, 0.25, False, False, {"success": len(self.actions) == 2}

    def close(self):
        self.closed = True


def test_robocasa365_uses_native_registry_codec_observations_and_score(monkeypatch):
    kitchen = FakeKitchen()
    registry = SimpleNamespace(
        ATOMIC_TASK_DATASETS={"OpenDrawer": {"horizon": 2}},
        COMPOSITE_TASK_DATASETS={},
        TASK_SET_REGISTRY={"target50": ("OpenDrawer",)},
    )

    def gym_make(task, *, split, camera_depths):
        assert (task, split, camera_depths) == ("robocasa/OpenDrawer", "pretrain", True)
        return kitchen

    import_table = {
        "robocasa.utils.dataset_registry": registry,
        "robocasa": SimpleNamespace(),
        "robosuite": SimpleNamespace(),
        "mujoco": SimpleNamespace(__version__=wrapper.MUJOCO_VERSION),
        "gymnasium": SimpleNamespace(make=gym_make, __version__="test"),
        "robocasa.wrappers.gym_wrapper": SimpleNamespace(),
        "robocasa.utils.env_utils": SimpleNamespace(convert_action=lambda action: tuple(action)),
        "robosuite.utils.camera_utils": SimpleNamespace(
            get_real_depth_map=lambda _sim, depth: depth,
            get_camera_intrinsic_matrix=lambda *_args: np.eye(3),
            get_camera_extrinsic_matrix=lambda *_args: np.eye(4),
        ),
    }
    monkeypatch.setattr(wrapper, "import_module", import_table.__getitem__)
    monkeypatch.setattr(wrapper, "_checkout", lambda _module, revision, _requested: {"commit": revision})
    assert list_tasks("benchmark.robocasa365", task_set="target50") == ["OpenDrawer"]

    with make_env("benchmark.robocasa365", task="OpenDrawer", split="pretrain") as env:
        assert env.action_spec.shape == (12,)
        observation, info = env.reset(seed=11)
        assert env.capabilities.robot_state and env.capabilities.mobile_control
        assert env.capabilities.navigation_frames
        _, replay_reset = env.reset(seed=11)
        assert info["reset_sha256"] == replay_reset["reset_sha256"]
        assert observation["instruction"] == "Open the drawer."
        assert set(observation["proprioception"]) == set(wrapper._PROPRIO)
        frame = env.render()
        assert frame["frame"] == "world" and frame["depth_valid"].all()
        with pytest.raises(ValueError, match="outside"):
            env.step([2] * 12)
        assert not kitchen.actions
        _, reward, terminated, truncated, result = env.step([0] * 12)
        assert (reward, terminated, truncated, result["success"], result["control_step"]) == (
            0.25,
            False,
            False,
            False,
            1,
        )
        _, _, terminated, truncated, result = env.step([0] * 12)
        assert (terminated, truncated, result["success"], result["control_step"]) == (True, False, True, 2)
        assert kitchen.actions == [(0,) * 12, (0,) * 12]
    assert kitchen.closed


def test_robocasa365_mobile_control_encodes_measured_frames_and_holds_gripper():
    kitchen = FakeKitchen()
    root = kitchen.unwrapped.env
    arm = SimpleNamespace(
        output_min=np.full(6, -0.25),
        output_max=np.full(6, 0.25),
        input_min=-1,
        input_max=1,
    )
    base = SimpleNamespace(
        init_ori=np.eye(3),
        get_base_pose=lambda: (np.zeros(3), np.eye(3)),
        qvel_index=[0, 1, 2],
    )
    torso = SimpleNamespace(
        output_min=np.array([-0.05]),
        output_max=np.array([0.05]),
        input_min=-1,
        input_max=1,
    )
    root.robots = [
        SimpleNamespace(
            composite_controller=SimpleNamespace(
                part_controllers={"right": arm, "base": base, "torso": torso}
            ),
            eef_site_id={"right": 0},
            robot_model=SimpleNamespace(base=SimpleNamespace(correct_naming=lambda name: f"base_{name}")),
        )
    ]
    root.sim.data.get_body_xpos = {"base_wheeled_base": np.array([1.0, 1.8, 0.192])}.__getitem__
    root.sim.data.site_xpos = np.array([[1, 2.4, 0.9]])
    root.sim.data.site_xmat = np.array([[0, -1, 0, 1, 0, 0, 0, 0, 1]])
    names = {f"base_actuator_mobile_{axis}": index for index, axis in enumerate(("forward", "side", "yaw"))}
    root.sim.model.actuator_name2id = names.__getitem__
    root.sim.model.dof_frictionloss = np.full(3, 250.0)
    root.sim.model.actuator_gainprm = np.array([[1000], [1000], [1500]])
    root.sim.model.actuator_ctrlrange = np.array([[-1, 1], [-1, 1], [-1.5, 1.5]])
    root.sim.model.joint_name2id = {"base_joint_torso_height": 0}.__getitem__
    root.sim.model.jnt_qposadr = [1]
    wrapper_env = wrapper._RoboCasa365(
        kitchen,
        codec=lambda action: tuple(action),
        camera_utils=None,
        cameras=(),
        depth=False,
        horizon=2,
        split="pretrain",
        identity={},
    )
    wrapper_env.reset(seed=1)
    assert not wrapper_env.capabilities.navigation_frames
    root.sim.data.qpos[1] = 0.16
    kitchen.raw.update(
        {
            "state.base_position": np.array([1.0, 2.0, 0.8]),
            "state.base_rotation": np.array([0, 0, 2**-0.5, 2**-0.5]),
            "state.end_effector_position_relative": np.array([0.4, 0, 0.1]),
            "state.end_effector_rotation_relative": np.array([0, 0, 0, 1.0]),
            "state.gripper_qpos": np.array([0.032, -0.032]),
        }
    )
    assert wrapper_env.mobile_control_spec["arms"] == {"right": {"open_width_m": 0.08}}
    assert wrapper_env.mobile_control_spec["torso"] == {"lower_m": 0.0, "upper_m": 0.34, "step_m": 0.025}
    assert wrapper_env.robot_state("torso") == {"height_m": 0.16, "frame": "base"}
    np.testing.assert_allclose(wrapper_env.robot_state("base")["position"], [1, 1.8, 0])
    assert wrapper_env.robot_state("base")["yaw_rad"] == pytest.approx(np.pi / 2)
    arm_state = wrapper_env.robot_state("right")
    np.testing.assert_allclose(arm_state["ee_pose_wxyz"], [1.0, 2.4, 0.9, 2**-0.5, 0, 0, 2**-0.5])
    assert arm_state["gripper_width_m"] == pytest.approx(0.064)

    command = wrapper_env.encode_mobile_action(
        arm="right",
        translation_m=[0, 0.01, 0],
        gripper_widths={"right": 0},
    )
    np.testing.assert_allclose(command, [0.04, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0], atol=1e-7)
    assert not kitchen.actions
    wrapper_env.step(command)
    command = wrapper_env.encode_mobile_action(base_delta=[0.012, 0, -0.02])
    np.testing.assert_allclose(command, [0, 0, 0, 0, 0, 0, 1, 0.49, 0, -(0.4 + 250 / 1500) / 1.5, 0, 1])
    assert len(kitchen.actions) == 1
    with pytest.raises(ValueError, match="per-tick limit"):
        wrapper_env.encode_mobile_action(base_delta=[0.02, 0, 0])
    np.testing.assert_allclose(wrapper_env.encode_mobile_action(torso_delta_m=0.02)[[6, 10, 11]], [1, 0.4, 0])
    with pytest.raises(ValueError, match="torso delta"):
        wrapper_env.encode_mobile_action(torso_delta_m=0.05)
    assert wrapper_env.encode_mobile_action()[6] == 1


def test_robocasa_navigation_ranges_are_lazy_with_private_self_hits_masked(monkeypatch):
    kitchen = FakeKitchen()
    native = kitchen.unwrapped.env
    native.robots = [
        SimpleNamespace(
            robot_model=SimpleNamespace(base=SimpleNamespace(correct_naming=lambda name: f"base_{name}")),
        )
    ]
    native.sim.data._data = object()
    model = native.sim.model
    model._model = object()
    model.nbody = 4
    model.body_name2id = {"base_base": 1}.__getitem__
    model.body_parentid = np.array([0, 0, 1, 0])
    model.geom_bodyid = np.array([1, 2, 3])
    measurements = []

    def raycast(_model, _data, origin, vectors, _groups, _static, _exclude, hits, distance, count, _cutoff):
        measurements.append(origin.copy())
        np.testing.assert_allclose(np.linalg.norm(vectors.reshape(count, 3), axis=1), 1.0)
        hits[:], distance[:] = -1, -1.0
        hits[::2], distance[::2] = 2, 0.50
        hits[1::4], distance[1::4] = 1, 0.02

    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(mj_multiRay=raycast))
    env = wrapper._RoboCasa365(
        kitchen,
        codec=lambda action: tuple(action),
        camera_utils=None,
        cameras=(),
        depth=True,
        horizon=2,
        split="pretrain",
        identity={},
    )
    env.robot_state = lambda _name: {"position": [1.0, 2.0, 0.0], "yaw_rad": 0.0}
    observation, _ = env.reset(seed=1)
    assert observation["cameras"] == {} and measurements == []
    frames = env.navigation_frames()
    assert set(frames) == {"navigation_front", "navigation_left", "navigation_back", "navigation_right"}
    front = frames["navigation_front"]
    assert set(front) == {"depth", "depth_valid", "intrinsics", "extrinsics", "frame"}
    assert front["frame"] == "world" and front["depth"].shape == (64, 64)
    assert front["depth_valid"].sum() == 2048
    assert np.array_equal(np.isfinite(front["depth"]), front["depth_valid"])
    np.testing.assert_allclose(front["extrinsics"][:3, 3], [1.35, 2.0, 0.38])
    front["depth"][:] = 0
    assert env.navigation_frames()["navigation_front"]["depth"][0, 0] > 0
    assert len(measurements) == 4 and kitchen.actions == []
    env.step(np.zeros(12))
    env.navigation_frames()
    assert len(measurements) == 8
