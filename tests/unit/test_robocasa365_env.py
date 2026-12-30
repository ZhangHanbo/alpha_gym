import sys
from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym import list_instances, list_tasks, make_env, preflight
from alpha_gym.benchmarks.robocasa365 import adapter as wrapper
from alpha_gym.benchmarks.robocasa365 import dataset_horizon, kitchen_pairs, scenario_seed
from alpha_gym.core.contracts import StepUncertainError


class FakeKitchen:
    def __init__(self):
        sim = SimpleNamespace(
            data=SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2)),
            model=SimpleNamespace(body_pos=np.zeros(3), body_quat=np.ones(4), geom_size=np.ones(3)),
        )
        self.unwrapped = SimpleNamespace(
            env=SimpleNamespace(
                sim=sim, control_freq=20, layout_id=11, style_id=11, obj_instance_split="pretrain"
            )
        )
        self.unwrapped.observation_space = {
            "annotation.human.task_description": SimpleNamespace(max_length=256, characters="a.")
        }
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


@pytest.fixture
def kitchen(monkeypatch):
    kitchen = FakeKitchen()
    registry = SimpleNamespace(
        ATOMIC_TASK_DATASETS={"OpenDrawer": {"horizon": 750}},
        COMPOSITE_TASK_DATASETS={},
        TASK_SET_REGISTRY={"target50": ("OpenDrawer",)},
    )

    def gym_make(task, **options):
        kitchen.request = task, options
        return kitchen

    import_table = {
        "robocasa.utils.dataset_registry": registry,
        "robocasa": SimpleNamespace(),
        "robosuite": SimpleNamespace(),
        "mujoco": SimpleNamespace(__version__=wrapper.MUJOCO_VERSION),
        "gymnasium": SimpleNamespace(
            make=gym_make,
            spec=lambda task: task,
            spaces=SimpleNamespace(Box=SimpleNamespace, Text=SimpleNamespace),
            __version__="test",
        ),
        "robocasa.wrappers.gym_wrapper": SimpleNamespace(),
        "robocasa.models.fixtures.counter": SimpleNamespace(Counter=type("Counter", (), {})),
        "robocasa.utils.env_utils": SimpleNamespace(convert_action=lambda action: tuple(action)),
        "robosuite.utils.camera_utils": SimpleNamespace(
            get_real_depth_map=lambda _sim, depth: depth,
            get_camera_intrinsic_matrix=lambda *_args: np.eye(3),
            get_camera_extrinsic_matrix=lambda *_args: np.eye(4),
        ),
    }
    monkeypatch.setattr(wrapper, "import_module", import_table.__getitem__)
    monkeypatch.setattr(wrapper, "_checkout", lambda _module, revision, _requested: {"commit": revision})
    kitchen.registry = registry
    return kitchen


def test_preflight_checks_registry_but_never_creates_a_kitchen(kitchen):
    result = preflight("robocasa365/v1", task="OpenDrawer", split="pretrain", instance=0)
    assert result["checked"] == "native_case" and result["horizon"] == 750
    assert not hasattr(kitchen, "request")
    kitchen.registry.ATOMIC_TASK_DATASETS["OpenDrawer"]["horizon"] = 1
    with pytest.raises(ValueError, match="horizon"):
        preflight("robocasa365/v1", task="OpenDrawer", split="pretrain", instance=0)


def test_missing_assets_include_recovery_instructions(kitchen):
    def missing_assets(*, seed):
        raise ValueError("Probabilities contain NaN")

    kitchen.reset = missing_assets
    with make_env("robocasa365", task="OpenDrawer", split="pretrain") as env:
        with pytest.raises(RuntimeError, match="AIGen"):
            env.reset()


def test_robocasa365_uses_native_registry_codec_observations_and_score(kitchen):
    with make_env("benchmark.robocasa365", task="OpenDrawer", split="pretrain") as env:
        assert kitchen.request == ("robocasa/OpenDrawer", {"split": "pretrain", "camera_depths": True})
        assert kitchen.unwrapped.observation_space["state.base_position"].high == np.inf
        assert kitchen.unwrapped.observation_space["annotation.human.task_description"].charset == "a.-/"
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


def test_hard_reset_releases_only_the_previous_render_target(kitchen):
    events = []

    def renderer(name):
        return SimpleNamespace(
            gl_ctx=SimpleNamespace(make_current=lambda: events.append((name, "current"))),
            con=SimpleNamespace(free=lambda: events.append((name, "free"))),
        )

    original_reset = kitchen.reset
    sim = kitchen.unwrapped.env.sim
    sim._render_context_offscreen = renderer("old")
    active = renderer("active")

    def reset(*, seed):
        sim._render_context_offscreen = active
        return original_reset(seed=seed)

    kitchen.reset = reset
    wrapper.import_module("mujoco").mjr_getError = lambda: 0
    with make_env("robocasa365", task="OpenDrawer", split="pretrain") as env:
        env.reset()
        env.reset()
        assert events == [("old", "current"), ("old", "free"), ("active", "current")]
    assert events[3:] == [("active", "current"), ("active", "free")]
    assert kitchen.closed


def test_rgb_read_rejects_failed_framebuffer_even_after_unrelated_gl_flag(kitchen):
    errors = iter([0x0501, 0x0506, 0])
    wrapper.import_module("mujoco").mjr_getError = lambda: next(errors)
    kitchen.unwrapped.env.sim._render_context_offscreen = SimpleNamespace(
        gl_ctx=SimpleNamespace(make_current=lambda: None), con=SimpleNamespace(free=lambda: None)
    )
    env = wrapper.make(task="OpenDrawer", split="pretrain", camera_depths=False)
    try:
        with pytest.raises(RuntimeError, match="framebuffer"):
            env.reset(seed=11)
    finally:
        env.close()


@pytest.mark.parametrize("value", [-0.01, 1.01, np.nan, np.inf])
def test_invalid_depth_is_rejected_before_metric_conversion(kitchen, value):
    with make_env("robocasa365", task="OpenDrawer", split="pretrain") as env:
        env.reset()
        kitchen.raw[f"video.{wrapper._CAMERAS[-1]}_depth"][0, 0, 0] = value
        with pytest.raises(StepUncertainError, match="invalid depth buffer"):
            env.step([0] * 12)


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


def test_offline_catalog_keeps_dataset_and_exploration_tasks_separate(monkeypatch):
    monkeypatch.setattr(wrapper, "import_module", lambda name: pytest.fail(f"Imported {name}"))
    all_tasks = list_tasks("robocasa365")
    dataset = list_tasks("robocasa365/v1")
    assert len(set(all_tasks)) == len(all_tasks) == 365
    assert len(list_tasks("robocasa365", category="atomic")) == 65
    assert len(list_tasks("robocasa365", category="composite")) == 300
    assert len(set(dataset)) == len(dataset) == 317
    assert set(dataset) == set(list_tasks("benchmark.robocasa365", task_set="all_tasks"))
    assert set(dataset) == {task for task in all_tasks if dataset_horizon(task) is not None}
    target = set(list_tasks("robocasa365", task_set="target50"))
    pretrain = set(list_tasks("robocasa365", task_set="pretrain300"))
    assert len(target) == 50 and len(pretrain) == 300 and len(target & pretrain) == 34
    assert set(dataset) - target - pretrain == {"PlaceOnDishRack"}
    groups = [
        set(list_tasks("robocasa365", task_set=name))
        for name in ("atomic_seen", "composite_seen", "composite_unseen")
    ]
    assert [len(group) for group in groups] == [18, 16, 16]
    assert target == set.union(*groups)
    assert list_instances("robocasa365", task="AddToSoupPot") == []
    assert list_instances("robocasa365/v1", task="OpenDrawer", split="target") == list(range(50))
    with pytest.raises(ValueError, match="task set"):
        list_tasks("robocasa365", task_set="unknown")


def test_kitchen_pairs_apply_native_split_and_task_exclusions():
    assert kitchen_pairs("OpenDrawer", "target") == tuple((i, i) for i in range(1, 11))
    assert len(kitchen_pairs("OpenDrawer", "pretrain")) == 2500
    assert len(kitchen_pairs("AddIceCubes", "pretrain")) == 48 * 50
    assert all(i not in {21, 27} for i, _ in kitchen_pairs("AddIceCubes", "pretrain"))
    assert kitchen_pairs("PlaceOnDishRack", "target") == ((1, 1), (3, 3), (4, 4), (6, 6), (9, 9))
    for task in list_tasks("robocasa365"):
        for split in ("pretrain", "target"):
            assert kitchen_pairs(task, split)


def test_scenarios_have_stable_seeds_across_splits():
    assert scenario_seed("OpenDrawer", "pretrain", 0) == 3727359410
    assert scenario_seed("OpenDrawer", "pretrain", 49) == 2221886829
    assert scenario_seed("OpenDrawer", "target", 0) == 1866168366
    for invalid in (-1, 50, True, 1.0, "0"):
        with pytest.raises(ValueError, match="integer"):
            scenario_seed("OpenDrawer", "pretrain", invalid)
    with pytest.raises(ValueError, match="Exploration-only"):
        scenario_seed("AddToSoupPot", "target", 0)
    with pytest.raises(ValueError, match="split"):
        scenario_seed("OpenDrawer", "train", 0)
    with pytest.raises(ValueError, match="Unknown"):
        kitchen_pairs("Missing", "target")


@pytest.mark.parametrize(
    "task, split, options",
    [
        ("OpenDrawer", "target", {"layout_id": 1, "style_id": 2}),
        ("OpenDrawer", "target", {"layout_id": 1}),
        ("OpenDrawer", "pretrain", {"layout_id": 12, "style_id": 12, "instance": 0}),
        ("OpenDrawer", "target", {"layout_id": True, "style_id": 1}),
        ("AddIceCubes", "pretrain", {"layout_id": 21, "style_id": 30}),
        ("PlaceOnDishRack", "target", {"layout_id": 2, "style_id": 2}),
    ],
)
def test_bad_kitchens_rejected_before_runtime(task, split, options):
    with pytest.raises(ValueError, match="kitchen|layout_id"):
        wrapper.make(task=task, split=split, **options)


def test_frozen_case_rejects_seed_override_and_reports_actual_kitchen(kitchen):
    with make_env("robocasa365/v1", task="OpenDrawer", split="pretrain", instance=0) as env:
        _, info = env.reset()
        assert (info["instance"], info["seed"]) == (0, 3727359410)
        assert (info["layout_id"], info["style_id"]) == (11, 11)
        assert env.reset()[1]["reset_sha256"] == info["reset_sha256"]
        with pytest.raises(ValueError, match="seed"):
            env.reset(seed=123)


def test_custom_kitchen_pins_scene_and_preserves_object_split(kitchen):
    kitchen.unwrapped.env.style_id = 18
    kitchen.unwrapped.env._setup_model = lambda: None
    with make_env(
        "robocasa365", task="OpenDrawer", split="pretrain", layout_id=11, style_id=18, seed=29
    ) as env:
        assert kitchen.request == (
            "robocasa/OpenDrawer",
            {
                "split": None,
                "obj_instance_split": "pretrain",
                "layout_and_style_ids": [(11, 18)],
                "camera_depths": True,
            },
        )
        _, info = env.reset()
        assert info["seed"] == 29 and info["instance"] is None
        assert info["identity"]["counter_region_order"] == "offset_size/v1"
        kitchen.unwrapped.env.style_id = 12
        with pytest.raises(RuntimeError, match="kitchen"):
            env.reset()


def test_exploration_stops_at_diagnostic_cap_without_reporting_success(kitchen):
    kitchen.step = lambda action: (kitchen.raw, 0, False, False, {"success": False})
    with make_env("robocasa365", task="AddToSoupPot", split="pretrain", seed=0, cameras=()) as env:
        _, info = env.reset()
        assert info["exploration_only"] and info["horizon"] == 1000
        for index in range(1000):
            _, _, terminated, truncated, result = env.step([0] * 12)
            assert truncated == (index == 999)
            assert not terminated and not result["success"]
            assert result["exploration_only"]
