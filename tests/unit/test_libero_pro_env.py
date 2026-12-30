import pickle
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from alpha_gym import catalog
from alpha_gym.envs import _libero_pro as libero_pro
from alpha_gym.envs import list_tasks, make_env

ENV_ID = "benchmark.libero_pro"
TASK = "libero_goal_swap/0"


class NativeEpisode:
    language_instruction = "Use the language in the BDDL file."

    def __init__(self):
        self.actions = []
        self.seeds = []
        self.states = []
        self.resets = 0
        self.closed = False
        self.success = False
        self.sim = SimpleNamespace(data=SimpleNamespace(time=0.0))

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.resets += 1
        self.success = False
        self.sim.data.time = 0.0

    def set_init_state(self, state):
        self.states.append(state.copy())
        state[:] = -1

    def step(self, action):
        self.actions.append(action.copy())
        self.sim.data.time += 0.05
        raw = {"robot0_joint_vel": np.zeros(7), "object_positions": np.ones(3)}
        return raw, 1.25, self.success, {"native": True}

    def check_success(self):
        return self.success

    def close(self):
        self.closed = True


@pytest.fixture
def backend(monkeypatch, tmp_path):
    bddl = tmp_path / "task.bddl"
    bddl.write_bytes(b"task")
    archive = tmp_path / "task.pruned_init"
    archive.write_bytes(b"archive")
    suite = SimpleNamespace(n_tasks=10, get_task_bddl_file_path=lambda index: bddl)
    native = NativeEpisode()
    construction = []
    loads = []
    frames = []

    def make_native(path, horizon):
        construction.append((path, horizon))
        return native

    def saved_state(path, instance):
        loads.append((path, instance))
        return np.array([0.25, 0.75])

    def render_frame(env, camera, width, height, depth):
        assert env is native
        frames.append((camera, width, height, depth))
        return {"rgb": np.zeros((height, width, 3), dtype=np.uint8)}

    monkeypatch.setattr(libero_pro, "_catalog", lambda: dict.fromkeys(libero_pro._HORIZONS, lambda: suite))
    monkeypatch.setattr(
        catalog,
        "task_entry",
        lambda name, task: {
            "label": NativeEpisode.language_instruction,
            "revision": libero_pro.REVISION,
            "robosuite_revision": libero_pro.ROBOSUITE_REVISION,
            "horizon": 300,
            "bddl_sha256": sha256(b"task").hexdigest(),
            "states_sha256": sha256(b"archive").hexdigest(),
        },
    )
    monkeypatch.setattr(libero_pro, "_state_path", lambda task_suite, index: archive)
    monkeypatch.setattr(libero_pro, "_make_native", make_native)
    monkeypatch.setattr(libero_pro, "_native_reset", lambda env: env.reset())
    monkeypatch.setattr(libero_pro, "_saved_state", saved_state)
    monkeypatch.setattr(libero_pro, "_render_frame", render_frame)
    return SimpleNamespace(
        native=native,
        suite=suite,
        bddl=bddl,
        archive=archive,
        construction=construction,
        loads=loads,
        frames=frames,
    )


def test_native_task_discovery_does_not_create_world_or_load_instances(backend):
    tasks = list_tasks(ENV_ID)
    assert len(tasks) == len(set(tasks)) == 160
    expected = [f"libero_goal_swap/{index}" for index in range(10)]
    assert list_tasks(ENV_ID, suite="libero_goal_swap") == expected
    assert not backend.construction and not backend.loads


def test_saved_state_decoder_only_accepts_native_numpy_tables(tmp_path):
    path = tmp_path / "initial.pruned_init"
    expected = np.arange(12, dtype=np.float64).reshape(3, 4)
    with ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(expected, protocol=4))
    np.testing.assert_array_equal(libero_pro._load_init_table(path), expected)

    with ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(set, protocol=4))
    with pytest.raises(pickle.UnpicklingError, match="Unexpected LIBERO-Pro saved-state type"):
        libero_pro._load_init_table(path)


def test_saved_instance_seed_and_native_actions_are_independent(backend):
    native = backend.native
    with make_env(ENV_ID, task=TASK, instance=3) as env:
        observation, info = env.reset(seed=51)
        assert backend.construction == [(backend.bddl, 300)]
        assert backend.loads == [(backend.archive, 3)]
        assert info["control_step"] == 0
        assert info["seed"] == 51 and info["instance"] == 3
        assert (
            info["libero_revision"] == libero_pro.REVISION
            and info["robosuite_revision"] == libero_pro.ROBOSUITE_REVISION
        )
        assert info["init_mode"] == "saved" and info["success"] is False
        assert observation["instruction"] == native.language_instruction
        assert observation["cameras"] == {} and not backend.frames
        assert set(observation["proprioception"]) == {"robot0_joint_vel"}
        np.testing.assert_array_equal(native.actions, np.zeros((5, 7)))

        action = np.array([0.1, 0.2, -0.1, 0.4, 0.0, 0.0, -1.0])
        _, reward, terminated, truncated, info = env.step(action)
        assert reward == 1.25 and not terminated and not truncated
        assert info["native"] and info["control_step"] == 1
        assert info["sim_time"] == pytest.approx(0.05)
        np.testing.assert_array_equal(native.actions[-1], action)

        env.reset(seed=52)
        assert native.resets == 2 and native.seeds == [51, 52]
        np.testing.assert_array_equal(native.states, [[0.25, 0.75], [0.25, 0.75]])
        assert len(backend.loads) == 1
    assert native.closed


@pytest.mark.parametrize(
    ("options", "has_sites", "rebuild"),
    [
        ({"instance": 3}, True, False),
        ({"init_mode": "seeded"}, True, True),
        ({"init_mode": "seeded"}, False, False),
    ],
)
def test_only_seeded_site_relative_placements_rebuild_fixtures(backend, options, has_sites, rebuild):
    backend.native.env = SimpleNamespace(
        hard_reset=False,
        conditional_placement_initializer=SimpleNamespace(samplers={"site": object()} if has_sites else {}),
    )
    with make_env(ENV_ID, task=TASK, **options) as env:
        env.reset(seed=21)
        assert backend.native.env.hard_reset is rebuild


def test_seeded_mode_and_optional_cameras_use_one_frame_per_tick(backend):
    frame_options = ("robot0_eye_in_hand", 64, 48, True)
    with make_env(
        ENV_ID,
        task=TASK,
        init_mode="seeded",
        cameras=("robot0_eye_in_hand",),
        camera_width=64,
        camera_height=48,
        camera_depths=True,
    ) as env:
        observation, info = env.reset(seed=1)
        assert not env.capabilities.viewer_camera
        backend.native.sim.model = SimpleNamespace(camera_names=("birdview",))
        assert env.capabilities.viewer_camera
        assert not backend.loads and not backend.native.states
        assert info["init_mode"] == "seeded" and info["instance"] is None
        assert set(observation["cameras"]) == {"robot0_eye_in_hand"}
        assert backend.frames == [frame_options]
        env.render("robot0_eye_in_hand")
        assert backend.frames == [frame_options]
        assert env.render()["rgb"].shape == (48, 64, 3)
        env.step(np.zeros(7))
        assert backend.frames == [frame_options, ("agentview", 64, 48, True), frame_options]


@pytest.mark.parametrize("success", [False, True])
def test_native_success_takes_precedence_on_last_allowed_step(backend, success):
    with make_env(ENV_ID, task=TASK, instance=0, cameras=()) as env:
        _, info = env.reset()
        action = np.zeros(7)
        for _ in range(info["horizon"] - 1):
            _, _, terminated, truncated, _ = env.step(action)
            assert not terminated and not truncated
        backend.native.success = success
        _, _, terminated, truncated, info = env.step(action)
        assert (terminated, truncated, info["success"]) == (success, not success, success)
        assert info["control_step"] == 300


@pytest.mark.parametrize(
    ("task", "options", "message"),
    [
        ("libero_spatial/0", {"instance": 0}, "Unknown LIBERO-Pro task"),
        ("libero_goal_swap/00", {"instance": 0}, "Unknown LIBERO-Pro task"),
        ("libero_goal_swap/10", {"instance": 0}, "Suite indices"),
        (TASK, {}, "explicit nonnegative integer instance"),
        (TASK, {"init_mode": "seeded", "instance": 0}, "cannot select a saved instance"),
        (TASK, {"instance": 0, "cameras": ["not-a-camera"]}, "distinct choices"),
    ],
)
def test_invalid_cases_fail_before_building_the_native_world(backend, task, options, message):
    with pytest.raises(ValueError, match=message):
        make_env(ENV_ID, task=task, **options)
    assert not backend.construction


@pytest.mark.parametrize("asset,match", [("bddl", "bddl_sha256"), ("archive", "states_sha256")])
def test_reject_changed_inputs_before_loading_world_or_state(backend, asset, match):
    getattr(backend, asset).write_bytes(b"modified")
    with pytest.raises(ValueError, match=match):
        libero_pro.preflight(task=TASK, instance=0)
    assert not backend.construction and not backend.loads


def test_native_instruction_drift_closes_unpublished_case(backend):
    backend.native.language_instruction = "Different task"
    with pytest.raises(ValueError, match="instruction differs"):
        make_env(ENV_ID, task=TASK, instance=0)
    assert backend.native.closed


def test_catalog_uses_perturbed_goal_instead_of_filename(backend):
    tasks = libero_pro._task_descriptions()
    assert tasks["libero_goal_task/0"] == "open the bottom drawer of the cabinet"
    assert tasks["libero_goal_swap/0"] == "open the middle layer of the drawer"
    assert tasks["libero_object_task/0"] == "pick the cream cheese and place it in the basket"
    assert "libero_object_object/9" in tasks and "libero_10_lan/0" in tasks
    assert not backend.construction and not backend.loads
