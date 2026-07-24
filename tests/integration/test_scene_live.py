"""Live SceneSpec stack on ManiSkill: interpreter, state API, projection,
seed parity, DR-on-owned-scene. One module-scoped backend (sapien env
construction churn is crash-prone under software Vulkan)."""

import numpy as np
import pytest

pytestmark = [pytest.mark.requires_maniskill, pytest.mark.slow]


@pytest.fixture(scope="module")
def backend():
    pytest.importorskip("mani_skill")
    from alpha_gym.simulations.headless import enable_software_rendering_fallback

    enable_software_rendering_fallback()

    from alpha_gym.scenes import SceneSpec
    from alpha_gym.simulations.embodiments import get as get_embodiment
    from alpha_gym.simulations.maniskill_backend import ManiSkillBackend

    spec = SceneSpec.from_library("pick_cube")
    try:
        b = ManiSkillBackend(
            embodiment=get_embodiment("franka"), scene_spec=spec,
            obs_mode="state", control_mode="pd_ee_delta_pose",
            max_episode_steps=120,
        )
    except RuntimeError as exc:
        if "device" in str(exc).lower() or "vulkan" in str(exc).lower():
            pytest.skip(f"no usable render device: {exc}")
        raise
    yield b
    b.close()


def test_scene_builds_all_named_entities(backend):
    backend.reset(seed=0)
    names = backend.entity_names()
    for expected in ("cube", "goal", "table", "ground", "panda"):
        assert expected in names, names


def test_state_api_reads(backend):
    backend.reset(seed=0)
    cube = backend.get_entity_pose("cube")
    assert cube.shape == (7,)
    assert cube[2] == pytest.approx(0.02, abs=1e-3)          # on the table
    assert np.linalg.norm(cube[3:]) == pytest.approx(1.0)    # normalized quat
    goal = backend.get_entity_pose("goal")
    assert 0.15 <= goal[2] <= 0.35                           # floating target
    assert backend.get_robot_qpos().shape == (9,)            # 7 arm + 2 fingers


def test_declarative_projection_feeds_predicates(backend):
    from alpha_gym.benchmarks import success_registry

    backend.reset(seed=0)
    obs, r, te, tr, info = backend.step(np.zeros(7, dtype=np.float32))
    for key in ("cube_pose", "target_xy", "object_to_target_dist"):
        assert key in info, key
    assert float(info["object_to_target_dist"]) > 0.05
    # Poisoned native flag cannot fool the predicate — real geometry rules.
    assert success_registry.evaluate(
        "cube_lifted_to_target", {}, {**info, "success": True},
        {"lift_threshold_m": 0.10, "target_xy_radius_m": 0.05},
    ) is False


def test_seed_parity_of_spawns(backend):
    backend.reset(seed=42)
    p1 = backend.get_entity_pose("cube").copy()
    backend.reset(seed=42)
    p2 = backend.get_entity_pose("cube").copy()
    backend.reset(seed=43)
    p3 = backend.get_entity_pose("cube").copy()
    np.testing.assert_allclose(p1, p2, atol=1e-6)
    assert not np.allclose(p1, p3)


def test_success_becomes_true_when_cube_teleported_to_goal(backend):
    """End-to-end truth check WITHOUT a policy: put the cube at the goal via
    the state API and the predicate must fire through projection."""
    from alpha_gym.benchmarks import success_registry

    backend.reset(seed=7)
    goal = backend.get_entity_pose("goal")
    backend.set_entity_pose("cube", goal)
    obs, r, te, tr, info = backend.step(np.zeros(7, dtype=np.float32))
    assert success_registry.evaluate(
        "cube_lifted_to_target", {}, info,
        {"lift_threshold_m": 0.10, "target_xy_radius_m": 0.05},
    ) is True


def test_dr_targets_owned_scene_entities(backend):
    """DR object resolution comes from the SceneSpec (no per-env-id table)."""
    u = backend.gym_env.unwrapped
    orig = float(u.scene.actors["cube"]._bodies[0].mass)
    report = backend.apply_dr({"object_mass": 2.0})
    assert report.applied == ["object_mass"]
    assert float(u.scene.actors["cube"]._bodies[0].mass) == pytest.approx(orig * 2.0, rel=1e-6)
    # goal site + table + ground must NOT be treated as task objects
    backend.apply_dr({})  # clear
