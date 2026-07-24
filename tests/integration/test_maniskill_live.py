"""Live ManiSkill tests: state projection + domain randomization + horizon.

One MODULE-scoped, state-obs backend serves every test:
- repeated sapien env construction/teardown in a single process is
  crash-prone under software Vulkan (lavapipe), and camera sensors do not
  survive lavapipe at all — so this module uses ``obs_mode="state"`` and a
  single construction. Camera-dependent DR behavior (rgb/depth noise) is
  covered by unit tests on the post-processing math; the sensor plumbing
  runs on GPU-Vulkan machines through the same code path.
- the DR design (spec replacement + originals cache) makes a shared scene
  safe; only the mass test must observe the pristine scene first, hence it
  is defined before the other DR tests.

Each DR test encodes one audited failure mode: multiplicative compounding
across resets, scene-shared PhysX material leaks, table re-placement wiping
table_height, and silently dropped skips.
"""

import numpy as np
import pytest

pytestmark = [pytest.mark.requires_maniskill, pytest.mark.slow]


@pytest.fixture(scope="module")
def backend(maniskill_backend_factory):
    from alpha_gym.scenes import SceneSpec

    # Owned pick_cube scene (the benchmark path) — env_id delegation is gone.
    b = maniskill_backend_factory(
        "AlphaGymScene-v1", scene_spec=SceneSpec.from_library("pick_cube")
    )
    yield b
    b.close()


# ── state projection ─────────────────────────────────────────────────────────


def test_info_carries_projected_keys(backend):
    backend.reset(seed=0)
    obs, reward, term, trunc, info = backend.step(np.zeros(7, dtype=np.float32))
    for key in ("cube_pose", "target_xy", "object_to_target_dist"):
        assert key in info, key
    assert np.asarray(info["cube_pose"]).shape == (3,)
    assert np.isfinite(float(info["object_to_target_dist"]))
    assert float(info["object_to_target_dist"]) > 0.0


def test_predicate_uses_real_path_not_fallback(backend):
    from alpha_gym.benchmarks import success_registry

    backend.reset(seed=0)
    obs, reward, term, trunc, info = backend.step(np.zeros(7, dtype=np.float32))
    # Poison the native flag: if the predicate were still falling back to
    # info["success"], this would return True. The real geometric check must
    # say False at spawn (cube on the table, far from the lift target).
    info = dict(info)
    info["success"] = True
    assert success_registry.evaluate(
        "cube_lifted_to_target", {}, info,
        {"lift_threshold_m": 0.05, "target_xy_radius_m": 0.05},
    ) is False


def test_horizon_forwarded_to_env(backend):
    # PickCube registers max_episode_steps=50; the backend was built with
    # 120 — truncation must NOT fire at the registered default.
    backend.reset(seed=1)
    action = np.zeros(7, dtype=np.float32)
    for step in range(60):
        obs, reward, term, trunc, info = backend.step(action)
        assert not bool(np.asarray(trunc).reshape(-1)[0]), f"truncated at step {step}"


# ── domain randomization ─────────────────────────────────────────────────────


def _cube_mass(b) -> float:
    return float(b.gym_env.unwrapped.scene.actors["cube"]._bodies[0].mass)


def test_mass_idempotent_across_resets(backend):
    orig = _cube_mass(backend)
    report = backend.apply_dr({"object_mass": 1.5})
    assert report.applied == ["object_mass"]
    once = _cube_mass(backend)
    assert once == pytest.approx(orig * 1.5, rel=1e-6)
    backend.reset(seed=1)
    backend.reset(seed=2)
    assert _cube_mass(backend) == pytest.approx(once, rel=1e-9), "compounded!"


def test_friction_does_not_leak_to_ground(backend):
    u = backend.gym_env.unwrapped
    ground_shape = u.scene.actors["ground"]._bodies[0].get_collision_shapes()[0]
    ground_before = float(ground_shape.get_physical_material().static_friction)
    backend.apply_dr({"object_friction": 0.5})
    cube_shape = u.scene.actors["cube"]._bodies[0].get_collision_shapes()[0]
    cube_after = float(cube_shape.get_physical_material().static_friction)
    ground_after = float(
        u.scene.actors["ground"]._bodies[0].get_collision_shapes()[0]
        .get_physical_material().static_friction
    )
    assert cube_after < ground_before  # cube actually changed
    assert ground_after == pytest.approx(ground_before, abs=1e-9)


def test_table_height_survives_reset(backend):
    u = backend.gym_env.unwrapped
    backend.apply_dr({})  # clear active axes, then measure nominal post-reset
    backend.reset(seed=3)
    z0 = float(u.scene.actors["table"].pose.sp.p[2])
    backend.apply_dr({"table_height": -0.03})
    backend.reset(seed=4)
    z1 = float(u.scene.actors["table"].pose.sp.p[2])
    assert (z1 - z0) == pytest.approx(-0.03, abs=1e-6)


def test_multi_axis_report(backend):
    report = backend.apply_dr(
        {
            "lighting_intensity": 0.5,
            "object_color": (0.9, 0.1, 0.1),
            "object_size": 0.8,
            "distractor_count": 3,
        }
    )
    assert "lighting_intensity" in report.applied
    assert "object_color" in report.applied
    assert "distractor_count" in report.applied
    skipped_axes = [axis for axis, _ in report.skipped]
    assert skipped_axes == ["object_size"]


def test_distractors_spawn_and_clear(backend):
    u = backend.gym_env.unwrapped
    backend.apply_dr({"distractor_count": 4})
    names = set(u.scene.actors)
    assert sum(n.startswith("__dr_distractor") for n in names) == 4
    backend.apply_dr({"distractor_count": 0})
    names = set(u.scene.actors)
    assert sum(n.startswith("__dr_distractor") for n in names) == 0
