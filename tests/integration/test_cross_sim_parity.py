"""Cross-simulator parity: ONE SceneSpec, same seed, two engines.

The core promise of the scene architecture: entity names, seeded initial
placements (canonical-wxyz component-wise), and declarative projection
semantics are identical on ManiSkill and PyBullet. Physics AFTER the
initial state may differ (different solvers) — that is documented, not
asserted away.
"""

import numpy as np
import pytest

pytestmark = [pytest.mark.requires_maniskill, pytest.mark.slow]


@pytest.fixture(scope="module")
def spec():
    from alpha_gym.scenes import SceneSpec

    return SceneSpec.from_library("pick_cube")


@pytest.fixture(scope="module")
def pb(spec):
    pytest.importorskip("pybullet")
    from alpha_gym.simulations.embodiments import get as get_embodiment
    from alpha_gym.simulations.pybullet_backend import PyBulletBackend

    b = PyBulletBackend(embodiment=get_embodiment("franka"), scene_spec=spec,
                        max_episode_steps=120)
    yield b
    b.close()


@pytest.fixture(scope="module")
def ms(spec):
    pytest.importorskip("mani_skill")
    from alpha_gym.simulations.headless import enable_software_rendering_fallback

    enable_software_rendering_fallback()
    from alpha_gym.simulations.embodiments import get as get_embodiment
    from alpha_gym.simulations.maniskill_backend import ManiSkillBackend

    try:
        b = ManiSkillBackend(embodiment=get_embodiment("franka"), scene_spec=spec,
                             obs_mode="state", control_mode="pd_ee_delta_pose",
                             max_episode_steps=120)
    except RuntimeError as exc:
        if "device" in str(exc).lower() or "vulkan" in str(exc).lower():
            pytest.skip(f"no usable render device: {exc}")
        raise
    yield b
    b.close()


def test_capability_gate_passes_both(spec):
    from alpha_gym.scenes.support import assert_supported

    assert_supported(spec, "maniskill")
    assert_supported(spec, "pybullet")


def test_entity_name_parity(pb, ms):
    pb.reset(seed=0)
    ms.reset(seed=0)
    shared = {"cube", "goal", "table", "ground"}
    assert shared <= set(pb.entity_names())
    assert shared <= set(ms.entity_names())


def test_seeded_initial_pose_parity(pb, ms):
    for seed in (0, 42, 1000):
        pb.reset(seed=seed)
        ms.reset(seed=seed)
        for name in ("cube", "goal"):
            np.testing.assert_allclose(
                pb.get_entity_pose(name), ms.get_entity_pose(name),
                atol=1e-4, err_msg=f"{name} @ seed {seed}",
            )


def test_projection_semantic_parity(pb, ms):
    pb.reset(seed=7)
    ms.reset(seed=7)
    _, _, _, _, pb_info = pb.step(np.zeros(9, dtype=np.float32))
    _, _, _, _, ms_info = ms.step(np.zeros(7, dtype=np.float32))
    for key in ("cube_pose", "target_xy", "object_to_target_dist"):
        assert key in pb_info and key in ms_info, key
    # one settling step of different physics → loose-but-tight tolerance
    assert float(pb_info["object_to_target_dist"]) == pytest.approx(
        float(ms_info["object_to_target_dist"]), abs=5e-3)


def test_predicate_verdict_parity(pb, ms):
    from alpha_gym.benchmarks import success_registry

    extras = {"lift_threshold_m": 0.10, "target_xy_radius_m": 0.05}
    for backend, adim in ((pb, 9), (ms, 7)):
        backend.reset(seed=3)
        _, _, _, _, info = backend.step(np.zeros(adim, dtype=np.float32))
        assert success_registry.evaluate(
            "cube_lifted_to_target", {}, {**info, "success": True}, extras
        ) is False  # both engines: real geometry beats the poisoned flag
        backend.set_entity_pose("cube", backend.get_entity_pose("goal"))
        _, _, _, _, info = backend.step(np.zeros(adim, dtype=np.float32))
        assert success_registry.evaluate(
            "cube_lifted_to_target", {}, info, extras
        ) is True


def test_partnet_urdf_loads_in_pybullet():
    """PartNet-Mobility URDFs use OBJ meshes → PyBullet-loadable."""
    p = pytest.importorskip("pybullet")
    from pathlib import Path

    root = Path.home() / ".maniskill" / "data" / "partnet_mobility" / "dataset"
    if not root.exists():
        pytest.skip("partnet assets not downloaded")
    urdf = next(root.iterdir()) / "mobility.urdf"
    client = p.connect(p.DIRECT)
    try:
        body = p.loadURDF(str(urdf), useFixedBase=True, physicsClientId=client)
        assert p.getNumJoints(body, physicsClientId=client) > 0
    finally:
        p.disconnect(physicsClientId=client)
