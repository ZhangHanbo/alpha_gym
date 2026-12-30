"""Private scene design stays disjoint from benchmark case generation."""

import numpy as np
import pytest

from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene
from alpha_gym.data_engine.cases.franka_shift import clearance, inspect_scene, proposal, reference, separation


def test_source_membership_and_semantics():
    refs = {}
    for seed in range(20261220, 20261223):
        scene = proposal(seed)
        assert scene == proposal(seed)
        original = make_composition_scene(seed)
        assert scene.sha256 != original.sha256
        for key, value in original.to_dict().items():
            if key not in {"geometry_version", "initial_positions"}:
                assert value == scene.to_dict()[key]
        xyz = np.array(scene.initial_positions)
        assert np.array_equal(xyz[:, 2], original.half_extents_m)
        clearance(scene, xyz)
        refs[f"old-{seed}"] = np.array(original.initial_positions)[:, :2]
        assert separation(xyz[:, :2], refs)["min_distance_m"] > 0.05
        refs[str(seed)] = xyz[:, :2]


def test_shift_refusals(tmp_path):
    with pytest.raises(ValueError, match="150-reset"):
        reference(tmp_path)
    scene = proposal(1)
    xyz = np.array(scene.initial_positions)
    with pytest.raises(ValueError, match="Within"):
        separation(xyz[:, :2], {"permuted": xyz[::-1, :2]})
    with pytest.raises(ValueError, match="Within"):
        separation([[0, 0]], {"boundary": [[0, 0.05]]})
    a, b, _ = np.flatnonzero(np.array(scene.initial_sources) == 0)
    xyz[a] = xyz[b]
    with pytest.raises(ValueError, match="clearance"):
        clearance(scene, xyz)
    xyz[a, 0] = 1
    with pytest.raises(ValueError, match="outside"):
        clearance(scene, xyz)


@pytest.mark.requires_pybullet
def test_native_static_reset_only():
    pytest.importorskip("pybullet")
    original = np.asarray(make_composition_scene(20261220).initial_positions)[:, :2]
    row = inspect_scene(0, 20261220, {"original": original})
    assert row["status"] == "static_witness"
    assert row["geometric_witnesses"] >= 1
    assert row["min_distance_m"] > 0.05


def test_v2_reachability_projection_preserves_semantics():
    from alpha_gym.simulations.pybullet.config import DualFrankaConfig

    cfg = DualFrankaConfig()
    for seed in range(20261220, 20261227):
        old = proposal(seed)
        new = proposal(seed, shoulder_clearance=True)
        assert new.semantic_object_ids == old.semantic_object_ids
        assert new.initial_sources == old.initial_sources
        xyz = np.array(new.initial_positions)
        assert np.array_equal(xyz[:, 1:], np.array(old.initial_positions)[:, 1:])
        for mount in (cfg.left_base_position, cfg.right_base_position):
            assert np.all(np.linalg.norm(xyz[:, :2] - mount[:2], axis=1) >= 0.29 - 1e-12)
