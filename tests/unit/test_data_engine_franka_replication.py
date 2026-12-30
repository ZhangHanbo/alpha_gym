"""Check prospective geometry only, without opening any learned or simulator outputs."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from alpha_gym.benchmarks.franka_dual_pnp.scene import SOURCE_X, SOURCE_Y
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene
from alpha_gym.data_engine.cases import example, franka_families
from alpha_gym.data_engine.cases.franka_intervention import scenes
from alpha_gym.data_engine.cases.franka_replication import FAMILIES, scene
from alpha_gym.data_engine.cases.franka_shift import clearance, proposal
from alpha_gym.data_engine.datasets.geometry import bottleneck
from alpha_gym.simulations.pybullet.config import DualFrankaConfig


def _xy(spec):
    return np.array(spec.initial_positions)[:, :2]


def _schedule():
    for i, name in enumerate(FAMILIES):
        for j in range(8):
            yield name, scene(name, 20266000 + 16 * (8 * i + j) + 8 * (j % 2) + i)


def test_replication_preserves_semantics_and_large_cube_clearance():
    assert FAMILIES == ("offset_spine", "upper_shelf")
    with pytest.raises(ValueError, match="Unknown"):
        scene("apex_far", 0)
    cfg = DualFrankaConfig()
    for family, spec in _schedule():
        original = make_composition_scene(spec.seed)
        assert spec == scene(family, spec.seed)
        assert spec.geometry_version.endswith(family)
        assert (
            replace(
                spec, geometry_version=original.geometry_version, initial_positions=original.initial_positions
            )
            == original
        )
        assert np.array_equal(np.array(spec.initial_positions)[:, 2], spec.half_extents_m)
        xy = _xy(spec)
        clearance(replace(spec, half_extents_m=(max(spec.half_extents_m),) * 9), xy)
        for mount in (cfg.left_base_position, cfg.right_base_position):
            assert np.linalg.norm(xy - mount[:2], axis=1).min() > 0.29


def _separate_pads(left, right):
    for x in SOURCE_X:
        assert bottleneck(left[np.abs(left[:, 0] - x) < 0.14], right[np.abs(right[:, 0] - x) < 0.14]) > 0.05


def test_replication_separation():
    original = [
        _xy(make_composition_scene(example(i, j)["case"]["seed"])) for i in range(3) for j in range(50)
    ]
    shifted = [
        _xy(proposal(s, shoulder_clearance=c)) for s in range(20261220, 20261228) for c in (False, True)
    ]
    swaps = [_xy(spec) for seed in range(20262000, 20262016) for spec in scenes(seed).values()]
    old = [
        _xy(franka_families.scene(family, 20264000 + 16 * (8 * i + j) + 8 * (j % 2) + i))
        for i, family in enumerate(franka_families.FAMILIES)
        for j in range(8)
    ]
    current = [(family, _xy(spec)) for family, spec in _schedule()]
    assert len(current) == 16
    for _, xy in current:
        assert min(bottleneck(xy, other) for other in original + shifted + swaps + old) > 0.05
        for earlier in old:
            _separate_pads(xy, earlier)
        # All v1/v2 centre-pad points stay within 14 mm of one of these mirror templates.
        middle = xy[np.abs(xy[:, 0]) < 0.14] - [0, SOURCE_Y]
        for x in (-0.0785, 0.0785):
            assert bottleneck(middle, [[x, -0.097], [-x, 0], [x, 0.097]]) > 0.05 + 0.014
    for (family, left), (other, right) in combinations(current, 2):
        if family == other:
            assert bottleneck(left, right) <= np.sqrt(2) * 0.004
        else:
            assert bottleneck(left, right) > 0.05
            _separate_pads(left, right)
