"""Offline guarantees for the fixed 48-scene schedule. Robot visibility still requires rendering."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from alpha_gym.benchmarks.franka_dual_pnp.scene import SOURCE_Y
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene
from alpha_gym.data_engine.cases import example
from alpha_gym.data_engine.cases.franka_families import FAMILIES, scene
from alpha_gym.data_engine.cases.franka_intervention import scenes
from alpha_gym.data_engine.cases.franka_shift import clearance, proposal
from alpha_gym.data_engine.datasets.geometry import bottleneck
from alpha_gym.simulations.pybullet.config import DualFrankaConfig


def _xy(spec):
    return np.asarray(spec.initial_positions)[:, :2]


def _schedule():
    for i, family in enumerate(FAMILIES):
        for j in range(8):
            seed = 20264000 + (i * 8 + j) * 16 + (j % 2) * 8 + i
            yield family, scene(family, seed)


def test_schedule_keeps_legacy_semantics():
    assert FAMILIES == (
        "apex_far",
        "apex_near",
        "diagonal_rising",
        "diagonal_falling",
        "corner_left",
        "corner_right",
    )
    with pytest.raises(ValueError, match="Unknown"):
        scene("unassigned", 0)
    for family, spec in _schedule():
        source = make_composition_scene(spec.seed)
        assert spec == scene(family, spec.seed)
        assert (
            replace(
                spec, initial_positions=source.initial_positions, geometry_version=source.geometry_version
            )
            == source
        )
        assert np.array_equal(np.asarray(spec.initial_positions)[:, 2], source.half_extents_m)


def test_clearance_and_overhead_projection_allow_arbitrary_size_permutations():
    config = DualFrankaConfig()
    for _, spec in _schedule():
        xy = _xy(spec)
        half = max(spec.half_extents_m)
        clearance(replace(spec, half_extents_m=(half,) * 9), xy)
        for mount in (config.left_base_position, config.right_base_position):
            assert np.linalg.norm(xy - mount[:2], axis=1).min() >= 0.29

        # At any height, the projected centre lies between the footprint and
        # top-face centres. Enclose the whole projection in a table-plane disc.
        camera = spec.runtime_scene.to_scene_spec().cameras[0]
        assert camera.projection_model == "pinhole" and camera.eye[:2] == camera.target[:2]
        offset = xy - camera.eye[:2]
        scale = camera.eye[2] / (camera.eye[2] - 2 * half)
        centres = offset * (1 + scale) / 2
        radii = np.sqrt(2) * half * scale + np.linalg.norm(offset, axis=1) * (scale - 1) / 2
        for a, b in combinations(range(9), 2):
            assert np.linalg.norm(centres[a] - centres[b]) > radii[a] + radii[b]


def test_separation_from_previous_layouts_and_across_families():
    legacy = [_xy(make_composition_scene(example(i, j)["case"]["seed"])) for i in range(3) for j in range(50)]
    shifted = [
        _xy(proposal(seed, shoulder_clearance=clear))
        for seed in range(20261220, 20261228)
        for clear in (False, True)
    ]
    swaps = [_xy(s) for seed in range(20262000, 20262016) for s in scenes(seed).values()]
    scheduled = [(family, _xy(spec)) for family, spec in _schedule()]
    assert len(scheduled) == 48
    for _, xy in scheduled:
        assert min(bottleneck(xy, old) for old in legacy + shifted + swaps) > 0.05
        # The centre pad is unaffected by shoulder projection or size swaps.
        # The old mirrored triangles jitter by <14 mm around these two templates.
        centre = xy[np.abs(xy[:, 0]) < 0.14] - [0, SOURCE_Y]
        for x in (0.0785, -0.0785):
            assert bottleneck(centre, [[x, -0.097], [-x, 0], [x, 0.097]]) > 0.05 + 0.014
    for (family, left), (other, right) in combinations(scheduled, 2):
        distance = bottleneck(left, right)
        if family == other:
            assert distance <= np.sqrt(2) * 0.004
        else:
            assert distance > 0.05
            for x in (-0.39, 0.0, 0.39):
                assert (
                    bottleneck(left[np.abs(left[:, 0] - x) < 0.14], right[np.abs(right[:, 0] - x) < 0.14])
                    > 0.05
                )
