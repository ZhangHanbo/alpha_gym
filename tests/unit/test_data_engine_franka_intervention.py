"""The target and sham swaps preserve the composition task's physical and semantic contract."""

from collections import Counter

from alpha_gym.data_engine.cases.franka_intervention import scenes
from alpha_gym.data_engine.cases.franka_shift import proposal


def test_balanced_size_interventions():
    sides = Counter()
    for seed in range(20262000, 20262016):
        source = proposal(seed, shoulder_clearance=True)
        triplet = scenes(seed)
        assert list(triplet) == ["base", "swap", "sham"]
        assert triplet == scenes(seed)
        assert len({s.geometry_version for s in (source, *triplet.values())}) == 4
        largest, second = sorted(source.half_extents_m, reverse=True)[:2]
        color = source.legacy_colors[source.half_extents_m.index(largest)]
        base = triplet["base"]
        for name, scene in triplet.items():
            sizes = scene.half_extents_m
            assert sorted(sizes) == sorted(source.half_extents_m)
            assert scene.legacy_colors == source.legacy_colors
            assert scene.initial_sources == source.initial_sources
            assert scene.initial_yaws == source.initial_yaws
            assert scene.initial_positions == tuple(
                (x, y, sizes[i]) for i, (x, y, _) in enumerate(source.initial_positions)
            )
            for c in range(3):
                members = [i for i, value in enumerate(scene.legacy_colors) if value == c]
                order = sorted(members, key=sizes.__getitem__, reverse=True)
                assert [scene.semantic_object_ids[i] for i in order] == list(range(3 * c, 3 * c + 3))
            large, small = sizes.index(largest), sizes.index(second)
            side = 2 if bool(seed & 8) != (name == "swap") else 0
            assert scene.legacy_colors[large] == scene.legacy_colors[small] == color
            assert scene.initial_sources[large] == side and scene.initial_sources[small] == 2 - side
            sides[name, side] += 1
            if name != "base":
                changed = {i for i, size in enumerate(sizes) if size != base.half_extents_m[i]}
                target = color if name == "swap" else (color + 1) % 3
                assert {(scene.legacy_colors[i], scene.initial_sources[i]) for i in changed} == {
                    (target, 0),
                    (target, 2),
                }
    assert sides == {(name, side): 8 for name in ("base", "swap", "sham") for side in (0, 2)}
