"""A candidate pinch must track the physical rim, even with a tilted support."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from alpha_gym.data_engine.privileged.rim import Pinch, _extract, _transfer, rim_offset, samples


@pytest.mark.parametrize("tilt", [0.0, 0.25, -0.31])
def test_rim_rotation_and_height_come_from_the_bowl_frame(tilt):
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    points = np.column_stack([0.047 * np.cos(angles), 0.047 * np.sin(angles), np.full_like(angles, 0.034)])
    rotation = Rotation.from_euler("y", tilt).as_matrix()
    geoms = np.vstack([points, points * 0.46]) @ rotation.T
    offset = rim_offset(geoms, rotation, np.array([1.0, 0.0, 0.0]), Pinch(np.pi / 2))
    assert np.allclose(rotation.T @ offset, [0.044, 0.0, 0.029])
    assert rim_offset(geoms[:2], rotation, np.array([1.0, 0.0, 0.0]), Pinch(np.pi / 2)) is None
    assert rim_offset(geoms, rotation, rotation[:, 2], Pinch(0.0)) is None


@pytest.mark.parametrize("detour", [0, 0.065, -0.065])
def test_transfer_keeps_full_clearance_and_accounts_for_each_endpoint(detour):
    pick, release = np.array([0.14, -0.07, 0.92]), np.array([-0.26, -0.14, 0.98])
    path, steps = _transfer(pick, release, detour)
    assert len(steps) == len(path) + 5
    assert all(t > 0 for t in steps) and sum(steps) <= 220
    assert np.allclose(path[0][:2], pick[:2]) and np.allclose(path[-2][:2], release[:2])
    assert np.allclose(path[-1], release)
    assert all(p[2] >= release[2] + 0.116 - 1e-9 for p in path[:-1])
    if detour:
        assert len(path) == 4
        assert path[1][1] - (0.48 * pick[1] + 0.52 * release[1]) == pytest.approx(detour)
    else:
        assert len(path) == 3


def test_detours_follow_all_direct_grasps():
    offsets = [s.detour for s in samples()]
    assert set(offsets) == {0.0, -0.065, 0.065}
    assert offsets == sorted(offsets, key=abs)


@pytest.mark.parametrize("route", ["outward", "around_lip"])
def test_drawer_extraction_moves_off_the_shelf_before_final_descent(route):
    pick, target = np.array([0.06, -0.13, 1.1]), np.array([0.04, 0.04, 0.94])
    path, steps = _extract(pick, target, route)
    assert len(steps) == len(path) + 5 and sum(steps) <= 220
    assert path[0][1] > pick[1] and path[0][2] == path[1][2] > pick[2]
    assert np.linalg.norm(path[-1][:2] - target[:2]) <= 0.032
    if route == "around_lip":
        assert path[1][1] == path[2][1] > path[3][1]
        assert path[1][2] > path[2][2] > path[3][2]
    with pytest.raises(ValueError, match="Unknown extraction"):
        _extract(pick, target, "unknown")
