"""Check that two public views identify the intended dial and the fresh approach."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_burner as motion
from alpha_gym.data_engine.harness.adapters import kitchen_dials as layout
from alpha_gym.data_engine.harness.adapters import kitchen_knob_rgb as rgb
from alpha_gym.data_engine.harness.adapters import kitchen_knobs as depth
from alpha_gym.data_engine.rua.schema import _receipt


@pytest.mark.parametrize("height,spans,roles", [*layout.HORIZONTAL, *layout.WIDE])
def test_registration_uses_semantic_roles_and_both_ends(height, spans, roles):
    z = height if height > 0.2 else height + 0.024
    points = np.asarray([[0.24, 0.39 - d, z, 0.035] for d in spans])
    for i, role in enumerate(roles):
        pos = layout.register(points[::-1], role, horizontal=height > 0.2)
        if role == "-":
            assert pos is None
        else:
            np.testing.assert_allclose(pos, points[i])
    assert layout.register(points[:3], "front left", horizontal=height > 0.2) is None


@pytest.mark.parametrize("x,y", [(0.282, 0.16), (0.39, -0.426), (0.345, -0.042)])
def test_top_knobs_turn_about_the_vertical_axis(x, y):
    start = [x, y, 0.238]
    dx, dy = motion.translation(start)
    phases = list(motion.route([x - dx, y - dy, 0.238]))
    assert len(phases) + 3 == len(motion.PATH)
    align = next(p for p in phases if p.name == "align")
    approach = next(p for p in phases if p.name == "approach")
    assert align.pitch == 0 and approach.position[2] > align.position[2]
    assert align.position[:2] == approach.position[:2]
    assert np.allclose(np.sum(motion.displacements(dx, dy), axis=0), [dx, dy])
    for q in (start, align.position):
        _receipt(
            "robocasa365", dict(status="success", frame="robot_base", method="stereo_dial_v1", position=q), 0
        )


def test_approach_cannot_use_a_stale_or_twice_consumed_alignment(monkeypatch):
    start = np.array([0.26, -0.31, 0.243])
    dx, dy = motion.translation(start)
    expected = start - [dx, dy, 0.0]
    seen = []

    def read(obs, query, *, profile, expected):
        seen.append(expected)
        xyz = start if query == motion.ROW else expected
        return dict(status="success", position=xyz.tolist())

    monkeypatch.setattr(motion, "locate", read)
    ctx = SimpleNamespace(
        profile="robot_rgbd",
        obs={"instruction": "Turn on the rear right burner of the stove."},
        step=lambda a: None,
    )
    dial = motion.Dial()
    assert dial.read(ctx, motion.DIAL)["status"] == "uncertain"
    assert dial.read(ctx, motion.ROW)["status"] == "success"
    assert dial.move(ctx, dx=dx, dy=dy + 0.1, dyaw=0.0)["status"] == "refused"
    assert dial.move(ctx, dx=dx, dy=dy, dyaw=0.0)["status"] == "refused"
    dial.read(ctx, motion.ROW)
    assert dial.move(ctx, dx=dx, dy=dy, dyaw=0.0)["status"] == "success"
    assert dial.read(ctx, motion.DIAL)["status"] == "success"
    assert seen[0] is seen[1] is None
    np.testing.assert_allclose(seen[2], expected)
    assert dial.read(ctx, motion.DIAL)["status"] == "uncertain"


def _scores(center):
    x, y = np.meshgrid(np.arange(256), np.arange(256))
    for side in [1, -1]:
        u, v = rgb._project(center, side)
        yield (3 * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 6)).astype("f4")


def test_inconsistent_second_view_or_wrong_range_is_not_accepted():
    pos = np.array([0.55, -0.30, 0.153])
    left, right = _scores(pos + [0.013, 0, 0])
    np.testing.assert_allclose(rgb._aligned([left, right], pos), pos, atol=0.004)
    with pytest.raises(ValueError, match="inconsistent"):
        rgb._aligned([left, np.zeros_like(right)], pos)
    with pytest.raises(ValueError, match="inconsistent"):
        rgb._aligned([left, right], pos + [0.081, 0, 0])


def test_new_center_measurement_uses_both_eyes_and_the_full_row():
    z, spans, roles = layout.HORIZONTAL[4]
    scores = np.max([list(_scores(np.array([0.28, 0.21 - off, z]))) for off in spans], axis=0)
    center = rgb._row(scores, "center")
    assert abs(center[1]) < 0.006
    assert center[2] == pytest.approx(z + 0.006)


def test_reobserve_requires_a_protruding_control_close_to_the_prediction():
    center = np.array([0.55, -0.31, 0.151])
    x, y, z = np.meshgrid(
        np.linspace(-0.006, 0.009, 4), np.linspace(-0.021, 0.021, 5), np.linspace(-0.017, 0.027, 7)
    )
    patch = np.stack([x, y, z], axis=-1).reshape(-1, 3) + center
    np.testing.assert_allclose(depth._local(patch, center), center, atol=0.003)
    assert depth._local(patch + [0.10, 0, 0], center) is None
    assert depth._local(patch + [0, -0.09, 0], center) is None
    patch[:, 0] = center[0]
    assert depth._local(patch, center) is None
