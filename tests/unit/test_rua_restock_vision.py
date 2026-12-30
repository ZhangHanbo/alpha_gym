"""Public restocking recovery must be driven by current camera and hand evidence."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_packing as pack
from alpha_gym.data_engine.harness.adapters import kitchen_rgb as rgb
from alpha_gym.data_engine.harness.adapters.restock_order import ORDER
from alpha_gym.data_engine.rua.context import annotate

JARS = [np.array([x, 0.0, 0.308]) for x in (0.24, 0.35, 0.46)]
VIEW = [0.295, 0.206, 0.538]


def overhead(hand=VIEW):
    pytest.importorskip("scipy.spatial.transform")
    return dict(
        cameras={"robot0_eye_in_hand": dict(rgb=np.zeros((256, 256, 3), dtype=np.uint8))},
        proprioception=dict(
            end_effector_position_relative=hand,
            end_effector_rotation_relative=[1, 0, 0, 0],
        ),
    )


def raster(obs, height):
    # Independent pinhole model for the face-down fixture used in this test.
    px, py, pz = obs["proprioception"]["end_effector_position_relative"]
    scale = (pz + 0.097 - height) / 166.81285
    v, u = np.mgrid[0:256, 0:256]
    return px + 0.05 - (v - 127.5) * scale, py - (u - 127.5) * scale


def board():
    obs = overhead()
    x, y = raster(obs, 0.279)
    img = obs["cameras"]["robot0_eye_in_hand"]["rgb"]
    for j, colors in enumerate(((1, 2, 4), (5, 6, 3), (7, 7, 7))):
        for i, color in enumerate(colors):
            pad = (abs(x - (0.24 + i * 0.11)) < 0.037) & (abs(y - (0.11 + j * 0.11)) < 0.037)
            img[pad] = [235 if color & bit else 60 for bit in (1, 2, 4)]
    return obs


def unclear():
    raise ValueError("ambiguous_station_purple")


def test_missing_station_requires_a_measured_change_of_view_and_all_nine_marks():
    mapping = pack.PackingMap()
    initial = overhead([0.26, -0.02, 0.56])
    hint = mapping._layout(initial, JARS, unclear)
    assert hint["status"] == "uncertain" and not mapping.places
    np.testing.assert_allclose(hint["viewpoint"], VIEW)
    with pytest.raises(ValueError, match="scan_pose_not_reached"):
        mapping._layout(initial, JARS, unclear)
    with pytest.raises(ValueError, match="ambiguous_station"):
        mapping._layout(overhead(), JARS, unclear)
    assert not mapping.places
    result = mapping._layout(board(), JARS, unclear)
    assert result["method"] == "wrist" and len(result["stations"]) == 12
    np.testing.assert_allclose(result["stations"]["purple"], [0.24, 0.22, 0.279], atol=0.003)
    np.testing.assert_allclose(result["stations"]["far"], [0.46, 0.33, 0.279], atol=0.003)


@pytest.mark.parametrize("jars", [JARS[:2], [*JARS[:2], JARS[1]], [JARS[0] + [0, 0.09, 0], *JARS[1:]]])
def test_unresolved_or_inconsistent_supply_row_cannot_authorize_motion(jars):
    mapping = pack.PackingMap()
    with pytest.raises(ValueError):
        mapping._layout(overhead(), jars, unclear)
    assert mapping.scan is None and not mapping.places


@pytest.mark.parametrize("shape", ["missing", "tilted", "ring", "small", "multiple", "lid"])
def test_lid_fallback_requires_distinct_observed_support(monkeypatch, shape):
    mapping = pack.PackingMap()
    center = np.array([0.35, 0.206, 0.279])
    mapping.places["cyan"] = center
    obs = overhead([0.35, 0.206, 0.38])
    x, y = raster(obs, 0.339)
    radius = np.hypot(x - center[0], y - center[1])
    mask = radius < (0.010 if shape == "small" else 0.021)
    if shape == "ring":
        mask &= radius > 0.014
    obs["cameras"]["robot0_eye_in_hand"]["rgb"][mask] = [255, 109, 16]
    if shape == "tilted":
        obs["proprioception"]["end_effector_rotation_relative"] = [0, 0, 0, 1]
    if shape == "missing":
        obs["cameras"] = {}
    monkeypatch.setattr(rgb, "images", lambda cameras: [])
    monkeypatch.setattr(
        rgb, "jars", lambda views: [center, center + [0.02, 0, 0]] if shape == "multiple" else []
    )
    result = mapping.locate(obs, "cyan")
    if shape != "lid":
        assert result["status"] == "uncertain" and "position" not in result
    else:
        assert result["method"] == "wrist"
        np.testing.assert_allclose(result["position"], [0.35, 0.206, 0.308], atol=0.001)


@pytest.mark.parametrize("move_status", ["failed", "success"])
def test_scan_budget_and_causal_annotation(move_status):
    calls = []
    hint = dict(status="uncertain", reason="ambiguous_station_purple", viewpoint=VIEW)

    def call(tool, **arguments):
        calls.append(dict(tool=tool, arguments=arguments))
        if tool == "locate":
            return hint
        assert tool == "move_to_pose" and arguments["position"] == VIEW
        return dict(status=move_status)

    value = pack.pack(SimpleNamespace(call=call))
    assert value == ("uncertain" if move_status == "success" else "failed")
    assert [c["tool"] for c in calls] == ["locate", "move_to_pose"] + (
        ["locate"] if move_status == "success" else []
    )
    label = annotate(ORDER + "Close the left drawer.", [calls[1]], dict(action=calls[0], receipt=hint))
    assert label["evidence"]["viewpoint"] == VIEW and "wrist" in label["rationale"]
