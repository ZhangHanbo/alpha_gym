"""Countertop stereo registration, uncertainty and public trace boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import kitchen_appliance as appliance
from alpha_gym.data_engine.harness.adapters import kitchen_contours as stereo
from alpha_gym.data_engine.harness.adapters import kitchen_control_fit, kitchen_doors, kitchen_rgb
from alpha_gym.data_engine.harness.adapters import kitchen_mechanism as mechanism
from alpha_gym.data_engine.harness.adapters.kitchen_knob_rgb import _project
from alpha_gym.data_engine.rua.schema import check_structure


def images():
    return [np.zeros((256, 256, 3), dtype=np.uint8) for _ in range(2)]


def render(key, index, position):
    cv2 = pytest.importorskip("cv2")
    outputs = images()
    # Synthetic foreground and background, no real kitchen or simulator.
    with np.load(stereo._WEIGHTS, allow_pickle=False) as archive:
        points = np.cumsum(archive[key][index], axis=2)[..., :3] * 0.002
    view = round(position[1] / 0.14) + 2
    for camera, side in enumerate([1, -1]):
        uv = _project(points[view, camera] + position, side)
        cv2.fillPoly(outputs[camera], [np.rint(uv).astype("i4")], (218, 218, 218))
    return outputs


@pytest.mark.parametrize(
    "key", ["open_kettle", "stand_mixer", "toaster", "coffee_machine", "blender", "electric_kettle"]
)
def test_filters_follow_each_pretraining_bank(key):
    if key in ("stand_mixer", "toaster", "open_kettle"):
        _, dimensions = mechanism._bank("electric_kettle" if key == "open_kettle" else key)
    else:
        _, height, pitch = kitchen_control_fit._bank(key)
        dimensions = np.column_stack([height, pitch])
    offsets, angles = stereo._filters(key)
    assert angles.shape == (len(dimensions), 5, 2, 96)
    assert angles.min() >= 0 and angles.max() < 8
    for rays in offsets:
        assert rays.shape == (len(dimensions), 5, 96, 3) and np.all(np.isfinite(rays))
    with pytest.raises(ValueError, match="inconsistent_contour"):
        stereo.locate(images(), key, dimensions[:-1])


@pytest.mark.parametrize("xy", [(0.44, -0.12), (0.51, 0.13)])
def test_geometric_fit_tracks_new_translation_in_both_rgb_cameras(xy):
    _, params = mechanism._bank("toaster")
    position = np.array([*xy, kitchen_control_fit._COUNTER + params[2, 0]])
    rgb = render("toaster", 2, position)
    point, chosen = stereo.locate(rgb, "toaster", params)
    np.testing.assert_allclose(point, position, atol=0.009)
    np.testing.assert_equal(chosen, params[2])


def test_empty_views_and_near_tied_translations_are_not_actionable(monkeypatch):
    pytest.importorskip("cv2")
    _, params = mechanism._bank("toaster")
    with pytest.raises(ValueError, match="ambiguous_contour"):
        stereo.locate(images(), "toaster", params)

    def tie(*args):
        return np.array([[0.4, 0.04, 0.37], [0.4, -0.04, 0.37]]), np.array([0, 0]), np.array([0.7, 0.699])

    monkeypatch.setattr(stereo, "_search", tie)
    with pytest.raises(ValueError, match="ambiguous_contour"):
        stereo.locate(images(), "toaster", params)


@pytest.mark.parametrize("side", [-1, 1])
def test_loaded_bank_requires_distinct_bread_evidence(side):
    cv2 = pytest.importorskip("cv2")
    center = np.array([0.42, 0, 0.38])
    views = images()
    with pytest.raises(ValueError, match="ambiguous_loaded_slot"):
        stereo.loaded_slot(views, center, 0.06, 0.061)
    for direction in (side, -side):
        for image, camera in zip(views, [1, -1], strict=True):
            ends = center + np.array([[0.09, direction * 0.05, 0.06], [0.22, direction * 0.05, 0.06]])
            p, q = np.rint(_project(ends, camera)).astype(int)
            cv2.line(image, tuple(p), tuple(q), (205, 125, 57), thickness=4)
        if direction == side:
            assert stereo.loaded_slot(views, center, 0.06, 0.061) == direction * 0.061
    with pytest.raises(ValueError, match="ambiguous_loaded_slot"):
        stereo.loaded_slot(views, center, 0.06, 0.061)


@pytest.mark.parametrize(
    "family,goal",
    [
        (appliance, appliance.COFFEE),
        (appliance, appliance.BLENDER),
        (appliance, appliance.KETTLE),
        (mechanism, mechanism.MIXER),
        (mechanism, mechanism.KETTLE),
        (mechanism, mechanism.TOASTER),
    ],
)
def test_rgb_projection_and_receipt_are_bound_to_the_profile(monkeypatch, family, goal):
    query = family.QUERIES[goal]
    instruction = next(k for k, v in family.INSTRUCTIONS.items() if v == goal)
    cameras = {
        "robot0_agentview_" + key: dict(rgb=view)
        for key, view in zip(["left", "right"], images(), strict=True)
    }
    obs = dict(instruction=instruction, cameras=cameras)

    def fitted(views, key, params):
        assert len(views) == 2 and all(view.shape == (256, 256, 3) for view in views)
        pick = next(i for i, row in enumerate(params) if key != "toaster" or row[4] == 0)
        return np.array([0.41, 0.03, 0.4]), params[pick]

    monkeypatch.setattr(stereo, "locate", fitted)
    monkeypatch.setattr(kitchen_doors, "_points", lambda *_: pytest.fail("depth used"))
    fix = kitchen_doors.locate(obs, query, profile="benchmark_rgb")
    assert fix["method"] == family.METHODS["benchmark_rgb"]
    cameras["robot0_agentview_left"]["depth"] = np.zeros((256, 256))
    assert kitchen_doors.locate(obs, query, profile="benchmark_rgb")["status"] == "unsupported"

    call = dict(
        call_id=1,
        decision_id=1,
        tool="locate",
        arguments={"query": query},
        caller="agent",
        parent_call_id=None,
        start_step=0,
    )
    spec = dict(name="locate", category="perception", inputs=["query?:text"])
    trace = dict(
        profile="benchmark_rgb",
        instruction=instruction,
        tools=[spec],
        contract=None,
        robot="robocasa365",
        control_hz=20,
        dimension=12,
        proprioception=[],
        calls={1: call},
        receipts={1: dict(result=fix, end_step=0)},
        turns=[],
        segments=[],
    )
    check_structure(trace)
    with pytest.raises(ValueError, match="Unregistered"):
        check_structure(dict(trace, profile="robot_rgbd"))
    fix["method"] = family.METHOD
    with pytest.raises(ValueError, match="Unregistered"):
        check_structure(trace)
    check_structure(dict(trace, profile="robot_rgbd"))
    if family is mechanism:
        ctx = SimpleNamespace(
            profile="benchmark_rgb", call=lambda *_: pytest.fail("motion after mixed profiles")
        )
        assert mechanism.perform(ctx, goal, fix) == "refused"


def test_frame_projection_refuses_hidden_state_and_calibration():
    for field in ["intrinsics", "extrinsics", "depth", "segmentation", "scene"]:
        pairs = {
            "robot0_agentview_" + side: dict(rgb=view)
            for side, view in zip(["left", "right"], images(), strict=True)
        }
        pairs["robot0_agentview_right"][field] = None
        with pytest.raises(ValueError, match="fixed_stereo_rgb_required"):
            kitchen_rgb.images(pairs)
