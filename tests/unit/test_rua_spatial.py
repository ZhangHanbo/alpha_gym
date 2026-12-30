"""Language disambiguation and the sensor boundary for relative bowl placements."""

from types import SimpleNamespace

import numpy as np
import pytest

from alpha_gym.data_engine.harness.adapters import libero, libero_landmarks, libero_plate
from alpha_gym.data_engine.harness.adapters.libero_spatial import TABLE_RELATIONS, locate_rgb, relation
from alpha_gym.data_engine.rua.coverage import bindings
from alpha_gym.data_engine.rua.schema import _receipt
from alpha_gym.data_engine.tasks.catalog import registered
from alpha_gym.data_engine.tasks.upstream import references

INSTRUCTION = "Pick up the black bowl between the plate and the ramekin and place it on the plate"


def test_spatial_directions_are_bound_in_both_profiles():
    tasks = [
        task
        for env in ("libero_classic", "libero_pro")
        for task in references(env)
        if "/libero_spatial" in task
    ]
    assert len(tasks) == 50
    covered = set()
    for ref in tasks:
        assert bindings(ref) == ("dish_placed", ["robot_rgbd", "benchmark_rgb"])
        condition = relation(registered(ref)["instruction"])
        assert condition in TABLE_RELATIONS
        covered.add(condition)
    assert covered == TABLE_RELATIONS
    classes, _ = libero_landmarks._bank()
    assert all(classes[f"bowl {name}"] for name in covered)
    assert classes["serving plate"]


@pytest.mark.parametrize("profile", ["benchmark_rgb", "robot_rgbd"])
def test_monocular_estimate_never_receives_non_rgb_values(monkeypatch, profile):
    camera = dict(rgb=np.ones((128, 128, 3), np.uint8), depth=object(), extrinsics=object())
    seen = []

    def estimate(values, query):
        seen.append(query)
        assert set(values) == {"rgb"} and values["rgb"] is camera["rgb"]
        return dict(
            status="success", method="local_rgb_landmark_v1", descriptor_distance=0.0, position=[0, 0, 1]
        )

    def calibrated(*_):
        assert profile == "robot_rgbd"
        return dict(status="uncertain")

    monkeypatch.setattr(libero_landmarks, "locate", estimate)
    monkeypatch.setattr(libero, "locate_bowl", calibrated)
    monkeypatch.setattr(libero, "locate", calibrated)
    adapter = libero.Libero(
        SimpleNamespace(profile=profile, obs=dict(instruction=INSTRUCTION, cameras=dict(agentview=camera)))
    )
    assert adapter.locate("bowl")["relation"] == "between"
    assert adapter.locate("plate")["status"] == "success"
    assert seen == ["bowl between", "serving plate"]


def test_calibrated_geometry_wins_when_rim_visible(monkeypatch):
    observed = dict(status="success", method="spatial_rim", relation="outside")
    monkeypatch.setattr(libero, "locate_bowl", lambda camera, c: observed if c == "outside" else None)
    monkeypatch.setattr(libero_landmarks, "locate", lambda *a: pytest.fail("used fallback"))
    ctx = SimpleNamespace(
        profile="robot_rgbd",
        obs=dict(instruction=INSTRUCTION.replace("between", "not between"), cameras=dict(agentview={})),
    )
    assert libero.Libero(ctx).locate("bowl") is observed


def test_no_ambiguous_spatial_target_on_blank_image():
    pytest.importorskip("cv2")
    for color in (0, 80, 165, 255):
        camera = dict(rgb=np.full((128, 128, 3), color, np.uint8))
        for condition in TABLE_RELATIONS:
            result = locate_rgb(camera, condition, "bowl")
            assert result["status"] == "uncertain" and "position" not in result
    assert locate_rgb({}, "unknown", "bowl")["status"] == "unsupported"


def _raised_scene(*centers):
    # Project physical radii onto the camera independently of the score function.
    classes, _ = libero_landmarks._bank()
    plane = next(t["plane"] for t in classes["serving plate"] if 0.94 < t["height"] < 0.95)
    pixels = np.indices((128, 128))
    points = np.array(plane) @ np.vstack([pixels[1].ravel(), pixels[0].ravel(), np.ones(128**2)])
    xy = (points[:2] / points[2]).T.reshape(128, 128, 2)
    image = np.full((128, 128, 3), 22, np.uint8)
    for center in centers:
        radius = np.linalg.norm(xy - center, axis=2)
        image[(radius < 0.125) & (xy[:, :, 0] > center[0])] = 196
        image[radius < 0.071] = [111, 61, 64]
        image[radius < 0.048] = [155, 154, 148]
    return image


def test_elevated_plate_requires_unique_visible_rim_and_no_depth(monkeypatch):
    pytest.importorskip("cv2")
    xy = (-0.22, -0.15)
    monkeypatch.setattr(libero_landmarks, "locate", lambda *_: dict(status="uncertain"))
    frame = dict(rgb=_raised_scene(xy), depth=object(), segmentation=object(), intrinsics=object())
    receipt = locate_rgb(frame, "near_cookie", "plate")
    assert receipt["status"] == "success" and receipt["method"] == libero_plate.METHOD
    np.testing.assert_allclose(receipt["position"][:2], xy, atol=0.013)
    # The archive directory groups both editions as "libero". The
    # hardware journal retains the concrete environment identifier.
    for edition in ("libero_classic", "libero_pro"):
        _receipt(edition, receipt, 0)
    for invalid in (
        dict(receipt, position=[1, 0, 0.944]),
        dict(receipt, position=[False, 0, 0.944]),
        dict(receipt, position=[0, 0, np.nan]),
        dict(receipt, weights_sha256="0" * 64),
        dict(receipt, object_id=2),
    ):
        with pytest.raises(ValueError):
            _receipt("libero_pro", invalid, 0)
    for other in ("libero", "libero_pro_extra", "robocasa365"):
        with pytest.raises(ValueError):
            _receipt(other, receipt, 0)
    for image in (_raised_scene(), _raised_scene(xy, (-0.22, 0.15)), frame["rgb"][::2]):
        assert libero_plate.locate(image) is None


@pytest.mark.parametrize(
    "support,source,plate,offset",
    [
        ("on_cookie", (0.06, 0.04, 0.96), (0.04, -0.28, 0.915), (0, -0.046, -0.026)),
        ("on_stove", (-0.25, -0.13, 0.975), (-0.19, 0.19, 0.915), (-0.044, 0, -0.017)),
        ("on_ramekin", (-0.21, 0.20, 1.0), (0.05, 0.03, 0.934), (-0.044, 0, -0.026)),
        ("drawer", (0.09, -0.15, 1.11), (0.08, 0.02, 0.915), (-0.044, 0, -0.026)),
        ("on_cookie", (0.06, 0.04, 0.96), (0.04, 0.22, 0.915), (0, 0.044, -0.026)),
    ],
)
def test_visible_placement_geometry_controls_rim_approach(monkeypatch, support, source, plate, offset):
    adapter = libero.Libero(SimpleNamespace())
    monkeypatch.setattr(adapter, "_run", lambda orientation, stages: {x[0]: x[1] for x in stages})
    route = adapter._spatial_transfer(dict(position=source, relation=support), dict(position=plate))
    np.testing.assert_allclose(route["descend"] - source, offset)
    if support == "drawer":
        assert route["transport"][2] == route["clear"][2] > route["lower"][2]
