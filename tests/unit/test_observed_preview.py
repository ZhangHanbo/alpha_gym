import base64
import io

import numpy as np
import pytest
from PIL import Image

from alpha_gym.data_engine.observed.inspector import _encode, _preview


def _call(cid="root", parent=None, a=0, b=1):
    return {"id": cid, "parent": parent, "a": a, "b": b}


def _ok_observe(k):
    return {"robot0_eef_pos": [0.0, 0.0, 0.0]}, {"front": np.zeros((2, 2, 3), dtype=np.uint8)}


def _assert_jpeg(value, size):
    assert isinstance(value, str)
    raw = base64.b64decode(value, validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        assert image.format == "JPEG"
        assert image.size == size


def test_encode_returns_jpeg_without_transposing_dimensions():
    rgb = np.zeros((5, 7, 3), dtype=np.uint8)
    _assert_jpeg(_encode(rgb), (7, 5))


@pytest.mark.parametrize(
    "rgb",
    [
        np.empty((0, 4, 3), dtype=np.uint8),
        np.zeros((2, 2), dtype=np.uint8),
        np.zeros((2, 2, 4), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.float32),
        np.empty((1, 1920 * 1080 + 1, 3), dtype=np.uint8),
    ],
)
def test_encode_rejects_invalid_rgb_arrays(rgb):
    with pytest.raises(ValueError):
        _encode(rgb)


def test_preview_basic_frames_and_actual_camera_images():
    steps = 4
    calls = [_call("r1", None, 0, 2), _call("c1", "r1", 0, 1), _call("r2", None, 2, 4)]

    def observe(k):
        cameras = {"front": np.zeros((4, 6, 3), dtype=np.uint8)}
        if k != 0:
            cameras["wrist"] = np.zeros((3, 5, 3), dtype=np.uint8)
        return {"robot0_eef_pos": [float(k), 0.0, 0.0]}, cameras

    result = _preview(steps, calls, [], np.zeros((steps, 7)), observe, sample=2)
    assert result["steps"] == steps
    assert {c["id"] for c in result["calls"]} == {"r1", "c1", "r2"}
    frames = result["frames"]
    ks = [f["k"] for f in frames]
    assert ks == sorted(set(ks)) and ks[0] == 0 and ks[-1] == steps
    for frame in frames:
        expected = {"front"} if frame["k"] == 0 else {"front", "wrist"}
        assert set(frame["images"]) == expected
        _assert_jpeg(frame["images"]["front"], (6, 4))
        if "wrist" in expected:
            _assert_jpeg(frame["images"]["wrist"], (5, 3))


@pytest.mark.parametrize(
    "steps,calls,actions,sample",
    [
        (0, [_call(b=3)], np.zeros((3, 7)), 2),
        (-1, [_call(b=3)], np.zeros((3, 7)), 2),
        (3, [_call(b=3)], np.zeros((2, 7)), 2),
        (3, [_call(b=3)], np.zeros((3, 6)), 2),
        (3, [_call(b=3)], np.zeros((7, 3)), 2),
        (3, [_call(b=3)], np.zeros(21), 2),
        (3, [_call(b=3)], np.full((3, 7), np.nan), 2),
        (3, [_call(b=3)], np.full((3, 7), np.inf), 2),
        (3, [_call(b=3)], np.zeros((3, 7)), 1),
        (3, [_call(b=3)], np.zeros((3, 7)), 129),
    ],
)
def test_preview_rejects_invalid_steps_actions_and_sample(steps, calls, actions, sample):
    with pytest.raises(ValueError):
        _preview(steps, calls, [], actions, _ok_observe, sample=sample)


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [_call("r", None, 0, 3), _call("r", "r", 1, 2)],
        [_call("r", None, 0, 3), _call("c", "missing", 1, 2)],
        [_call("late", None, 2, 3), _call("early", None, 0, 2)],
        [_call("c", "r", 0, 1), _call("r", None, 0, 3)],
        [_call("r1", None, 0, 1), _call("r2", None, 2, 3)],
        [_call("r1", None, 0, 2), _call("r2", None, 1, 3)],
        [_call("r", None, 0, 2), _call("c", "r", 1, 3), _call("r2", None, 2, 3)],
        [_call("r", None, -1, 3)],
        [_call("r", None, 0, 4)],
        [_call("r", None, 2, 2)],
    ],
)
def test_preview_rejects_invalid_calls(calls):
    with pytest.raises(ValueError):
        _preview(3, calls, [], np.zeros((3, 7)), _ok_observe, sample=2)


def test_preview_rejects_empty_cameras():
    def observe(k):
        return {"robot0_eef_pos": [0.0, 0.0, 0.0]}, {}

    with pytest.raises(ValueError):
        _preview(2, [_call(b=2)], [], np.zeros((2, 7)), observe, sample=2)


def test_preview_does_not_hide_unreachable_interior_observations():
    attempted = []

    def observe(k):
        attempted.append(k)
        if 0 < k < 4:
            raise ValueError("unreachable")
        return _ok_observe(k)

    with pytest.raises(ValueError, match="unreachable"):
        _preview(4, [_call(b=4)], [], np.zeros((4, 7)), observe, sample=16)
    assert any(0 < k < 4 for k in attempted)
