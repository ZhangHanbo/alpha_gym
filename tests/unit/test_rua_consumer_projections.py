"""Reject changed pixels and invalid depth in consumer projections."""

from __future__ import annotations

import numpy as np
import pytest

from tools.rua.verify_consumers import _cameras


def example():
    rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    source = {
        "cam": {
            "frame": 3,
            "rgb": rgb,
            "depth": np.array([[1.024, np.nan], [2, 0.499]]),
            "depth_valid": np.array([[True, True], [False, True]]),
        }
    }
    observed = {
        "cam": {"frame": 3, "rgb": rgb.copy()},
        "cam_depth_mm": {
            "frame": 3,
            "rgb": np.array([[[4, 0, 255], [0, 0, 0]], [[0, 0, 0], [1, 243, 255]]], dtype=np.uint8),
        },
    }
    return source, observed


def test_depth_projection_preserves_metric_values_and_validity():
    source, observed = example()
    assert _cameras(source, observed) == 1
    del source["cam"]["depth"]
    with pytest.raises(ValueError, match="unexpected"):
        _cameras(source, observed)
    del observed["cam_depth_mm"]
    assert _cameras(source, observed) == 0


@pytest.mark.parametrize("channel", [0, 1, 2])
@pytest.mark.parametrize("name", ["cam", "cam_depth_mm"])
def test_altered_view_is_detected(channel, name):
    source, observed = example()
    observed[name]["rgb"][0, 0, channel] ^= 1
    with pytest.raises(ValueError):
        _cameras(source, observed)


def test_demonstrations_are_joined_by_case_identity_not_filename_order(tmp_path):
    from types import SimpleNamespace

    from tools.rua.verify_consumers import _source_turns

    # Two opaque filenames in reverse order. Each row still carries its original ID.
    files = {"rua-pinned-0": "z.json", "rua-pinned-1": "a.json"}
    rows = {tmp_path / name: dict(case_id=case, turns=[case]) for case, name in files.items()}

    def read(path, case_id):
        if rows[path]["case_id"] != case_id:
            raise ValueError("wrong case")
        return rows[path]

    api = SimpleNamespace(demonstration_row_path=files.get, read_demonstration_row=read)
    assert _source_turns(api, tmp_path, "pinned", 0) == ["rua-pinned-0"]
    assert _source_turns(api, tmp_path, "pinned", 1) == ["rua-pinned-1"]
    files["rua-pinned-1"] = "z.json"
    with pytest.raises(ValueError, match="wrong case"):
        _source_turns(api, tmp_path, "pinned", 1)
