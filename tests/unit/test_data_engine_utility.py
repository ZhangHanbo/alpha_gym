"""Small hand-computable predictions. The release verifier has separate integration tests."""

import sys
from types import SimpleNamespace

import pytest

from alpha_gym.data_engine.evaluation.utility import utility
from alpha_gym.data_engine.util import append


@pytest.fixture
def release(tmp_path, monkeypatch):
    def verify(path, *, expected_digest):
        assert path == tmp_path
        if expected_digest != "trusted":
            raise ValueError("Untrusted release")
        return {}

    key = "alpha_gym.data_engine.datasets.bundle"
    monkeypatch.setitem(sys.modules, key, SimpleNamespace(verify_bundle=verify))
    return tmp_path


def _write(path, token, samples, instruction="test"):
    for i, (x, y) in enumerate(samples):
        append(
            path / "actions.jsonl",
            dict(
                assets=token,
                observation=dict(step=i, proprioception=x, instruction=instruction),
                target=dict(action=y, contract="test_v1", dtype="float64"),
            ),
        )


def test_fixed_fit_and_dimension_scales(release):
    _write(release, "z", [([0, 0], [1, 9]), ([10, 0], [3, 9])])
    _write(release, "a", [([10, 100], [3, 8]), ([0, 500], [1, 8])])
    _write(release, "b", [([5, 200], [1, 9])])
    report = utility(release, expected_digest="trusted")
    assert report["training"]["assets"] == "z"
    assert report["training"]["constant_action_dimensions"] == [1]
    assert report["training"]["constant_input_dimensions"] == [1]
    a, b = report["trajectories"]
    assert a["methods"]["nearest"] == dict(mae_by_dimension=[0, 1], normalized_mae=0)
    assert a["methods"]["mean"]["normalized_mae"] == 0.5
    assert a["methods"]["oracle_time"]["normalized_mae"] == 1
    assert b["methods"]["nearest"]["normalized_mae"] == 0
    assert b["methods"]["mean"]["mae_by_dimension"] == [1, 0]


def test_all_constant_and_mapping_inputs(release):
    _write(release, "train", [({"q": [1], "x": [0]}, [2])])
    _write(release, "test", [({"x": [3], "q": [0]}, [5])])
    result = utility(release, expected_digest="trusted")
    for method in result["trajectories"][0]["methods"].values():
        assert method == dict(mae_by_dimension=[3], normalized_mae=None)


def test_verify_before_read_and_reject_mixed_data(release):
    with pytest.raises(ValueError, match="Untrusted"):
        utility(release, expected_digest="other")
    _write(release, "train", [([1], [2])])
    with pytest.raises(ValueError, match="two or more"):
        utility(release, expected_digest="trusted")
    _write(release, "test", [([1], [2])], "changed")
    with pytest.raises(ValueError, match="Mixed"):
        utility(release, expected_digest="trusted")
