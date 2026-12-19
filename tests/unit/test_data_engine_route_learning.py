"""Deterministic public-only probes and their information ablations."""

import json

import numpy as np
import pytest

from alpha_gym.data_engine.evaluation import route_learning as probe


def _pair():
    left = np.array([[-0.35, 0.2, 0.07, 1], [0.35, 0.2, 0.04, 0]])
    right = left.copy()
    right[:, 2:] = left[::-1, 2:]
    return [(left, "direct_left", left[0, :2].tolist()), (right, "stage_right", right[1, :2].tolist())]


def test_features_only_use_rgb_and_preserve_ties(monkeypatch):
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    assert probe.features(image).shape == (0, 4)

    def locate(frame, profile):
        assert list(frame) == ["rgb"] and frame["rgb"] is image and profile == "benchmark_rgb"
        return dict(
            status="success",
            blocks=[
                dict(xy=[0.3, 0.1], size=0.04),
                dict(xy=[0.2, 0.1], size=0.05),
                dict(xy=[-0.3, 0.1], size=0.04),
            ],
        )

    monkeypatch.setattr(probe, "locate", locate)
    x = probe.features(image)
    assert x[:, 0].tolist() == [-0.3, 0.2, 0.3]
    assert x[:, 3].tolist() == [0, 1, 0]


@pytest.mark.parametrize("seed", range(5))
def test_equal_budget_and_size_swap(seed):
    data = _pair()
    models = [probe.fit(data, arm=arm, seed=seed) for arm in probe.ARMS]
    assert models[0]["cost"] == models[1]["cost"] == models[2]["cost"]
    assert models[0]["cost"]["sample_visits"] == 400
    for model in models:
        assert model == json.loads(json.dumps(model, allow_nan=False))
        assert probe.predict(model, np.empty((0, 4))) == {"tool": "abstain"}
    for x, label, xy in data:
        assert probe.predict(models[0], x) == dict(tool=label, xy=xy)
    for model in models[1:]:
        assert probe.predict(model, data[0][0]) == probe.predict(model, data[1][0])
    assert probe.fit(data, arm="rgb", seed=seed) == models[0]


def test_tool_is_learned_and_masks_hold_for_training_and_prediction():
    data = _pair()
    reversed_routes = [(x, probe.TOOLS[1 - i], xy) for i, (x, _, xy) in enumerate(data)]
    model = probe.fit(reversed_routes, arm="rgb", seed=13)
    for x, label, xy in reversed_routes:
        assert probe.predict(model, x) == dict(tool=label, xy=xy)
    for arm in ("no_size", "constant"):
        edited = []
        for x, tool, xy in data:
            z = x.copy()
            z[:, 2:] = x[::-1, 2:]
            if arm == "constant":
                z[:, :2] += 0.1
                xy = (np.asarray(xy) + 0.1).tolist()
            edited.append((z, tool, xy))
        baseline = probe.fit(data, arm=arm, seed=2)
        assert baseline == probe.fit(edited, arm=arm, seed=2)
        for (x, _, _), (z, _, _) in zip(data, edited, strict=True):
            before, after = probe.predict(baseline, x), probe.predict(baseline, z)
            assert before["tool"] == after["tool"]
            np.testing.assert_allclose(
                np.array(before["xy"]) + (0.1 if arm == "constant" else 0), after["xy"]
            )


def test_missing_ambiguous_or_invalid_labels_do_not_silently_drop_samples():
    x, tool, xy = _pair()[0]
    for matrix in (np.empty((0, 4)), np.vstack((x, x)), x[1:]):
        with pytest.raises(ValueError, match="exactly one"):
            probe.fit([(matrix, tool, xy)], arm="rgb", seed=2)
    with pytest.raises(ValueError, match="teacher label"):
        probe.fit([(x, "invalid", xy)], arm="rgb", seed=2)
    with pytest.raises(ValueError, match="probe arm"):
        probe.fit(_pair(), arm="invalid", seed=2)
