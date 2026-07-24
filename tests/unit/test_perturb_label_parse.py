"""parse_perturb_label — including the multi-mode axis-name regression."""

from alpha_gym.benchmarks.evaluation.runner import parse_perturb_label


def test_nominal():
    assert parse_perturb_label("nominal") == ("nominal", None, None)


def test_single():
    assert parse_perturb_label("single:lighting_intensity:level2") == (
        "single", "lighting_intensity", 2)


def test_multi_axis_is_not_the_level():
    # Regression: the old report grouped "multi:level1" under axis "level1".
    mode, axis, level = parse_perturb_label("multi:level1")
    assert mode == "multi"
    assert axis is None
    assert level == 1
