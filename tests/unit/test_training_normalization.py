import numpy as np

from alpha_gym.benchmarks.causal_dual_franka_composition.normalization import (
    training_normalizer,
    training_sums,
)


def summary(split, value, count):
    return dict(
        split=split,
        actions=count,
        action_sum=[value * count] * 18,
        action_square_sum=[value * value * count] * 18,
    )


def test_evaluation_outliers_do_not_fit_scaler_and_constant_forces_are_valid():
    training = [summary("train", 2.0, 5), summary("train", 4.0, 5)]
    expected = training_normalizer([training_sums(training)])
    mixed = training_normalizer([training_sums(training + [summary("test_id", 1e9, 10000)])])
    assert mixed == expected
    np.testing.assert_allclose(mixed["mean"], 3.0)
    np.testing.assert_allclose(mixed["scale"], 1.0)
    constant = training_normalizer([training_sums([summary("train", 20.0, 5)])])
    assert constant["constant_dimensions"] == list(range(18))
    np.testing.assert_array_equal(constant["scale"], np.ones(18))
    assert (
        training_normalizer([training_sums([summary("test_id", 3.0, 5)])])["status"] == "no_training_samples"
    )
