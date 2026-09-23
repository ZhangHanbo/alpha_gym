"""Explicit compatibility adapters must preserve frame, units and arm order."""

import numpy as np
import pytest

from alpha_gym.benchmarks.causal_dual_franka.compatibility import (
    adapt_legacy_causal_14d,
    adapt_pi05_16d,
    adapt_umi_20d,
)
from alpha_gym.simulations.pybullet.action import decode_action
from alpha_gym.simulations.runtime_v2 import RuntimeContractError


def test_legacy_suction_maps_to_physical_width_and_rpy_to_rotvec():
    source = np.zeros(14)
    source[3:6] = [0.0, 0.0, 0.1]
    source[6] = 1.0
    converted = adapt_legacy_causal_14d(source)
    action = decode_action(converted.command)
    np.testing.assert_allclose(action.left.rotation_delta_rad, [0.0, 0.0, 0.1], atol=1e-12)
    assert action.left.gripper_width_m == 0.0
    assert action.right.gripper_width_m == 0.08


def test_pi05_relative_quaternion_is_normalized_and_converted():
    source = np.zeros(16)
    source[3] = 2.0
    source[7] = 0.04
    source[8 + 3] = 1.0
    source[8 + 7] = 0.06
    action = decode_action(adapt_pi05_16d(source).command)
    np.testing.assert_allclose(action.left.rotation_delta_rad, 0.0)
    assert action.left.gripper_width_m == pytest.approx(0.04)
    assert action.right.gripper_width_m == pytest.approx(0.06)


def test_umi_swaps_right_first_to_left_first():
    identity_6d = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    source = np.zeros(20)
    source[0:3] = [0.01, 0.02, 0.03]
    source[3:9] = identity_6d
    source[9] = 0.25
    source[10:13] = [-0.01, -0.02, -0.03]
    source[13:19] = identity_6d
    source[19] = 0.75
    action = decode_action(adapt_umi_20d(source).command)
    np.testing.assert_allclose(action.left.translation_delta_m, [-0.01, -0.02, -0.03])
    np.testing.assert_allclose(action.right.translation_delta_m, [0.01, 0.02, 0.03])
    assert action.left.gripper_width_m == pytest.approx(0.06)
    assert action.right.gripper_width_m == pytest.approx(0.02)


def test_degenerate_umi_rotation_fails_closed():
    with pytest.raises(RuntimeContractError, match="degenerate"):
        adapt_umi_20d(np.zeros(20))
