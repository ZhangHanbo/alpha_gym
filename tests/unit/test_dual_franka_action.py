"""Unit coverage for the versioned dual-Franka action boundary."""

import numpy as np
import pytest

from alpha_gym.simulations.pybullet.action import (
    ACTION_CONTRACT,
    ArmCartesianAction,
    DualCartesianAction,
    compose_world_delta,
    decode_action,
    encode_action,
    world_rotation_delta,
)
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError


def test_action_codec_is_left_first_world_frame_and_round_trips():
    left = ArmCartesianAction(np.array([0.01, -0.02, 0.03]), np.array([0.02, 0.0, -0.01]), 0.04)
    right = ArmCartesianAction(np.array([-0.01, 0.0, 0.02]), np.array([0.0, 0.03, 0.0]), 0.07)
    command = encode_action(DualCartesianAction(left, right))
    assert command.contract == ACTION_CONTRACT
    assert command.frame == "world"
    decoded = decode_action(command)
    np.testing.assert_allclose(decoded.left.translation_delta_m, left.translation_delta_m)
    np.testing.assert_allclose(decoded.right.rotation_delta_rad, right.rotation_delta_rad)
    assert decoded.left.gripper_width_m == pytest.approx(0.04)
    assert decoded.right.gripper_width_m == pytest.approx(0.07)


@pytest.mark.parametrize(
    "command",
    [
        ActionCommand(np.zeros(13), ACTION_CONTRACT, "world"),
        ActionCommand(np.zeros(14), "unknown", "world"),
        ActionCommand(np.zeros(14), ACTION_CONTRACT, "base"),
        ActionCommand(np.r_[0.051, np.zeros(13)], ACTION_CONTRACT, "world"),
        ActionCommand(np.r_[np.zeros(6), 0.081, np.zeros(7)], ACTION_CONTRACT, "world"),
    ],
)
def test_action_contract_fails_closed(command):
    with pytest.raises(RuntimeContractError):
        decode_action(command)


def test_world_rotation_delta_composes_to_target():
    pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
    target = np.array([np.cos(0.2), 0.0, 0.0, np.sin(0.2)])
    delta = world_rotation_delta(pose[3:], target)
    action = ArmCartesianAction(np.array([0.01, 0.0, -0.02]), delta, 0.08)
    composed = compose_world_delta(pose, action, 1.0)
    np.testing.assert_allclose(composed[:3], [0.11, 0.2, 0.28])
    np.testing.assert_allclose(composed[3:], target, atol=1e-12)
