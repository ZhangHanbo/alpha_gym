import math

import numpy as np
import pytest

from alpha_gym.simulations.pybullet.flexiv_umi_action import (
    ACTION_CONTRACT,
    ACTION_DIM,
    ROT6D_IDENTITY,
    UMIArmAction,
    UMIDualAction,
    compose_tcp_relative,
    decode_umi_action,
    encode_umi_action,
    hold_umi_action,
    rotation_6d_to_matrix,
)
from alpha_gym.simulations.runtime_v2 import RuntimeContractError


def test_hold_action_matches_hive_right_then_left_layout():
    command = hold_umi_action(right_gripper_normalized=0.25, left_gripper_normalized=0.75)
    assert command.contract == ACTION_CONTRACT
    assert command.frame == "ee"
    assert command.values.shape == (ACTION_DIM,)
    np.testing.assert_array_equal(command.values[3:9], ROT6D_IDENTITY)
    np.testing.assert_array_equal(command.values[13:19], ROT6D_IDENTITY)
    assert command.values[9] == 0.25
    assert command.values[19] == 0.75


def test_rotation_6d_uses_first_two_columns_and_rejects_degeneracy():
    angle = 0.3
    rotation = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    encoded = np.concatenate((rotation[:, 0], rotation[:, 1]))
    np.testing.assert_allclose(rotation_6d_to_matrix(encoded), rotation, atol=1e-12)
    with pytest.raises(RuntimeContractError, match="degenerate"):
        rotation_6d_to_matrix(np.zeros(6))
    with pytest.raises(RuntimeContractError, match="collinear"):
        rotation_6d_to_matrix(np.ones(6))


def test_decode_norm_limits_motion_and_clamps_gripper():
    values = hold_umi_action().values.copy()
    values[:3] = (0.06, 0.08, 0.0)
    values[9] = 1.2
    angle = 0.8
    rotation = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    values[3:9] = np.concatenate((rotation[:, 0], rotation[:, 1]))
    decoded = decode_umi_action(values, max_translation_delta_m=0.05, max_rotation_delta_rad=0.2)
    assert np.linalg.norm(decoded.right.translation_tcp_m) == pytest.approx(0.05)
    assert decoded.right.translation_scale == pytest.approx(0.5)
    assert decoded.right.rotation_scale == pytest.approx(0.25)
    assert decoded.right.gripper_width_normalized == 1.0
    assert decoded.right.gripper_clipped


def test_compose_tcp_relative_uses_current_tcp_coordinates():
    yaw = math.pi / 2.0
    pose = np.asarray((1.0, 2.0, 3.0, math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
    arm = UMIArmAction(
        translation_tcp_m=np.asarray((0.1, 0.0, 0.0)),
        rotation_tcp=np.eye(3),
        gripper_width_normalized=0.0,
    )
    target = compose_tcp_relative(pose, arm)
    np.testing.assert_allclose(target[:3], (1.0, 2.1, 3.0), atol=1e-12)
    np.testing.assert_allclose(target[3:], pose[3:], atol=1e-12)


def test_encode_round_trip_preserves_arm_order_and_rotation():
    right = UMIArmAction(np.asarray((0.01, 0.02, 0.03)), np.eye(3), 0.2)
    angle = 0.2
    left_rotation = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    left = UMIArmAction(np.asarray((-0.01, 0.0, 0.0)), left_rotation, 0.8)
    decoded = decode_umi_action(encode_umi_action(UMIDualAction(right=right, left=left)))
    np.testing.assert_allclose(decoded.right.translation_tcp_m, right.translation_tcp_m)
    np.testing.assert_allclose(decoded.left.translation_tcp_m, left.translation_tcp_m)
    np.testing.assert_allclose(decoded.left.rotation_tcp, left.rotation_tcp)
    assert decoded.right.gripper_width_normalized == pytest.approx(0.2)
    assert decoded.left.gripper_width_normalized == pytest.approx(0.8)
