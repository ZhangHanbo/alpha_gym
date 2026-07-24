"""sim2real action_remap unit tests."""

import numpy as np

from alpha_gym.simulations.sim2real import ActionRemap, franka_remap


def test_franka_remap_clips_into_limits():
    qpos_limits = np.array([[-2.0, 2.0]] * 7, dtype=np.float32)
    rm = franka_remap(qpos_limits)
    # 8-dim contract: 7 joint targets + normalized gripper.
    a_sim = np.array([10.0, -10.0, 0.0, 0.5, -0.5, 0.1, 0.5, 0.5], dtype=np.float32)
    a_real = rm(a_sim)
    # Arm within limits ± margin (0.02 default for franka_remap)
    assert (a_real[:7] <= 2.0 - 0.02 + 1e-6).all()
    assert (a_real[:7] >= -2.0 + 0.02 - 1e-6).all()
    # Gripper: 0.5 normalized → 0.04 m width
    assert abs(a_real[7] - 0.04) < 1e-5


def test_franka_remap_ignores_finger_rows():
    # Embodiment qpos_limits carry 9 rows (7 arm + 2 fingers); franka_remap
    # must use only the arm rows and expose a single width channel.
    qpos_limits = np.array([[-2.0, 2.0]] * 7 + [[0.0, 0.04]] * 2, dtype=np.float32)
    rm = franka_remap(qpos_limits)
    a_real = rm(np.zeros(8, dtype=np.float32))
    assert a_real.shape == (8,)
    assert abs(a_real[7] - 0.0) < 1e-6


def test_remap_clips_to_limits():
    rm = ActionRemap(
        joint_indices_sim_to_real=np.arange(3),
        joint_lower_real=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
        joint_upper_real=np.array([+1.0, +1.0, +1.0], dtype=np.float32),
        safety_margin=0.0,
        gripper_index_sim=-1,
        gripper_max_real=0.08,
    )
    a_sim = np.array([5.0, -5.0, 0.5], dtype=np.float32)
    a_real = rm(a_sim)
    np.testing.assert_array_compare(np.less_equal, a_real, np.array([1.0, 1.0, 1.0]))
    np.testing.assert_array_compare(np.greater_equal, a_real, np.array([-1.0, -1.0, -1.0]))


def test_gripper_remap():
    rm = ActionRemap(
        joint_indices_sim_to_real=np.array([0, 1]),
        joint_lower_real=np.array([-1.0, 0.0], dtype=np.float32),
        joint_upper_real=np.array([+1.0, 1.0], dtype=np.float32),
        safety_margin=0.0,
        gripper_index_sim=1,
        gripper_max_real=0.08,
    )
    a_sim = np.array([0.5, 0.5], dtype=np.float32)
    a_real = rm(a_sim)
    # gripper [0,1] mapped → [0, 0.08]; 0.5 → 0.04
    assert abs(a_real[1] - 0.04) < 1e-5


def test_gripper_lands_in_permuted_real_slot():
    # Regression: with a non-identity permutation the width must land in the
    # REAL slot assigned to the sim gripper index, not at the sim index.
    rm = ActionRemap(
        joint_indices_sim_to_real=np.array([1, 0]),  # real[0]=sim[1], real[1]=sim[0]
        joint_lower_real=np.array([-1.0, -1.0], dtype=np.float32),
        joint_upper_real=np.array([+1.0, +1.0], dtype=np.float32),
        safety_margin=0.0,
        gripper_index_sim=0,
        gripper_max_real=0.08,
    )
    a_sim = np.array([1.0, 0.25], dtype=np.float32)  # sim[0] = gripper fully open
    a_real = rm(a_sim)
    assert abs(a_real[1] - 0.08) < 1e-6  # width in real slot 1
    assert abs(a_real[0] - 0.25) < 1e-6  # joint value permuted into slot 0
