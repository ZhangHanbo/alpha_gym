"""sim2real action_remap unit tests."""

import numpy as np

from alpha_gym.simulations.sim2real import ActionRemap, franka_remap


def test_franka_remap_clips_into_limits():
    qpos_limits = np.array([[-2.0, 2.0]] * 7, dtype=np.float32)
    rm = franka_remap(qpos_limits)
    a_sim = np.array([10.0, -10.0, 0.0, 0.5, -0.5, 0.1, 0.5], dtype=np.float32)
    a_real = rm(a_sim)
    # Within sim's limits ± margin (0.02 default for franka_remap)
    assert (a_real <= 2.0 - 0.02 + 1e-6).all()
    assert (a_real >= -2.0 + 0.02 - 1e-6).all()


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
