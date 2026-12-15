"""Stateless position-hold baseline for the ordered composition development protocol."""

import numpy as np


def franka(observation, info, action_spec):
    if action_spec.contract != "dual_franka_joint_position_width_force_v1":
        raise ValueError("Expected the dual Franka position, width and force contract")
    state = np.asarray(observation["proprioception"], dtype=action_spec.dtype)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected two measured seven-joint positions and gripper widths")
    return np.concatenate([state[:8], [20.0], state[8:], [20.0]]).astype(action_spec.dtype)
