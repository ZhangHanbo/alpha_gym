import numpy as np
import pytest

from alpha_gym.benchmarks.causal_dual_franka_composition.format import validate_trajectory_state_header


def exact_arrays():
    shapes = {
        "arm_qpos": (1, 2, 7),
        "arm_qvel": (1, 2, 7),
        "finger_qpos": (1, 2, 2),
        "finger_qvel": (1, 2, 2),
        "ee_pose_wxyz": (1, 2, 7),
        "gripper_width_m": (1, 2),
        "object_pose_wxyz": (1, 9, 7),
        "object_velocity": (1, 9, 6),
    }
    result = {key: np.zeros(shape, dtype=np.float64) for key, shape in shapes.items()}
    result["native_command_fixed_point"] = np.ones(0, dtype=np.bool_)
    return result


def test_exact_headers_reject_missing_fingers_and_float32_states(tmp_path):
    path = tmp_path / "trajectory.npz"
    arrays = exact_arrays()
    np.savez(path, **arrays)
    validate_trajectory_state_header(path, frames=1)
    arrays.pop("finger_qpos")
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="individual-finger"):
        validate_trajectory_state_header(path, frames=1)
    arrays = exact_arrays()
    arrays["object_pose_wxyz"] = arrays["object_pose_wxyz"].astype(np.float32)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="float64"):
        validate_trajectory_state_header(path, frames=1)


def test_exact_headers_reject_missing_or_mistyped_native_fixed_point(tmp_path):
    path = tmp_path / "trajectory.npz"
    arrays = exact_arrays()
    arrays.pop("native_command_fixed_point")
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="fixed-point evidence"):
        validate_trajectory_state_header(path, frames=1)
    arrays["native_command_fixed_point"] = np.ones(0, dtype=np.float32)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="bool T"):
        validate_trajectory_state_header(path, frames=1)
