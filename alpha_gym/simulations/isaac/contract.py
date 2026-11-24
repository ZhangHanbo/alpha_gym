"""Engine-free constants shared by the diagnostic adapter and its tests."""

import numpy as np

ISAAC_VERSION = "5.1.0"
SCENE = "diagnostic.isaac_franka_cube_v1"
CONTRACT = "franka_joint_position_width_m_v1"
DUAL_SCENE = "diagnostic.isaac_dual_franka_cube_v1"
DUAL_CONTRACT = "dual_franka_joint_position_width_m_v1"
DUAL_ROBOTS = ("franka_left", "franka_right")
CAMERA = "base_0_rgb"
JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
HOME = np.array([0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398])
PHYSICS_DT = 1 / 240
SUBSTEPS = 12
WIDTH, HEIGHT = 320, 240


def cube_position(seed: int) -> np.ndarray:
    """Reproducible initial pose only; not a cross-device physics determinism promise."""
    if not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative int64")
    position = np.array([0.3, 0.3, 0.3])
    if seed:
        position[:2] += np.random.default_rng(seed).uniform(-0.04, 0.04, size=2)
    return position


def validate_action(values: np.ndarray, contract: str, frame: str, limits: np.ndarray) -> None:
    if contract != CONTRACT or frame != "joint":
        raise ValueError("expected Franka joint position / gripper width contract")
    if values.shape != (8,) or not np.isfinite(values).all():
        raise ValueError("action must contain seven finite joint positions and one gripper width")
    if np.any(values[:7] < limits[:, 0]) or np.any(values[:7] > limits[:, 1]):
        raise ValueError("joint target outside the loaded asset's limits")
    if not 0 <= values[7] <= 0.08:
        raise ValueError("gripper width must be between 0 and 0.08 metres")


def camera_arrays(
    frame: dict, expected_time: float, *, width: int = WIDTH, height: int = HEIGHT
) -> tuple[np.ndarray, np.ndarray]:
    """Require sensor time, sizes and actual data; never substitute a blank frame."""
    stamp = frame.get("rendering_time")
    if stamp is None or not np.isfinite(stamp) or abs(float(stamp) - expected_time) > 1e-6:
        raise RuntimeError("camera timestamp does not match the physics state")
    rgb = np.asarray(frame.get("rgb"))
    depth = np.asarray(frame.get("distance_to_image_plane"))
    if rgb.shape not in {(height, width, 3), (height, width, 4)} or rgb.dtype != np.uint8:
        raise RuntimeError("camera RGB is not ready or has an unexpected format")
    if depth.shape != (height, width) or not np.issubdtype(depth.dtype, np.floating):
        raise RuntimeError("camera depth is not ready or has an unexpected format")
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise RuntimeError("camera produced no valid depth")
    return rgb[..., :3].copy(), np.where(valid, depth, 0).astype(np.float32)
