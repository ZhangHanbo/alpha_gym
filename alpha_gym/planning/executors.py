"""Per-sim trajectory execution over the SimBackend middleware.

The planner emits move-group joint trajectories (rows = one control step,
because ``time_step == control dt``). Execution is deliberately thin:
each row becomes a joint-position target action —

- ManiSkill: ``pd_joint_pos`` raw-radian targets (+ gripper channel);
- PyBullet:  POSITION_CONTROL targets on the movable joints;
- Isaac Lab: joint position targets (verify on Isaac box).

Gripper convention: a single scalar appended after the arm targets;
``+1`` = open, ``-1`` = closed (both sims clamp to the actual finger
joint limits).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0


def make_action(arm_targets: np.ndarray, gripper: float, action_dim: int) -> np.ndarray:
    """Assemble a full backend action from arm targets + gripper scalar."""
    action = np.zeros(action_dim, dtype=np.float32)
    arm = np.asarray(arm_targets, dtype=np.float32).reshape(-1)
    n = min(len(arm), action_dim)
    action[:n] = arm[:n]
    if action_dim > len(arm):
        action[len(arm):] = gripper
    return action


def follow_trajectory(
    backend: Any,
    trajectory: np.ndarray,
    *,
    gripper: float,
    action_dim: int,
    on_step: Callable[[dict, float, bool, bool, dict], None] | None = None,
) -> tuple:
    """Step the backend through every trajectory row. Returns the last
    (obs, reward, terminated, truncated, info) tuple."""
    last = None
    for row in np.asarray(trajectory, dtype=np.float64):
        action = make_action(row, gripper, action_dim)
        last = backend.step(action)
        if on_step is not None:
            on_step(*last)
    return last


def hold(
    backend: Any,
    arm_targets: np.ndarray,
    *,
    gripper: float,
    action_dim: int,
    steps: int,
) -> tuple:
    """Hold a joint configuration for N control steps (e.g. while the
    gripper closes)."""
    last = None
    action = make_action(arm_targets, gripper, action_dim)
    for _ in range(steps):
        last = backend.step(action)
    return last


__all__ = ["GRIPPER_CLOSED", "GRIPPER_OPEN", "follow_trajectory", "hold", "make_action"]
