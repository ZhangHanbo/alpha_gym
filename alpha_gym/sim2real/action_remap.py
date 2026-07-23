"""Action-space remapping between sim and real-robot conventions.

Common deltas:
- Gripper: sim outputs normalized [0, 1]; Franka real takes width in metres
  (0..0.08).
- Joint limits: sim is generous; real driver clamps. Cap with safety margin.
- Joint order: usually identical for Franka but Stretch's MuJoCo XML and
  hello-robot's `stretch_body` driver disagree on head joint ordering —
  document per embodiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass
class ActionRemap:
    """Static remapping from sim action vector → real driver action vector."""

    joint_indices_sim_to_real: np.ndarray   # 1D int permutation
    joint_lower_real: np.ndarray
    joint_upper_real: np.ndarray
    safety_margin: float = 0.02
    gripper_index_sim: int = -1
    gripper_max_real: float = 0.08          # metres (Franka default)

    def __call__(self, action_sim: np.ndarray) -> np.ndarray:
        action_real = action_sim[self.joint_indices_sim_to_real].astype(np.float32)
        margin = self.safety_margin
        action_real = np.clip(
            action_real,
            self.joint_lower_real + margin,
            self.joint_upper_real - margin,
        )
        if self.gripper_index_sim >= 0:
            g = float(action_sim[self.gripper_index_sim])
            action_real[self.gripper_index_sim] = max(0.0, min(1.0, g)) * self.gripper_max_real
        return action_real


def franka_remap(qpos_limits: np.ndarray) -> ActionRemap:
    """Reasonable Franka default."""
    return ActionRemap(
        joint_indices_sim_to_real=np.arange(qpos_limits.shape[0]),
        joint_lower_real=qpos_limits[:, 0].astype(np.float32),
        joint_upper_real=qpos_limits[:, 1].astype(np.float32),
        gripper_index_sim=qpos_limits.shape[0] - 1,
        gripper_max_real=0.08,
    )
