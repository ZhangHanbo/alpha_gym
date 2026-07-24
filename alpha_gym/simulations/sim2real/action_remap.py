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
        action_sim = np.asarray(action_sim, dtype=np.float32)
        perm = self.joint_indices_sim_to_real
        # action_real[i] = action_sim[perm[i]] — perm[i] is the SIM index
        # that feeds real slot i.
        action_real = action_sim[perm].astype(np.float32)
        margin = self.safety_margin
        action_real = np.clip(
            action_real,
            self.joint_lower_real + margin,
            self.joint_upper_real - margin,
        )
        if self.gripper_index_sim >= 0:
            # The gripper must land in the REAL slot the permutation assigns
            # to it, and its output lives in width space [0, gripper_max_real]
            # (inherently bounded — the joint-space margin does not apply).
            real_slot = int(np.flatnonzero(perm == self.gripper_index_sim)[0])
            g = float(np.clip(action_sim[self.gripper_index_sim], 0.0, 1.0))
            action_real[real_slot] = g * self.gripper_max_real
        return action_real


def franka_remap(qpos_limits: np.ndarray) -> ActionRemap:
    """Franka default: 7 arm joints + one normalized gripper channel.

    ``qpos_limits`` comes from the franka embodiment spec (arm rows first;
    finger rows beyond the first 7 are ignored — the real driver takes a
    single gripper *width*, not per-finger joints). Sim action contract:
    8-dim = 7 joint targets followed by a gripper command in [0, 1].
    """
    arm = np.asarray(qpos_limits, dtype=np.float32)[:7]
    lower = np.concatenate([arm[:, 0], [0.0]]).astype(np.float32)
    upper = np.concatenate([arm[:, 1], [0.08]]).astype(np.float32)
    return ActionRemap(
        joint_indices_sim_to_real=np.arange(8),
        joint_lower_real=lower,
        joint_upper_real=upper,
        gripper_index_sim=7,
        gripper_max_real=0.08,
    )
