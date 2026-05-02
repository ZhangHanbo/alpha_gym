"""Kinematic-twin glove → LEAP hand driver — placeholder.

A Manus / SenseGlove style data glove streams 16 joint angles → mapped 1:1
to LEAP hand qpos. Implementation lands in M8 alongside dexterous teleop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class KinematicTwinDriver:
    action_dim: int = 16
    name: str = "kinematic_twin"

    def start(self) -> None:
        raise NotImplementedError("KinematicTwinDriver: M8 deliverable")

    def stop(self) -> None:
        pass

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        raise NotImplementedError("KinematicTwinDriver: M8 deliverable")
