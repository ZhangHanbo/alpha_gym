"""GELLO leader-follower arm driver — placeholder.

GELLO is an open-source low-cost leader-follower arm (Wu et al. 2023). The
driver reads joint angles from the GELLO leader → mirrors to the follower
(our Franka). Full implementation requires the ``gello-software`` submodule
(M8 deliverable).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class GelloDriver:
    action_dim: int = 7
    name: str = "gello"

    def start(self) -> None:
        raise NotImplementedError(
            "GelloDriver: M8 deliverable; add `gello-software` to third_party/ first."
        )

    def stop(self) -> None:
        pass

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        raise NotImplementedError("GelloDriver: M8 deliverable")
