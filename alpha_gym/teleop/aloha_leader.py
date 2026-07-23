"""ALOHA bimanual leader-follower driver — placeholder.

Two leader arms backdrive two follower Frankas. M9 deliverable; included
here only to keep the registry complete.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class AlohaLeaderDriver:
    action_dim: int = 14   # 7 per arm × 2
    name: str = "aloha_leader"

    def start(self) -> None:
        raise NotImplementedError("AlohaLeaderDriver: M9 deliverable")

    def stop(self) -> None:
        pass

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        raise NotImplementedError("AlohaLeaderDriver: M9 deliverable")
