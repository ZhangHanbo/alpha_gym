"""Meta Quest 3 (oculus_reader) teleop driver — placeholder.

Full implementation requires:
  - ``oculus_reader`` (Android sideload + USB tether)
  - 6-DoF wrist pose stream → IK to embodiment qpos
  - per-embodiment workspace remapping

This stub establishes the API contract. Full impl ships in M8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Quest3Driver:
    action_dim: int = 7
    name: str = "quest3"

    def start(self) -> None:
        try:
            import oculus_reader  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Quest3Driver requires `oculus_reader` (M8 deliverable; "
                "see docs/REPO_INTEGRATION.md)."
            ) from exc
        raise NotImplementedError("Quest3Driver: M8 deliverable")

    def stop(self) -> None:
        pass

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        raise NotImplementedError("Quest3Driver: M8 deliverable")
