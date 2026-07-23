"""TeleopDriver Protocol shared by every device.

Drivers are stateful — they may own a thread, hardware handle, or socket —
so the contract is a class-based Protocol with explicit ``start`` / ``stop``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class TeleopDriver(Protocol):
    """One-tick teleop driver."""

    name: str
    action_dim: int

    def start(self) -> None:
        """Acquire hardware / start input thread. Idempotent."""
        ...

    def stop(self) -> None:
        """Release hardware / join thread. Idempotent."""
        ...

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        """Return next action (shape (action_dim,)) or None for "no command".

        Returning None lets recorders skip ticks where the human didn't
        provide input (e.g. between keyboard presses), keeping the timestep
        boundary aligned with sim ticks.
        """
        ...
