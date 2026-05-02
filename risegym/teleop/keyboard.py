"""Keyboard teleop driver.

Originally lived in ``examples/teleop.py`` (Fetch whole-body). Generalized
here so it works for any embodiment — the ``key_to_delta`` table maps each
keypress to a delta in the embodiment's action space.

Default mapping is for a 7-DoF arm + 1-DoF gripper (8-D action):
    q/a/w/s/e/d/r/f/t/g/y/h/u/j   → arm joints 1-7 ±
    [/]                            → gripper open/close

For terminal-blocking input we use ``select`` so ``step()`` returns None
when no key was pressed (lets the env tick at its native rate).
"""

from __future__ import annotations

import select
import sys
import termios
import tty
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


_DEFAULT_KEY_TO_DELTA = {
    "q": (0, +1.0), "a": (0, -1.0),
    "w": (1, +1.0), "s": (1, -1.0),
    "e": (2, +1.0), "d": (2, -1.0),
    "r": (3, +1.0), "f": (3, -1.0),
    "t": (4, +1.0), "g": (4, -1.0),
    "y": (5, +1.0), "h": (5, -1.0),
    "u": (6, +1.0), "j": (6, -1.0),
    "[": (7, +1.0), "]": (7, -1.0),
}


@dataclass
class KeyboardDriver:
    """Generalised keyboard driver."""

    action_dim: int = 8
    step_size: float = 0.05
    key_to_delta: Dict[str, tuple] = field(default_factory=lambda: dict(_DEFAULT_KEY_TO_DELTA))
    name: str = "keyboard"

    _old_termios: Any = None
    _started: bool = False

    def start(self) -> None:
        if self._started:
            return
        if not sys.stdin.isatty():
            self._started = True
            return
        fd = sys.stdin.fileno()
        self._old_termios = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        if self._old_termios is not None and sys.stdin.isatty():
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_termios)
        self._started = False
        self._old_termios = None

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        if not self._started or not sys.stdin.isatty():
            return None
        # Non-blocking read: check if a key is available without blocking.
        readable, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not readable:
            return None
        ch = sys.stdin.read(1)
        if ch not in self.key_to_delta:
            return None
        idx, sign = self.key_to_delta[ch]
        if idx >= self.action_dim:
            return None
        a = np.zeros(self.action_dim, dtype=np.float32)
        a[idx] = sign * self.step_size
        return a
