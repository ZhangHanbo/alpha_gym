"""Keyboard teleop driver + reusable terminal key reader.

`TerminalKeyReader` is the ONE terminal-input implementation in the repo
(cbreak mode, select-based, safe off-TTY); `KeyboardDriver` and
``examples/teleop.py`` both build on it — previously each carried its own
divergent termios handling (cbreak vs raw).

Default `KeyboardDriver` mapping is for a 7-DoF arm + 1-DoF gripper
(8-D action):
    q/a/w/s/e/d/r/f/t/g/y/h/u/j   → arm joints 1-7 ±
    [/]                            → gripper open/close
"""

from __future__ import annotations

import select
import sys
import termios
import tty
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


class TerminalKeyReader:
    """cbreak-mode, select-based, non-blocking single-key reader.

    Context manager; a no-op when stdin is not a TTY (``read_key`` then
    always returns None). cbreak — unlike raw mode — keeps Ctrl-C working.
    """

    def __init__(self) -> None:
        self._old_termios: Any = None
        self._active = False

    def __enter__(self) -> "TerminalKeyReader":
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()

    def start(self) -> None:
        if self._active:
            return
        if sys.stdin.isatty():
            fd = sys.stdin.fileno()
            self._old_termios = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        self._active = True

    def stop(self) -> None:
        if not self._active:
            return
        if self._old_termios is not None and sys.stdin.isatty():
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_termios)
        self._old_termios = None
        self._active = False

    def read_key(self, timeout: float = 0.0) -> Optional[str]:
        """Return one pressed key, or None if none arrived within timeout."""
        if not self._active or not sys.stdin.isatty():
            return None
        readable, _, _ = select.select([sys.stdin], [], [], timeout)
        if not readable:
            return None
        return sys.stdin.read(1)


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
    """Generalised keyboard driver over `TerminalKeyReader`."""

    action_dim: int = 8
    step_size: float = 0.05
    key_to_delta: Dict[str, tuple] = field(default_factory=lambda: dict(_DEFAULT_KEY_TO_DELTA))
    name: str = "keyboard"

    _reader: Optional[TerminalKeyReader] = None

    def start(self) -> None:
        if self._reader is None:
            self._reader = TerminalKeyReader()
        self._reader.start()

    def stop(self) -> None:
        if self._reader is not None:
            self._reader.stop()

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        if self._reader is None:
            return None
        ch = self._reader.read_key(timeout=0.0)
        if ch is None or ch not in self.key_to_delta:
            return None
        idx, sign = self.key_to_delta[ch]
        if idx >= self.action_dim:
            return None
        a = np.zeros(self.action_dim, dtype=np.float32)
        a[idx] = sign * self.step_size
        return a
