"""3DConnexion SpaceMouse driver.

Maps SpaceMouse 6-DoF state to a delta-pose action. Requires
``pyspacemouse`` (optional).

Action layout assumption: first 6 dims are translation (x,y,z) + rotation
(rx,ry,rz) deltas; remaining dims (e.g. gripper) are passed through 0.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class SpaceMouseDriver:
    action_dim: int = 7   # 6 ee delta + 1 gripper
    translation_scale: float = 0.01
    rotation_scale: float = 0.05
    name: str = "spacemouse"

    _state: Dict[str, float] = field(default_factory=dict)
    _running: bool = False
    _thread: Optional[threading.Thread] = None
    _device: Any = None

    def _import(self):
        try:
            import pyspacemouse  # type: ignore
            return pyspacemouse
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "SpaceMouseDriver requires `pip install pyspacemouse`."
            ) from exc

    def start(self) -> None:
        if self._running:
            return
        sm = self._import()
        if not sm.open():
            raise RuntimeError("could not open SpaceMouse — is it plugged in?")
        self._device = sm
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        while self._running:
            state = self._device.read()
            self._state = {
                "x": state.x, "y": state.y, "z": state.z,
                "roll": state.roll, "pitch": state.pitch, "yaw": state.yaw,
                "buttons": state.buttons,
            }

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._device is not None:
            try:
                self._device.close()
            except Exception:  # noqa: BLE001
                pass

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        if not self._running or not self._state:
            return None
        a = np.zeros(self.action_dim, dtype=np.float32)
        a[0] = self._state["x"] * self.translation_scale
        a[1] = self._state["y"] * self.translation_scale
        a[2] = self._state["z"] * self.translation_scale
        if self.action_dim >= 6:
            a[3] = self._state["roll"] * self.rotation_scale
            a[4] = self._state["pitch"] * self.rotation_scale
            a[5] = self._state["yaw"] * self.rotation_scale
        if self.action_dim >= 7:
            buttons = self._state.get("buttons", [0, 0])
            # Left button = open (+1), right = close (-1)
            a[6] = float(buttons[0]) - float(buttons[1] if len(buttons) > 1 else 0)
        if not np.any(np.abs(a) > 1e-3):
            return None  # no movement → no command
        return a
