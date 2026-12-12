"""Typed collaboration boundary between task planning and physical primitives."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .programs import MoveBlockTask


class ManipulationContext(Protocol):
    task: MoveBlockTask | None

    def object_pose(self) -> np.ndarray: ...
    def orientation_for(self, robot_name: str, object_yaw: float) -> np.ndarray: ...
    def orientation_from_euler(self, roll: float, pitch: float, yaw: float) -> np.ndarray: ...
    def reason(self, phase: str, decision: str, **evidence: Any) -> None: ...
    def dock(self, robot_name: str, *, synchronize_joints: bool = False) -> None: ...
    def pick(self, robot_name: str, **kwargs: Any) -> None: ...
    def place(self, robot_name: str, position: np.ndarray, **kwargs: Any) -> None: ...


def opposing_grasp(evidence: Any) -> bool:
    return evidence.state == "STABLE" and evidence.opposing_contact_normals
