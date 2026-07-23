"""Replay an existing dataset as a teleop driver.

Useful for testing the teleop → recorder → dataset round trip without
hardware in CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from alpha_gym.baselines.dataset_io import AlphaGymDataset


@dataclass
class ScriptedReplayDriver:
    """Yield actions from a pre-recorded dataset, one episode at a time."""

    src: Path
    action_dim: int = 8
    name: str = "scripted_replay"

    _episodes: List[Any] = field(default_factory=list)
    _ep_idx: int = 0
    _step_idx: int = 0
    _started: bool = False

    def start(self) -> None:
        if self._started:
            return
        ds = AlphaGymDataset.load(Path(self.src))
        if not ds.episodes:
            raise RuntimeError(f"empty dataset at {self.src}")
        self._episodes = ds.episodes
        self.action_dim = int(self._episodes[0].action.shape[1])
        self._ep_idx = 0
        self._step_idx = 0
        self._started = True

    def stop(self) -> None:
        self._started = False

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        if not self._started:
            return None
        if self._ep_idx >= len(self._episodes):
            return None
        ep = self._episodes[self._ep_idx]
        if self._step_idx >= ep.action.shape[0]:
            self._ep_idx += 1
            self._step_idx = 0
            if self._ep_idx >= len(self._episodes):
                return None
            ep = self._episodes[self._ep_idx]
        action = np.asarray(ep.action[self._step_idx], dtype=np.float32)
        self._step_idx += 1
        return action
