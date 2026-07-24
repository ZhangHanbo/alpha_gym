"""Kinematic-twin driver: mirror a leader's joint positions as actions.

The leader can be anything exposing joint positions — a second (possibly
human-driven) sim env, a real-robot proprioception stream, or a data glove
wrapper. Each `step()` reads the leader's current qpos and emits it as a
joint-position action for the follower env, optionally through an index
map and scale (e.g. glove 16-DoF → LEAP 16-DoF, or a 9-DoF Panda leader
driving a 7+1 action space).

This makes sim-to-sim twin teleop fully functional today; hardware leaders
plug in by passing a ``read_qpos`` callable that talks to the device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from alpha_gym.simulations.obs_utils import obs_to_qpos, to_numpy


@dataclass
class KinematicTwinDriver:
    """Mirror joint positions from a leader source as follower actions.

    Exactly one of ``leader_env`` / ``read_qpos`` must be provided:

    - ``leader_env``: an object with either ``get_joint_states() ->
      (names, positions)`` (alpha_gym envs), a ``robot`` with
      ``get_qpos()`` (ManiSkill agents), or an ``obs`` attribute the
      driver can extract qpos from.
    - ``read_qpos``: a zero-arg callable returning the leader qpos array —
      the hardware-integration hook (glove SDK, leader-arm driver, …).
    """

    leader_env: Optional[Any] = None
    read_qpos: Optional[Callable[[], np.ndarray]] = None
    joint_indices: Optional[Sequence[int]] = None  # follower action = qpos[indices]
    scale: float = 1.0
    action_dim: Optional[int] = None  # pad/clip target; None = as-read
    name: str = "kinematic_twin"

    def __post_init__(self) -> None:
        if (self.leader_env is None) == (self.read_qpos is None):
            raise ValueError(
                "KinematicTwinDriver needs exactly one of leader_env / read_qpos"
            )

    def start(self) -> None:  # nothing to open for sim leaders
        pass

    def stop(self) -> None:
        pass

    def _leader_qpos(self) -> np.ndarray:
        if self.read_qpos is not None:
            return to_numpy(self.read_qpos()).astype(np.float32).reshape(-1)
        env = self.leader_env
        if hasattr(env, "get_joint_states"):
            _names, positions = env.get_joint_states()
            return np.asarray(positions, dtype=np.float32).reshape(-1)
        robot = getattr(getattr(env, "agent", None), "robot", None)
        if robot is not None and hasattr(robot, "get_qpos"):
            return to_numpy(robot.get_qpos()).astype(np.float32).reshape(-1)
        # Fall back to the leader's last observation, if it keeps one.
        return obs_to_qpos(getattr(env, "obs", None))

    def step(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        qpos = self._leader_qpos()
        if qpos.size == 0:
            return None
        if self.joint_indices is not None:
            qpos = qpos[np.asarray(self.joint_indices, dtype=int)]
        action = qpos * float(self.scale)
        if self.action_dim is not None:
            out = np.zeros(self.action_dim, dtype=np.float32)
            n = min(self.action_dim, action.shape[0])
            out[:n] = action[:n]
            action = out
        return action.astype(np.float32)
