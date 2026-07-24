"""Shared observation/action conversion helpers.

Single home for the torch→numpy, batch-squeeze, and proprioception-extraction
logic that the interactive envs (`alpha_gym.envs`), the demo generators
(`alpha_gym.baselines.data_gen`), and the eval runner
(`alpha_gym.benchmarks.evaluation`) all need. Previously each site carried its
own copy; they had already drifted.

ManiSkill conventions handled here:
- observations arrive as torch tensors with a leading batch dim (num_envs);
- depth images are int16 **millimeters** (convert with `depth_to_meters`);
- proprioception may live under several keys depending on obs_mode.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

# ManiSkill depth frames are int16 millimeters.
DEPTH_MM_TO_M = 1.0 / 1000.0


def to_numpy(x: Any) -> np.ndarray:
    """Convert a torch tensor (detach/cpu) or array-like to a numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def scalarize(x: Any) -> float:
    """Best-effort conversion of a scalar-ish value (tensor / 0-d / 1-elem
    array / python number) to a float."""
    if hasattr(x, "item"):
        try:
            return float(x.item())
        except Exception:  # noqa: BLE001 — multi-element tensors fall through
            pass
    arr = to_numpy(x)
    return float(arr.reshape(-1)[0])


def squeeze_batch(x: Any) -> np.ndarray:
    """Drop a leading batch dim of size 1 if present, returning numpy."""
    arr = to_numpy(x)
    if arr.ndim >= 1 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def depth_to_meters(depth: Any) -> np.ndarray:
    """Convert a ManiSkill int16-millimeter depth frame to float32 meters."""
    return to_numpy(depth).astype(np.float32) * DEPTH_MM_TO_M


def obs_to_qpos(obs: Any) -> np.ndarray:
    """Extract a flat float32 qpos vector from an observation.

    Tries, in order: ``obs["qpos"]``, ``obs["agent"]["qpos"]``,
    ``obs["observation.state"]``, ``obs["state"]``. Non-dict observations or
    a total miss yield an EMPTY array — callers that require proprioception
    must check ``.size`` (the episode validator rejects zero-width qpos).
    """
    if not isinstance(obs, dict):
        return np.zeros(0, dtype=np.float32)
    v = None
    if "qpos" in obs:
        v = obs["qpos"]
    elif isinstance(obs.get("agent"), dict) and "qpos" in obs["agent"]:
        v = obs["agent"]["qpos"]
    elif "observation.state" in obs:
        v = obs["observation.state"]
    elif "state" in obs:
        v = obs["state"]
    if v is None:
        return np.zeros(0, dtype=np.float32)
    return to_numpy(v).astype(np.float32).reshape(-1)


def action_dim_for(spec: Any) -> int:
    """Action dimension for a TaskSpec, derived from its embodiment's
    controller layout. Falls back to 8 with no layout (legacy default)."""
    from alpha_gym.simulations.embodiments import get as get_embodiment

    embodiment = get_embodiment(spec.embodiment_name)
    layout = embodiment.controller_layout
    return int(layout.action_dim) if layout is not None else 8


def zero_policy_for(spec: Any) -> Callable[[dict[str, Any]], np.ndarray]:
    """A constant zero-action policy sized for the task's embodiment."""
    dim = action_dim_for(spec)

    def _zero(obs: dict[str, Any]) -> np.ndarray:
        return np.zeros(dim, dtype=np.float32)

    return _zero


__all__ = [
    "DEPTH_MM_TO_M",
    "to_numpy",
    "scalarize",
    "squeeze_batch",
    "depth_to_meters",
    "obs_to_qpos",
    "action_dim_for",
    "zero_policy_for",
]
