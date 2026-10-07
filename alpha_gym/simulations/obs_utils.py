"""Shared array and dual-arm observation conversion helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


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


def backend_qpos(backend: Any, obs: Any) -> np.ndarray:
    """Read every arm in the runtime's explicit robot order, or use legacy state."""
    runtime = getattr(backend, "runtime", None)
    if runtime is not None:
        return np.concatenate(
            [
                np.asarray(runtime.robot_state(name).qpos, dtype=np.float32).reshape(-1)
                for name in runtime.robot_names
            ]
        )
    try:
        return np.asarray(backend.get_robot_qpos(), dtype=np.float32).reshape(-1)
    except (AttributeError, NotImplementedError):
        return obs_to_qpos(obs)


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
    "to_numpy",
    "scalarize",
    "obs_to_qpos",
    "backend_qpos",
    "action_dim_for",
    "zero_policy_for",
]
