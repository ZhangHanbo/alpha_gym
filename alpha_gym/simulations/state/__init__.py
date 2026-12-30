"""Private physical evidence for reset and branch verification.

These readers never become part of an observation or an agent's tool interface.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _canonical(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("Cannot fingerprint object arrays")
        return [value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical(asdict(value))
    if isinstance(value, (set, frozenset)):
        return _canonical(sorted(value))
    return value


def fingerprint(value: Any) -> str:
    """Exact equality for pairing; a false negative only disqualifies the branch."""
    encoded = json.dumps(_canonical(value), allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def mujoco_sim(env):
    if env.env_id == "libero_classic":
        return env._backend.native.sim
    if env.env_id == "libero_pro":
        return env._backend._native.sim
    if env.env_id == "robocasa365":
        return env._backend._sim
    return None


def physics_step(env, info, origin=0):
    """Report measured physics ticks, leaving unavailable remote clocks unknown."""
    if info.get("physics_step") is not None:
        return int(info["physics_step"])
    sim = mujoco_sim(env)
    if sim is not None:
        return round(float(sim.data.time) / float(sim.model.opt.timestep)) - origin
    return None


def read_state(env, info):
    if env.env_id == "dual_franka":
        runtime = env._backend._runtime
        return {
            "physics": runtime.get_state(),
            "contacts": runtime.world.contact_points(),
            "program": runtime.progress.report() if hasattr(runtime, "progress") else None,
        }
    sim = mujoco_sim(env)
    if sim is not None:
        data = getattr(sim.data, "_data", sim.data)
        keys = (
            "qpos",
            "qvel",
            "act",
            "ctrl",
            "qacc_warmstart",
            "qfrc_applied",
            "xfrc_applied",
            "mocap_pos",
            "mocap_quat",
            "userdata",
            "eq_active",
            "sensordata",
        )
        return {
            "time": float(data.time),
            "physics": {k: np.asarray(getattr(data, k)) for k in keys if hasattr(data, k)},
            "contacts": [
                (int(c.geom1), int(c.geom2), float(c.dist), c.pos, c.frame) for c in data.contact[: data.ncon]
            ],
        }
    return None
