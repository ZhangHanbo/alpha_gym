"""Single-episode recording helper.

Wraps a (env, driver) pair into one shot. Used by ``tools/data_gen/teleop.py``
when collecting demos interactively, and by tests via the ScriptedReplayDriver.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from alpha_gym.baselines.dataset_io import Episode, AlphaGymDataset

log = logging.getLogger(__name__)


def record_episode(
    env: Any,
    driver: Any,
    *,
    max_steps: int,
    language_instruction: Optional[str] = None,
    out_root: Optional[Path] = None,
    seed: int = 0,
) -> Episode:
    """Drive `env` with `driver`, return the resulting Episode (and optionally save).

    `env` must implement ``reset(seed) → obs`` and ``step(action) → 5-tuple``
    (any SimBackend or gym Env). `driver` must conform to TeleopDriver.
    """
    obs = env.reset(seed=seed)
    driver.start()
    qpos_buf, action_buf, reward_buf, term_buf = [], [], [], []
    success = False
    try:
        for _ in range(max_steps):
            a = driver.step(obs)
            if a is None:
                continue
            a = np.asarray(a, dtype=np.float32)
            qpos_buf.append(_obs_to_qpos(obs))
            action_buf.append(a)
            obs, reward, terminated, truncated, info = env.step(a)
            reward_buf.append(_scalarize(reward))
            done_t = bool(_scalarize(terminated))
            term_buf.append(done_t)
            if done_t and reward_buf[-1] > 0:
                success = True
            if done_t or bool(_scalarize(truncated)):
                break
    finally:
        driver.stop()

    if not qpos_buf:
        raise RuntimeError("driver produced zero actions — episode empty")

    ep = Episode(
        qpos=np.stack(qpos_buf, axis=0).astype(np.float32),
        action=np.stack(action_buf, axis=0).astype(np.float32),
        rewards=np.asarray(reward_buf, dtype=np.float32),
        terminated=np.asarray(term_buf, dtype=bool),
        success=success,
        seed=seed,
        language_instruction=language_instruction,
        generation_method=f"teleop:{getattr(driver, 'name', 'unknown')}",
    )

    if out_root is not None:
        ds = AlphaGymDataset(root=Path(out_root))
        ds.add(ep)
        ds.save()

    return ep


def _scalarize(x) -> float:
    if hasattr(x, "item"):
        try:
            return float(x.item())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(x, np.ndarray):
        return float(x.reshape(-1)[0])
    return float(x)


def _obs_to_qpos(obs):
    if isinstance(obs, dict):
        if "qpos" in obs:
            v = obs["qpos"]
        elif "observation.state" in obs:
            v = obs["observation.state"]
        elif "agent" in obs and isinstance(obs["agent"], dict) and "qpos" in obs["agent"]:
            v = obs["agent"]["qpos"]
        else:
            v = np.zeros(0, dtype=np.float32)
    else:
        v = np.zeros(0, dtype=np.float32)
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=np.float32).reshape(-1)
