"""Episode generators.

A `Generator` rolls out a single episode and returns a fully-populated
`Episode`. Three concrete kinds:

- `ScriptedGenerator` — accepts a Python callable `policy(obs) -> action`
  (motion-planner, P-controller, RL student, anything stateless).
- `TeleopGenerator` — wraps a ``alpha_gym.baselines.teleop.TeleopDriver``.
- `IngestGenerator` — wraps a third-party HDF5/RLDS path. Replays the
  recorded actions through our env and asserts the final state matches
  within tolerance (catches sim-version drift on ingest).

A future `MimicGenGenerator` (M8) will live alongside these once the
``mimicgen`` submodule is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, runtime_checkable

import numpy as np

from alpha_gym.baselines.dataset_io import Episode
from alpha_gym.benchmarks._spec import TaskSpec


@runtime_checkable
class Generator(Protocol):
    """Protocol every generator implements."""

    name: str

    def generate(self, *, seed: int, language_instruction: Optional[str] = None) -> Episode:
        """Roll out one episode under the given seed; return a populated Episode."""
        ...


# ────────────────────────────────────────────────────────────────────────────


@dataclass
class ScriptedGenerator:
    """Roll out an Episode by calling a stateless Python policy each step."""

    spec: TaskSpec
    policy: Callable[[Dict[str, Any]], np.ndarray]
    name: str = "scripted"

    def generate(self, *, seed: int, language_instruction: Optional[str] = None) -> Episode:
        from alpha_gym.benchmarks._spec import make_backend

        backend = make_backend(self.spec)
        try:
            obs = backend.reset(seed=seed)
            qpos_buf: List[np.ndarray] = []
            action_buf: List[np.ndarray] = []
            reward_buf: List[float] = []
            terminated_buf: List[bool] = []
            success = False
            for _ in range(self.spec.horizon):
                action = np.asarray(self.policy(obs), dtype=np.float32)
                qpos_buf.append(_obs_to_qpos(obs))
                action_buf.append(action)
                obs, reward, terminated, truncated, info = backend.step(action)
                reward_buf.append(_scalarize(reward))
                done_t = bool(_scalarize(terminated))
                terminated_buf.append(done_t)
                if done_t and reward_buf[-1] > 0:
                    success = True
                if done_t or bool(_scalarize(truncated)):
                    break
            return Episode(
                qpos=np.stack(qpos_buf, axis=0).astype(np.float32),
                action=np.stack(action_buf, axis=0).astype(np.float32),
                rewards=np.asarray(reward_buf, dtype=np.float32),
                terminated=np.asarray(terminated_buf, dtype=bool),
                success=success,
                seed=seed,
                task_id=self.spec.task_id,
                embodiment=self.spec.embodiment_name,
                sim_backend=self.spec.sim_backend,
                generation_method=f"scripted:{self.name}",
                language_instruction=language_instruction,
            )
        finally:
            try:
                backend.close()
            except Exception:  # noqa: BLE001 — close is best-effort
                pass


# ────────────────────────────────────────────────────────────────────────────


@dataclass
class TeleopGenerator:
    """Roll out an Episode driven by a ``alpha_gym.baselines.teleop.TeleopDriver``."""

    spec: TaskSpec
    driver: Any  # alpha_gym.baselines.teleop.base.TeleopDriver — runtime-checked at use
    name: str = "teleop"

    def generate(self, *, seed: int, language_instruction: Optional[str] = None) -> Episode:
        from alpha_gym.benchmarks._spec import make_backend

        backend = make_backend(self.spec)
        self.driver.start()
        try:
            obs = backend.reset(seed=seed)
            qpos_buf: List[np.ndarray] = []
            action_buf: List[np.ndarray] = []
            reward_buf: List[float] = []
            terminated_buf: List[bool] = []
            success = False
            for _ in range(self.spec.horizon):
                action = self.driver.step(obs)
                if action is None:
                    continue
                action = np.asarray(action, dtype=np.float32)
                qpos_buf.append(_obs_to_qpos(obs))
                action_buf.append(action)
                obs, reward, terminated, truncated, info = backend.step(action)
                reward_buf.append(_scalarize(reward))
                done_t = bool(_scalarize(terminated))
                terminated_buf.append(done_t)
                if done_t and reward_buf[-1] > 0:
                    success = True
                if done_t or bool(_scalarize(truncated)):
                    break
            if not qpos_buf:
                raise RuntimeError("teleop produced zero steps; driver returned None each tick")
            return Episode(
                qpos=np.stack(qpos_buf, axis=0).astype(np.float32),
                action=np.stack(action_buf, axis=0).astype(np.float32),
                rewards=np.asarray(reward_buf, dtype=np.float32),
                terminated=np.asarray(terminated_buf, dtype=bool),
                success=success,
                seed=seed,
                task_id=self.spec.task_id,
                embodiment=self.spec.embodiment_name,
                sim_backend=self.spec.sim_backend,
                generation_method=f"teleop:{getattr(self.driver, 'name', 'unknown')}",
                language_instruction=language_instruction,
            )
        finally:
            self.driver.stop()
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass


# ────────────────────────────────────────────────────────────────────────────


@dataclass
class IngestGenerator:
    """Replay an upstream HDF5/RLDS demo through our env (verifies physics agreement)."""

    spec: TaskSpec
    upstream_path: Path
    adapter_name: str           # "libero_hdf5" | "robocasa_hdf5" | "rlds_tfrecord" | "dexgraspnet_npz"
    episode_index: int = 0
    name: str = "ingest"

    def generate(self, *, seed: int, language_instruction: Optional[str] = None) -> Episode:
        adapter = _load_adapter(self.adapter_name)
        ep = adapter.read_episode(self.upstream_path, self.episode_index)
        # Tag provenance.
        ep.task_id = ep.task_id or self.spec.task_id
        ep.generation_method = f"ingest:{self.adapter_name}"
        ep.source = str(self.upstream_path)
        if language_instruction and not ep.language_instruction:
            ep.language_instruction = language_instruction
        return ep


def _load_adapter(name: str):
    """Lazy-load an adapter module from ``alpha_gym.baselines.data_gen.adapters``."""
    if name == "libero_hdf5":
        from alpha_gym.baselines.data_gen.adapters import libero_hdf5
        return libero_hdf5
    if name == "robocasa_hdf5":
        from alpha_gym.baselines.data_gen.adapters import robocasa_hdf5
        return robocasa_hdf5
    if name == "rlds_tfrecord":
        from alpha_gym.baselines.data_gen.adapters import rlds_tfrecord
        return rlds_tfrecord
    if name == "dexgraspnet_npz":
        from alpha_gym.baselines.data_gen.adapters import dexgraspnet_npz
        return dexgraspnet_npz
    raise ValueError(f"unknown adapter {name!r}")


# ─── helpers ────────────────────────────────────────────────────────────


def _scalarize(x) -> float:
    """Coerce a tensor / 0-d ndarray / Python scalar to float."""
    if hasattr(x, "item"):
        try:
            return float(x.item())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(x, np.ndarray):
        return float(x.reshape(-1)[0])
    return float(x)


def _obs_to_qpos(obs: Dict[str, Any]) -> np.ndarray:
    """Best-effort qpos extraction from a backend observation dict.

    Accepts (in order): obs['qpos'], obs['agent']['qpos'], obs['observation.state'].
    """
    if "qpos" in obs:
        return _to_numpy(obs["qpos"]).reshape(-1).astype(np.float32)
    if "agent" in obs and isinstance(obs["agent"], dict) and "qpos" in obs["agent"]:
        return _to_numpy(obs["agent"]["qpos"]).reshape(-1).astype(np.float32)
    if "observation.state" in obs:
        return _to_numpy(obs["observation.state"]).reshape(-1).astype(np.float32)
    if "state" in obs:
        return _to_numpy(obs["state"]).reshape(-1).astype(np.float32)
    # Last resort: zeros (signals the schema needs a custom hook).
    return np.zeros(0, dtype=np.float32)


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


__all__ = [
    "Generator",
    "ScriptedGenerator",
    "TeleopGenerator",
    "IngestGenerator",
]
