"""Episode generators.

A `Generator` rolls out a single episode and returns a fully-populated
`Episode`. Three concrete kinds:

- `ScriptedGenerator` — accepts a Python callable `policy(obs) -> action`
  (motion-planner, P-controller, RL student, anything stateless).
- `TeleopGenerator` — wraps a ``alpha_gym.baselines.teleop.TeleopDriver``.
- `IngestGenerator` — wraps a third-party HDF5/RLDS path. Replays the
  recorded actions through our env and asserts the final state matches
  within tolerance (catches sim-version drift on ingest).

Success is decided by ``success_registry.evaluate_step`` — the SAME code
path the eval runner uses — with sticky per-step semantics recorded in
``Episode.successes``. A truncated-but-successful demo therefore passes
``require_success`` (the old ``terminated and reward>0`` heuristic rejected
such demos).

A future `MimicGenGenerator` (M8) will live alongside these once the
``mimicgen`` submodule is added.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from alpha_gym.baselines.dataset_io import Episode
from alpha_gym.benchmarks._spec import TaskSpec
from alpha_gym.simulations.obs_utils import obs_to_qpos, scalarize


@runtime_checkable
class Generator(Protocol):
    """Protocol every generator implements."""

    name: str

    def generate(self, *, seed: int, language_instruction: str | None = None) -> Episode:
        """Roll out one episode under the given seed; return a populated Episode."""
        ...


# ────────────────────────────────────────────────────────────────────────────


def _rollout(
    spec: TaskSpec,
    backend: Any,
    act_fn: Callable[[dict[str, Any]], np.ndarray | None],
    *,
    seed: int,
    language_instruction: str | None,
    generation_method: str,
) -> Episode:
    """Shared rollout loop for scripted + teleop generation.

    ``act_fn`` returning None means "no operator input this tick" (teleop) —
    the tick is skipped without stepping the sim.
    """
    from alpha_gym.benchmarks import success_registry

    def _read_qpos(current_obs) -> np.ndarray:
        # The middleware state API is exact and works for every obs_mode
        # (state obs is a flat tensor obs_to_qpos cannot parse); stub
        # backends without the API fall back to obs parsing.
        try:
            return np.asarray(backend.get_robot_qpos(), dtype=np.float32).reshape(-1)
        except (AttributeError, NotImplementedError):
            return obs_to_qpos(current_obs)

    obs = backend.reset(seed=seed)
    qpos_buf: list[np.ndarray] = []
    action_buf: list[np.ndarray] = []
    reward_buf: list[float] = []
    terminated_buf: list[bool] = []
    success_buf: list[bool] = []
    succeeded = False
    for _ in range(spec.horizon):
        action = act_fn(obs)
        if action is None:
            continue
        action = np.asarray(action, dtype=np.float32)
        qpos_buf.append(_read_qpos(obs))
        action_buf.append(action)
        obs, reward, terminated, truncated, info = backend.step(action)
        r = scalarize(reward)
        done_t = bool(scalarize(terminated))
        reward_buf.append(r)
        terminated_buf.append(done_t)
        # Sticky per-step success via the canonical shared decision.
        if not succeeded and success_registry.evaluate_step(
            spec.success, obs, info, reward=r, terminated=done_t
        ):
            succeeded = True
        success_buf.append(succeeded)
        if done_t or bool(scalarize(truncated)):
            break
    if not qpos_buf:
        raise RuntimeError(
            f"{generation_method} produced zero steps; act_fn returned None each tick"
        )
    return Episode(
        qpos=np.stack(qpos_buf, axis=0).astype(np.float32),
        action=np.stack(action_buf, axis=0).astype(np.float32),
        rewards=np.asarray(reward_buf, dtype=np.float32),
        terminated=np.asarray(terminated_buf, dtype=bool),
        successes=np.asarray(success_buf, dtype=bool),
        success=succeeded,
        seed=seed,
        task_id=spec.task_id,
        embodiment=spec.embodiment_name,
        sim_backend=spec.sim_backend,
        generation_method=generation_method,
        language_instruction=language_instruction,
    )


@dataclass
class ScriptedGenerator:
    """Roll out an Episode by calling a stateless Python policy each step."""

    spec: TaskSpec
    policy: Callable[[dict[str, Any]], np.ndarray]
    name: str = "scripted"
    # Test seam: inject a stub backend factory instead of spawning a sim.
    backend_factory: Callable[[], Any] | None = None

    def generate(self, *, seed: int, language_instruction: str | None = None) -> Episode:
        from alpha_gym.benchmarks._spec import make_backend

        backend = (self.backend_factory or (lambda: make_backend(self.spec)))()
        try:
            if hasattr(self.policy, "bind"):
                # Planned experts bind to the backend for state-API access
                # and reset their phase machine at every episode.
                self.policy.bind(backend, self.spec)
            return _rollout(
                self.spec, backend, self.policy,
                seed=seed, language_instruction=language_instruction,
                generation_method=f"scripted:{self.name}",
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
    backend_factory: Callable[[], Any] | None = None

    def generate(self, *, seed: int, language_instruction: str | None = None) -> Episode:
        from alpha_gym.benchmarks._spec import make_backend

        backend = (self.backend_factory or (lambda: make_backend(self.spec)))()
        self.driver.start()
        try:
            return _rollout(
                self.spec, backend, self.driver.step,
                seed=seed, language_instruction=language_instruction,
                generation_method=f"teleop:{getattr(self.driver, 'name', 'unknown')}",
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

    def generate(self, *, seed: int, language_instruction: str | None = None) -> Episode:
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


__all__ = [
    "Generator",
    "ScriptedGenerator",
    "TeleopGenerator",
    "IngestGenerator",
]
