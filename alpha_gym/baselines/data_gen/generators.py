"""Simulator-independent scripted and injected-driver episode generators."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from alpha_gym.baselines.dataset_io import Episode
from alpha_gym.benchmarks._spec import TaskSpec
from alpha_gym.simulations.obs_utils import backend_qpos, scalarize


@contextmanager
def _managed_backend(backend: Any):
    """Always close; preserve a rollout exception if cleanup also fails."""
    try:
        yield backend
    except BaseException:
        try:
            backend.close()
        except Exception:
            import logging

            logging.getLogger(__name__).exception("Backend cleanup failed after rollout failure")
        raise
    else:
        backend.close()


@contextmanager
def _started_driver(driver: Any):
    """Stop a started driver even on interruption, without hiding rollout errors."""
    driver.start()
    try:
        yield driver
    except BaseException:
        try:
            driver.stop()
        except Exception:
            import logging

            logging.getLogger(__name__).exception("Driver cleanup failed after rollout failure")
        raise
    else:
        driver.stop()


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
        qpos_buf.append(backend_qpos(backend, obs))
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
        raise RuntimeError(f"{generation_method} produced zero steps; act_fn returned None each tick")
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

        backend = (
            self.backend_factory()
            if self.backend_factory is not None
            else make_backend(self.spec, sim_kwargs_override={"seed": seed})
        )
        with _managed_backend(backend):
            if hasattr(self.policy, "bind"):
                # Planned experts bind to the backend for state-API access
                # and reset their phase machine at every episode.
                self.policy.bind(backend, self.spec)
            return _rollout(
                self.spec,
                backend,
                self.policy,
                seed=seed,
                language_instruction=language_instruction,
                generation_method=f"scripted:{self.name}",
            )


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

        backend = (
            self.backend_factory()
            if self.backend_factory is not None
            else make_backend(self.spec, sim_kwargs_override={"seed": seed})
        )
        with _managed_backend(backend), _started_driver(self.driver):
            return _rollout(
                self.spec,
                backend,
                self.driver.step,
                seed=seed,
                language_instruction=language_instruction,
                generation_method=f"teleop:{getattr(self.driver, 'name', 'unknown')}",
            )


# ────────────────────────────────────────────────────────────────────────────


__all__ = ["Generator", "ScriptedGenerator", "TeleopGenerator"]
