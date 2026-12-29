"""Single-writer host runtime for local and RemoteSim environments."""

from __future__ import annotations

import threading
from copy import deepcopy
from typing import Any
from uuid import uuid4

import numpy as np

from alpha_gym.benchmarks.libero_reset import training_scope
from alpha_gym.core.contracts import StepRejectedError, StepUncertainError, reset_identity
from alpha_gym.envs import make_env
from alpha_gym.simulations.randomization import SceneRecipe
from alpha_gym.simulations.state import fingerprint, physics_step, read_state

from .derive import derive_trajectory
from .recovery import Checkpoint, RecoveryError, fork

__all__ = ["EpisodeRuntime", "Checkpoint", "PhysicsClockError", "RecoveryError", "derive_trajectory"]


class PhysicsClockError(StepUncertainError):
    """A simulator stopped advancing or reset itself during an action."""

    def __init__(self, previous: int, current: int):
        super().__init__(previous, current)
        self.previous = previous
        self.current = current

    def __str__(self):
        return f"Nonmonotonic physics clock ({self.previous} -> {self.current}). Reset required"


class EpisodeRuntime:
    """Own one episode. Only the host may access the underlying Env and checkpoints.

    The wrapper can borrow an environment from an existing context manager.
    Passing a factory is required to reuse a custom environment when branching.
    """

    def __init__(
        self,
        env,
        *,
        owns_env=False,
        factory=make_env,
        state_reader=None,
        recipe: SceneRecipe | None = None,
        expected_reset: str | None = None,
        pooled=False,
    ):
        self.env = env
        self._case = env.case
        self._factory = factory
        self._owns_env = owns_env
        self._reader = state_reader or read_state
        self.recipe = recipe
        self._expected_reset = expected_reset
        self._pooled = pooled
        self._owner = threading.get_ident()
        self._closed = self._active = self._ended = False
        self._actions: list[np.ndarray] = []
        self._info: dict = {}
        self._observation: dict = {}
        self.physics_step: int | None = None
        self.lineage: dict[str, Any] = {}
        self.recovery_level = "C"
        self.reset_digest = self.episode_id = ""
        self.uncertain = False
        self.rebuilt = False

    @classmethod
    def open(cls, case, *, factory=make_env, **kwargs):
        return cls(factory(case), owns_env=True, factory=factory, **kwargs)

    def _check(self, *, active=True):
        if self._closed or self._owner != threading.get_ident():
            raise RuntimeError("Closed episode or wrong writer thread")
        if active and not self._active:
            raise RuntimeError("Reset required before interacting with the episode")

    @property
    def tick(self) -> int:
        return len(self._actions)

    def _start(self, seed):
        with training_scope(self.env):
            raw, info = self.env.reset(seed=seed)
        if info.get("control_step", 0) != 0:
            raise RuntimeError("Reset did not start at step zero")
        self._physics_origin = 0 if "physics_step" in info else (physics_step(self.env, info) or 0)
        self.physics_step = physics_step(self.env, info, self._physics_origin)
        if self.recipe:
            settings = self.recipe.apply_physics(self.env)
            raw = self.recipe.observe(self.env, raw, 0)
            info = {**info, "variation": {"recipe": self.recipe.record(), "measured": settings}}
        self._info = info
        self._observation = raw
        self._reset_seed = seed
        physical = self._reader(self.env, info)
        self._has_state = physical is not None
        self.reset_digest = fingerprint(
            [reset_identity(info), self.env.action_spec.contract, physical, raw, info.get("variation")]
        )

    def reset(self, *, seed=None):
        self._check(active=False)
        self._active = False
        if self._pooled and seed is not None:
            raise ValueError("Acquire the matching seeded case for a pooled reset")
        if self.recipe:
            if seed is not None:
                raise ValueError("Use the recipe's layout stream to select the reset seed")
            seed = self.recipe.reset_seed(self._case)
        # A warm worker must reproduce the first measured reset on every
        # acquisition, including repeated resets within a single lease.
        self._start(seed)
        if self._expected_reset and self._expected_reset != self.reset_digest:
            if not self._owns_env:
                raise RuntimeError("Pooled worker returned an inconsistent initial state")
            self.env.close()
            self.env = self._factory(self._case)
            self.rebuilt = True
            self._start(seed)
            if self._expected_reset != self.reset_digest:
                raise RuntimeError("Fresh simulator could not reproduce the original reset")
        if self._pooled:
            self._expected_reset = self.reset_digest
        self._active = True
        self._ended = self.uncertain = False
        self._actions.clear()
        self.episode_id = uuid4().hex
        self.lineage = {}
        self.recovery_level = "C"
        return self._observation, self._info

    def observe(self):
        self._check()
        return deepcopy(self._observation)

    def _accept(self, obs, info, requested):
        expected = self.tick + 1
        if info.get("control_step", expected) != expected:
            raise RuntimeError("Reported control step disagrees with confirmed prefix")
        physical = physics_step(self.env, info, self._physics_origin)
        if self.physics_step is not None and physical is not None and physical <= self.physics_step:
            raise PhysicsClockError(self.physics_step, physical)
        self.physics_step = physical
        if self.recipe:
            obs = self.recipe.observe(self.env, obs, expected)
        self._info = info
        self._observation = obs
        self._actions.append(requested)

    def step(self, action):
        self._check()
        if self._ended:
            raise RuntimeError("Episode has ended")
        try:
            requested = self.env.action_spec.prepare(action).copy()
            dispatched = self.recipe.action(requested) if self.recipe else requested
        except (TypeError, ValueError) as exc:
            raise StepRejectedError(str(exc)) from exc
        try:
            obs, reward, term, trunc, info = self.env.step(dispatched.copy())
            if self.recipe and self.recipe.control_gain:
                info = {**info, "dispatched_action": dispatched}
            self._accept(obs, info, requested)
        except StepRejectedError as exc:
            self._active = not exc.reset_required
            raise
        except Exception as exc:
            self._active = False
            self.uncertain = True
            if isinstance(exc, StepUncertainError):
                raise
            raise StepUncertainError("Cannot confirm control tick. Reset required") from exc
        self._ended = bool(term or trunc)
        return self._observation, reward, term, trunc, info

    def checkpoint(self) -> Checkpoint:
        self._check()
        return Checkpoint.capture(self)

    def fork(self, checkpoint: Checkpoint, *, probes=None) -> EpisodeRuntime:
        """Create a new, independent branch. The parent is never stepped for verification."""
        self._check()
        return fork(self, checkpoint, probes)

    def close(self):
        if not self._closed:
            self._check(active=False)
            self._closed = True
            if self._owns_env:
                self.env.close()

    def __enter__(self):
        self._check(active=False)
        return self

    def __exit__(self, *_):
        self.close()
