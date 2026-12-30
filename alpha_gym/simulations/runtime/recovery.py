"""Verified branch creation. Recovery grades apply only to the tested prefix."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alpha_gym.core.contracts import StepUncertainError
from alpha_gym.core.environment import Env
from alpha_gym.simulations.state import fingerprint
from alpha_gym.simulations.state.bullet import BulletSnapshot
from alpha_gym.simulations.state.libero import LiberoSnapshot

_REMOTE = {"autolife", "behavior_1k"}


class RecoveryError(RuntimeError):
    """A pairing could not be verified and must be excluded from the data."""


def _evidence(ep):
    world = ep._reader(ep.env, ep._info)
    if world is None:
        raise RecoveryError("No privileged physical evidence to verify this backend")
    return fingerprint(
        [
            world,
            ep._observation,
            ep.tick,
            ep.physics_step,
            ep._ended,
            ep._info.get("success"),
            ep._info.get("native_metrics"),
            ep._info.get("executed_action"),
        ]
    )


@dataclass(frozen=True)
class Checkpoint:
    episode_id: str
    tick: int
    reset_digest: str
    state_digest: str
    prefix_digest: str
    _snapshot: BulletSnapshot | LiberoSnapshot | None = field(repr=False)
    _info: dict[str, Any] = field(repr=False)
    _observation: dict[str, Any] = field(repr=False)
    _physics_step: int | None

    @classmethod
    def capture(cls, ep):
        if ep._ended or ep.env.env_id in _REMOTE or ep._case is None or "endpoint" in ep._case._runtime:
            raise RecoveryError("Cannot branch a terminal, remote or unbound episode")
        snapshot = None
        # Task decorators can have their own progress trackers. Reconstruct
        # them by replay, never by restoring only their wrapped environment.
        native = type(ep.env) is Env and ep.env._goal is None
        if native and ep.env.env_id == "dual_franka":
            snapshot = BulletSnapshot.capture(ep.env)
        elif native and ep.env.env_id == "libero_pro":
            snapshot = LiberoSnapshot.capture(ep.env)
        return cls(
            ep.episode_id,
            ep.tick,
            ep.reset_digest,
            _evidence(ep),
            fingerprint(ep._actions),
            snapshot,
            deepcopy(ep._info),
            ep.observe(),
            ep.physics_step,
        )


@contextmanager
def _rng_scope():
    """Robosuite reseeds global RNGs on reset. Isolate private verification trials."""
    import random

    py, np_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


def _open(parent, cp, use_snapshot):
    branch = type(parent).open(
        parent._case, factory=parent._factory, state_reader=parent._reader, recipe=parent.recipe
    )
    try:
        branch.reset(seed=parent._reset_seed if parent.recipe is None else None)
        if branch.reset_digest != cp.reset_digest:
            raise RecoveryError("Reset digest mismatch")
        actions = parent._actions[: cp.tick]
        if use_snapshot:
            cp._snapshot.restore(branch.env)
            branch._actions = list(actions)
            branch._observation = deepcopy(cp._observation)
            branch._info = deepcopy(cp._info)
            branch.physics_step = cp._physics_step
        else:
            for action in actions:
                branch.step(action)
        if cp.state_digest != _evidence(branch):
            raise RecoveryError("Physical state, observation or clock mismatch after restoration")
        return branch
    except BaseException:
        branch.close()
        raise


def _probe(branch, probes):
    outcomes = []
    for action in probes:
        _, reward, term, trunc, _ = branch.step(action)
        outcomes.append((_evidence(branch), reward, term, trunc))
        if term or trunc:
            break
    return fingerprint(outcomes)


def _default_probes(parent, cp):
    if cp.tick:
        # A confirmed native action exercises the same controller as the prefix.
        return [parent._actions[cp.tick - 1]] * 2
    env = parent.env
    if env.env_id == "dual_franka":
        values = []
        for arm in ("left", "right"):
            state = cp._snapshot.controller["world"]["robots"][arm] if cp._snapshot else env.robot_state(arm)
            if env.action_spec.frame == "joint":
                joint = state["qpos"] if "position" in env.action_spec.contract else np.zeros(7)
                values.extend([*joint, state["gripper_width_m"], 20.0])
            else:
                values.extend([*np.zeros(6), state["gripper_width_m"]])
        return [values] * 2
    return [np.zeros(env.action_spec.shape)] * 2


def fork(parent, cp, probes):
    if cp.episode_id != parent.episode_id or cp.reset_digest != parent.reset_digest:
        raise RecoveryError("Stale checkpoint")
    if cp.tick > parent.tick or cp.prefix_digest != fingerprint(parent._actions[: cp.tick]):
        raise RecoveryError("Incorrect confirmed prefix")
    commands = list(probes) if probes is not None else _default_probes(parent, cp)
    if not commands:
        raise ValueError("At least one verification command is required")
    parent.recovery_level = "C"
    with _rng_scope():
        # Independent replay is the reference. Probes are discarded, never rewound
        # into the training history. Check individual capabilities at this fork.
        with _open(parent, cp, False) as reference:
            expected = _probe(reference, commands)
        level = "B"
        if cp._snapshot is not None:
            try:
                with _open(parent, cp, True) as test:
                    if _probe(test, commands) == expected:
                        level = "A"
            except StepUncertainError:
                raise
            except (RecoveryError, ValueError):
                pass
        if level == "B":
            with _open(parent, cp, False) as replay:
                if _probe(replay, commands) != expected:
                    raise RecoveryError("Independent probe responses diverged")
        branch = _open(parent, cp, level == "A")
    branch.lineage = {
        "parent_episode_id": cp.episode_id,
        "fork_step": cp.tick,
        "prefix_digest": cp.prefix_digest,
        "state_digest": cp.state_digest,
        "reset_digest": cp.reset_digest,
        "recovery_level": level,
        "probe_digest": fingerprint(commands),
        "response_digest": expected,
    }
    branch.recovery_level = parent.recovery_level = level
    return branch
