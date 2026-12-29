"""Warm, bounded local simulator leases with per-case reset checks."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from threading import get_ident
from typing import Any

from alpha_gym.envs import make_env
from alpha_gym.simulations.runtime import EpisodeRuntime
from alpha_gym.simulations.state import fingerprint


class SimulatorPool:
    """One pool per worker process. Rendering contexts never migrate between threads.

    A lease must call reset before use. Cache keys include the resolved identity,
    runtime bindings and recipe. RemoteSim lifetimes belong to the remote manager.
    """

    def __init__(self, max_size: int = 1, *, factory=make_env, state_reader=None):
        if type(max_size) is not int or max_size < 1:
            raise ValueError("max_size must be a positive integer")
        self._factory = factory
        self._state_reader = state_reader
        self._owner = get_ident()
        self._max = max_size
        self._closed = False
        self._leased = 0
        self._idle: OrderedDict[str, tuple[Any, str]] = OrderedDict()
        self.rebuilds = 0

    def _check(self):
        if self._closed or self._owner != get_ident():
            raise RuntimeError("Closed pool or different owner thread")

    @contextmanager
    def acquire(self, case, *, recipe=None):
        self._check()
        if case.env_id in ("autolife", "behavior_1k") or "endpoint" in case._runtime:
            raise ValueError("Use a managed RemoteSim lease for remote episodes")
        if self._leased >= self._max:
            raise RuntimeError("All local simulator slots are busy")
        key = fingerprint([case.record(), case._runtime, recipe.record() if recipe else None])
        if key in self._idle:
            env, expected = self._idle.pop(key)
        else:
            if self._leased + len(self._idle) >= self._max:
                _, (old, _) = self._idle.popitem(last=False)
                old.close()
            env, expected = self._factory(case), None
        ep = EpisodeRuntime(
            env,
            owns_env=True,
            recipe=recipe,
            factory=self._factory,
            state_reader=self._state_reader,
            expected_reset=expected,
            pooled=True,
        )
        self._leased += 1
        try:
            yield ep
            if (
                not ep._closed
                and ep._active
                and ep._has_state
                and ep._reset_seed == (recipe.reset_seed(case) if recipe else None)
            ):
                if key in self._idle:
                    self._idle.pop(key)[0].close()
                self._idle[key] = ep.env, ep.reset_digest
                ep._owns_env = False
        finally:
            self._leased -= 1
            self.rebuilds += int(ep.rebuilt)
            ep.close()

    def warm(self, cases):
        digests = []
        for case in cases:
            with self.acquire(case) as ep:
                ep.reset()
                digests.append(ep.reset_digest)
        return digests

    def close(self):
        if self._closed:
            return
        self._check()
        if self._leased:
            raise RuntimeError("Cannot close a pool with active leases")
        self._closed = True
        while self._idle:
            self._idle.popitem()[1][0].close()

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()


_process_pool: SimulatorPool | None = None


def _initialize(max_size, factory):
    from multiprocessing.util import Finalize

    from .threads import configure_worker

    global _process_pool
    configure_worker()
    _process_pool = SimulatorPool(max_size, factory=factory)
    Finalize(None, _process_pool.close, exitpriority=1)


def _execute(callback, case):
    assert _process_pool is not None
    with _process_pool.acquire(case) as ep:
        raw, info = ep.reset()
        return callback(ep, raw, info)


class ParallelSimulators:
    """Run importable rollout functions in persistent spawned, process-local pools."""

    def __init__(self, workers, *, slots_per_worker=1, factory=make_env):
        self._executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_initialize,
            initargs=(slots_per_worker, factory),
        )

    def map(self, callback, cases):
        from itertools import repeat

        return self._executor.map(_execute, repeat(callback), cases)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._executor.shutdown(wait=True, cancel_futures=True)
