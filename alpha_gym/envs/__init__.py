"""A small policy-facing API for Alpha Gym playgrounds and native benchmarks."""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from importlib import import_module
from threading import RLock
from typing import Any

from alpha_gym.catalog.native import BENCHMARKS as _BENCHMARKS
from alpha_gym.catalog.native import DISPLAY
from alpha_gym.catalog.native import PLAYGROUNDS as _PLAYGROUNDS
from alpha_gym.core.contracts import (
    ActionSpec,
    EnvBackend,
    EnvCapabilities,
    StepRejectedError,
    StepUncertainError,
    reset_identity,
)
from alpha_gym.core.contracts import Frame as Frame
from alpha_gym.core.contracts import Info as Info
from alpha_gym.core.contracts import Observation as Observation
from alpha_gym.core.contracts import Transition as Transition
from alpha_gym.core.environment import Env, Goal

_PRESETS: dict[tuple[str, str], tuple[Callable[..., EnvBackend], Goal | None]] = {}


def list_envs(*, kind: str | None = None, legacy: bool = False) -> list[str]:
    """List playgrounds and optional benchmarks without importing simulators."""

    from alpha_gym.catalog import list_envs as environments

    return environments(kind=kind, legacy=legacy)


def describe(env_id: str) -> dict[str, Any]:
    """Return static catalog metadata without importing an upstream simulator."""
    if env_id not in DISPLAY:
        from alpha_gym.catalog import ALIASES, PROTOCOLS, canonical_id

        canonical = canonical_id(env_id)
        result = describe(ALIASES[canonical])
        result.update(
            env_id=canonical,
            kind="benchmark" if env_id in PROTOCOLS else result["kind"],
            protocols=[k for k, v in PROTOCOLS.items() if v == canonical],
        )
        return result
    label, robot, _ = DISPLAY[env_id]
    return {
        "env_id": env_id,
        "name": label,
        "embodiment": robot,
        "kind": "playground" if env_id in _PLAYGROUNDS else "benchmark",
    }


def preflight(env_id: str, *, task: str | None = None, **options: Any) -> dict[str, Any]:
    """Check catalog membership or a native case, never reset or advance a world.

    A catalog-only result does not verify a runtime, an endpoint or a controller.
    """
    if env_id not in DISPLAY:
        from alpha_gym.core.cases import resolve_case

        from .cases import RUNTIME_OPTIONS

        runtime = {k: options.pop(k) for k in list(options) if k in RUNTIME_OPTIONS}
        case = resolve_case(env_id, task=task, **options).bind(**runtime)
        native, preset, settings = case.native()
        if native in _BENCHMARKS and (check := getattr(_benchmark(native), "preflight", None)) is not None:
            return {
                **describe(env_id),
                "task_id": case.task_id,
                "case": case.record(),
                "checked": "native_case",
                **check(task=preset, **settings),
            }
        return {**describe(env_id), "task_id": case.task_id, "case": case.record(), "checked": "catalog"}
    metadata = describe(env_id)
    if env_id in _PLAYGROUNDS and task is None:
        task = "free_play"
    if not isinstance(task, str) or not task:
        raise ValueError(f"{env_id} requires an explicit task ID")
    check = getattr(_benchmark(env_id), "preflight", None) if env_id in _BENCHMARKS else None
    if check is not None:
        return {**metadata, "task_id": task, "checked": "native_case", **check(task=task, **options)}
    if task not in list_tasks(env_id):
        raise ValueError(f"Unknown task {task!r} for {env_id}")
    return {**metadata, "task_id": task, "checked": "catalog"}


_PRESET_IMPORT_LOCK = RLock()


def _load_presets() -> None:
    """An operator can configure the same trusted registrations in each isolated runtime."""
    configured = os.environ.get("ALPHA_GYM_PRESET_MODULES", "")
    if not configured:
        return
    with _PRESET_IMPORT_LOCK:
        for name in configured.split(","):
            name = name.strip()
            if name:
                if not all(part.isidentifier() for part in name.split(".")):
                    raise ValueError(f"Invalid Python preset module name {name!r}")
                # Importlib caches loaded modules, including the current module
                # during recursive discovery from its registration code.
                import_module(name)


def _playground_tasks(env_id: str) -> dict[str, Callable[..., EnvBackend]]:
    from alpha_gym.playground.presets import presets

    custom = {task: factory for (env, task), (factory, _) in _PRESETS.items() if env == env_id}
    return {**presets(env_id), **custom}


def _benchmark(env_id: str) -> Any:
    if env_id not in _BENCHMARKS:
        raise ValueError(f"Unknown environment {env_id!r}. Available environments: {list_envs()}")
    return import_module(_BENCHMARKS[env_id], __name__)


def list_tasks(env_id: str, **options: Any) -> list[str]:
    """List task IDs from the playground presets or configured benchmark catalog."""

    if env_id not in DISPLAY:
        from alpha_gym.catalog import list_tasks as discover

        return discover(env_id, **options)
    if env_id in _PLAYGROUNDS:
        if options:
            raise TypeError("Playground task discovery takes only an environment ID")
        _load_presets()
        return list(_playground_tasks(env_id))
    return list(_benchmark(env_id).list_tasks(**options))


def register_playground_preset(
    env_id: str, task_id: str, factory: Callable[..., EnvBackend], *, goal: Goal | None = None
) -> None:
    """Register a trusted Python factory and an optional post-step goal predicate."""

    from alpha_gym.catalog import ALIASES

    env_id = ALIASES.get(env_id, env_id)
    if env_id not in _PLAYGROUNDS:
        raise ValueError(f"Preset environment must be one of {_PLAYGROUNDS}")
    if not isinstance(task_id, str) or not task_id.strip() or not callable(factory):
        raise ValueError("A preset needs a nonempty task ID and a callable factory")
    if goal is not None and not callable(goal):
        raise ValueError("A preset goal must be callable")
    if task_id in _playground_tasks(env_id):
        raise ValueError(f"Preset already registered: {env_id}/{task_id}")
    _PRESETS[env_id, task_id] = (factory, goal)


def make_env(env_id: Any, *, task: str | None = None, **options: Any) -> Env:
    """Build a playground preset or open an explicitly selected native benchmark task."""

    if not isinstance(env_id, str) or env_id not in DISPLAY:
        from alpha_gym.core.cases import Case, resolve_case

        from .cases import RUNTIME_OPTIONS

        if isinstance(env_id, str):
            from alpha_gym.catalog import ALIASES, PLAYGROUNDS

            if env_id in PLAYGROUNDS:
                _load_presets()
                if task is not None and (ALIASES[env_id], task) in _PRESETS:
                    plugin = _native_env(ALIASES[env_id], task=task, **options)
                    plugin.env_id = env_id
                    return plugin
        runtime = {k: options.pop(k) for k in list(options) if k in RUNTIME_OPTIONS}
        if isinstance(env_id, Case):
            if options or task is not None:
                raise ValueError("A resolved case only accepts runtime overrides")
            case = Case.from_record(env_id.record(), runtime_options=env_id._runtime)
        else:
            case = resolve_case(env_id, task=task, **options)
        native, preset, settings = case.bind(**runtime).native()
        env = _native_env(native, task=preset, **settings)
        env.env_id, env.task_id, env.case = case.env_id, case.task_id, case
        return env
    from alpha_gym.catalog import CANONICAL

    warnings.warn(
        f"{env_id} is a legacy ID. Use {CANONICAL[env_id]} for new cases.", DeprecationWarning, stacklevel=2
    )
    return _native_env(env_id, task=task, **options)


def _native_env(env_id: str, *, task: str | None = None, **options: Any) -> Env:
    goal = None
    if env_id in _PLAYGROUNDS:
        _load_presets()
        presets = _playground_tasks(env_id)
        task = "free_play" if task is None else task
        if task not in presets:
            raise ValueError(f"Unknown preset {task!r} for {env_id}. Available presets: {list(presets)}")
        backend = presets[task](**options)
        if (env_id, task) in _PRESETS:
            goal = _PRESETS[env_id, task][1]
    else:
        module = _benchmark(env_id)
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"{env_id} requires an explicit task ID")
        backend = module.make(task=task, **options)
    return Env(backend, env_id, task, goal)


__all__ = [
    "ActionSpec",
    "Env",
    "EnvBackend",
    "EnvCapabilities",
    "StepRejectedError",
    "StepUncertainError",
    "describe",
    "preflight",
    "list_envs",
    "list_tasks",
    "make_env",
    "register_playground_preset",
    "reset_identity",
]
