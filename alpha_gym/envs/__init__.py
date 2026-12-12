"""A small policy-facing API for Alpha Gym playgrounds and native benchmarks."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from alpha_gym.envs._contract import ActionSpec, EnvBackend, Frame, Info, Observation, Transition

_PLAYGROUNDS = ("playground.franka", "playground.flexiv", "playground.autolife")
_BENCHMARKS = {
    "benchmark.libero_pro": "._libero_pro",
    "benchmark.behavior_1k": "._behavior",
}
Goal = Callable[[EnvBackend, Observation, Info], bool]
_PRESETS: dict[tuple[str, str], tuple[Callable[..., EnvBackend], Goal | None]] = {}


class Env:
    """One active episode with native actions and a common observation envelope."""

    def __init__(self, backend: EnvBackend, env_id: str, task_id: str, goal: Goal | None = None) -> None:
        self._backend = backend
        self._goal = goal
        self.env_id, self.task_id = env_id, task_id
        self._closed = self._reset = self._finished = False

    @property
    def action_spec(self) -> ActionSpec:
        return self._backend.action_spec

    @property
    def camera_names(self) -> tuple[str, ...]:
        return self._backend.camera_names

    @property
    def default_camera(self) -> str | None:
        return self._backend.default_camera

    def _require_reset(self) -> None:
        if self._closed:
            raise RuntimeError("Environment is closed")
        if not self._reset:
            raise RuntimeError("Reset the environment before interacting with the episode")

    def _info(self, info: Info) -> Info:
        return {"success": None, **info, "env_id": self.env_id, "task_id": self.task_id}

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]:
        if self._closed:
            raise RuntimeError("Environment is closed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("seed must be a nonnegative integer or None")
        self._reset = False
        observation, info = self._backend.reset(seed=seed)
        self._reset = True
        self._finished = False
        return observation, self._info(info)

    def step(self, action: Any) -> Transition:
        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has ended. Reset before stepping again")
        prepared = self.action_spec.prepare(action)
        observation, reward, terminated, truncated, info = self._backend.step(prepared)
        if self._goal is not None:
            # Use a free-play backend for authored goals. Native termination
            # can signal a safety failure and always takes precedence.
            try:
                success = not terminated and bool(self._goal(self._backend, observation, info))
            except Exception:
                self._reset = False
                raise
            info = {**info, "success": success}
            terminated = terminated or success
        self._finished = bool(terminated or truncated)
        return observation, float(reward), bool(terminated), bool(truncated), self._info(info)

    def render(self, camera: str | None = None) -> Frame:
        self._require_reset()
        selected = self.default_camera if camera is None else camera
        if selected is None:
            raise NotImplementedError("This environment has no renderable camera")
        if selected not in self.camera_names:
            raise ValueError(f"Unknown camera {selected!r}. Available cameras: {self.camera_names}")
        return self._backend.render(selected)

    def evaluate_terminal(self, **options: Any) -> dict[str, Any]:
        """Run a backend's explicit terminal procedure, where supported."""

        self._require_reset()
        if self._finished:
            raise RuntimeError("Episode has already ended")
        evaluate = getattr(self._backend, "evaluate_terminal", None)
        if evaluate is None:
            raise NotImplementedError("This task has no explicit terminal procedure")
        report = evaluate(**options)
        self._finished = True
        return report

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._backend.close()

    def __enter__(self) -> Env:
        if self._closed:
            raise RuntimeError("Environment is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def list_envs() -> list[str]:
    """List playgrounds and optional benchmarks without importing simulators."""

    return [*_PLAYGROUNDS, *_BENCHMARKS]


def _playground_tasks(env_id: str) -> dict[str, Callable[..., EnvBackend]]:
    from alpha_gym.envs._playground import presets

    custom = {task: factory for (env, task), (factory, _) in _PRESETS.items() if env == env_id}
    return {**presets(env_id), **custom}


def _benchmark(env_id: str) -> Any:
    if env_id not in _BENCHMARKS:
        raise ValueError(f"Unknown environment {env_id!r}. Available environments: {list_envs()}")
    return import_module(_BENCHMARKS[env_id], __name__)


def list_tasks(env_id: str, **options: Any) -> list[str]:
    """List task IDs from the playground presets or configured benchmark catalog."""

    if env_id in _PLAYGROUNDS:
        if options:
            raise TypeError("Playground task discovery takes only an environment ID")
        return list(_playground_tasks(env_id))
    return list(_benchmark(env_id).list_tasks(**options))


def register_playground_preset(
    env_id: str, task_id: str, factory: Callable[..., EnvBackend], *, goal: Goal | None = None
) -> None:
    """Register a trusted Python factory and an optional post-step goal predicate."""

    if env_id not in _PLAYGROUNDS:
        raise ValueError(f"Preset environment must be one of {_PLAYGROUNDS}")
    if not isinstance(task_id, str) or not task_id.strip() or not callable(factory):
        raise ValueError("A preset needs a nonempty task ID and a callable factory")
    if goal is not None and not callable(goal):
        raise ValueError("A preset goal must be callable")
    if task_id in _playground_tasks(env_id):
        raise ValueError(f"Preset already registered: {env_id}/{task_id}")
    _PRESETS[env_id, task_id] = (factory, goal)


def make_env(env_id: str, *, task: str | None = None, **options: Any) -> Env:
    """Build a playground preset or open an explicitly selected native benchmark task."""

    goal = None
    if env_id in _PLAYGROUNDS:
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
    "list_envs",
    "list_tasks",
    "make_env",
    "register_playground_preset",
]
