"""Explicit registry for versioned simulator runtime factories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    RuntimeContractError,
    SimRuntimeV2,
)

RuntimeBuilder = Callable[..., SimRuntimeV2]
ActionAdapter = Callable[[np.ndarray], ActionCommand]


class UnknownRuntimeError(KeyError):
    """A TaskSpec references a runtime id that was not registered."""


class UnsupportedRuntimeBackendError(ValueError):
    """A registered runtime cannot execute on the requested backend."""


@dataclass(frozen=True)
class RuntimeFactorySpec:
    """Serializable identity plus callables needed to construct one runtime."""

    runtime_id: str
    api_version: int
    supported_backends: tuple[str, ...]
    build_runtime: RuntimeBuilder
    action_adapter: ActionAdapter
    default_camera: str = "base_0_rgb"
    primary_robot: str | None = None

    def __post_init__(self) -> None:
        if not self.runtime_id or self.api_version != 2:
            raise ValueError("RuntimeFactorySpec requires a non-empty id and api_version=2")
        if not self.supported_backends:
            raise ValueError(f"runtime {self.runtime_id!r} declares no supported backend")


_REGISTRY: dict[str, RuntimeFactorySpec] = {}
REGISTRY = MappingProxyType(_REGISTRY)


def register_runtime(factory: RuntimeFactorySpec) -> None:
    if factory.runtime_id in _REGISTRY:
        raise ValueError(f"runtime factory already registered: {factory.runtime_id}")
    _REGISTRY[factory.runtime_id] = factory


def get_runtime_factory(runtime_id: str) -> RuntimeFactorySpec:
    try:
        return _REGISTRY[runtime_id]
    except KeyError as exc:
        raise UnknownRuntimeError(
            f"unknown runtime {runtime_id!r}; known: {sorted(_REGISTRY)}"
        ) from exc


def build_runtime(runtime_id: str, *, backend: str, **kwargs: Any) -> SimRuntimeV2:
    factory = get_runtime_factory(runtime_id)
    if backend not in factory.supported_backends:
        raise UnsupportedRuntimeBackendError(
            f"runtime {runtime_id!r} does not support backend {backend!r}; "
            f"supported={factory.supported_backends}"
        )
    runtime = factory.build_runtime(backend=backend, **kwargs)
    if not isinstance(runtime, SimRuntimeV2):
        raise RuntimeContractError(
            f"runtime factory {runtime_id!r} returned {type(runtime).__name__}, "
            "which does not satisfy SimRuntimeV2"
        )
    return runtime


__all__ = [
    "ActionAdapter",
    "REGISTRY",
    "RuntimeBuilder",
    "RuntimeFactorySpec",
    "UnknownRuntimeError",
    "UnsupportedRuntimeBackendError",
    "build_runtime",
    "get_runtime_factory",
    "register_runtime",
]
