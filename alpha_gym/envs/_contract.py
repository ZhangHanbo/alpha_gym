"""Small environment contract shared by the built-in and upstream adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

Observation = dict[str, Any]
Info = dict[str, Any]
Frame = dict[str, Any]
Transition = tuple[Observation, float, bool, bool, Info]


@dataclass(frozen=True)
class ActionSpec:
    """Native action layout. Bounds describe the controller's input domain."""

    contract: str
    shape: tuple[int, ...]
    dtype: str
    frame: str
    components: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    low: np.ndarray | None = None
    high: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.contract or not self.frame or not self.shape or any(size <= 0 for size in self.shape):
            raise ValueError("An action spec needs a contract, frame and nonempty shape")
        dtype = np.dtype(self.dtype)
        if dtype.kind != "f":
            raise ValueError("Native action vectors must use a floating point dtype")
        object.__setattr__(self, "dtype", dtype.name)
        for name in ("low", "high"):
            value = getattr(self, name)
            if value is None:
                continue
            bound = np.array(value, dtype=np.float64, copy=True)
            if bound.shape != self.shape or np.isnan(bound).any():
                raise ValueError(f"Action {name} bound must have shape {self.shape} and contain no NaNs")
            bound.setflags(write=False)
            object.__setattr__(self, name, bound)
        if self.low is not None and self.high is not None and (self.low > self.high).any():
            raise ValueError("Action lower bounds exceed upper bounds")

    def prepare(self, action: Any) -> np.ndarray:
        """Validate representation before dispatch; limit behavior stays native."""

        array = np.asarray(action)
        if array.shape != self.shape or array.dtype.kind not in "fiu":
            raise ValueError(f"{self.contract} needs a real action of shape {self.shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(array, dtype=self.dtype)
        if not np.isfinite(array).all():
            raise ValueError(f"{self.contract} requires finite action values")
        return array


class EnvBackend(Protocol):
    """The adapter boundary. Each backend owns its simulator and any transport."""

    @property
    def action_spec(self) -> ActionSpec: ...

    @property
    def camera_names(self) -> tuple[str, ...]: ...

    @property
    def default_camera(self) -> str | None: ...

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]: ...

    def step(self, action: np.ndarray) -> Transition: ...

    def render(self, camera: str) -> Frame: ...

    def close(self) -> None: ...
