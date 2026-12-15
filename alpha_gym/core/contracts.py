"""Small environment contract shared by the built-in and upstream adapters."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

Observation = dict[str, Any]
Info = dict[str, Any]
Frame = dict[str, Any]
Transition = tuple[Observation, float, bool, bool, Info]


class StepRejectedError(ValueError):
    """The attempted action did not advance the simulator."""

    def __init__(self, message: str, *, reset_required: bool = False) -> None:
        super().__init__(message)
        self.reset_required = reset_required


class StepUncertainError(RuntimeError):
    """A transition could not be confirmed. Reset before submitting more actions."""


@dataclass(frozen=True)
class EnvCapabilities:
    """Optional operations offered by the current reset configuration.

    Individual operations can still require a particular episode state, such as
    a fresh reset for reset geometry or a final hold for terminal evaluation.
    """

    viewer_camera: bool = False
    robot_state: bool = False
    simulation_geometry: bool = False
    mobile_control: bool = False
    navigation_frames: bool = False
    pose_path: bool = False
    reset_task_geometry: bool = False
    configured_transfer: bool = False
    terminal_evaluation: bool = False


def reset_identity(info: Mapping[str, Any]) -> Info:
    """Project reset metadata onto fields used to verify a case across runs."""

    keys = (
        "env_id",
        "task_id",
        "seed",
        "direction",
        "object_name",
        "target_position",
        "program_id",
        "replica_index",
        "instance",
        "instance_id",
        "native_instance",
        "protocol_id",
        "manifest_sha256",
        "layout_id",
        "style_id",
        "exploration_only",
        "archive_sha256",
        "checksums_sha256",
        "native_task_id",
        "init_mode",
        "split",
        "reset_audit",
        "reset_sha256",
        "backend",
        "horizon",
        "control_dt",
        "physics_dt",
        "revision",
        "libero_revision",
        "robosuite_revision",
        "task_catalog_sha256",
    )
    identity = {key: deepcopy(info[key]) for key in keys if key in info}
    if isinstance(audit := identity.get("reset_audit"), dict):
        # An episode counter depends on worker lifetime, not on the resolved scene.
        audit.pop("reset_index", None)
    if isinstance(sources := info.get("identity"), Mapping):
        identity["identity"] = {
            name: {key: deepcopy(item) for key, item in value.items() if key != "source_root"}
            if isinstance(value, Mapping)
            else deepcopy(value)
            for name, value in sources.items()
        }
    return identity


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
    """The adapter boundary. Backends may additionally declare EnvCapabilities."""

    @property
    def action_spec(self) -> ActionSpec: ...

    @property
    def camera_names(self) -> tuple[str, ...]: ...

    @property
    def default_camera(self) -> str | None: ...

    def reset(self, *, seed: int | None = None) -> tuple[Observation, Info]: ...

    def step(self, action: np.ndarray) -> Transition:
        """Advance one tick or raise StepRejectedError if the action was never applied."""
        ...

    def render(self, camera: str) -> Frame: ...

    def close(self) -> None: ...
