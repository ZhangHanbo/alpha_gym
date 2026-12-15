"""Typed multi-robot runtime contracts.

The :class:`SimBackend` facade keeps rollout and evaluation APIs stable.
Dual-arm environments use named robot states and explicit action contracts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from alpha_gym.simulations.base import EmbodimentSpec, SimBackend


class RuntimeContractError(ValueError):
    """Raised when an action or observation violates its declared contract."""


class RuntimeActionRejectedError(RuntimeContractError):
    """The runtime rejected the command before applying any action."""


class AmbiguousRobotError(RuntimeError):
    """Raised when a single-robot accessor is used for a multi-robot world."""


_ACTION_FRAMES = {"world", "base", "ee", "joint"}


def _array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
    ndim: int | None = None,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Copy and validate an array crossing the public runtime boundary."""

    result = np.asarray(value, dtype=dtype)
    if shape is not None and result.shape != shape:
        raise RuntimeContractError(f"{name} must have shape {shape}, got {result.shape}")
    if ndim is not None and result.ndim != ndim:
        raise RuntimeContractError(f"{name} must be {ndim}-D, got shape {result.shape}")
    if not np.isfinite(result).all():
        raise RuntimeContractError(f"{name} must contain only finite values")
    result = result.copy()
    result.flags.writeable = False
    return result


def _finite_float(value: Any, *, name: str, nonnegative: bool = False) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise RuntimeContractError(f"{name} must be finite")
    if nonnegative and result < 0.0:
        raise RuntimeContractError(f"{name} must be non-negative")
    return result


@dataclass(frozen=True)
class ActionCommand:
    """Versioned flat action at a runtime boundary."""

    values: np.ndarray
    contract: str
    frame: Literal["world", "base", "ee", "joint"]

    def __post_init__(self) -> None:
        if not isinstance(self.contract, str) or not self.contract.strip():
            raise RuntimeContractError("action contract must be a non-empty versioned identifier")
        if self.frame not in _ACTION_FRAMES:
            raise RuntimeContractError(f"action frame must be one of {sorted(_ACTION_FRAMES)}")
        object.__setattr__(
            self,
            "values",
            _array(self.values, name="action values", ndim=1),
        )


@dataclass(frozen=True)
class RobotState:
    """Named robot state in canonical world/wxyz conventions."""

    name: str
    qpos: np.ndarray
    qvel: np.ndarray
    ee_pose_wxyz: np.ndarray
    gripper_width_m: float

    def __post_init__(self) -> None:
        if not self.name:
            raise RuntimeContractError("robot state name must be non-empty")
        qpos = _array(self.qpos, name=f"{self.name}.qpos", ndim=1)
        qvel = _array(self.qvel, name=f"{self.name}.qvel", ndim=1)
        if qpos.shape != qvel.shape:
            raise RuntimeContractError(
                f"{self.name} qpos/qvel shapes must match, got {qpos.shape}/{qvel.shape}"
            )
        object.__setattr__(self, "qpos", qpos)
        object.__setattr__(self, "qvel", qvel)
        object.__setattr__(
            self,
            "ee_pose_wxyz",
            _array(self.ee_pose_wxyz, name=f"{self.name}.ee_pose_wxyz", shape=(7,)),
        )
        object.__setattr__(
            self,
            "gripper_width_m",
            _finite_float(
                self.gripper_width_m,
                name=f"{self.name}.gripper_width_m",
                nonnegative=True,
            ),
        )


@dataclass(frozen=True)
class EntityState:
    """Rigid-entity state in world coordinates."""

    name: str
    pose_wxyz: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray

    def __post_init__(self) -> None:
        if not self.name:
            raise RuntimeContractError("entity state name must be non-empty")
        object.__setattr__(
            self,
            "pose_wxyz",
            _array(self.pose_wxyz, name=f"{self.name}.pose_wxyz", shape=(7,)),
        )
        object.__setattr__(
            self,
            "linear_velocity",
            _array(self.linear_velocity, name=f"{self.name}.linear_velocity", shape=(3,)),
        )
        object.__setattr__(
            self,
            "angular_velocity",
            _array(self.angular_velocity, name=f"{self.name}.angular_velocity", shape=(3,)),
        )


@dataclass(frozen=True)
class Contact:
    """Engine-independent contact record."""

    body_a: str
    link_a: str
    body_b: str
    link_b: str
    position_world: np.ndarray
    normal_on_b_world: np.ndarray
    distance_m: float
    normal_force_n: float
    lateral_force_n: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ("body_a", "link_a", "body_b", "link_b"):
            if not getattr(self, field_name):
                raise RuntimeContractError(f"contact {field_name} must be non-empty")
        object.__setattr__(
            self,
            "position_world",
            _array(self.position_world, name="contact.position_world", shape=(3,)),
        )
        object.__setattr__(
            self,
            "normal_on_b_world",
            _array(self.normal_on_b_world, name="contact.normal_on_b_world", shape=(3,)),
        )
        object.__setattr__(self, "distance_m", _finite_float(self.distance_m, name="contact.distance_m"))
        object.__setattr__(
            self,
            "normal_force_n",
            _finite_float(self.normal_force_n, name="contact.normal_force_n", nonnegative=True),
        )
        object.__setattr__(
            self,
            "lateral_force_n",
            _finite_float(self.lateral_force_n, name="contact.lateral_force_n", nonnegative=True),
        )


@dataclass(frozen=True)
class CameraFrame:
    """A synchronized camera observation."""

    name: str
    rgb: np.ndarray
    depth_m: np.ndarray | None
    intrinsics: np.ndarray
    extrinsics_world_from_camera: np.ndarray
    physics_step: int
    control_step: int
    depth_valid: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise RuntimeContractError("camera frame name must be non-empty")
        rgb = np.asarray(self.rgb)
        if rgb.ndim != 3 or rgb.shape[2] not in {3, 4}:
            raise RuntimeContractError(f"camera rgb must have shape (H,W,3|4), got {rgb.shape}")
        if not np.issubdtype(rgb.dtype, np.integer) and not np.isfinite(rgb).all():
            raise RuntimeContractError("camera rgb must contain finite values")
        rgb = rgb.copy()
        rgb.flags.writeable = False
        object.__setattr__(self, "rgb", rgb)
        if self.depth_m is not None:
            object.__setattr__(
                self,
                "depth_m",
                _array(
                    self.depth_m,
                    name="camera depth_m",
                    shape=rgb.shape[:2],
                    dtype=np.float32,
                ),
            )
        if self.depth_valid is not None:
            if self.depth_m is None:
                raise RuntimeContractError("depth validity requires a depth image")
            object.__setattr__(
                self,
                "depth_valid",
                _array(self.depth_valid, name="camera depth_valid", shape=rgb.shape[:2], dtype=np.bool_),
            )
        object.__setattr__(
            self,
            "intrinsics",
            _array(self.intrinsics, name="camera intrinsics", shape=(3, 3)),
        )
        object.__setattr__(
            self,
            "extrinsics_world_from_camera",
            _array(
                self.extrinsics_world_from_camera,
                name="camera extrinsics_world_from_camera",
                shape=(4, 4),
            ),
        )
        if int(self.physics_step) < 0 or int(self.control_step) < 0:
            raise RuntimeContractError("camera step counters must be non-negative")
        object.__setattr__(self, "physics_step", int(self.physics_step))
        object.__setattr__(self, "control_step", int(self.control_step))


@dataclass(frozen=True)
class SafetyEvent:
    """Structured record of a supervisor decision."""

    code: str
    requested_scale: float
    executed_scale: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepResult:
    """Gymnasium-compatible result with typed diagnostic fields."""

    observation: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.observation, dict) or not isinstance(self.info, dict):
            raise RuntimeContractError("StepResult observation and info must be dictionaries")
        object.__setattr__(self, "reward", _finite_float(self.reward, name="step reward"))
        object.__setattr__(self, "terminated", bool(self.terminated))
        object.__setattr__(self, "truncated", bool(self.truncated))


@runtime_checkable
class SimRuntimeV2(Protocol):
    """Minimal named multi-robot world protocol."""

    @property
    def robot_names(self) -> tuple[str, ...]: ...

    @property
    def entity_names(self) -> tuple[str, ...]: ...

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def step(self, command: ActionCommand) -> StepResult: ...

    def robot_state(self, name: str) -> RobotState: ...

    def entity_state(self, name: str) -> EntityState: ...

    def contacts(self) -> tuple[Contact, ...]: ...

    def render(self, camera: str) -> CameraFrame: ...

    def get_state(self) -> dict[str, Any]: ...

    def set_state(self, state: Mapping[str, Any]) -> None: ...

    def close(self) -> None: ...


class RuntimeV2SimBackendAdapter(SimBackend):
    """Explicit bridge for legacy consumers that still expect ``SimBackend`` IO.

    The facade intentionally requires an action adapter: a flat vector has no
    intrinsic frame, unit, or arm ordering.  Single-robot accessors are only
    enabled when the runtime is unambiguous or ``primary_robot`` is supplied.
    Unsupported scene mutation and state restoration fail loudly.
    """

    def __init__(
        self,
        runtime: SimRuntimeV2,
        *,
        action_adapter: Callable[[np.ndarray], ActionCommand],
        embodiment: EmbodimentSpec,
        primary_robot: str | None = None,
        owns_runtime: bool = False,
        default_camera: str = "base_0_rgb",
    ) -> None:
        if not isinstance(runtime, SimRuntimeV2):
            missing = [
                name
                for name in (
                    "robot_names",
                    "entity_names",
                    "reset",
                    "step",
                    "robot_state",
                    "entity_state",
                    "contacts",
                    "render",
                    "get_state",
                    "set_state",
                    "close",
                )
                if not hasattr(runtime, name)
            ]
            raise RuntimeContractError(f"runtime does not satisfy SimRuntimeV2; missing members: {missing}")
        self.runtime = runtime
        self.action_adapter = action_adapter
        self._embodiment = embodiment
        self.primary_robot = primary_robot
        self.owns_runtime = bool(owns_runtime)
        self.default_camera = default_camera
        if primary_robot is not None and primary_robot not in runtime.robot_names:
            raise KeyError(f"unknown primary robot {primary_robot!r}; known={runtime.robot_names}")

    def _primary_name(self) -> str:
        if self.primary_robot is not None:
            return self.primary_robot
        if len(self.runtime.robot_names) == 1:
            return self.runtime.robot_names[0]
        raise AmbiguousRobotError(
            "legacy single-robot accessor used for a multi-robot runtime; "
            "construct the facade with primary_robot=..."
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        merged = self._resolved_reset_options(options)
        return self.runtime.reset(seed=seed, options=merged or None)

    def step(self, action: np.ndarray):
        result = self.runtime.step(self.action_adapter(np.asarray(action, dtype=np.float64)))
        return (
            result.observation,
            result.reward,
            result.terminated,
            result.truncated,
            result.info,
        )

    def render(self, *, mode: str = "rgb_array", camera: str | None = None) -> np.ndarray:
        if mode != "rgb_array":
            raise NotImplementedError(f"RuntimeV2 facade supports only rgb_array, got {mode!r}")
        if camera is None:
            camera = self.default_camera
        return self.runtime.render(camera).rgb

    def get_state(self) -> dict[str, Any]:
        return self.runtime.get_state()

    def set_state(self, state: dict[str, Any]) -> None:
        self.runtime.set_state(state)

    def add_actor(
        self,
        *,
        urdf: str | None = None,
        mesh: str | None = None,
        primitive: Mapping[str, Any] | None = None,
        pose: np.ndarray | None = None,
        name: str | None = None,
        is_static: bool = False,
    ) -> str:
        raise NotImplementedError("scene mutation is owned by the RuntimeV2 factory")

    def add_articulation(
        self,
        *,
        urdf: str,
        pose: np.ndarray | None = None,
        name: str | None = None,
        fix_root: bool = False,
    ) -> str:
        raise NotImplementedError("scene mutation is owned by the RuntimeV2 factory")

    def apply_dr(self, spec: Mapping[str, Any], *, allow_partial: bool = False) -> None:  # noqa: ARG002
        raise NotImplementedError("domain randomization must be declared by the RuntimeV2 factory")

    def get_robot_qpos(self) -> np.ndarray:
        return self.runtime.robot_state(self._primary_name()).qpos.copy()

    def get_robot_qpos_named(self, name: str) -> np.ndarray:
        return self.runtime.robot_state(name).qpos.copy()

    def entity_names(self) -> Sequence[str]:
        return self.runtime.entity_names

    def get_entity_pose(self, name: str) -> np.ndarray:
        if name in self.runtime.robot_names:
            return self.runtime.robot_state(name).ee_pose_wxyz.copy()
        return self.runtime.entity_state(name).pose_wxyz.copy()

    def set_entity_pose(self, name: str, pose: np.ndarray) -> None:
        setter = getattr(self.runtime, "set_entity_pose", None)
        if setter is None:
            raise NotImplementedError("runtime does not expose entity-pose mutation")
        setter(name, pose)

    def get_joint_qpos(self, name: str, joint: str | None = None):
        if name not in self.runtime.robot_names:
            raise KeyError(f"runtime entity {name!r} is not a robot")
        if joint is not None:
            raise NotImplementedError("RuntimeV2 adapter has no simulator-independent joint-name map")
        return self.runtime.robot_state(name).qpos.copy()

    def close(self) -> None:
        if self.owns_runtime:
            self.runtime.close()

    @property
    def name(self) -> str:
        return "runtime_v2_adapter"

    @property
    def num_envs(self) -> int:
        return 1

    @property
    def embodiment(self) -> EmbodimentSpec:
        return self._embodiment


# Backward-compatible import name.  New code should use the Adapter name,
# which accurately reflects that this object fulfils the SimBackend ABC.
RuntimeV2SimBackendFacade = RuntimeV2SimBackendAdapter


__all__ = [
    "ActionCommand",
    "AmbiguousRobotError",
    "CameraFrame",
    "Contact",
    "EntityState",
    "RobotState",
    "RuntimeContractError",
    "RuntimeV2SimBackendAdapter",
    "RuntimeV2SimBackendFacade",
    "SafetyEvent",
    "SimRuntimeV2",
    "StepResult",
]
