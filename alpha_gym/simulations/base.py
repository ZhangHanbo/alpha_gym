"""Engine-independent simulator contracts and embodiment/controller descriptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Union

import numpy as np

# ---------------------------------------------------------------------------
# Spec dataclasses (cross-cutting; consumed by every backend).
# ---------------------------------------------------------------------------

ArrayLike = Union[np.ndarray, "Any"]  # accept torch.Tensor without importing torch


@dataclass(frozen=True)
class CameraSpec:
    """Single camera mount."""

    name: str
    width: int
    height: int
    fov: float                       # vertical FOV in radians
    pose: np.ndarray | None = None    # 4x4 in robot/world frame; None = default
    parent_link: str | None = None    # mount link; None = world


@dataclass(frozen=True)
class ControllerLayout:
    """How an embodiment's action vector is sliced.

    `slices` maps controller name → (start, end) indices into a flat action
    vector. Runtime adapters use this to document slices for their
    pd_joint_pos/pd_ee_delta_pose/etc. controllers.
    """

    name: str                                # e.g. "pd_joint_pos+gripper"
    slices: Mapping[str, tuple[int, int]]
    action_dim: int


@dataclass
class EmbodimentSpec:
    """A robot description independent of the simulator that loads it."""

    name: str                                       # "dual_franka", "dual_flexiv_umi3"
    urdf_path: str                                  # absolute path or third_party/ relative
    base_link: str
    ee_link: str                                    # primary tool/EEF link
    fingertip_links: Sequence[str] = ()             # for grasp / contact analyses
    controller_layout: ControllerLayout | None = None
    cameras: Sequence[CameraSpec] = ()
    initial_qpos: np.ndarray | None = None
    qpos_limits: np.ndarray | None = None        # (n, 2): lower, upper per joint
    qvel_limits: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)  # per-robot odd bits


# ---------------------------------------------------------------------------
# SimBackend — the engine-facing ABC.
# ---------------------------------------------------------------------------


class SimBackend(ABC):
    """Engine-facing contract for simulator adapters.

    A `SimBackend` instance owns ONE physics world (potentially with N parallel
    sub-environments). Loading robots/objects/cameras and stepping physics is
    its responsibility. Higher-level concerns (rewards, success criteria,
    randomization recipes) live in `tasks/` and `domain_randomization/`.
    """

    # ── Lifecycle ───────────────────────────────────────────────────────────

    @abstractmethod
    def __init__(
        self,
        *,
        embodiment: EmbodimentSpec,
        num_envs: int = 1,
        device: str = "cpu",
        sim_freq: int = 500,
        control_freq: int = 20,
        **kwargs: Any,
    ) -> None: ...

    @abstractmethod
    def close(self) -> None:
        """Tear down the physics world and free resources."""

    # ── Episode boundaries ─────────────────────────────────────────────────

    @abstractmethod
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, ArrayLike]:
        """Reset all envs; return the initial observation dict."""

    def configure_reset(self, defaults: Mapping[str, Any]) -> None:
        """Attach TaskSpec reset defaults without coupling simulators to benchmarks."""

        self._default_reset_options = deepcopy(dict(defaults))

    def _resolved_reset_options(
        self, options: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        from alpha_gym.simulations.reset import merge_reset_options

        return merge_reset_options(getattr(self, "_default_reset_options", None), options)

    @property
    def last_reset_randomization_keys(self) -> tuple[str, ...]:
        """Declarative DR axes consumed by the latest reset."""

        return tuple(getattr(self, "_last_reset_randomization_keys", ()))

    @abstractmethod
    def step(self, action: ArrayLike) -> tuple[
        dict[str, ArrayLike],   # obs
        ArrayLike,              # reward
        ArrayLike,              # terminated
        ArrayLike,              # truncated
        dict[str, Any],         # info
    ]:
        """Apply a control action, advance physics, return Gymnasium-style 5-tuple."""

    # ── Observation helpers ─────────────────────────────────────────────────

    @abstractmethod
    def render(self, *, mode: str = "rgb_array", camera: str | None = None) -> ArrayLike:
        """Return RGB(D) or human view from the named camera."""

    @abstractmethod
    def get_state(self) -> dict[str, ArrayLike]:
        """Snapshot every articulation/actor state for save/load."""

    @abstractmethod
    def set_state(self, state: dict[str, ArrayLike]) -> None:
        """Restore a snapshot returned by `get_state`."""

    # ── Scene composition ─────────────────────────────────────────────────

    @abstractmethod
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
        """Add a rigid body. Returns the new actor's id/name. Exactly one
        of urdf/mesh/primitive must be set."""

    @abstractmethod
    def add_articulation(
        self,
        *,
        urdf: str,
        pose: np.ndarray | None = None,
        name: str | None = None,
        fix_root: bool = False,
    ) -> str:
        """Add an articulated body (e.g., a cabinet). Returns its id/name."""

    # ── Domain randomization ────────────────────────────────────────────────

    @abstractmethod
    def apply_dr(
        self, spec: Mapping[str, Any], *, allow_partial: bool = False
    ) -> Any:
        """Apply a domain-randomization recipe to the current scene.

        Concrete spec schema is defined in `alpha_gym/simulations/domain_randomization/`.
        Backends that cannot honour a knob raise by default. Evaluation may
        explicitly request partial application and must record the report.
        """

    # ── Named-entity state API (SceneSpec-driven scenes) ───────────────────
    # Concrete raising defaults (not abstract): backends gain these when they
    # implement the scene-interpreter path; legacy env_id usage doesn't need
    # them. The sim-agnostic projection layer (alpha_gym.scenes.projection)
    # reads ONLY this API, which is what makes success evaluation identical
    # across simulators.

    def entity_names(self) -> Sequence[str]:
        """Names of all scene entities (actors + articulations + robots)."""
        raise NotImplementedError(f"{type(self).__name__} has no scene state API")

    def get_entity_pose(self, name: str) -> np.ndarray:
        """(7,) [x y z qw qx qy qz] world pose of a named entity."""
        raise NotImplementedError(f"{type(self).__name__} has no scene state API")

    def set_entity_pose(self, name: str, pose: np.ndarray) -> None:
        raise NotImplementedError(f"{type(self).__name__} has no scene state API")

    def get_joint_qpos(
        self, name: str, joint: str | None = None
    ) -> np.ndarray | float:
        """Articulation qpos — full vector, or a scalar for a named joint."""
        raise NotImplementedError(f"{type(self).__name__} has no scene state API")

    def get_joint_open_frac(self, name: str, joint: str | None = None) -> float:
        """(qpos - lower) / (upper - lower) for a named articulation joint."""
        raise NotImplementedError(f"{type(self).__name__} has no scene state API")

    def get_robot_qpos(self) -> np.ndarray:
        """Flat robot joint positions (first/only robot)."""
        raise NotImplementedError(f"{type(self).__name__} has no scene state API")

    # ── Identity / introspection ────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier, e.g. 'pybullet' or 'runtime_v2_adapter'."""

    @property
    @abstractmethod
    def num_envs(self) -> int:
        """Number of parallel sub-envs in this world."""

    @property
    @abstractmethod
    def embodiment(self) -> EmbodimentSpec:
        """The robot description this world was instantiated with."""
