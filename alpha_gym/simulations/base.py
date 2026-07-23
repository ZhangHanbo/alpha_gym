"""Engine-facing abstraction for alpha_gym simulator adapters.

`SimBackend` is the thin contract every concrete simulator (ManiSkill, Isaac
Lab, PyBullet) must implement. It is intentionally small: an LLM agent porting
a new sim only has to fill in ~10 methods. Higher-level robot operations
(move_base, control_gripper, navigate_to, ...) belong on `RobotEnv` in
`alpha_gym/envs/base.py`, which composes a `SimBackend` with an `EmbodimentSpec`.

Design notes:
- All step/reset/state IO uses dict-of-arrays so adapters can return
  whatever native tensors they prefer; downstream code converts as needed.
- Domain randomization is delegated to `apply_dr` so each backend can choose
  the cheapest implementation (pre-randomized parallel envs in ManiSkill,
  per-env config in Isaac Lab, runtime mutation in PyBullet).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
    pose: Optional[np.ndarray] = None    # 4x4 in robot/world frame; None = default
    parent_link: Optional[str] = None    # mount link; None = world


@dataclass(frozen=True)
class ControllerLayout:
    """How an embodiment's action vector is sliced.

    `slices` maps controller name → (start, end) indices into a flat action
    vector. ManiSkill backend uses this to route slices to its
    pd_joint_pos/pd_ee_delta_pose/etc. controllers.
    """

    name: str                                # e.g. "pd_joint_pos+gripper"
    slices: Mapping[str, Tuple[int, int]]
    action_dim: int


@dataclass
class EmbodimentSpec:
    """A robot description independent of the simulator that loads it."""

    name: str                                       # "franka", "leap", "stretch"
    urdf_path: str                                  # absolute path or third_party/ relative
    base_link: str
    ee_link: str                                    # primary tool/EEF link
    fingertip_links: Sequence[str] = ()             # for grasp / contact analyses
    controller_layout: Optional[ControllerLayout] = None
    cameras: Sequence[CameraSpec] = ()
    initial_qpos: Optional[np.ndarray] = None
    qpos_limits: Optional[np.ndarray] = None        # (n, 2): lower, upper per joint
    qvel_limits: Optional[np.ndarray] = None
    extras: Dict[str, Any] = field(default_factory=dict)  # per-robot odd bits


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
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, ArrayLike]:
        """Reset all envs; return the initial observation dict."""

    @abstractmethod
    def step(self, action: ArrayLike) -> Tuple[
        Dict[str, ArrayLike],   # obs
        ArrayLike,              # reward
        ArrayLike,              # terminated
        ArrayLike,              # truncated
        Dict[str, Any],         # info
    ]:
        """Apply a control action, advance physics, return Gymnasium-style 5-tuple."""

    # ── Observation helpers ─────────────────────────────────────────────────

    @abstractmethod
    def render(self, *, mode: str = "rgb_array", camera: Optional[str] = None) -> ArrayLike:
        """Return RGB(D) or human view from the named camera."""

    @abstractmethod
    def get_state(self) -> Dict[str, ArrayLike]:
        """Snapshot every articulation/actor state for save/load."""

    @abstractmethod
    def set_state(self, state: Dict[str, ArrayLike]) -> None:
        """Restore a snapshot returned by `get_state`."""

    # ── Scene composition ─────────────────────────────────────────────────

    @abstractmethod
    def add_actor(
        self,
        *,
        urdf: Optional[str] = None,
        mesh: Optional[str] = None,
        primitive: Optional[Mapping[str, Any]] = None,
        pose: Optional[np.ndarray] = None,
        name: Optional[str] = None,
        is_static: bool = False,
    ) -> str:
        """Add a rigid body. Returns the new actor's id/name. Exactly one
        of urdf/mesh/primitive must be set."""

    @abstractmethod
    def add_articulation(
        self,
        *,
        urdf: str,
        pose: Optional[np.ndarray] = None,
        name: Optional[str] = None,
        fix_root: bool = False,
    ) -> str:
        """Add an articulated body (e.g., a cabinet). Returns its id/name."""

    # ── Domain randomization ────────────────────────────────────────────────

    @abstractmethod
    def apply_dr(self, spec: Mapping[str, Any]) -> None:
        """Apply a domain-randomization recipe to the current scene.

        Concrete spec schema is defined in `alpha_gym/simulations/domain_randomization/`.
        Backends that cannot honour a knob should raise NotImplementedError
        for that key, NOT silently ignore it.
        """

    # ── Identity / introspection ────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier, e.g. 'maniskill', 'isaaclab', 'pybullet'."""

    @property
    @abstractmethod
    def num_envs(self) -> int:
        """Number of parallel sub-envs in this world."""

    @property
    @abstractmethod
    def embodiment(self) -> EmbodimentSpec:
        """The robot description this world was instantiated with."""


# ---------------------------------------------------------------------------
# Controller — pluggable strategy used by SimBackend implementations.
# ---------------------------------------------------------------------------


class Controller(ABC):
    """Pluggable mapping from `TaskSpec`-defined action layout to backend
    primitive joint commands.

    The default ManiSkill backend ships three siblings: `JointPosController`,
    `JointVelController` (the legacy waypoint MPC from maniskill_env.py),
    and `EEDeltaPoseController`. Tasks pick by name in their `EmbodimentSpec`.
    """

    name: str

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def __call__(self, action: ArrayLike, qpos: ArrayLike, qvel: ArrayLike) -> ArrayLike:
        """Convert one tick of `action` into a primitive joint command."""
