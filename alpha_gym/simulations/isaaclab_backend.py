"""Isaac Lab implementation of `SimBackend` (skeleton).

NVIDIA Isaac Lab adapter — heavy dep, lazy-imported. Tests using this
backend should call `pytest.importorskip("isaaclab")` so they no-op when
Isaac Lab isn't installed.

This skeleton intentionally implements only enough to validate the import
contract. Full envs come from M3 follow-up once a concrete Isaac Lab task
graph is selected.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from alpha_gym.simulations.base import (
    ArrayLike,
    EmbodimentSpec,
    SimBackend,
)


def _import_isaaclab():
    """Lazy import; raise a clear error if isaaclab isn't installed."""
    try:
        import isaaclab  # noqa: F401, WPS433
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Isaac Lab is not installed. Follow the NVIDIA install guide at "
            "https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/"
        ) from exc
    return isaaclab


class IsaacLabBackend(SimBackend):
    """Skeleton SimBackend wrapping an Isaac Lab task environment.

    NotImplementedError on every method until concretized — the goal at
    M3 is just to verify the ABC import contract holds without requiring
    Isaac Lab to be installed in the dev environment.
    """

    def __init__(
        self,
        *,
        embodiment: EmbodimentSpec,
        num_envs: int = 4096,
        device: str = "cuda",
        sim_freq: int = 120,
        control_freq: int = 60,
        env_id: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        _import_isaaclab()
        self._embodiment = embodiment
        self._num_envs = num_envs
        self._device = device
        self._sim_freq = sim_freq
        self._control_freq = control_freq
        self._env_id = env_id
        # Concrete env construction deferred until a real Isaac Lab task is
        # picked. Keeping __init__ side-effect-free so importorskip works.

    @property
    def name(self) -> str:
        return "isaaclab"

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def embodiment(self) -> EmbodimentSpec:
        return self._embodiment

    def close(self) -> None:
        pass

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, ArrayLike]:
        raise NotImplementedError("IsaacLabBackend.reset: pending concrete env.")

    def step(self, action: ArrayLike) -> Tuple[
        Dict[str, ArrayLike], ArrayLike, ArrayLike, ArrayLike, Dict[str, Any]
    ]:
        raise NotImplementedError("IsaacLabBackend.step: pending concrete env.")

    def render(self, *, mode: str = "rgb_array", camera: Optional[str] = None) -> ArrayLike:
        raise NotImplementedError("IsaacLabBackend.render: pending concrete env.")

    def get_state(self) -> Dict[str, ArrayLike]:
        raise NotImplementedError("IsaacLabBackend.get_state: pending concrete env.")

    def set_state(self, state: Dict[str, ArrayLike]) -> None:
        raise NotImplementedError("IsaacLabBackend.set_state: pending concrete env.")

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
        raise NotImplementedError("IsaacLabBackend.add_actor: pending concrete env.")

    def add_articulation(
        self,
        *,
        urdf: str,
        pose: Optional[np.ndarray] = None,
        name: Optional[str] = None,
        fix_root: bool = False,
    ) -> str:
        raise NotImplementedError("IsaacLabBackend.add_articulation: pending concrete env.")

    def apply_dr(self, spec: Mapping[str, Any]) -> None:
        from alpha_gym.simulations.domain_randomization import apply

        apply(self, spec)
