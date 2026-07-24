"""Isaac Lab implementation of `SimBackend`.

STATUS (verify on Isaac box): Isaac Sim does not install on this WSL2
machine (pip attempt documented in docs/SCENE_SPEC.md), so this backend is
a VALIDATED-TRANSLATION skeleton: given a `scene_spec` it runs the pure-
python Isaac cfg translation (`scenes.interpreters.isaaclab.translate_scene`
— unit-tested everywhere) at construction, then requires `isaaclab` for the
actual assembly/stepping. On an Isaac-capable machine, finish `assemble()`
in the interpreter and wire reset/step here against ManagerBasedEnv.

Tests using the live path should `pytest.importorskip("isaaclab")`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
        scene_spec: Any | None = None,
        num_envs: int = 4096,
        device: str = "cuda",
        sim_freq: int = 120,
        control_freq: int = 60,
        env_id: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._scene_spec = scene_spec
        self._cfg_plan = None
        if scene_spec is not None:
            # Pure-python translation runs (and validates) everywhere; only
            # assembly/stepping needs Isaac (verify on Isaac box).
            from alpha_gym.scenes.interpreters.isaaclab import translate_scene

            self._cfg_plan = translate_scene(scene_spec)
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
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> dict[str, ArrayLike]:
        raise NotImplementedError("IsaacLabBackend.reset: pending concrete env.")

    def step(self, action: ArrayLike) -> tuple[
        dict[str, ArrayLike], ArrayLike, ArrayLike, ArrayLike, dict[str, Any]
    ]:
        raise NotImplementedError("IsaacLabBackend.step: pending concrete env.")

    def render(self, *, mode: str = "rgb_array", camera: str | None = None) -> ArrayLike:
        raise NotImplementedError("IsaacLabBackend.render: pending concrete env.")

    def get_state(self) -> dict[str, ArrayLike]:
        raise NotImplementedError("IsaacLabBackend.get_state: pending concrete env.")

    def set_state(self, state: dict[str, ArrayLike]) -> None:
        raise NotImplementedError("IsaacLabBackend.set_state: pending concrete env.")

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
        raise NotImplementedError("IsaacLabBackend.add_actor: pending concrete env.")

    def add_articulation(
        self,
        *,
        urdf: str,
        pose: np.ndarray | None = None,
        name: str | None = None,
        fix_root: bool = False,
    ) -> str:
        raise NotImplementedError("IsaacLabBackend.add_articulation: pending concrete env.")

    def apply_dr(self, spec: Mapping[str, Any]) -> None:
        from alpha_gym.simulations.domain_randomization import apply

        apply(self, spec)
