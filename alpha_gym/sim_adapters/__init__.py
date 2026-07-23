"""Simulator adapter layer.

Exports the engine-facing `SimBackend` ABC plus the dataclass specs that
every backend consumes. Concrete adapters (ManiSkill, Isaac Lab, PyBullet)
are imported lazily so missing optional deps don't break the package.
"""

from alpha_gym.sim_adapters.base import (
    CameraSpec,
    Controller,
    ControllerLayout,
    EmbodimentSpec,
    SimBackend,
)

__all__ = [
    "CameraSpec",
    "Controller",
    "ControllerLayout",
    "EmbodimentSpec",
    "SimBackend",
]
