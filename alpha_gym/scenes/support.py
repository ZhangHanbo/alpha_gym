"""Capability discovery for the retained PyBullet dual-arm runtimes."""

from dataclasses import dataclass
from pathlib import Path

from alpha_gym.scenes.spec import SceneSpec
from alpha_gym.simulations.embodiments import get as get_embodiment
from alpha_gym.simulations.embodiments import resolve_urdf

BACKENDS = ("pybullet",)


class UnsupportedRobotError(RuntimeError):
    """The requested robot is not available in a retained runtime."""


class UnsupportedSceneError(RuntimeError):
    """The scene needs a capability not provided by the retained runtimes."""


@dataclass(frozen=True)
class BackendCapabilities:
    backend: str
    status: str
    features: frozenset[str]
    reason: str = ""

    @property
    def runnable(self) -> bool:
        return self.status == "runnable"


def backend_capabilities(backend: str, embodiment_name: str) -> BackendCapabilities:
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")
    features = frozenset({"bimanual", "runtime_v2", "named_robot_state", "named_camera"})
    if embodiment_name not in {"dual_franka", "dual_flexiv_umi3"}:
        return BackendCapabilities(backend, "unavailable", frozenset(), "only dual-arm runtimes are retained")
    try:
        import pybullet  # noqa: F401

        path = Path(resolve_urdf(get_embodiment(embodiment_name), backend))
        if not path.is_file():
            raise FileNotFoundError(path)
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        return BackendCapabilities(backend, "unavailable", features, str(exc))
    return BackendCapabilities(backend, "runnable", features)


def supported_backends(embodiment_name: str) -> list[str]:
    return [name for name in BACKENDS if backend_capabilities(name, embodiment_name).runnable]


def assert_supported(scene: SceneSpec, backend: str) -> None:
    """Validate the SceneSpec path currently accepted by DualFrankaWorld.

    Flexiv's combined-body scene is assembled by its own registered factory.
    This check does not claim that arbitrary SceneSpecs can be interpreted.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")
    robots = {robot.name: robot for robot in scene.robots}
    if set(robots) != {"left", "right"} or any(r.embodiment != "franka" for r in robots.values()):
        raise UnsupportedSceneError(
            "SceneSpec assembly requires left/right Franka arms; use the registered Flexiv factory for Flexiv"
        )
    report = backend_capabilities(backend, "dual_franka")
    if not report.runnable:
        raise UnsupportedRobotError(report.reason)


__all__ = [
    "BACKENDS",
    "BackendCapabilities",
    "UnsupportedRobotError",
    "UnsupportedSceneError",
    "assert_supported",
    "backend_capabilities",
    "supported_backends",
]
