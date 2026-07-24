"""alpha_gym — multi-sim robotics research framework.

Top-level re-exports are lazy (PEP 562): the interactive envs pull in the
full mani_skill/sapien stack, and importing `alpha_gym.baselines.dataset_io`
or `alpha_gym.simulations.headless` on a box without a simulator must not
fail (nor trigger sapien's import-time Vulkan environment mutation).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover — static-analysis only
    from alpha_gym.envs import ManiSkillEnv, RobotEnv, TableEnv, UplookEnv  # noqa: F401

__all__ = ["RobotEnv", "ManiSkillEnv", "TableEnv", "UplookEnv", "__version__"]

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("alpha_gym")
except PackageNotFoundError:  # pragma: no cover — uninstalled source tree
    __version__ = "0.0.0+unknown"


def __getattr__(name: str):
    if name in ("RobotEnv", "ManiSkillEnv", "TableEnv", "UplookEnv"):
        from alpha_gym import envs

        return getattr(envs, name)
    raise AttributeError(f"module 'alpha_gym' has no attribute {name!r}")
