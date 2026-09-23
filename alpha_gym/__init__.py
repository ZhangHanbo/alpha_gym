"""Dual-arm robotics benchmarks with explicit Runtime V2 contracts."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("alpha_gym")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
