"""Dexterous-grasping task suite."""

from alpha_gym.benchmarks.dexterous import (  # noqa: F401  — registers SPECs
    allegro_inhand_cube,
    cabinet_open,
    dexgraspnet_static,
    leap_inhand_cube,
    trifinger_rotate_cube,
)

__all__ = [
    "allegro_inhand_cube",
    "cabinet_open",
    "dexgraspnet_static",
    "leap_inhand_cube",
    "trifinger_rotate_cube",
]
