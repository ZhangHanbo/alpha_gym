"""Cross-sim embodiment registry.

Each embodiment is a Python factory returning an `EmbodimentSpec` plus an
optional dict of per-sim overrides (e.g. ManiSkill ``robot_uids`` name).
"""

from alpha_gym.simulations.embodiments.allegro import allegro_spec
from alpha_gym.simulations.embodiments.dual_franka import dual_franka_spec
from alpha_gym.simulations.embodiments.fetch import fetch_spec
from alpha_gym.simulations.embodiments.franka import franka_spec
from alpha_gym.simulations.embodiments.leap import leap_spec
from alpha_gym.simulations.embodiments.stretch import stretch_spec
from alpha_gym.simulations.embodiments.trifinger import trifinger_spec

REGISTRY = {
    "franka": franka_spec,
    "leap": leap_spec,
    "stretch": stretch_spec,
    "allegro": allegro_spec,
    "fetch": fetch_spec,
    "dual_franka": dual_franka_spec,
    "trifinger": trifinger_spec,
}


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(
            f"unknown embodiment {name!r}; known: {sorted(REGISTRY)}"
        )
    return REGISTRY[name]()


__all__ = [
    "REGISTRY", "get",
    "franka_spec", "leap_spec", "stretch_spec",
    "allegro_spec", "fetch_spec", "dual_franka_spec", "trifinger_spec",
]
