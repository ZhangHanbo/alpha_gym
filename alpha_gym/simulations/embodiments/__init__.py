"""Dual-arm embodiments and the Panda arm component used by SceneSpec."""

from alpha_gym.simulations.embodiments.dual_flexiv import dual_flexiv_spec
from alpha_gym.simulations.embodiments.dual_franka import dual_franka_spec
from alpha_gym.simulations.embodiments.franka import franka_spec

REGISTRY = {
    "franka": franka_spec,  # component of the dual-Franka scene, not a standalone task
    "dual_franka": dual_franka_spec,
    "dual_flexiv_umi3": dual_flexiv_spec,
}


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"unknown embodiment {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def resolve_urdf(embodiment, backend: str = "pybullet") -> str:
    if backend != "pybullet":
        raise ValueError(f"unsupported backend {backend!r}; available: pybullet")
    target = embodiment.urdf_path
    if "://" in str(target):
        from alpha_gym.assets import registry as asset_registry

        return str(asset_registry.resolve(str(target)))
    return str(target)


__all__ = ["REGISTRY", "get", "resolve_urdf", "franka_spec", "dual_franka_spec", "dual_flexiv_spec"]
