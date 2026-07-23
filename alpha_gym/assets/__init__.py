"""Asset registry — see `alpha_gym.assets.registry`."""

from alpha_gym.assets.registry import (
    AssetRecord,
    all_records,
    register,
    resolve,
    write_provenance_yaml,
)

__all__ = [
    "AssetRecord",
    "all_records",
    "register",
    "resolve",
    "write_provenance_yaml",
]
