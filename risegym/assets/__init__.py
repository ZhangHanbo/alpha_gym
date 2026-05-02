"""Asset registry — see `risegym.assets.registry`."""

from risegym.assets.registry import (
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
