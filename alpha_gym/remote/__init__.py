"""Optional engine-independent RemoteSim client and Runtime V2 proxy."""

from typing import TYPE_CHECKING, Any

from .client import Client, RemoteError
from .codec import Record

if TYPE_CHECKING:
    from .runtime import RemoteRuntimeV2 as RemoteRuntimeV2
    from .runtime import connect as connect

__all__ = ["Client", "Record", "RemoteError", "RemoteRuntimeV2", "connect"]


def __getattr__(name: str) -> Any:
    if name in {"RemoteRuntimeV2", "connect"}:
        from . import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
