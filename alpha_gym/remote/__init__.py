"""Optional engine-independent RemoteSim client and Runtime V2 proxy."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import Client as Client
    from .client import RemoteError as RemoteError
    from .codec import Record as Record
    from .runtime import RemoteRuntimeV2 as RemoteRuntimeV2
    from .runtime import connect as connect

__all__ = ["Client", "Record", "RemoteError", "RemoteRuntimeV2", "connect"]


def __getattr__(name: str) -> Any:
    if name in {"Client", "RemoteError"}:
        from . import client

        return getattr(client, name)
    if name == "Record":
        from .codec import Record

        return Record
    if name in {"RemoteRuntimeV2", "connect"}:
        from . import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
