"""An operator-specified free-space floor inherited by spawned collection workers."""

from __future__ import annotations

import errno
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

_ENV = "ALPHA_GYM_RUA_RESERVE_GIB"
GIB = 1024**3
CAPACITY_EXIT = 5


def floor_bytes() -> int:
    amount = int(os.environ.get(_ENV, "0"))
    if amount < 0:
        raise ValueError("Expected a non-negative disk reserve")
    return amount * GIB


def available(root) -> int:
    path = Path(root).resolve()
    while not path.exists():
        if path.parent == path:
            raise FileNotFoundError(root)
        path = path.parent
    return shutil.disk_usage(path).free


def capacity_error(root, required, free):
    return OSError(
        errno.ENOSPC,
        f"Free disk reserve reached at {root} ({free / GIB:.2f} GiB free, "
        f"{required / GIB:.2f} GiB required). Free space, then resume the same range.",
    )


def check_space(path, upcoming=0):
    """Check the target filesystem immediately before consuming another unit of work."""
    reserve = floor_bytes()
    if not reserve:
        return
    required = reserve + upcoming
    free = shutil.disk_usage(path).free
    if free < required:
        raise capacity_error(path, required, free)


@contextmanager
def collection_budget(root, gib):
    """Limit the override to a CLI invocation and its subprocesses."""
    if type(gib) is not int or gib < 0:
        raise ValueError("Expected a non-negative disk reserve")
    free = available(root)
    if free < gib * GIB:
        raise capacity_error(root, gib * GIB, free)
    old = os.environ.get(_ENV)
    os.environ[_ENV] = str(gib)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = old
