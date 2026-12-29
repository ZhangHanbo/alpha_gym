"""Publish completed files by hardlink without replacing existing targets."""

import errno
import os
import stat
import tempfile
from pathlib import Path

_CHUNK_SIZE = 64 * 1024


def _copy_then_link(source: Path, target: Path) -> None:
    """Copy *source* into a private temp file, fsync it, and hardlink to *target*."""
    fd, name = tempfile.mkstemp(prefix=".publish-", dir=target.parent)
    tmp = Path(name)
    try:
        os.fchmod(fd, 0o600)
        with source.open("rb") as src:
            out = os.fdopen(fd, "wb")
            fd = -1
            with out:
                while chunk := src.read(_CHUNK_SIZE):
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        os.link(tmp, target, follow_symlinks=False)
    finally:
        if fd >= 0:
            os.close(fd)
        tmp.unlink(missing_ok=True)


def publish(source: Path, target: Path) -> None:
    """Publish *source* at *target* exactly once, never replacing a destination."""
    if not isinstance(source, Path) or not isinstance(target, Path):
        raise ValueError("source and target must be pathlib.Path instances")
    if not stat.S_ISREG(os.lstat(source).st_mode):
        raise ValueError(f"source must be a regular file: {source}")
    try:
        os.link(source, target, follow_symlinks=False)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        _copy_then_link(source, target)
