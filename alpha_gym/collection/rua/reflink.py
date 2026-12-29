"""Physical block reuse for a freshly serialized public training episode.

A snapshot is only a space-saving hint. Raw admission and projection still run,
and every byte in the new archive must agree before publishing a clone.
"""

from __future__ import annotations

import errno
import os
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from alpha_gym.data_engine.observed.publication import publish

from ..recording.space import check_space

_BUFFER = 16 * 1024**2
_CHUNK = 1024**2


def _mac_clone(fd, target):
    """Use the open regular file. Do not inherit owner, ACLs or user attributes."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        result = libc.fclonefileat(fd, directory, os.fsencode(target.name), 2)  # CLONE_NOOWNERCOPY
    finally:
        os.close(directory)
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    names = ctypes.create_string_buffer(4096)
    size = libc.listxattr(os.fsencode(target), names, len(names), 0)
    if size < 0 or set(names.raw[:size].split(b"\x00")) - {b"", b"com.apple.provenance"}:
        return False
    return True


def _clone(snapshot: Path | None, target: Path) -> bool:
    """Fail back to fresh bytes on absent, indirect, or unsupported snapshots."""
    if snapshot is None or sys.platform not in ("darwin", "linux"):
        return False
    try:
        if snapshot.resolve(strict=True) != snapshot.absolute() or not snapshot.is_file():
            return False
        with open(
            snapshot, "rb", opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        ) as src:
            info = os.fstat(src.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or not info.st_size
                or info.st_dev != target.parent.stat().st_dev
            ):
                return False
            if sys.platform == "darwin":
                if not _mac_clone(src.fileno(), target):
                    return False
            else:
                import fcntl

                with target.open("xb") as dst:
                    fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # Linux FICLONE
        dest = target.lstat()
        if (
            not stat.S_ISREG(dest.st_mode)
            or dest.st_nlink != 1
            or dest.st_ino == info.st_ino
            or dest.st_size != info.st_size
        ):
            return False
        target.chmod(0o600)
        return True
    except OSError as error:
        if error.errno in (errno.ENOSPC, errno.EDQUOT):
            raise
        return False


def _identical(output, clone):
    if output.seek(0, os.SEEK_END) != clone.stat().st_size:
        return False
    output.seek(0)
    with clone.open("rb") as src:
        while block := output.read(_CHUNK):
            if src.read(len(block)) != block:
                return False
        return not src.read(1)


@contextmanager
def episode_file(path: Path, snapshot: Path | None):
    """Yield a seekable ZIP sink and publish exclusively, even across racing writers."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".packing-") as directory:
        root = Path(directory)
        clone, packed = root / "clone", root / "fresh"
        reusable = _clone(snapshot, clone)
        small = reusable and clone.stat().st_size <= _BUFFER
        # Limit memory for long trajectories and for stale hints that understate
        # the size. Large episodes use the staged file directly as the fallback.
        stream = (
            tempfile.SpooledTemporaryFile(max_size=_BUFFER, dir=directory) if small else packed.open("x+b")
        )
        with stream as output:
            yield output
            if reusable and _identical(output, clone):
                source = clone
            else:
                source = packed
                if small:
                    check_space(root, output.seek(0, os.SEEK_END))
                    output.seek(0)
                    with packed.open("xb") as target:
                        shutil.copyfileobj(output, target, length=_CHUNK)
        source.chmod(0o600)
        with source.open("rb") as handle:
            os.fsync(handle.fileno())
        publish(source, path)
