"""Optional transparent storage compression of an owned, closed simulation journal."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from ..util import file_hash
from .space import available, floor_bytes

_DITTO = "/usr/bin/ditto"
_THRESHOLD = 256 * 1024


def _attributes(info):
    return info.st_size, info.st_mode, info.st_uid, info.st_gid, info.st_mtime_ns, info.st_nlink


def _version(info):
    return info.st_dev, info.st_ino, info.st_ctime_ns, _attributes(info)


def compact_world(private: Path) -> int:
    """Preserve the regular JSONL byte stream and all readers, including the dashboard.

    Called by the exclusive writer after draining, before sealing. On macOS,
    ditto requests transparent compression from the destination filesystem.
    If it offers no savings, retain the existing file. No format fallback or
    additional recovery command is required on another platform.
    """
    if sys.platform != "darwin" or not os.path.isfile(_DITTO):
        return 0
    path = private / "world.jsonl"
    before = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_size < _THRESHOLD
        or before.st_nlink != 1
        or before.st_uid != os.getuid()
        or bool(getattr(before, "st_flags", 0))
        or available(private) < floor_bytes() + before.st_size + _THRESHOLD
    ):
        return 0
    with tempfile.TemporaryDirectory(dir=private, prefix=".compress-") as tmp:
        candidate = Path(tmp) / path.name
        try:
            subprocess.run(
                [_DITTO, "--hfsCompression", str(path.absolute()), str(candidate.absolute())],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except (subprocess.SubprocessError, OSError):
            return 0
        after = candidate.lstat()
        saved = (before.st_blocks - after.st_blocks) * 512
        if saved <= 0 or _attributes(before) != _attributes(after):
            return 0
        if file_hash(candidate) != file_hash(path):
            raise ValueError("World journal changed during transparent compression")
        with candidate.open("rb") as stream:
            os.fsync(stream.fileno())
        if _version(path.lstat()) != _version(before):
            raise ValueError("World journal writer is still active")
        os.replace(candidate, path)
        return saved
