"""Temporary RGB spool. Each record is durable across process death after close.

The first image set in each block is absolute. Later records store uint8
differences from the preceding set. At most BLOCK records are needed to
recover a frame. Sealed Zarr chunks use their original independent codec.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from ..util import digest
from .compression import codec, decode
from .frames import BLOCK, MAX_BYTES, Frames, _chunk

PENDING = ".pending-rgb"
FILE = "delta.zst"
LIMIT = MAX_BYTES // (4 * BLOCK)


def _layout(index, shapes):
    if not isinstance(shapes, dict) or not 1 <= len(shapes) <= 16:
        raise ValueError("Invalid camera inventory")
    total = 0
    for name, shape in shapes.items():
        _chunk(name, index, shape)
        total += math.prod(shape)
    if total > LIMIT:
        raise ValueError("Oversized pending frame")
    return total


def _hash(index, shapes, raw):
    return digest([index, shapes, hashlib.sha256(raw).hexdigest()])


def stage(folder: Path, index: int, cameras, buffers):
    """Copy each image once. Publish the observation row only after the payload."""
    shapes = {name: data["rgb"].shape for name, data in sorted(cameras.items())}
    size = _layout(index, shapes)
    if any(data["rgb"].dtype != np.uint8 for data in cameras.values()):
        raise ValueError("Camera geometry changed")
    if index == 0:
        buffers.update({name: np.empty((BLOCK, *shape), np.uint8) for name, shape in shapes.items()})
    if shapes != {name: a.shape[1:] for name, a in buffers.items()}:
        raise ValueError("Camera geometry changed")
    slot = index % BLOCK
    raw = np.empty(size, np.uint8)
    start = 0
    checksum = hashlib.sha256()
    for name in sorted(buffers):
        a = buffers[name]
        a[slot] = cameras[name]["rgb"]
        checksum.update(a[slot])
        end = start + a[slot].size
        segment = raw[start:end].reshape(a.shape[1:])
        if slot:
            np.subtract(a[slot], a[slot - 1], out=segment)
        else:
            segment[:] = a[slot]
        start = end
    payload = codec().encode(raw)
    if not slot:
        folder.mkdir()
    with (folder / FILE).open("ab" if slot else "xb") as f:
        f.write(len(payload).to_bytes(4, "little"))
        f.write(payload)
    return dict(file=FILE, index=index, shapes=shapes, sha256=digest([index, shapes, checksum.hexdigest()]))


def recover(folder: Path, ref):
    """Decode exactly the requested prefix and validate the reconstructed frame."""
    path = folder / FILE
    if (
        folder.name != PENDING
        or folder.is_symlink()
        or path.is_symlink()
        or set(ref) != {"file", "index", "shapes", "sha256"}
        or ref["file"] != FILE
    ):
        raise ValueError("Invalid pending frame")
    shapes, index = ref["shapes"], ref["index"]
    size = _layout(index, shapes)
    raw = np.empty(size, np.uint8)
    change = np.empty_like(raw)
    with path.open("rb") as stream:
        for slot in range(index % BLOCK + 1):
            length = stream.read(4)
            count = int.from_bytes(length, "little")
            if len(length) != 4 or not 0 < count <= 2 * LIMIT:
                raise ValueError("Invalid pending frame length")
            record = stream.read(count)
            if len(record) != count:
                raise ValueError("Truncated pending frame")
            try:
                decode(record, change if slot else raw)
            except RuntimeError as exc:
                raise ValueError("Corrupt pending frame") from exc
            if slot:
                np.add(raw, change, out=raw)
    if _hash(index, shapes, raw) != ref["sha256"]:
        raise ValueError("Pending image checksum changed")
    result = Frames()
    offset = 0
    for name, shape in sorted(shapes.items()):
        end = offset + math.prod(shape)
        result[name] = raw[offset:end].copy().reshape(shape)
        result[name].flags.writeable = False
        offset = end
    return result
