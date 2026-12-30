"""Bounded, lossless private records shared by capture and training.

RUAT v1 holds independent Zstandard frames. Each covers one MessagePack array
of JSON-compatible records. The two lengths precede each frame. A mandatory
empty frame marker distinguishes a clean close from a truncated stream.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..util import encode
from .compression import codec, decode
from .space import check_space

_MAGIC = b"RUT1"
_LENGTHS = struct.Struct("<II")
_LIMIT = 8 * 1024 * 1024
_COUNT = 128


@contextmanager
def write_records(path: Path):
    import msgpack

    with path.open("xb") as out:
        out.write(_MAGIC)
        packer = msgpack.Packer(use_bin_type=True)
        pending = bytearray()
        count = 0

        def flush():
            nonlocal count
            if not count:
                return
            plain = packer.pack_array_header(count) + pending
            block = codec().encode(plain)
            check_space(path.parent, len(block) + _LENGTHS.size)
            out.write(_LENGTHS.pack(len(block), len(plain)))
            out.write(block)
            pending.clear()
            count = 0

        def append(row):
            nonlocal count
            # Retain the same finite floats, numpy conversion and canonical
            # dictionary order as the original training JSONL.
            if not isinstance(row, dict):
                raise ValueError("Expected a private record")
            packed = packer.pack(json.loads(encode(row)))
            if len(packed) + 5 > _LIMIT:
                raise ValueError("Oversized private record")
            if len(pending) + len(packed) + 5 > _LIMIT or count == _COUNT:
                flush()
            pending.extend(packed)
            count += 1

        yield append
        flush()
        out.write(_LENGTHS.pack(0, 0))


def read_records(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)
        return

    import msgpack

    with path.open("rb") as stream:
        if stream.read(4) != _MAGIC:
            raise ValueError("Unknown private record format")
        while True:
            lengths = stream.read(_LENGTHS.size)
            if len(lengths) != _LENGTHS.size:
                raise ValueError("Truncated private stream")
            size, length = _LENGTHS.unpack(lengths)
            if size == length == 0:
                if stream.read(1):
                    raise ValueError("Extra private data")
                return
            if not (0 < size <= 2 * _LIMIT and 0 < length <= _LIMIT):
                raise ValueError("Invalid private block dimensions")
            block = stream.read(size)
            if len(block) != size:
                raise ValueError("Truncated private block")
            plain = np.empty(length, np.uint8)
            try:
                decode(block, plain)
                records = msgpack.unpackb(plain, raw=False)
            except (RuntimeError, ValueError, TypeError) as exc:
                raise ValueError("Corrupt private block") from exc
            if (
                not isinstance(records, list)
                or not 1 <= len(records) <= _COUNT
                or not all(isinstance(row, dict) for row in records)
            ):
                raise ValueError("Invalid private records")
            yield from records


def content_hash(path: Path):
    """Stable identity for review, de-duplication and mixed-version corpora."""
    if path.is_symlink():
        raise ValueError("Indirect teacher sample")
    checksum = hashlib.sha256()
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
    else:
        for row in read_records(path):
            checksum.update((encode(row) + "\n").encode())
    return checksum.hexdigest()
