"""Self-contained calibrated observations for the raw trace.

AGD1 adds only a bounded camera shape table to an RUA depth block. Old
calibration journals can still reference NPZ files. Trust the journal's
exact step and digest, never a path or shape supplied by an array member.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .depth_codec import decode_depth, encode_depth
from .frames import MAX_BYTES, Frames
from .space import check_space

_MAGIC = b"AGD1"
_REQUIRED = {"depth", "intrinsics", "extrinsics"}
_FIELDS = _REQUIRED | {"depth_valid", "frame"}


def _table(streams):
    if not isinstance(streams, dict) or not 1 <= len(streams) <= 16:
        raise ValueError("Invalid depth streams")
    for name, shape in streams.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z0-9_]{1,96}", name)
            or not isinstance(shape, (list, tuple))
            or len(shape) != 3
            or shape[-1] != 3
            or not all(type(dim) is int and 0 < dim <= 8192 for dim in shape)
        ):
            raise ValueError("Invalid depth stream geometry")
    return json.dumps(streams, sort_keys=True, separators=(",", ":")).encode()


def encode_observation(calibration):
    cameras = {}
    streams = {}
    for name, fields in calibration.items():
        if not _REQUIRED <= fields.keys() <= _FIELDS:
            raise ValueError("Unexpected calibration fields")
        data = {k: np.asarray(v) for k, v in fields.items()}
        if any(v.dtype.hasobject for v in data.values()):
            raise ValueError("Object arrays are not portable")
        if "frame" in data:
            if data["frame"].shape or data["frame"].dtype.kind != "U":
                raise ValueError("Invalid coordinate frame")
            data["frame"] = data["frame"].item()
        cameras[name] = data
        streams[name] = (*data["depth"].shape, 3)
    table = _table(streams)
    block = encode_depth(cameras, streams, allow_codes=True)
    raw = _MAGIC + len(table).to_bytes(2, "little") + table + block
    if len(raw) > MAX_BYTES:
        raise ValueError("Oversized depth artifact")
    return raw


def _split(raw, expected):
    n = int.from_bytes(raw[4:6], "little")
    if raw[:4] != _MAGIC or not 0 < n <= 4096 or not 6 + n < len(raw) <= MAX_BYTES:
        raise ValueError("Invalid depth table")
    table = raw[6 : 6 + n]
    try:
        streams = json.loads(table)
    except RecursionError as exc:
        raise ValueError("Invalid depth streams") from exc
    if _table(streams) != table or (expected is not None and _table(expected) != table):
        raise ValueError("Depth and RGB geometry disagree")
    return raw[6 + n :], streams


def decode_observation(raw, streams=None):
    return _fields(decode_depth(*_split(raw, streams), allow_codes=True))


def _fields(cameras):
    return Frames({f"{c}/{k}": np.asarray(v) for c, fields in cameras.items() for k, v in fields.items()})


def save_depth(folder, step, calibration):
    raw = encode_observation(calibration)
    path = Path(folder) / f"depth-{step:06d}.dz"
    check_space(path.parent, len(raw))
    tmp = path.with_suffix(".dz.tmp")
    with tmp.open("xb") as stream:
        stream.write(raw)
    os.replace(tmp, path)
    return dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest())


def legacy_arrays(raw):
    """Check each NPY payload length before NumPy allocates the declared tensor."""
    result = Frames()
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) > 16 * len(_FIELDS) or sum(m.file_size for m in members) > MAX_BYTES:
                raise ValueError("Oversized calibration")
            for m in members:
                name = m.filename.removesuffix(".npy")
                if name == m.filename or name in result:
                    raise ValueError("Invalid calibration member")
                with archive.open(m) as stream:
                    header = np.lib.format
                    version = header.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = header.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = header.read_array_header_2_0(stream)
                    else:
                        raise ValueError("Invalid array version")
                    if (
                        dtype.kind not in "biufU"
                        or dtype.itemsize <= 0
                        or any(n < 0 for n in shape)
                        or stream.tell() + math.prod(shape) * dtype.itemsize != m.file_size
                    ):
                        raise ValueError("Unsafe calibration array")
                    stream.seek(0)
                    result[name] = header.read_array(stream, allow_pickle=False)
    except (BadZipFile, EOFError) as exc:
        raise ValueError("Damaged depth artifact") from exc
    return result


def load_depth(folder, ref, step, *, streams=None):
    """Load one journaled boundary as camera/field arrays, with no simulator dependency."""
    return read_boundary(folder, ref, step, streams=streams)[0]


def read_boundary(folder, ref, step, *, streams):
    """Return decoded arrays and the matching verified bytes, if already in block format."""
    if type(step) is not int or step < 0 or not isinstance(ref, dict) or set(ref) != {"file", "sha256"}:
        raise ValueError("Invalid depth reference")
    stem = f"depth-{step:06d}"
    if ref["file"] not in (stem + ".dz", stem + ".npz"):
        raise ValueError("Invalid depth reference")
    path = Path(folder) / ref["file"]
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Invalid depth artifact")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("Depth checksum mismatch")
    if path.suffix == ".npz":
        return legacy_arrays(raw), None
    block, table = _split(raw, streams)
    return _fields(decode_depth(block, table, allow_codes=True)), block
