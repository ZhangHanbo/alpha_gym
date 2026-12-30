"""Lossless calibrated depth blocks shared by the recorder and RUA archives."""

from __future__ import annotations

import json
import math

import numpy as np

from .compression import codec, decode
from .frames import MAX_BYTES

_FLOATS = ("<f2", ">f2", "<f4", ">f4", "<f8", ">f8")
# Raw diagnostic sensors can report integer device codes. Only metric floats
# pass the additional geometry and measurement checks for a training episode.
_DEPTH_TYPES = _FLOATS + tuple(
    np.dtype(f"{order}{kind}{width}").str
    for order in ("<", ">")
    for kind in ("i", "u")
    for width in (1, 2, 4, 8)
)


def _bits(dtype):
    return np.dtype(f"{dtype.str[0]}u{dtype.itemsize}")


def _spec(meta, streams, *, allow_codes):
    if not isinstance(meta, dict) or set(meta) != set(streams):
        raise ValueError("Depth camera set changed")
    matrices = ("intrinsics", "extrinsics")
    for cam in sorted(meta):
        fields = meta[cam]
        if not isinstance(fields, list) or len(fields) != 5:
            raise ValueError("Invalid depth header")
        dt, intr, extr, frame, mask = fields
        if (
            dt not in (_DEPTH_TYPES if allow_codes else _FLOATS)
            or intr not in _FLOATS
            or extr not in _FLOATS
            or type(mask) is not bool
            or frame not in (None, "base", "world", "camera", "robot_base")
        ):
            raise ValueError("Invalid depth representation")
        height, width, _ = streams[cam]
        yield cam, "depth", np.dtype(dt), (height, width)
        for n, t, size in zip(matrices, (intr, extr), (3, 4), strict=True):
            yield cam, n, np.dtype(t), (size, size)
        if mask:
            yield cam, "depth_valid", np.dtype("bool"), (height, width)


def _size(layout):
    n = sum(t.itemsize * math.prod(shape) for _, _, t, shape in layout)
    if not 0 < n <= MAX_BYTES:
        raise ValueError("Oversized depth observation")
    return n


def encode_depth(cameras, streams, *, allow_codes=False):
    """Row-wise modular differences on unsigned bit patterns, then byte planes."""
    meta = {
        cam: [
            a["depth"].dtype.str,
            a["intrinsics"].dtype.str,
            a["extrinsics"].dtype.str,
            a.get("frame"),
            "depth_valid" in a,
        ]
        for cam, a in cameras.items()
    }
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    if len(header) > 4096:
        raise ValueError("Oversized depth metadata")
    layout = list(_spec(meta, streams, allow_codes=allow_codes))
    payload = np.empty(_size(layout), np.uint8)
    offset = 0
    for cam, name, dtype, shape in layout:
        a = np.ascontiguousarray(cameras[cam][name])
        if a.shape != shape or a.dtype != dtype:
            raise ValueError("Calibration tensor differs from declared camera geometry")
        if name == "depth":
            bits = a.view(_bits(dtype)).copy()
            np.subtract(bits[:, 1:], bits[:, :-1], out=bits[:, 1:])
            a = np.ascontiguousarray(bits.view(np.uint8).reshape(-1, dtype.itemsize).T)
        payload[offset : offset + a.nbytes] = a.view(np.uint8).reshape(-1)
        offset += a.nbytes
    return len(header).to_bytes(2, "little") + header + codec(level=9).encode(payload)


def decode_depth(raw, streams, *, allow_codes=False):
    n = int.from_bytes(raw[:2], "little")
    if n < 1 or n > 4096 or n + 2 >= len(raw):
        raise ValueError("Invalid depth header size")
    header = raw[2 : n + 2]
    try:
        meta = json.loads(header)
    except RecursionError as exc:
        raise ValueError("Invalid depth header") from exc
    if json.dumps(meta, sort_keys=True, separators=(",", ":")).encode() != header:
        raise ValueError("Non-canonical depth header")
    layout = list(_spec(meta, streams, allow_codes=allow_codes))
    payload = np.empty(_size(layout), np.uint8)
    try:
        decode(raw[2 + n :], payload)
    except RuntimeError as exc:
        raise ValueError("Damaged depth block") from exc
    cameras: dict[str, dict] = {k: ({} if v[3] is None else {"frame": v[3]}) for k, v in meta.items()}
    offset = 0
    for cam, name, dtype, shape in layout:
        size = dtype.itemsize * math.prod(shape)
        data = payload[offset : offset + size]
        if name == "depth":
            plane = np.ascontiguousarray(data.reshape(dtype.itemsize, -1).T)
            bits = plane.view(_bits(dtype)).reshape(shape)
            np.add.accumulate(bits, axis=1, dtype=bits.dtype.type, out=bits)
            cameras[cam][name] = bits.view(dtype)
        else:
            cameras[cam][name] = data.view(dtype).reshape(shape).copy()
        offset += size
    return cameras
