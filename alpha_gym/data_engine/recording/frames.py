"""Zarr v2 RGB. Read the current block codec and earlier zlib/Zstd stores.

Immutable chunk files precede their journal entry.
Only the final shape needs to be written on seal, so interrupted runs can be read
from the per-frame descriptors without repairing a mutable array header.
"""

from __future__ import annotations

import hashlib
import os
import re
import zlib
from pathlib import Path

import numpy as np

from ..util import digest, write

MAX_BYTES = 128 * 1024 * 1024
STORE = "cameras.zarr"
BLOCK = 16
RGB_ID = "alpha_gym.rgb.v1"


class Frames(dict):
    @property
    def files(self):
        return list(self)


def _chunk(name, step, shape):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_]{1,96}", name):
        raise ValueError("Invalid camera")
    if type(step) is not int or step < 0:
        raise ValueError("Invalid camera tick")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or shape[2] != 3
        or not all(type(n) is int and 0 < n <= 8192 for n in shape)
    ):
        raise ValueError("Invalid camera shape")
    return Path(STORE) / name / f"{step}.0.0.0"


def metadata(shape, length, block=1, *, encoding=RGB_ID):
    if type(block) is not int or block not in (1, BLOCK):
        raise ValueError("Unknown camera blocking")
    if block == 1:
        compressor = dict(id="zlib", level=1)
    elif encoding is None:
        from .compression import codec

        compressor = codec().get_config()
    elif encoding == RGB_ID:
        from .rgb import RGBBlock

        compressor = RGBBlock([block, *shape]).get_config()
    else:
        raise ValueError("Unknown RGB codec")

    return dict(
        zarr_format=2,
        dtype="|u1",
        shape=[length, *shape],
        chunks=[block, *shape],
        order="C",
        compressor=compressor,
        filters=None,
        fill_value=0,
    )


def save_frame(folder, tick, cameras, shapes):
    if not tick:
        write(folder / STORE / ".zgroup", {"zarr_format": 2})
    refs = {}
    for name, data in sorted(cameras.items()):
        rgb = np.asarray(data["rgb"])
        chunk = folder / _chunk(name, tick, rgb.shape)
        if rgb.dtype != np.uint8 or shapes.setdefault(name, rgb.shape) != rgb.shape:
            raise ValueError("Camera geometry changed")
        chunk.parent.mkdir(exist_ok=True)
        raw = zlib.compress(rgb.tobytes(), 1)
        tmp = chunk.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, chunk)
        refs[name] = dict(shape=list(rgb.shape), sha256=hashlib.sha256(raw).hexdigest())
    if refs.keys() != shapes.keys():
        raise ValueError("Missing camera")
    return dict(file=STORE, index=tick, cameras=refs, sha256=digest([tick, refs]))


def frame_files(ref):
    if set(ref) != {"file", "index", "cameras", "sha256"} or ref["file"] != STORE:
        raise ValueError("Invalid frame reference")
    step, cameras = ref["index"], ref["cameras"]
    if not 1 <= len(cameras) <= 16 or digest([step, cameras]) != ref["sha256"]:
        raise ValueError("Corrupt frame descriptor")
    if type(step) is not int or step < 0:
        raise ValueError("Invalid camera tick")
    for name, item in cameras.items():
        block = item.get("block", 1)
        if (
            type(block) is not int
            or block not in (1, BLOCK)
            or not {"shape", "sha256"} <= item.keys() <= {"shape", "block", "sha256", "codec"}
            or ("codec" in item and (item["codec"] != RGB_ID or block != BLOCK))
            or not isinstance(item["sha256"], str)
        ):
            raise ValueError("Invalid RGB block descriptor")
        yield name, _chunk(name, step // block, item["shape"]), item


def _checked_bytes(folder, chunk, item):
    path = folder / chunk
    if path.resolve() != folder.resolve() / chunk or path.stat().st_size > MAX_BYTES:
        raise ValueError("Indirect or oversized chunk")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("Corrupt artifact " + str(chunk))
    return raw


def aligned_block(folder, refs, streams):
    """Reuse whole RGB blocks only. Never copy padding or unreferenced frames."""
    if len(refs) != BLOCK or refs[0].get("file") != STORE or refs[0]["index"] % BLOCK:
        return None
    first = list(frame_files(refs[0]))
    if any(item.get("codec") != RGB_ID for _, _, item in first):
        return None
    if {k: tuple(item["shape"]) for k, _, item in first} != streams:
        raise ValueError("Camera geometry changed")
    for i, ref in enumerate(refs[1:], 1):
        if ref["index"] != refs[0]["index"] + i or list(frame_files(ref)) != first:
            raise ValueError("Inconsistent RGB block references")
    from .rgb import RGBBlock

    result = {}
    for name, chunk, item in first:
        raw = _checked_bytes(folder, chunk, item)
        RGBBlock([BLOCK, *streams[name]]).decode(raw)
        result[name] = raw
    return result


def load_frame(folder, ref, *, cache=None):
    if ref.get("file") != STORE:
        from .pending import recover

        return recover(folder, ref)
    out = Frames()
    budget = MAX_BYTES
    for name, chunk, item in frame_files(ref):
        path = folder / chunk
        size = int(np.prod(item["shape"]))
        block = item.get("block", 1)
        budget -= size * block
        if budget < 0:
            raise ValueError("Oversized RGB block")
        # A cache is private to one sequential verifier or exporter. Do not
        # share data across independent verification passes.
        key = (path, item["sha256"], tuple(item["shape"]), item.get("codec"))
        if block != 1 and cache is not None and name in cache and cache[name][0] == key:
            out[name] = cache[name][1][ref["index"] % block].copy()
            out[name].flags.writeable = False
            continue
        raw = _checked_bytes(folder, chunk, item)
        if block != 1:
            from .compression import decode

            group = np.empty((block, *item["shape"]), np.uint8)
            try:
                if item.get("codec") == RGB_ID:
                    from .rgb import RGBBlock

                    RGBBlock(group.shape).decode(raw, out=group)
                else:
                    decode(raw, group)
            except RuntimeError as error:
                raise ValueError("Corrupt RGB block") from error
            group.flags.writeable = False
            # Never expose a base pointer to the surrounding observations.
            out[name] = group[ref["index"] % block].copy()
            out[name].flags.writeable = False
            if cache is not None:
                cache[name] = (key, group)
            continue
        decoder = zlib.decompressobj()
        data = decoder.decompress(raw, size + 1)
        if len(data) != size or not decoder.eof or decoder.unused_data:
            raise ValueError("Corrupt RGB bytes")
        out[name] = np.frombuffer(data, np.uint8).reshape(item["shape"])
    return out
