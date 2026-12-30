"""One lossless RGB block format for Zarr capture and seekable RUA episodes."""

from __future__ import annotations

import io
import math
import struct
import zlib

import numpy as np
from numcodecs.abc import Codec  # type: ignore[import-untyped]
from numcodecs.registry import register_codec  # type: ignore[import-untyped]
from PIL import Image, features

from .compression import codec, decode
from .frames import MAX_BYTES, RGB_ID

_RAW, _DELTA, _ZSTD = range(3)
_HEADER = struct.Struct("<BI")


def _pixels(payload, width, height):
    # Check the only permitted RIFF layout and the 14-bit VP8L dimensions
    # before a decoder can allocate buffers. No animation or extra metadata.
    n = int.from_bytes(payload[16:20], "little")
    if (
        len(payload) < 25
        or payload[:4] != b"RIFF"
        or int.from_bytes(payload[4:8], "little") != len(payload) - 8
        or payload[8:16] != b"WEBPVP8L"
        or len(payload) != 20 + n + n % 2
        or payload[20] != 47
        or int.from_bytes(payload[21:25], "little") != ((height - 1) << 14) | (width - 1)
    ):
        raise ValueError("Invalid lossless RGB image")
    try:
        with Image.open(io.BytesIO(payload), formats=["WEBP"]) as image:
            if image.mode != "RGB" or image.size != (width, height):
                raise ValueError("Unexpected RGB layout")
            return np.asarray(image)
    except OSError as exc:
        raise ValueError("Corrupt lossless RGB image") from exc


class RGBBlock(Codec):
    """Independent blocks. A predictor never references a previous block."""

    codec_id = RGB_ID

    def __init__(self, shape):
        if (
            not isinstance(shape, (tuple, list))
            or len(shape) != 4
            or not all(type(k) is int and 1 <= k <= 8192 for k in shape)
            or shape[0] > 128
            or shape[-1] != 3
            or math.prod(shape) > MAX_BYTES
        ):
            raise ValueError("Invalid RGB block dimensions")
        self.shape = list(shape)

    def _checksum(self, mode, payload):
        return zlib.crc32(payload, zlib.crc32(struct.pack("<B4H", mode, *self.shape)))

    def encode(self, buf):
        n, h, w, _ = self.shape
        array = np.frombuffer(buf, dtype=np.uint8).reshape(self.shape)
        delta = np.empty_like(array)
        delta[0] = array[0]
        np.subtract(array[1:], array[:-1], out=delta[1:])
        if n * h > 16383 or not features.check("webp"):
            # Very tall stacks exceed the dimensions supported by WebP.
            mode, payload = _ZSTD, codec().encode(delta)
        else:
            # Moving wrist cameras often decorrelate faster than adjacent pixels.
            motion = np.count_nonzero(delta[1:]) > 0.6 * delta[1:].size
            mode, planes = (_RAW, array) if motion else (_DELTA, delta)
            image = Image.fromarray(planes.reshape(n * h, w, 3))
            out = io.BytesIO()
            # In lossless mode quality controls search effort, never pixel precision.
            image.save(out, format="WEBP", lossless=True, method=2, quality=40, exact=True)
            payload = out.getvalue()
        return _HEADER.pack(mode, self._checksum(mode, payload)) + payload

    def decode(self, buf, out=None):
        if not _HEADER.size < memoryview(buf).nbytes <= MAX_BYTES:
            raise ValueError("Invalid RGB block length")
        raw = bytes(buf)
        mode, crc = _HEADER.unpack_from(raw)
        payload = raw[_HEADER.size :]
        if mode not in (_RAW, _DELTA, _ZSTD) or crc != self._checksum(mode, payload):
            raise ValueError("Corrupt RGB block")
        n, h, w, _ = self.shape
        if out is None:
            out = np.empty(self.shape, dtype=np.uint8)
        array = np.frombuffer(out, dtype=np.uint8).reshape(self.shape)
        if mode == _ZSTD:
            try:
                decode(payload, array)
            except RuntimeError as exc:
                raise ValueError("Corrupt RGB fallback") from exc
        else:
            if n * h > 16383:
                raise ValueError("Oversized RGB image")
            array.reshape(n * h, w, 3)[:] = _pixels(payload, w, n * h)
        if mode != _RAW:
            for i in range(1, n):
                array[i] += array[i - 1]
        return out


register_codec(RGBBlock)
