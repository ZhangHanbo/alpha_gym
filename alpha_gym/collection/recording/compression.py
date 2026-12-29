"""Bounded lossless frames shared by raw Zarr and the RUA training archive."""

from __future__ import annotations


def codec():
    from numcodecs import Zstd  # type: ignore[import-untyped]

    return Zstd(level=3, checksum=True)


def decode(raw, out):
    # numcodecs accepts an oversized output buffer, leaving its tail uninitialized.
    # Check the frame size first (RFC 8878 §3.1.1). This writer uses checksums,
    # known lengths and no dictionary. Limit decompression to the declared geometry.
    if len(raw) < 10 or raw[:4] != b"\x28\xb5\x2f\xfd" or raw[4] & 0x1F != 4:
        raise ValueError("Unexpected Zstandard header")
    single = bool(raw[4] & 32)
    width = (int(single), 2, 4, 8)[raw[4] >> 6]
    start = 5 if single else 6
    size = int.from_bytes(raw[start : start + width], "little") + (256 if width == 2 else 0)
    if not width or size != out.nbytes:
        raise ValueError("Compressed block length disagrees with tensor dimensions")
    codec().decode(raw, out=out)
