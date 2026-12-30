"""Bounded lossless frames shared by raw Zarr and the RUA training archive."""

from __future__ import annotations


def codec(*, level=3):
    from numcodecs import Zstd  # type: ignore[import-untyped]

    return Zstd(level=level, checksum=True)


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
    # numcodecs also accepts concatenated and skippable frames. Never carry
    # trailing opaque payloads from an acquisition into a public archive.
    pos = start + width
    while pos + 3 <= len(raw) - 4:
        header = int.from_bytes(raw[pos : pos + 3], "little")
        kind, length = (header >> 1) & 3, header >> 3
        if kind == 3 or length > 128 * 1024:
            raise ValueError("Invalid Zstandard block")
        pos += 3 + (1 if kind == 1 else length)
        if header & 1:
            break
    else:
        raise ValueError("Missing Zstandard final block")
    if pos + 4 != len(raw):
        raise ValueError("Unexpected Zstandard frame length")
    codec().decode(raw, out=out)
