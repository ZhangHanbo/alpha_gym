"""Offline cold storage for completed legacy single-frame zlib screening runs.

The journal and its original checksums remain authoritative. Never invoke
during collection. Packing leaves sources in place unless --evict is set.
Restore before revalidating an older bundle. New block-format runs do not
need this migration.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import zlib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from alpha_gym.data_engine.recording.compression import codec, decode
from alpha_gym.data_engine.recording.frames import MAX_BYTES, STORE, frame_files, metadata
from alpha_gym.data_engine.util import digest as record_digest

CACHE = STORE + ".cold"
GROUP = 32


def _layout(public):
    """Derive all paths and lengths from the original sealed journal, never from ZIP names."""
    result = json.loads((public.parent / "result.json").read_bytes())
    if result.pop("digest") != record_digest(result):
        raise ValueError("Unsealed screening result")
    journal = public / "observations.jsonl"
    digest = sha256()
    cameras: defaultdict[str, list[tuple[str, str, list[int]]]] = defaultdict(list)
    headers = {".zgroup": {"zarr_format": 2}}
    count = 0
    with journal.open("rb") as rows:
        for count, line in enumerate(rows, 1):
            digest.update(line)
            ref = json.loads(line)["frame"]
            if ref["index"] != count - 1 or (cameras and cameras.keys() != ref["cameras"].keys()):
                raise ValueError("Discontinuous screening journal")
            for name, path, info in frame_files(ref):
                if info.get("block", 1) != 1:
                    raise ValueError("Only legacy one-frame zlib stores are eligible")
                shape = info["shape"]
                if cameras[name] and cameras[name][0][2] != shape:
                    raise ValueError("Camera changed size")
                if int(np.prod(shape)) * GROUP > MAX_BYTES:
                    raise ValueError("Oversized camera group")
                cameras[name].append((str(path.relative_to(STORE)), info["sha256"], shape))
    if (
        not count
        or count != result["steps"] + 1
        or digest.hexdigest() != result["checksums"]["public/observations.jsonl"]
    ):
        raise ValueError("Unsealed or changed screening journal")
    for name, frames in cameras.items():
        headers[f"{name}/.zarray"] = metadata(frames[0][2], count)
    return headers, cameras


def _groups(cameras):
    for name, frames in sorted(cameras.items()):
        for step in range(0, len(frames), GROUP):
            yield f"{name}/{step}.zst", frames[step : step + GROUP]


def _tree(src, headers, cameras):
    expected = {*headers, *cameras, *(name for frames in cameras.values() for name, _, _ in frames)}
    if src.is_symlink() or not src.is_dir():
        raise ValueError("Invalid frame root")
    total = 0
    for path in src.rglob("*"):
        key = str(path.relative_to(src))
        if (
            path.is_symlink()
            or key not in expected
            or (path.is_dir() if key in cameras else path.is_file()) is False
        ):
            raise ValueError(f"Unexpected file in frame root: {key}")
        expected.remove(key)
        total += path.stat().st_size
    if expected:
        raise ValueError("Incomplete frame store")
    return total


def _read(zf, key, limit):
    member = zf.getinfo(key)
    if member.compress_type != ZIP_STORED or member.file_size > limit:
        raise ValueError("Invalid archive member")
    return zf.read(member)


def _unpack(archive, layout, output=None):
    headers, cameras = layout
    with ZipFile(archive) as zf:
        names = {*headers, *(key for key, _ in _groups(cameras))}
        if names != set(zf.namelist()) or len(names) != len(zf.infolist()):
            raise ValueError("Unexpected or missing group")
        for name, expected in headers.items():
            content = _read(zf, name, 8192)
            if json.loads(content) != expected:
                raise ValueError("Zarr metadata mismatch")
            if output:
                path = output / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(content)
        for key, frames in _groups(cameras):
            images = np.empty((len(frames), *frames[0][2]), np.uint8)
            decode(_read(zf, key, images.nbytes * 2 + 1024), images)
            for image, (name, checksum, _) in zip(images, frames, strict=True):
                raw = zlib.compress(image, 1)
                if sha256(raw).hexdigest() != checksum:
                    raise ValueError(
                        f"Cannot reconstruct original zlib chunk {name} using {zlib.ZLIB_RUNTIME_VERSION}"
                    )
                if output:
                    (output / name).write_bytes(raw)


def _write(src, archive, layout):
    headers, cameras = layout
    with ZipFile(archive, "x", compression=ZIP_STORED) as zf:
        for name in headers:
            zf.writestr(name, (src / name).read_bytes())
        for key, frames in _groups(cameras):
            block = bytearray()
            for name, checksum, shape in frames:
                raw = (src / name).read_bytes()
                if sha256(raw).hexdigest() != checksum:
                    raise ValueError(f"Damaged source chunk {name}")
                size = int(np.prod(shape))
                reader = zlib.decompressobj()
                pixels = reader.decompress(raw, size + 1)
                if not reader.eof or reader.unused_data or len(pixels) != size:
                    raise ValueError("Not a complete zlib frame")
                block.extend(pixels)
            zf.writestr(key, codec().encode(block))
    with archive.open("rb") as f:
        os.fsync(f.fileno())


def archive_path(public):
    """Leave the signed episode tree byte-identical when it is online."""
    if public.name != "public" or public.parents[2].name != "episodes" or public.parents[4].name != "search":
        raise ValueError("Cold storage only accepts the search tree")
    if any(f.is_symlink() for f in [public, *public.parents[:5]]):
        raise ValueError("Unexpected link in screening tree")
    root = public.parents[3] / ".cold"
    if root.is_symlink():
        raise ValueError("Unexpected link in archive path")
    return root / f"{public.parents[1].name}-{public.parent.name}-{CACHE}"


def process(public, action, *, evict=False):
    """One transaction covers a single sealed candidate's camera store."""
    src = public / STORE
    archive = archive_path(public)
    if public.is_symlink() or archive.is_symlink() or (evict and action != "pack"):
        raise ValueError("Invalid cold storage request")
    layout = _layout(public)
    before = 0
    if action == "restore":
        if src.exists() or src.is_symlink():
            raise ValueError("Refusing to overwrite a frame store")
        with tempfile.TemporaryDirectory(dir=public) as folder:
            tree = Path(folder) / STORE
            tree.mkdir()
            _unpack(archive, layout, tree)
            before = _tree(tree, *layout)
            tree.rename(src)
        # Preserve the verified pack until the operator explicitly evicts again.
    elif action == "pack" and src.exists():
        before = _tree(src, *layout)
        if not archive.exists():
            archive.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=archive.parent) as folder:
                candidate = Path(folder) / CACHE
                _write(src, candidate, layout)
                _unpack(candidate, layout)
                os.link(candidate, archive)
                fd = os.open(archive.parent, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        else:
            _unpack(archive, layout)
            # Idempotent retries must re-check live chunks before eviction too.
            for frames in layout[1].values():
                for name, checksum, _ in frames:
                    if sha256((src / name).read_bytes()).hexdigest() != checksum:
                        raise ValueError("Source changed after packing")
        if evict:
            if _layout(public) != layout or _tree(src, *layout) != before:
                raise ValueError("Store changed during packing")
            with ZipFile(archive) as zf:
                for name in layout[0]:
                    if _read(zf, name, 8192) != (src / name).read_bytes():
                        raise ValueError("Header changed during packing")
            parked = public / ".verified-cold-backup"
            if parked.exists() or parked.is_symlink():
                raise ValueError("An earlier cold migration needs attention")
            src.rename(parked)
            shutil.rmtree(parked)
    elif action in ("check", "pack"):
        _unpack(archive, layout)
    else:
        raise ValueError("Unknown cold storage operation")
    return dict(
        public=str(public),
        original=before,
        stored=archive.stat().st_size,
        released=not src.exists(),
        zlib=zlib.ZLIB_RUNTIME_VERSION,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "check", "restore"))
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--evict", action="store_true", help="Remove only byte-verified legacy screening frames"
    )
    args = parser.parse_args()
    jobs = sorted(args.job.glob("preparation/*/search/*/episodes/*/*/public"))
    if not jobs:
        parser.error("No screening episodes under this job")
    for folder in jobs:
        if args.action == "restore" and (folder / STORE).is_dir():
            continue
        print(json.dumps(process(folder, args.action, evict=args.evict)), flush=True)


if __name__ == "__main__":
    main()
