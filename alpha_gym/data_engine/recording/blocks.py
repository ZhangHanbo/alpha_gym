"""A bounded Zarr writer for long simulation runs.

The current group is journalled one image at a time. A fully written RGB
chunk is published before the corresponding observation rows. A partial run
can therefore expose its confirmed prefix even if a process dies mid-flush.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np

from ..util import append, digest, rows, write
from .frames import BLOCK, RGB_ID, STORE, _chunk, save_frame
from .pending import LIMIT, PENDING, stage


class BlockJournal:
    """One writer thread. The spool has a maximum of BLOCK observations."""

    def __init__(self, public: Path, shapes: dict):
        self.public = public
        self.spool = public / PENDING
        self.shapes = shapes
        self.block = 0
        self.count = 0
        self.index = 0
        self.images: dict[str, np.ndarray] = {}

    def store(self, entry, cameras):
        if entry["step"] != self.index:
            raise ValueError("Nonconsecutive RGB clock")
        if not self.index:
            size = sum(cam["rgb"].nbytes for cam in cameras.values())
            self.block = BLOCK if size <= LIMIT else 1
        if self.block == 1:
            entry["frame"] = save_frame(self.public, self.index, cameras, self.shapes)
            append(self.public / "observations.jsonl", entry)
        else:
            if self.count != self.index % BLOCK:
                raise ValueError("Cannot extend a partial final RGB block")
            if not self.index:
                write(self.public / STORE / ".zgroup", {"zarr_format": 2})
            raw = stage(self.spool, self.index, cameras, self.images)
            if not self.index:
                self.shapes.update(raw["shapes"])
            append(self.spool / "observations.jsonl", dict(entry, frame=raw))
            self.count += 1
        self.index += 1
        if self.count == BLOCK:
            self.flush()

    def flush(self):
        if not self.count:
            return
        from .rgb import RGBBlock

        start = self.index - self.count
        refs = {}
        for name, buffer in self.images.items():
            buffer[self.count :] = 0
            encoded = RGBBlock(buffer.shape).encode(buffer)
            path = self.public / _chunk(name, start // BLOCK, buffer.shape[1:])
            path.parent.mkdir(exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(encoded)
            os.replace(tmp, path)
            refs[name] = dict(
                shape=list(buffer.shape[1:]),
                block=BLOCK,
                codec=RGB_ID,
                sha256=hashlib.sha256(encoded).hexdigest(),
            )
        i = 0
        for i, entry in enumerate(rows(self.spool / "observations.jsonl"), 1):
            tick = start + i - 1
            if entry["step"] != tick:
                raise ValueError("Pending RGB clock changed")
            entry["frame"] = dict(file=STORE, index=tick, cameras=refs, sha256=digest([tick, refs]))
            append(self.public / "observations.jsonl", entry)
        if i != self.count:
            raise ValueError("Incomplete pending image journal")
        shutil.rmtree(self.spool)
        self.count = 0


def prefix(public: Path):
    """Yield (camera root, row) from a partial journal without repeating a flush."""
    main = public / "observations.jsonl"
    n = 0
    if main.is_file():
        for record in rows(main, partial=True):
            if record["step"] != n:
                break
            yield public, record
            n += 1
    spool = public / PENDING
    journal = spool / "observations.jsonl"
    if journal.is_file():
        for record in rows(journal, partial=True):
            if record["step"] == n:
                yield spool, record
                n += 1
