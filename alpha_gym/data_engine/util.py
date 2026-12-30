"""Canonical portable identities and crash-safe small artifacts."""

import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np


def jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, default=jsonable, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def file_hash(path):
    """Bound memory while sealing and verifying long simulation journals."""
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for data in iter(lambda: src.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(encode(data) + "\n", encoding="utf8")
    os.replace(tmp, path)


def append(path, data):
    with Path(path).open("a", encoding="utf8") as out:
        out.write(encode(data) + "\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def rows(path, partial=False):
    with Path(path).open("rb") as f:
        for line in f:
            if not line.endswith(b"\n") and partial:
                return
            yield json.loads(line)
