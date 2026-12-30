"""Bounded, read-only access to one previously authorized Data Engine file."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from .data_catalog import _UNITS
from .data_media import checked

_MAX_RECORD = 16 * 1024 * 1024
_MAX_NPZ = 128 * 1024 * 1024
_MAX_FIELDS = 512
_MAX_DEPTH = 64
_JS_SAFE = 2**53 - 1


def token(owner: str, name: str) -> str:
    return hashlib.sha256(f"{owner}/{name}".encode()).hexdigest()[:32]


def _portable(v):
    """Preserve large integers in the browser. Original JSON is also served verbatim."""
    if isinstance(v, dict):
        return {key: _portable(item) for key, item in v.items()}
    if isinstance(v, list):
        return [_portable(item) for item in v]
    if (isinstance(v, int) and abs(v) > _JS_SAFE) or (isinstance(v, float) and not math.isfinite(v)):
        return str(v)
    return v


def _field(name, key, item):
    element, shape = item, []
    while isinstance(element, list):
        shape.append(len(element))
        element = element[0] if element else None
    dtype = {
        int: "integer",
        float: "number",
        str: "string",
        bool: "boolean",
        dict: "object",
        type(None): "null",
    }[type(element)]
    example = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    return dict(name=name, dtype=dtype, shape=shape, unit=_UNITS.get(key), example=example[:160])


def _schema(fields, value, prefix="", depth=0):
    """Collect observed paths, including optional keys in arrays of objects. Report truncation."""
    if depth >= _MAX_DEPTH:
        return True
    if isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)) and _schema(fields, item, prefix + "[]", depth + 1):
                return True
    else:
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else key
            if name not in fields and len(fields) >= _MAX_FIELDS:
                return True
            if name not in fields or (fields[name]["dtype"] == "null" and item is not None):
                fields[name] = _field(name, key, item)
            if isinstance(item, (dict, list)) and _schema(fields, item, name, depth + 1):
                return True
    return False


def _meta(value):
    call = value["call"] if isinstance(value.get("call"), dict) else {}
    obs = value["observation"] if isinstance(value.get("observation"), dict) else {}
    result = value["result"] if isinstance(value.get("result"), dict) else {}
    step = next(
        (
            v
            for v in (
                value.get("step"),
                value.get("observation_step"),
                value.get("start_step"),
                value.get("end_step"),
                obs.get("step"),
                call.get("observation_step"),
            )
            if type(v) is int
        ),
        None,
    )
    meta = dict(
        step=step,
        callId=value.get("call_id", call.get("call_id")),
        tool=value.get("tool", call.get("tool")),
        status=value.get("status", result.get("status")),
    )
    return {key: v if type(v) in (int, str) else None for key, v in meta.items()}


@dataclass
class Journal:
    offsets: list[int]
    meta: list[dict]
    fields: list[dict]
    digest: str
    errors: list[str]
    truncated: bool


def _read_record(stream, lines):
    data = stream.readline(_MAX_RECORD + 1) if lines else stream.read(_MAX_RECORD + 1)
    if len(data) > _MAX_RECORD:
        raise ValueError("Record exceeds the 16 MiB inspection limit.")
    return data


@lru_cache(maxsize=20)
def _index(path, version):
    # version is part of the cache key. Large rows are kept on disk, not in this index.
    offsets, metadata, errors = [], [], []
    fields: dict = {}
    truncated = False
    sha = hashlib.sha256()
    lines = path.suffix == ".jsonl"
    with path.open("rb") as stream:
        while data := _read_record(stream, lines):
            sha.update(data)
            offsets.append(stream.tell() - len(data))
            try:
                value = json.loads(data)
                item = _meta(value) if isinstance(value, dict) else _meta({})
                if not truncated:
                    truncated = _schema(fields, value if isinstance(value, dict) else {"$": value})
            except (ValueError, AttributeError, RecursionError):
                errors.append(f"Invalid JSON in record {len(offsets)}.")
                item = dict(_meta({}), error=errors[-1])
            metadata.append(item)
    return Journal(offsets, metadata, list(fields.values()), sha.hexdigest(), errors, truncated)


def journal(path):
    stat = checked(path).stat()
    return _index(path, (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))


def _sort_key(value):
    if isinstance(value, (float, int)):
        return 0, value
    return 1, str(value).casefold()


def _lookup(raw, key):
    try:
        value = json.loads(raw)
        for name in key.split("."):
            if not isinstance(value, dict):
                return None
            value = value.get(name)
        return value
    except (ValueError, RecursionError):
        return None


def page(path, *, offset=0, limit=50, q="", sort="index", order="asc", row=None, step=None):
    if not (0 <= offset and 1 <= limit <= 200) or order not in ("asc", "desc"):
        raise ValueError("Expected a non-negative offset, 1–200 rows and asc or desc.")
    if (row is not None and step is not None) or len(q) > 1024 or not 0 < len(sort) <= 256:
        raise ValueError("Invalid record query.")
    index = journal(path)
    with checked(path).open("rb") as stream:

        def read(i):
            stream.seek(index.offsets[i])
            return _read_record(stream, path.suffix == ".jsonl").decode("utf-8", errors="replace")

        def key(i):
            if sort in index.meta[i]:
                return _sort_key(index.meta[i][sort])
            return _sort_key(_lookup(read(i), sort))

        indices = list(range(len(index.offsets)))
        if q:
            needle = q.casefold()
            indices = [i for i in indices if needle in read(i).casefold()]
        if sort != "index":
            indices.sort(key=key)
        if order == "desc":
            indices.reverse()
        matched = None
        if step is not None or row is not None:
            for position, i in enumerate(indices):
                if i == row or (step is not None and index.meta[i]["step"] == step):
                    matched = i
                    offset = position // limit * limit
                    break
        rows = []
        for i in indices[offset : offset + limit]:
            raw = read(i)
            metadata = index.meta[i]
            value = None if "error" in metadata else _portable(json.loads(raw))
            rows.append(dict(metadata, index=i, raw=raw, value=value))
    return dict(offset=offset, limit=limit, matched=matched, rows=rows, total=len(indices))


def _image_type(name, shape, dtype):
    if len(shape) == 3 and shape[2] == 3 and dtype == np.uint8:
        return "rgb"
    if len(shape) == 2 and dtype.kind == "b":
        return "mask"
    if len(shape) == 2 and name.endswith("/depth") and dtype.kind == "f":
        return "depth"
    return None


def _array_field(file_id, name, camera, shape, dtype, total, example):
    preview = _image_type(name, shape, dtype)
    cam = name.split("/")[0] if "/" in name else camera
    if preview == "rgb" and name not in ("image", "wrist_image"):
        cam = name
    return dict(
        id=token(file_id, name),
        name=name,
        dtype=str(dtype),
        shape=list(shape),
        unit=_UNITS.get(name.rsplit("/", 1)[-1]),
        preview=preview,
        camera=cam,
        total=total,
        example=example,
    )


def _arrays(raw, file_id, camera):
    """Read NPY headers from the ZIP. Never extract paths or load object arrays."""
    arrays = []
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if not members or len(members) > 256 or sum(f.file_size for f in members) > _MAX_NPZ:
            raise ValueError("Empty archive or array size limit exceeded.")
        if len(set(archive.namelist())) != len(members):
            raise ValueError("Duplicate NPZ member.")
        for member in members:
            if not member.filename.endswith(".npy") or member.flag_bits & 1:
                raise ValueError("Invalid NPZ member.")
            name = member.filename.removesuffix(".npy")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported NPY version.")
                total = math.prod(shape)
                if (
                    dtype.kind not in "biufU"
                    or dtype.itemsize <= 0
                    or any(d < 0 for d in shape)
                    or (stream.tell() + total * dtype.itemsize != member.file_size)
                ):
                    raise ValueError("Unsafe type or inconsistent NPY header.")
                example = None
                if total and dtype.itemsize <= 4096:
                    sample = np.frombuffer(stream.read(dtype.itemsize), dtype=dtype, count=1)
                    example = str(sample[0])[:160]
            arrays.append(_array_field(file_id, name, camera, shape, dtype, total, example))
    return arrays


def archive_bytes(path):
    if checked(path).stat().st_size > _MAX_NPZ:
        raise ValueError("Archive exceeds the 128 MiB inspection limit.")
    raw = path.read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def depth_arrays(raw):
    from alpha_gym.data_engine.recording.depth import decode_observation

    return decode_observation(raw)


def archive_info(raw, file_id, camera):
    if isinstance(raw, dict):
        return [
            _array_field(file_id, k, camera, v.shape, v.dtype, v.size, str(v.flat[0])[:160])
            for k, v in raw.items()
        ]
    try:
        return _arrays(raw, file_id, camera)
    except (zipfile.BadZipFile, EOFError, zlib.error, RuntimeError) as exc:
        raise ValueError("Damaged NPZ archive.") from exc


def _png(data, kind, arrays, name):
    if not kind:
        raise ValueError("This array has no image interpretation.")
    if kind == "mask":
        data = data.astype(np.uint8) * 255
    elif kind == "depth":
        valid = np.isfinite(data) & (data > 0)
        if name + "_valid" in arrays.files:
            valid &= arrays[name + "_valid"]
        rgb = np.zeros((*data.shape, 3), np.uint8)
        if valid.any():
            values = data[valid]
            u = (values - values.min()) / max(float(np.ptp(values)), 1e-8)
            rgb[valid] = np.column_stack((255 * (1 - u), 235 - 150 * np.abs(2 * u - 1), 60 + 195 * u))
        data = rgb
    buf = io.BytesIO()
    Image.fromarray(data).save(buf, format="PNG")
    return buf.getvalue()


def array_content(path, file_id, camera, expected, array_id, *, offset=0, limit=128, preview=False):
    if offset < 0 or not 1 <= limit <= 4096:
        raise ValueError("Expected a non-negative offset and 1–4096 array values.")
    raw, checksum = archive_bytes(path)
    if expected and checksum != expected:
        raise ValueError("Artifact checksum mismatch.")
    if path.suffix == ".dz":
        raw = depth_arrays(raw)
    arrays = archive_info(raw, file_id, camera)
    info = next((a for a in arrays if a["id"] == array_id), None)
    if not info:
        raise FileNotFoundError("Unknown array.")
    if isinstance(raw, dict):
        return array_values(raw[info["name"]], info, raw, offset=offset, limit=limit, preview=preview)
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            data = archive[info["name"]]
            return array_values(data, info, archive, offset=offset, limit=limit, preview=preview)
    except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
        raise ValueError("Damaged array.") from exc


def array_values(data, info, archive=None, *, offset=0, limit=128, preview=False):
    if offset < 0 or not 1 <= limit <= 4096:
        raise ValueError("Expected a non-negative offset and 1–4096 array values.")
    if preview:
        return _png(data, info["preview"], archive, info["name"])
    low = high = None
    if data.dtype.kind in "iufb":
        finite = data[np.isfinite(data)]
        if finite.size:
            low, high = finite.min().item(), finite.max().item()
    values = data.reshape(-1)[offset : offset + limit].tolist()
    return dict(
        info,
        offset=offset,
        limit=limit,
        min=_portable(low),
        max=_portable(high),
        values=_portable(values),
    )
