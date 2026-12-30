"""Per-selection file inventory, isolated from simulation and policy execution."""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from . import data_file_content as content
from .data_catalog import _OPTIONAL, _PUBLIC
from .data_media import checked

_PUBLIC_FILES = {*_PUBLIC, *_OPTIONAL}
_PRIVATE_FILES = {
    "reset.json",
    "intents.jsonl",
    "controller_intents.jsonl",
    "runtime.json",
    "branch.json",
    "timings.json",
    "uncertain.json",
    "privileged_plan.json",
    "frozen.json",
    "dispatch.jsonl",
    "effects.jsonl",
    "world.jsonl",
    "calibration.jsonl",
    "mask_quality.jsonl",
    "perturbations.jsonl",
}
_ROOT_FILES = {"metadata.json", "audit.json", "result.json", "failure.json"}
_RUN = {"candidates.json", "ranking.json", "trials.json", "frozen.json", "scoped.json"}
_SPLITS = {
    f"splits/{name}.json"
    for name in (
        "pilot",
        "validation",
        "production",
        "research_test",
        "search",
        "test_scene",
        "test_task",
        "test_transfer",
    )
}
_SHARD = re.compile(
    r"(?:splits|reports)/(?:pilot|production|test_scene|test_task|test_transfer)-[0-9]+-[0-9]+\.json"
)
_EXPORT = {"manifest.json", "samples.jsonl"}
_BAD_DATA = (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError, OverflowError)


def _paths(folder, group, raw, private):
    """Only inspect one episode tree, or the known shared files of one group."""
    if group:
        shared = _RUN | _SPLITS if raw else _EXPORT
        if raw and private:
            for prefix in ("splits", "reports"):
                path = folder / prefix
                if path.is_dir() and not path.is_symlink():
                    shared.update(
                        f"{prefix}/{p.name}" for p in path.iterdir() if _SHARD.fullmatch(f"{prefix}/{p.name}")
                    )
        if not raw or private:
            for name in sorted(shared):
                file = folder / name
                if file.is_file() and not file.is_symlink() and file.resolve() == file:
                    yield name
        return
    for current, children, names in os.walk(folder, followlinks=False):
        here = Path(current)
        if here == folder and raw and not private:
            children[:] = [d for d in children if d == "public"]
            names = [n for n in names if n == "metadata.json"]
        for name in names:
            path = here / name
            if not path.is_symlink() and path.is_file():
                yield path.relative_to(folder).as_posix()


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256 reference.")
    return value


def _reference(row, name, calls):
    """Resolve a journal's artifact within the same directory, never as a caller path."""
    step, call_id = row.get("step"), row.get("call_id")
    camera = None
    if name == "receipts.jsonl":
        ref = row.get("result", {}).get("model_io")
        call = calls.get(call_id, {})
        step = call.get("observation_step", row.get("end_step"))
        camera = call.get("arguments", {}).get("camera")
    else:
        field = {
            "observations.jsonl": "frame",
            "calibration.jsonl": "artifact",
            "perturbations.jsonl": "original",
        }
        ref = row.get(field.get(name))
    if not ref:
        return None
    file = ref["file"]
    depth = name == "calibration.jsonl" and type(step) is int and step >= 0 and file == f"depth-{step:06d}.dz"
    if not depth and (not file.endswith(".npz") or Path(file).name != file or "\\" in file or "\x00" in file):
        raise ValueError("Invalid array reference.")
    return file, dict(sha256=_digest(ref.get("sha256")), step=step, callId=call_id, camera=camera)


def _references(row, name, calls):
    if name == "observations.jsonl" and row.get("frame", {}).get("file") == "cameras.zarr":
        from alpha_gym.data_engine.recording.frames import frame_files

        if row["step"] != row["frame"]["index"]:
            raise ValueError("Inconsistent frame step")
        for camera, chunk, item in frame_files(row["frame"]):
            ref = dict(sha256=_digest(item["sha256"]), step=row["step"], camera=camera)
            if item.get("block", 1) > 1:
                ref["steps"] = [row["step"]]
            yield chunk.as_posix(), ref
    elif asset := _reference(row, name, calls):
        yield asset


def _expected(folder, paths, raw, private, errors):
    refs: dict[str, dict] = {}
    if raw and (folder / "result.json").is_file():
        try:
            result = json.loads(checked(folder / "result.json").read_bytes())
            for name, checksum in result["checksums"].items():
                if (name == "metadata.json" or private or name.startswith("public/")) and (
                    name in _ROOT_FILES
                    or name in {"public/" + n for n in _PUBLIC_FILES}
                    or name in {"private/" + n for n in _PRIVATE_FILES}
                ):
                    refs[name] = dict(sha256=_digest(checksum))
        except _BAD_DATA:
            errors.append("Could not read the episode seal.")
    calls = {}
    for prefix in ["public/", "private/"] if raw else [""]:
        for name in (
            "observations.jsonl",
            "calibration.jsonl",
            "calls.jsonl",
            "receipts.jsonl",
            "perturbations.jsonl",
        ):
            if name not in (_PRIVATE_FILES if prefix == "private/" else _PUBLIC_FILES):
                continue
            if prefix + name not in paths:
                continue
            try:
                with checked(folder / (prefix + name)).open("rb") as stream:
                    for i, line in enumerate(stream):
                        try:
                            row = json.loads(line)
                            if name == "calls.jsonl":
                                calls[row["call_id"]] = row
                            else:
                                for filename, reference in _references(row, name, calls):
                                    key = prefix + filename
                                    if key in refs and "steps" in reference:
                                        previous = refs[key]
                                        if (
                                            "steps" not in previous
                                            or previous["sha256"] != reference["sha256"]
                                            or previous["steps"][-1] + 1 != reference["step"]
                                        ):
                                            raise ValueError("Inconsistent camera block")
                                        previous["steps"].append(reference["step"])
                                    else:
                                        refs[key] = reference
                        except _BAD_DATA:
                            if len(errors) < 20:
                                errors.append(f"{prefix}{name} · invalid reference or record {i + 1}.")
            except _BAD_DATA:
                errors.append(f"Could not read {prefix}{name}.")
    return refs


@dataclass(frozen=True)
class _Owner:
    id: str
    folder: Path
    group: bool
    raw: bool
    paired: bool = False

    def role(self, path):
        if self.group:
            return "shared"
        if not self.raw or path.startswith("public/"):
            return "public"
        return "metadata" if path == "metadata.json" and not self.paired else "private"

    def known(self, path):
        if self.group:
            if self.raw:
                return path in _RUN | _SPLITS or bool(_SHARD.fullmatch(path))
            return path in _EXPORT
        if not self.raw:
            return path in _PUBLIC_FILES
        return (
            path in _ROOT_FILES
            or (path.startswith("public/") and path[7:] in _PUBLIC_FILES)
            or (path.startswith("private/") and path[8:] in _PRIVATE_FILES)
        )


@dataclass
class _File:
    owner: _Owner
    item: dict

    @property
    def path(self):
        return self.owner.folder / self.item["path"]

    def readable(self):
        if self.item["status"] in ("unsupported", "unreferenced"):
            raise ValueError("Only supported Data Engine files can be read.")
        return checked(self.path)


def _descriptor(owner, name, ref, found):
    path = owner.folder / name
    fmt = {".json": "JSON", ".jsonl": "JSONL", ".npz": "NPZ", ".dz": "Depth"}.get(path.suffix, "OTHER")
    if "cameras.zarr" in Path(name).parts and ref.get("camera"):
        fmt = "Zarr"
    size = 0
    try:
        if not found:
            raise FileNotFoundError
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise FileNotFoundError
        size = st.st_size
        if fmt in ("NPZ", "Zarr", "Depth"):
            status = "available" if ref else "unreferenced"
        else:
            status = "available" if owner.known(name) else "unsupported"
        if not size and status == "available":
            status = "empty"
    except OSError:
        status = "missing"
    return dict(
        id=content.token(owner.id, name),
        path=name,
        size=size,
        format=fmt,
        role=owner.role(name),
        status=status,
        step=ref.get("step"),
        steps=ref.get("steps"),
        callId=ref.get("callId"),
        camera=ref.get("camera"),
        sha256=ref.get("sha256"),
        large=size >= 1024 * 1024,
    )


class DataFiles:
    def __init__(self, catalog):
        self.catalog = catalog
        self._files: dict[str, _File] = {}
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._files.clear()

    def _owner(self, key, group):
        if not group:
            entry = self.catalog._entry(key)
            return _Owner(key, entry.path, False, entry.raw, bool(entry.summary["pairId"]))
        info = next((g for g in self.catalog.catalog()["groups"] if g["id"] == key), None)
        if info is None:
            raise FileNotFoundError("Unknown group.")
        root = self.catalog.root
        folder = root / info["path"]
        if folder.resolve() != folder or not folder.is_relative_to(root):
            raise ValueError("Invalid group path.")
        return _Owner(key, folder, True, info["kind"] == "raw")

    def inventory(self, key, *, group=False, private=False):
        owner = self._owner(key, group)
        private = bool(private and owner.raw)
        paths = set(_paths(owner.folder, group, owner.raw, private))
        errors: list[str] = []
        refs = {} if group else _expected(owner.folder, paths, owner.raw, private, errors)
        if owner.paired and not private:
            # This journal includes the private intervention recipe.
            paths.discard("metadata.json")
            refs.pop("metadata.json", None)
        items = [
            _descriptor(owner, name, refs.get(name, {}), name in paths) for name in sorted(paths.union(refs))
        ]
        with self._lock:
            self._files.update({item["id"]: _File(owner, item) for item in items})
        sealed = None
        if owner.raw and not group:
            result = owner.folder / "result.json"
            sealed = not result.is_symlink() and result.is_file()
        return dict(id=key, private=private, sealed=sealed, files=items, errors=errors)

    def _resolve(self, key, private):
        with self._lock:
            file = self._files.get(key)
        if file is None:
            raise FileNotFoundError("Unknown file.")
        owner = file.owner
        if not private and owner.raw and (owner.group or file.item["role"] == "private"):
            raise FileNotFoundError("Unknown file.")
        if self._owner(owner.id, owner.group) != owner:
            raise FileNotFoundError("The collection has changed.")
        return file

    def _chunk(self, file, array_id=None):
        """Expose the journalled frames of one physical chunk, never its padding."""
        from alpha_gym.data_engine.recording.frames import load_frame

        entry = self.catalog._entry(file.owner.id)
        if entry.public.resolve() != entry.public:
            raise ValueError("Indirect paths are not allowed.")
        item = file.item
        trace = self.catalog._trace(entry, False)
        camera = item["camera"]
        cache: dict = {}
        for step in item["steps"] or [item["step"]]:
            name = f"{camera}@{step}" if item["steps"] else camera
            token = content.token(item["id"], name)
            if array_id is not None and token != array_id:
                continue
            ref = trace.observation(step)["frame"]
            if ref["index"] != step or ref["cameras"][camera]["sha256"] != item["sha256"]:
                raise ValueError("Camera reference changed. Refresh the catalog.")
            data = load_frame(entry.public, ref, cache=cache)[camera]
            info = dict(
                id=token,
                name=name,
                step=step,
                dtype=str(data.dtype),
                shape=list(data.shape),
                unit=None,
                preview="rgb",
                camera=camera,
                total=int(data.size),
                example=str(data.flat[0]),
            )
            yield data, info

    def info(self, key, private=False):
        file = self._resolve(key, private)
        result = dict(
            file.item,
            fields=[],
            arrays=[],
            count=0,
            checksum="none",
            error=None,
            errors=[],
            schemaTruncated=False,
        )
        if result["status"] in ("unsupported", "unreferenced"):
            result["error"] = "Unsupported or unreferenced file. Contents are unavailable."
            return result
        try:
            path = file.readable()
            size = path.stat().st_size
            result.update(size=size, status="available" if size else "empty", large=size >= 1024 * 1024)
            if result["format"] == "Zarr":
                arrays = [info for _, info in self._chunk(file)]
                result.update(arrays=arrays, count=len(arrays), fields=arrays, checksum="verified")
                return result
            if result["format"] in ("NPZ", "Depth"):
                raw, sha = content.archive_bytes(path)
            else:
                records = content.journal(path)
                result.update(
                    fields=records.fields, count=len(records.offsets), schemaTruncated=records.truncated
                )
                if records.truncated:
                    result["errors"].append("Schema truncated at its field or nesting limit.")
                if records.errors:
                    result["status"] = "damaged"
                    result["errors"].append(f"{len(records.errors)} unreadable records. {records.errors[0]}")
                sha = records.digest
            if result["sha256"] is not None:
                result["checksum"] = "verified" if result["sha256"] == sha else "mismatch"
                if result["checksum"] == "mismatch":
                    result.update(status="damaged", error="SHA-256 does not match the recorded checksum.")
            result["sha256"] = sha
            if result["format"] in ("NPZ", "Depth") and size and result["checksum"] != "mismatch":
                if result["format"] == "Depth":
                    raw = content.depth_arrays(raw)
                arrays = content.archive_info(raw, key, result["camera"])
                result.update(arrays=arrays, count=len(arrays), fields=arrays)
        except FileNotFoundError:
            result.update(status="missing", error="File not found.")
        except _BAD_DATA as exc:
            result.update(
                status="damaged", error=str(exc) if isinstance(exc, ValueError) else "Cannot read file."
            )
        return result

    def records(self, key, *, private=False, **params):
        file = self._resolve(key, private)
        if file.item["format"] not in ("JSON", "JSONL"):
            raise ValueError("Expected JSON or JSONL.")
        response = content.page(file.readable(), **params)
        owner = file.owner
        assets = {}
        if owner.group and not owner.raw:
            assets = {
                e["name"]: e["id"] for e in self.catalog.catalog()["episodes"] if e["groupId"] == owner.id
            }
        for row in response["rows"]:
            value = row["value"]
            row.update(refs=[], episodeRefs=[])
            if not isinstance(value, dict):
                continue
            if file.path.name == "samples.jsonl":
                row["episodeRefs"] = [
                    dict(id=assets[value[role]], name=value[role], role=role)
                    for role in ("assets", "chosen", "rejected")
                    if isinstance(value.get(role), str) and value[role] in assets
                ]
            elif file.path.name in (
                "observations.jsonl",
                "calibration.jsonl",
                "receipts.jsonl",
                "perturbations.jsonl",
            ):
                try:
                    for asset, ref in _references(value, file.path.name, {}):
                        name = str(Path(file.item["path"]).parent / asset)
                        link = dict(id=content.token(owner.id, name), path=name)
                        if "steps" in ref:
                            link["array"] = f"{ref['camera']}@{ref['step']}"
                        row["refs"].append(link)
                except _BAD_DATA:
                    row["error"] = "Invalid artifact reference."
        return response

    def array(self, key, array_id, *, private=False, **params):
        file = self._resolve(key, private)
        if file.item["format"] == "Zarr":
            file.readable()
            for data, info in self._chunk(file, array_id):
                return content.array_values(data, info, **params)
            raise FileNotFoundError("Unknown array.")
        if file.item["format"] not in ("NPZ", "Depth"):
            raise ValueError("Expected an array file.")
        return content.array_content(
            file.readable(), key, file.item["camera"], file.item["sha256"], array_id, **params
        )
