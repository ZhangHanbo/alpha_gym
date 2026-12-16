"""Read-only index of Data Engine runs and standalone public releases."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

from . import data_media as media

_RAW = "alpha_gym.tamp/v1"
_EXPORT = "alpha_gym.tamp.export/v1"
_PUBLIC = (
    "observations.jsonl",
    "actions.jsonl",
    "calls.jsonl",
    "receipts.jsonl",
    "tools.json",
    "program.json",
)
_DEPTH = "calibration.jsonl"
_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    EOFError,
    zipfile.BadZipFile,
    zlib.error,
    RuntimeError,
)
_UNITS = {
    "depth": "m",
    "intrinsics": "px",
    "extrinsics": "translation in m",
    "time_ns": "ns",
    "time": "s",
    "control_dt": "s",
    "physics_dt": "s",
    "step": "step",
    "start_step": "step",
    "end_step": "step",
    "observation_step": "step",
}


def _object(data):
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def _read(path):
    if not path.exists():
        return None
    return _object(media.checked(path).read_bytes())


def _rows(path, *, partial=False):
    if path.exists():
        with media.checked(path).open("rb") as stream:
            for line in stream:
                if partial and not line.endswith(b"\n"):
                    return
                yield _object(line)


def _id(kind, relative):
    return hashlib.sha256(f"{kind}/{relative}".encode()).hexdigest()[:32]


def _signature(public):
    """Public journals include frame digests and capture timestamps, even for repeated resets."""
    names = (*_PUBLIC, _DEPTH) if (public / _DEPTH).is_file() else _PUBLIC
    return tuple(hashlib.sha256(media.checked(public / name).read_bytes()).hexdigest() for name in names)


def _sealed_signature(result):
    checksums = result.get("checksums", {})
    names = (*_PUBLIC, _DEPTH) if "public/" + _DEPTH in checksums else _PUBLIC
    return tuple(checksums.get("public/" + name) for name in names)


def _index_samples(path, assets):
    """Keep file offsets, never a list of potentially long training histories."""
    by_asset: dict[str, dict] = defaultdict(dict)
    count = 0
    with media.checked(path).open("rb") as stream:
        while line := stream.readline():
            row = _object(line)
            roles = ("assets",) if "assets" in row else ("chosen", "rejected")
            if len(roles) == 2 and row["chosen"] == row["rejected"]:
                raise ValueError("Preference pair uses the same episode twice.")
            step = row.get("observation", {}).get("step", row.get("call", {}).get("observation_step"))
            for role in roles:
                token = row[role]
                if token not in assets:
                    raise ValueError("Sample refers to an unknown asset directory.")
                by_asset[token][count] = (
                    stream.tell() - len(line),
                    role,
                    step,
                    hashlib.sha256(line).digest(),
                )
            count += 1
    return by_asset, count


@dataclass(eq=False)
class _Episode:
    path: Path
    summary: dict[str, Any]
    samples: dict
    signature: tuple

    @property
    def raw(self):
        return self.summary["kind"] == "raw"

    @property
    def public(self):
        return self.path / "public" if self.raw else self.path

    def sample(self, index, *, load=False):
        if index not in self.samples:
            raise FileNotFoundError("Unknown sample for this episode.")
        offset, role, step, checksum = self.samples[index]
        row = None
        if load:
            with media.checked(self.path.parent / "samples.jsonl").open("rb") as stream:
                stream.seek(offset)
                line = stream.readline()
                row = _object(line)
                if row.get(role) != self.path.name or hashlib.sha256(line).digest() != checksum:
                    raise ValueError("Sample index changed. Refresh the catalog.")
        return dict(index=index, step=step, role=role, row=row)


def _inventory(public, raw, result, env):
    partial = raw and "digest" not in result
    first: dict = next(_rows(public / "observations.jsonl", partial=partial), {})
    calls = list(_rows(public / "calls.jsonl", partial=partial))
    segments = {c["call_id"] for c in calls if c.get("tool") == "segment"}
    if not raw:
        tools = _read(public / "tools.json") or {}
        env = next((t["capabilities"][0] for t in tools.get("tools", []) if t.get("capabilities")), "")
    steps = result.get("steps")
    if steps is None:
        steps = sum(1 for _ in _rows(public / "actions.jsonl", partial=partial))
    has_masks = bool(segments) and any(
        r.get("call_id") in segments and "model_io" in r["result"] and r["result"].get("scores")
        for r in _rows(public / "receipts.jsonl", partial=partial)
    )
    return first, len(calls), steps, has_masks, env


def _summary(path, group, relative, meta, result, samples):
    raw = group["kind"] == "raw"
    public = path / "public" if raw else path
    row = meta.get("row", {})
    case = row.get("case", {})
    env = case.get("env_id", "")
    error = None
    try:
        first, calls, steps, has_masks, env = _inventory(public, raw, result, env)
    except _ERRORS:
        first, calls, steps, has_masks = {}, 0, 0, False
        error = "Invalid public journal. Verify this episode to check its integrity."
    profile = meta.get("profile", "")
    task = case.get("task_id", "")
    case_id = row.get("id", "")
    branch = (
        path.name if raw and path.parent.name == case_id and path.parent.parent.name == "episodes" else None
    )
    return dict(
        id=_id(group["kind"], relative),
        groupId=group["id"],
        kind=group["kind"],
        name=path.name,
        path=relative,
        env=env,
        task=task,
        taskKey=_id("task", json.dumps([env, task])) if raw else None,
        run=group["name"] if raw else None,
        branch=branch,
        caseId=case_id,
        instruction=first.get("instruction", ""),
        role=row.get("role", "") if raw else ", ".join(meta.get("roles", [])),
        phase=meta.get("phase", "") if raw else "export",
        profile=profile,
        view=group["view"],
        status=result.get("status", "sealed" if "digest" in result else "partial") if raw else "exported",
        success=result.get("success") if raw else None,
        sealed="digest" in result if raw else None,
        terminated=result.get("terminated") if raw else None,
        truncated=result.get("truncated") if raw else None,
        steps=steps,
        calls=calls,
        samples=len(samples),
        sourceId=None,
        sourceCount=0,
        exportIds=[],
        hasFrames=bool(first),
        hasDepth=profile == "robot_rgbd" and (public / _DEPTH).is_file(),
        hasMasks=has_masks,
        readError=error,
    )


def _discover(root):
    entries: dict[str, _Episode] = {}
    groups: dict[str, dict] = {}
    originals: dict[tuple, list[str]] = defaultdict(list)
    errors: list[str] = []

    def group_for(folder, kind, manifest=None):
        label = str(folder.relative_to(root))
        key = _id(kind + "-group", label)
        if key not in groups:
            descriptor = manifest or {}
            groups[key] = dict(
                id=key,
                name=folder.name,
                kind=kind,
                path=label,
                profile=descriptor.get("profile", ""),
                phase="export" if manifest else "",
                view=descriptor.get("view", ""),
                episodes=0,
                samples=0,
                manifest=manifest,
            )
        return groups[key]

    def add(path, group, meta, result, samples, error=None):
        summary = _summary(path, group, str(path.relative_to(root)), meta, result, samples)
        if error:
            summary["readError"] = error
        entry = _Episode(path, summary, samples, ())
        key = summary["id"]
        if summary["readError"]:
            errors.append(f"{summary['path']}: {summary['readError']}")
        elif entry.raw and "digest" in result:
            entry.signature = _sealed_signature(result)
            originals[entry.signature].append(key)
            summary.update(sourceId=key, sourceCount=1)
        elif not entry.raw:
            try:
                entry.signature = _signature(entry.public)
            except _ERRORS:
                summary["readError"] = "Incomplete public journals. Inspect Files for details."
                errors.append(f"{summary['path']}: {summary['readError']}")
        entries[key] = entry
        group["episodes"] += 1
        for field in ("profile", "phase"):
            if not group[field]:
                group[field] = summary[field]
            elif group[field] != summary[field]:
                group[field] = "mixed"

    # Stop at episode directories. A collection can hold millions of image files.
    for current, subdirs, files in os.walk(root, followlinks=False):
        path = Path(current)
        subdirs.sort()
        try:
            if "metadata.json" in files:
                meta = _read(path / "metadata.json")
                if meta and meta.get("schema") == _RAW:
                    subdirs.clear()
                    folder = path.parent
                    if folder.parent.name == "episodes":
                        folder = folder.parent
                    if folder.name == "episodes":
                        folder = folder.parent
                    group = group_for(folder if folder.is_relative_to(root) else root, "raw")
                    error = None
                    try:
                        result = _read(path / "result.json") or _read(path / "failure.json") or {}
                        if "digest" in result and not isinstance(result.get("checksums"), dict):
                            raise ValueError("Missing checksum index.")
                    except _ERRORS:
                        result = {}
                        error = "Unreadable execution result. Inspect Files with private diagnostics."
                    add(path, group, meta, result, {}, error)
            if "manifest.json" in files and "samples.jsonl" in files:
                manifest = _read(path / "manifest.json")
                if not manifest or manifest.get("schema") != _EXPORT:
                    continue
                assets = {
                    name
                    for name in subdirs
                    if re.fullmatch(r"sample-\d+", name) and not (path / name).is_symlink()
                }
                subdirs.clear()
                group = group_for(path, "export", manifest)
                try:
                    index, count = _index_samples(path / "samples.jsonl", assets)
                except _ERRORS as exc:
                    errors.append(f"{group['path']}/samples.jsonl: {exc}")
                    index, count = {}, 0
                group["samples"] = count
                if count != manifest.get("samples") or len(assets) != manifest.get("episodes"):
                    errors.append(f"{group['path']}: manifest counts do not match the release.")
                for name in sorted(assets):
                    try:
                        add(path / name, group, manifest, {}, index.get(name, {}))
                    except _ERRORS as exc:
                        errors.append(f"{group['path']}/{name}: {exc}")
        except _ERRORS as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")

    tasks: dict[str, dict] = {}
    for entry in entries.values():
        item = entry.summary
        if not entry.raw:
            matched = originals.get(entry.signature, [])
            item.update(sourceCount=len(matched), sourceId=matched[0] if len(matched) == 1 else None)
            if item["sourceId"]:
                entries[item["sourceId"]].summary["exportIds"].append(item["id"])
            continue
        key = item["taskKey"]
        task = tasks.setdefault(
            key, dict(id=key, env=item["env"], task=item["task"], episodes=0, successes=0)
        )
        task["episodes"] += 1
        task["successes"] += int(item["success"] is True)
    return entries, dict(
        groups=list(groups.values()),
        tasks=list(tasks.values()),
        episodes=[e.summary for e in entries.values()],
        errors=errors,
    )


class _Trace:
    """One bounded, cached episode index. Large worlds and image arrays stay on disk."""

    def __init__(self, entry, private):
        self.entry = entry
        self.private = private and entry.raw
        public = entry.public
        partial = entry.raw and not entry.summary["sealed"]
        self.issues: list[str] = []

        def read(name, folder=public):
            try:
                return list(_rows(folder / name, partial=partial))
            except _ERRORS:
                self.issues.append(name)
                return []

        def by_step(name):
            records = read(name)
            if any(r["step"] != i for i, r in enumerate(records)):
                raise ValueError(f"Noncontiguous steps in {name}.")
            return {r["step"]: r for r in records}

        self.observations = by_step("observations.jsonl")
        self.actions = by_step("actions.jsonl")
        self.calls = read("calls.jsonl")
        self.receipts = read("receipts.jsonl")
        self.receipt_rows = {r["call_id"]: i for i, r in enumerate(self.receipts)}
        try:
            self.masks = media.masks(public, self.calls, self.receipts)
        except _ERRORS:
            self.issues.append("segmentation data")
            self.masks = []
        self.depth: dict[int, tuple] = {}
        self.depth_rows: dict[int, int] = {}
        self.world: dict[int, tuple] = {}
        self.effects: dict[int, dict] = {}
        self.effect_rows: dict[int, int] = {}
        internal = entry.path / "private"
        if entry.summary["profile"] == "robot_rgbd" or self.private:
            folder = public if entry.summary["profile"] == "robot_rgbd" else internal
            for i, r in enumerate(read(_DEPTH, folder)):
                self.depth[r["step"]] = (folder, r["artifact"])
                self.depth_rows[r["step"]] = i
        if self.private:
            for i, r in enumerate(read("effects.jsonl", internal)):
                self.effects[r["step"]] = r
                self.effect_rows[r["step"]] = i
            path = internal / "world.jsonl"
            try:
                if not path.is_file():
                    return
                with media.checked(path).open("rb") as stream:
                    for i, line in enumerate(iter(stream.readline, b"")):
                        if partial and not line.endswith(b"\n"):
                            break
                        row = _object(line)
                        self.world[row["step"]] = (stream.tell() - len(line), row.get("time"), i)
            except _ERRORS:
                self.issues.append("world.jsonl")

    def observation(self, step):
        if step not in self.observations:
            raise FileNotFoundError("No observation at this step.")
        return self.observations[step]

    def episode(self):
        entry = self.entry
        public = entry.public
        issues = self.issues.copy()

        def document(path):
            try:
                return _read(path)
            except _ERRORS:
                issues.append(path.name)
                return None

        cameras = []
        for obs in self.observations.values():
            try:
                cameras = media.cameras(public, obs["frame"])
                break
            except _ERRORS:
                if "RGB data" not in issues:
                    issues.append("RGB data")
        frames = [
            dict(
                step=step,
                frame=obs.get("frame", {}).get("file"),
                timeNs=str(obs.get("time_ns", "")),
                simTime=self.world.get(step, (None, None))[1],
                depth=step in self.depth,
                proprioception=obs.get("proprioception"),
            )
            for step, obs in self.observations.items()
        ]
        reset = document(entry.path / "private/reset.json") if entry.raw else None
        result = dict(
            entry.summary,
            hasFrames=bool(frames),
            cameras=cameras,
            frames=frames,
            controlDt=(reset or {}).get("control_dt"),
            actions=list(self.actions.values()),
            calls=self.calls,
            receipts=self.receipts,
            masks=self.masks,
            tools=document(public / "tools.json"),
            program=document(public / "program.json"),
            depthSteps=sorted(self.depth),
            depthFiles={
                step: str((folder / ref["file"]).relative_to(entry.path))
                for step, (folder, ref) in self.depth.items()
            },
            samples=[entry.sample(i) for i in entry.samples],
            private=self.private,
            metadata=document(entry.path / "metadata.json") if entry.raw else None,
            coverage=dict(
                observations=len(frames),
                actions=len(self.actions),
                depth=len(self.depth),
                maskSteps=len({m["step"] for m in self.masks}),
                masks=sum(len(m["candidates"]) for m in self.masks),
            ),
            audit=document(entry.path / "audit.json") if self.private else None,
            result=document(entry.path / "result.json") if self.private else None,
            failure=document(entry.path / "failure.json") if self.private else None,
            reset=reset if self.private else None,
        )
        if issues:
            result["readError"] = "Could not read " + ", ".join(issues) + ". Inspect Files for details."
        return result

    def step(self, step):
        observation = self.observation(step)
        # Row indices are zero-based physical positions. Sparse sensor logs and
        # receipts (written on return, in nested order) need independent indices.
        sources = {"observation": dict(path=self._public_path("observations.jsonl"), row=step)}
        if step in self.actions:
            sources["action"] = dict(path=self._public_path("actions.jsonl"), row=step)
        calibration = {}
        error = None
        if step in self.depth:
            folder, artifact = self.depth[step]
            sources["calibration"] = dict(
                path=str((folder / _DEPTH).relative_to(self.entry.path)),
                row=self.depth_rows[step],
                file=str((folder / artifact["file"]).relative_to(self.entry.path)),
            )
            try:
                calibration = media.calibration(folder, artifact)
            except _ERRORS:
                error = "Depth data could not be read. Check the calibration file."
        calls = []
        for row, call in enumerate(self.calls):
            receipt_row = self.receipt_rows.get(call["call_id"])
            receipt = self.receipts[receipt_row] if receipt_row is not None else None
            start = call["start_step"]
            end = receipt["end_step"] if receipt else None
            if start <= step and (end is None or step <= end):
                calls.append(dict(call=call, row=row, receipt=receipt, receiptRow=receipt_row))
        world = None
        if step in self.world:
            sources["world"] = dict(path="private/world.jsonl", row=self.world[step][2])
            with media.checked(self.entry.path / "private/world.jsonl").open("rb") as stream:
                stream.seek(self.world[step][0])
                world = _object(stream.readline())
        if step in self.effects:
            sources["effects"] = dict(path="private/effects.jsonl", row=self.effect_rows[step])
        return dict(
            step=step,
            sources=sources,
            calls=calls,
            observation=observation,
            action=self.actions.get(step),
            effects=self.effects.get(step),
            world=world,
            calibration=calibration,
            calibrationError=error,
            masks=[m for m in self.masks if m["step"] == step],
            private=self.private,
        )

    def _public_path(self, name):
        return f"public/{name}" if self.entry.raw else name

    def frame(self, step, camera, kind, call, mask):
        observation = self.observation(step)
        overlay = None
        if kind == "mask":
            if not any(
                m["step"] == step
                and m["camera"] == camera
                and m["callId"] == call
                and any(c["index"] == mask for c in m["candidates"])
                for m in self.masks
            ):
                raise FileNotFoundError("No matching segmentation at this step.")
            result = next(r["result"] for r in self.receipts if r["call_id"] == call)
            with media.artifact(self.entry.public, result["model_io"]) as arrays:
                overlay = arrays[f"mask_{mask}"]
        return media.image(
            self.entry.public, observation["frame"], camera, kind, self.depth.get(step), overlay
        )


class DataCatalog:
    """Resolve opaque IDs in one local outputs tree. No caller-supplied paths are opened."""

    def __init__(self, root: Path):
        root = Path(root).absolute()
        self.root = root.parent.resolve() / root.name
        self._lock = RLock()
        self._catalog: dict | None = None
        self._entries: dict[str, _Episode] = {}
        self._trace = lru_cache(maxsize=6)(_Trace)

    def catalog(self, refresh=False):
        with self._lock:
            if self.root.is_symlink():
                raise ValueError("Indirect data roots are not allowed.")
            if self._catalog is None or refresh:
                self._entries, self._catalog = _discover(self.root)
                self._trace.cache_clear()
            return self._catalog

    def _entry(self, id):
        with self._lock:
            self.catalog()
            if id not in self._entries:
                raise FileNotFoundError("Unknown episode.")
            entry = self._entries[id]
            if entry.path.resolve() != entry.path:
                raise ValueError("Indirect data paths are not allowed.")
            return entry

    def source(self, id):
        entry = self._entry(id)
        source_id = entry.summary["sourceId"]
        if not source_id:
            raise ValueError("Replay requires exactly one sealed source episode.")
        source = self._entry(source_id)
        media.checked(source.path / "metadata.json")
        media.checked(source.path / "result.json")
        if not entry.raw:
            _verify_export(entry)
        if _signature(source.public) != source.signature:
            raise ValueError("Recorded public journals have changed.")
        return source.path

    def episode(self, id, private=False):
        entry = self._entry(id)
        try:
            return self._trace(entry, private).episode()
        except _ERRORS:
            # Keep Verify reachable even if the first image or a journal is damaged.
            metadata = None
            if entry.raw:
                try:
                    metadata = _read(entry.path / "metadata.json")
                except _ERRORS:
                    pass
            return dict(
                entry.summary,
                readError="Unreadable episode. Verify the files or refresh the catalog.",
                private=private and entry.raw,
                cameras=[],
                frames=[],
                depthSteps=[],
                depthFiles={},
                actions=[],
                calls=[],
                receipts=[],
                masks=[],
                samples=[],
                tools=None,
                program=None,
                hasFrames=False,
                metadata=metadata,
                coverage=None,
                audit=None,
                result=None,
                failure=None,
                reset=None,
                controlDt=None,
            )

    def step(self, id, step, private=False):
        return self._trace(self._entry(id), private).step(step)

    def frame(self, id, step, camera, kind, private=False, call="", mask=0):
        return self._trace(self._entry(id), private).frame(step, camera, kind, call, mask)

    def sample(self, id, index):
        return self._entry(id).sample(index, load=True)

    def schema(self, id, private=False):
        entry = self._entry(id)
        trace = self._trace(entry, private)
        files = []
        if not entry.raw:
            manifest = _read(entry.path.parent / "manifest.json") or {}
            files.append(_json_schema("manifest.json", manifest))
            first = next(iter(entry.samples), None)
            sample = entry.sample(first, load=True)["row"] if first is not None else {}
            files.append(_json_schema("samples.jsonl", sample, manifest.get("samples", 0)))

        public = "public/" if entry.raw else ""
        names = [public + name for name in _PUBLIC]
        if entry.summary["profile"] == "robot_rgbd":
            names.append(public + _DEPTH)
        if trace.private:
            names += [
                "metadata.json",
                "audit.json",
                "result.json",
                "failure.json",
                "private/reset.json",
                "private/privileged_plan.json",
                "private/frozen.json",
                "private/dispatch.jsonl",
                "private/effects.jsonl",
                "private/world.jsonl",
                "private/calibration.jsonl",
                "private/mask_quality.jsonl",
                "private/perturbations.jsonl",
            ]
        for name in names:
            path = entry.path / name
            if not path.is_file():
                continue
            if path.suffix == ".jsonl":
                with media.checked(path).open("rb") as stream:
                    count = sum(1 for _ in stream)
                files.append(_json_schema(name, next(_rows(path, partial=True), {}), count))
            else:
                files.append(_json_schema(name, _read(path)))

        # Inspect one actual array bundle per stream, not thousands of identical files.
        refs = []
        if trace.observations:
            refs.append((entry.public, next(iter(trace.observations.values()))["frame"]))
        if trace.depth:
            refs.append(next(iter(trace.depth.values())))
        tools = {c["call_id"]: c["tool"] for c in trace.calls}
        seen = set()
        for r in trace.receipts:
            tool = tools.get(r["call_id"])
            if tool not in seen and "model_io" in r["result"]:
                refs.append((entry.public, r["result"]["model_io"]))
                seen.add(tool)
        for folder, ref in refs:
            name = str((folder / ref["file"]).relative_to(entry.path))
            with media.artifact(folder, ref) as arrays:
                fields = [
                    dict(
                        name=key,
                        dtype=str(a.dtype),
                        unit=_UNITS.get(key.rsplit("/", 1)[-1]),
                        shape=list(a.shape),
                        example=str(a.flat[0]) if a.size else "",
                    )
                    for key, a in arrays.items()
                ]
                files.append(dict(path=name, format="NPZ", rows=None, fields=fields))
        return dict(id=id, private=trace.private, files=files)

    def verify(self, id):
        entry = self._entry(id)
        try:
            if entry.raw:
                from alpha_gym.data_engine.datasets.verify import verify

                if not (entry.path / "result.json").is_file():
                    raise ValueError("Unsealed episode. No complete result is available.")
                media.checked(entry.path / "result.json")
                verify(entry.path)
                checks = ["Episode seal", "Case and reset", "Call and action alignment", "Artifact checksums"]
                message = "Sealed episode passed Data Engine verification."
            else:
                _verify_export(entry)
                checks = ["Manifest counts", "Public journals", "Sample references", "Artifact checksums"]
                message = "Public assets and sample rows checked for this episode."
        except _ERRORS as exc:
            return dict(id=id, ok=False, message=str(exc) or "Verification failed.", checks=[])
        return dict(id=id, ok=True, message=message, checks=checks)


def _json_schema(name, row, count=None):
    def field(key, value):
        shape = []
        element = value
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
        }.get(type(element), "unknown")
        preview = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return dict(name=key, dtype=dtype, shape=shape, unit=_UNITS.get(key), example=preview[:120])

    fields: list[dict] = []
    for key, value in row.items():
        if key == "proprioception" and isinstance(value, dict):
            fields.extend(field(f"{key}.{sensor}", data) for sensor, data in value.items())
        else:
            fields.append(field(key, value))
    return dict(path=name, format="JSONL" if count is not None else "JSON", rows=count, fields=fields)


def _verify_public_calls(trace):
    """Check the public portion of the engine's call and action contracts without a raw trace."""
    from alpha_gym.data_engine.harness.contracts import STATUSES
    from alpha_gym.data_engine.util import digest

    public = trace.entry.public
    catalog = _read(public / "tools.json") or {}
    program = _read(public / "program.json") or {}
    if digest({k: catalog[k] for k in ("tools", "providers")}) != program["registry_digest"]:
        raise ValueError("The public tool registry does not match the program.")
    tools = {t["name"] for t in catalog["tools"]}
    receipts = {r["call_id"]: r for r in trace.receipts}
    if len(receipts) != len(trace.receipts) or len(receipts) != len(trace.calls):
        raise ValueError("Unmatched tool receipts.")
    spans: dict[str, tuple[int, int]] = {}
    for call in trace.calls:
        key, parent = call["call_id"], call["parent_call_id"]
        if key in spans or key not in receipts or call["tool"] not in tools:
            raise ValueError("Unknown or duplicate tool call.")
        receipt = receipts[key]
        start, end = call["start_step"], receipt["end_step"]
        if (parent is None) != (call["caller"] == "agent") or (
            parent is not None
            and (parent not in spans or not spans[parent][0] <= start <= end <= spans[parent][1])
        ):
            raise ValueError("Invalid tool call hierarchy.")
        if (
            not 0 <= start <= end <= len(trace.actions)
            or start != call["observation_step"]
            or receipt["steps_executed"] != end - start
            or receipt["result"]["status"] not in STATUSES
            or (program["profile"] == "robot_rgbd" and not {start, end} <= trace.depth.keys())
        ):
            raise ValueError("Invalid tool call interval or receipt.")
        spans[key] = (start, end)

    dimensions = {
        "dual_franka": 18,
        "libero_classic": 7,
        "libero_pro": 7,
        "robocasa365": 12,
        "behavior_1k": 23,
    }
    width = dimensions[trace.entry.summary["env"]]
    for step, action in trace.actions.items():
        start, end = spans.get(action["call_id"], (-1, -1))
        if not start <= step < end or action["contract"] != catalog["contract"]:
            raise ValueError("Invalid action owner or contract.")
        for key in ("action", "requested"):
            values = action[key]
            if (
                not isinstance(values, list)
                or len(values) != width
                or not all(type(v) in (float, int) and math.isfinite(v) for v in values)
            ):
                raise ValueError(f"Expected {width} finite values in {key}.")


def _verify_export(entry):
    """Reproduce the selected view using only released data. No simulator or raw source needed."""
    from alpha_gym.data_engine.datasets.export import VIEWS, records

    folder = entry.public
    manifest = _read(folder.parent / "manifest.json") or {}
    view = manifest.get("view")
    if manifest.get("schema") != _EXPORT or view not in VIEWS:
        raise ValueError("Invalid export manifest.")
    if view != entry.summary["view"] or manifest.get("profile") != entry.summary["profile"]:
        raise ValueError("Release contract changed. Refresh the catalog.")
    assets = {
        p.name
        for p in folder.parent.iterdir()
        if re.fullmatch(r"sample-\d+", p.name) and not p.is_symlink() and p.is_dir()
    }
    index, count = _index_samples(folder.parent / "samples.jsonl", assets)
    if len(assets) != manifest.get("episodes") or count != manifest.get("samples"):
        raise ValueError("Export manifest counts differ from disk.")
    if index.get(folder.name, {}) != entry.samples or _signature(folder) != entry.signature:
        raise ValueError("Release changed. Refresh before verifying.")
    if (_read(folder / "program.json") or {}).get("profile") != manifest["profile"]:
        raise ValueError("Mismatched observation profile.")
    if (folder / _DEPTH).exists() != (manifest["profile"] == "robot_rgbd"):
        raise ValueError("Unexpected depth visibility.")
    trace = _Trace(entry, False)
    if trace.issues:
        raise ValueError("Unreadable release data. Check " + ", ".join(trace.issues))
    if len(trace.observations) != len(trace.actions) + 1:
        raise ValueError("Expected one initial observation and one per action.")
    _verify_public_calls(trace)
    refs = [r["frame"] for r in trace.observations.values()]
    refs.extend(ref for _, ref in trace.depth.values())
    refs.extend(r["result"]["model_io"] for r in trace.receipts if "model_io" in r["result"])
    for ref in refs:
        with media.artifact(folder, ref):
            pass
    samples = (entry.sample(i, load=True)["row"] for i in entry.samples)
    if view == "preference":
        for sample in samples:
            if set(sample) != {"chosen", "rejected"} or not set(sample.values()) <= assets:
                raise ValueError("Invalid preference pair references.")
            pair = [folder.parent / sample[side] for side in ("chosen", "rejected")]
            first: list[dict] = [next(_rows(p / "observations.jsonl"), {}) for p in pair]
            for observation in first:
                observation.pop("time_ns", None)
            if not first[0] or first[0] != first[1]:
                raise ValueError("Preference pair starts from different observations.")
            if _read(pair[0] / "program.json") == _read(pair[1] / "program.json"):
                raise ValueError("Preference pair requires different programs.")
    else:
        for sample, record in zip(samples, records(folder, view), strict=True):
            if sample != dict(assets=folder.name, **record):
                raise ValueError("Sample is inconsistent with the public trace.")
