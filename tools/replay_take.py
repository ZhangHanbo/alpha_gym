"""Journal and read model for interactive dashboard takes."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Thread
from time import time
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile

SCHEMA = "alpha_gym.interactive_take.v1"
TAKE_ID = re.compile(r"[a-f0-9]{32}", re.ASCII)
FRAME_PATH = re.compile(r"frames/[0-9]{8}\.jpg", re.ASCII)
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
log = logging.getLogger(__name__)


def _json_value(value):
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json_bytes(value):
    return (json.dumps(_json_value(value), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


@contextmanager
def _directory(path, *, parent=None):
    descriptor = os.open(path, DIRECTORY, dir_fd=parent)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _take_directory(root, take_id):
    if not isinstance(take_id, str) or TAKE_ID.fullmatch(take_id) is None:
        raise ValueError("Invalid interactive take ID.")
    with _directory(root) as parent, _directory(take_id, parent=parent) as directory:
        yield directory


@contextmanager
def _open_read(directory, name):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("The take artifact is not a regular file.")
        yield stream


def _atomic_write(directory, name, data):
    temporary = f".{name}-{uuid4().hex}"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode=0o600, dir_fd=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)


def _append(directory, name, value):
    encoded = _json_bytes(value)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(name, flags, mode=0o600, dir_fd=directory)
    with os.fdopen(descriptor, "wb") as stream:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("The take journal is not a regular file.")
        stream.write(encoded)
        stream.flush()
        os.fsync(descriptor)
        return stream.tell() - len(encoded)


def _rows(directory, name, *, offset=0):
    try:
        with _open_read(directory, name) as stream:
            stream.seek(offset)
            for line in stream:
                # A terminated writer or a read concurrent with a write may leave a partial tail.
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Invalid interactive take row.")
                yield row
    except FileNotFoundError:
        return


def _manifest(directory, take_id):
    with _open_read(directory, "manifest.json") as stream:
        value = json.load(stream)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA or value.get("id") != take_id:
        raise ValueError("Invalid interactive take manifest.")
    return value


class TakeJournal:
    """Write a single take from one simulator worker."""

    def __init__(self, root, take_id, *, identity, initial, action_spec):
        if not isinstance(take_id, str) or TAKE_ID.fullmatch(take_id) is None:
            raise ValueError("Invalid interactive take ID.")
        self.root = Path(root)
        self.id = take_id
        self._pending = None
        self._offsets = bytearray()
        self._sources = set()
        self._outcome = None
        self._frame_count = 0
        self._manifest = {
            "schema": SCHEMA,
            "id": take_id,
            "identity": _json_value(identity),
            "initial": _json_value(initial),
            "actionSpec": _json_value(action_spec),
            "createdAt": time(),
            "state": "recording",
            "steps": 0,
        }
        self.root.mkdir(parents=True, exist_ok=True)
        with _directory(self.root) as parent:
            os.mkdir(take_id, mode=0o700, dir_fd=parent)
            with _directory(take_id, parent=parent) as directory:
                os.mkdir("frames", mode=0o700, dir_fd=directory)
                _append(directory, "steps.jsonl", {"kind": "reset", **self._manifest})
                _atomic_write(directory, "manifest.json", _json_bytes(self._manifest))

    def status(self):
        keys = ("id", "state", "steps", "reason")
        return {key: self._manifest[key] for key in keys if key in self._manifest}

    def trajectory(self, arguments, *, run_id):
        """Save the waypoints as submitted before recording their native actions."""
        if self._manifest["state"] != "recording" or self._pending is not None:
            raise RuntimeError("This take cannot begin a trajectory.")
        with _take_directory(self.root, self.id) as directory:
            _append(
                directory,
                "steps.jsonl",
                {
                    "kind": "trajectory",
                    "step": self._manifest["steps"],
                    "timestamp": time(),
                    "runId": run_id,
                    "waypoints": arguments["waypoints"],
                },
            )

    def before_step(self, action, *, source, before=None, run_id=None):
        if self._manifest["state"] != "recording" or self._pending is not None:
            raise RuntimeError("This take cannot begin another step.")
        index = self._manifest["steps"] + 1
        intent = {
            "kind": "intent",
            "step": index,
            "timestamp": time(),
            "source": source,
            "runId": run_id,
            "before": before,
            "action": action,
        }
        with _take_directory(self.root, self.id) as directory:
            offset = _append(directory, "steps.jsonl", intent)
        # Preserve the first attempt at each tick so rejections remain visible.
        if len(self._offsets) == (index - 1) * 8:
            self._offsets.extend(struct.pack("<Q", offset))
        self._pending_source = source
        self._pending = index
        return index

    def after_step(self, index, *, after, outcome, applied=None):
        if self._manifest["state"] != "recording" or self._pending is None or index != self._pending:
            raise RuntimeError("The step receipt does not match the open take.")
        step = {
            "kind": "result",
            "step": index,
            "timestamp": time(),
            "after": after,
            "outcome": outcome,
            "applied": applied,
        }
        with _take_directory(self.root, self.id) as directory:
            _append(directory, "steps.jsonl", step)
        self._pending = None
        self._manifest["steps"] = index
        self._sources.add(self._pending_source)
        self._outcome = _json_value(outcome)

    def reject_step(self, index, reason):
        """Close a write-ahead intent explicitly rejected before any native tick."""
        if self._manifest["state"] != "recording" or self._pending is None or index != self._pending:
            raise RuntimeError("The rejection does not match the open take.")
        with _take_directory(self.root, self.id) as directory:
            _append(
                directory,
                "steps.jsonl",
                {
                    "kind": "rejected",
                    "step": index,
                    "timestamp": time(),
                    "reason": reason,
                },
            )
        self._pending = None

    def frame(self, jpeg, *, camera, step=None):
        if self._manifest["state"] != "recording":
            return None
        step = self._manifest["steps"] if step is None else step
        if type(step) is not int or not 0 <= step <= self._manifest["steps"]:
            raise ValueError("The JPEG must refer to a confirmed step.")
        name = f"{self._frame_count + 1:08d}.jpg"
        entry = {"path": f"frames/{name}", "step": step, "camera": camera, "timestamp": time()}
        with (
            _take_directory(self.root, self.id) as directory,
            _directory("frames", parent=directory) as frames,
        ):
            _atomic_write(frames, name, jpeg)
            _append(directory, "frames.jsonl", entry)
        self._frame_count += 1
        return _frame_reference(self.id, entry)

    def finish(self, reason, *, partial=False):
        if self._manifest["state"] != "recording":
            return self.status()
        manifest = {
            **self._manifest,
            "state": "partial" if partial or self._pending is not None else "saved",
            "reason": reason,
            "endedAt": time(),
        }
        with _take_directory(self.root, self.id) as directory:
            if self._pending is not None:
                _append(
                    directory,
                    "steps.jsonl",
                    {"kind": "uncertain", "step": self._pending, "reason": reason, "timestamp": time()},
                )
            _append(
                directory,
                "steps.jsonl",
                {
                    "kind": "finish",
                    "state": manifest["state"],
                    "reason": reason,
                    "timestamp": manifest["endedAt"],
                },
            )
            manifest["summary"] = _summary(directory, self._sources, self._outcome)
            _atomic_write(directory, "manifest.json", _json_bytes(manifest))
            # The journal is authoritative. The optional seek index is rebuildable.
            with suppress(OSError):
                _atomic_write(directory, "steps.idx", self._offsets)
        self._manifest = manifest
        if self._frame_count:
            _launch_video(self.root / self.id)
        return self.status()


def append_take_event(root, take_id, event):
    """Append a dashboard event independently of worker step and frame journals."""
    with _take_directory(root, take_id) as directory:
        _manifest(directory, take_id)
        _append(directory, "events.jsonl", {**event, "timestamp": time()})


def _step_index(rows):
    timeline = []
    finish = None
    for row in rows:
        if row.get("kind") == "intent":
            timeline.append(
                {
                    "step": row["step"],
                    "source": row["source"],
                    "runId": row.get("runId"),
                    "timestamp": row["timestamp"],
                    "status": "uncertain",
                }
            )
        elif row.get("kind") == "result" and timeline and row["step"] == timeline[-1]["step"]:
            outcome = row.get("outcome") or {}
            timeline[-1].update(
                status="blocked" if outcome.get("accepted") is False else "committed",
                timestamp=row["timestamp"],
            )
        elif row.get("kind") == "rejected" and timeline and row["step"] == timeline[-1]["step"]:
            # The intent reserved the next step; a rejection leaves playback at the prior step.
            timeline[-1].update(
                step=row["step"] - 1,
                status="rejected",
                timestamp=row["timestamp"],
                reason=row["reason"],
            )
        elif row.get("kind") == "finish":
            finish = row
    return timeline, finish


def _header(manifest, *, timeline, finish, active_ids):
    if manifest["state"] != "recording":
        return manifest
    header = {**manifest, "steps": sum(step["status"] in {"committed", "blocked"} for step in timeline)}
    if finish is not None:
        header.update(state=finish["state"], reason=finish["reason"], endedAt=finish["timestamp"])
    elif manifest["id"] not in active_ids:
        header.update(state="partial", reason="interrupted")
    return header


def _summary(directory, sources, outcome):
    prompt = next(
        (
            row.get("instruction", row.get("text"))
            for row in _rows(directory, "events.jsonl")
            if row.get("type") == "instruction"
        ),
        None,
    )
    return {"sources": sorted(sources), "outcome": outcome or {}, "instruction": prompt}


def _decorate(directory, manifest):
    if "summary" not in manifest:
        sources = set()
        outcome = None
        source = None
        for row in _rows(directory, "steps.jsonl"):
            if row.get("kind") == "intent":
                source = row.get("source")
            elif row.get("kind") == "result":
                outcome = row.get("outcome")
                if source:
                    sources.add(source)
        manifest["summary"] = _summary(directory, sources, outcome)


def list_takes(root, *, active_ids=()):
    """List saved and interrupted takes without loading large per-step states."""
    result = []
    try:
        with _directory(root) as parent, os.scandir(parent) as children:
            for child in children:
                if TAKE_ID.fullmatch(child.name) is None or not child.is_dir(follow_symlinks=False):
                    continue
                try:
                    with _directory(child.name, parent=parent) as directory:
                        manifest = _manifest(directory, child.name)
                        if manifest["state"] == "recording":
                            timeline, finish = _step_index(_rows(directory, "steps.jsonl"))
                            manifest = _header(
                                manifest, timeline=timeline, finish=finish, active_ids=active_ids
                            )
                except (OSError, ValueError, KeyError):
                    continue
                result.append(
                    {key: value for key, value in manifest.items() if key not in {"initial", "actionSpec"}}
                )
    except FileNotFoundError:
        return []
    return sorted(result, key=lambda take: take["createdAt"], reverse=True)


def _frame_reference(take_id, entry):
    return {**entry, "path": f"interactive/{take_id}/{entry['path']}"}


class TakeInProgress(ValueError):
    """The take journal can still change."""


def _frames(directory, take_id):
    return [
        _frame_reference(take_id, entry)
        for entry in _rows(directory, "frames.jsonl")
        if FRAME_PATH.fullmatch(entry.get("path", ""))
    ]


def playback_take(root, take_id, *, active_ids=()):
    """Read a saved camera timeline without parsing actions or opening any runtime."""
    with _take_directory(root, take_id) as directory:
        manifest = _manifest(directory, take_id)
        if manifest["state"] == "recording":
            timeline, finish = _step_index(_rows(directory, "steps.jsonl"))
            manifest = _header(manifest, timeline=timeline, finish=finish, active_ids=active_ids)
        return {
            **{key: manifest[key] for key in ("id", "identity", "state", "createdAt", "steps")},
            "frames": _frames(directory, take_id),
            "trajectoryPath": f"interactive/{take_id}/steps.jsonl",
        }


def load_take(root, take_id, *, active_ids=()):
    """Load the detailed journal for offline analysis outside dashboard playback."""
    from tools.replay_series import TakeSeries

    with _take_directory(root, take_id) as directory:
        manifest = _manifest(directory, take_id)
        plans = []
        series = TakeSeries(manifest)

        def rows():
            for row in _rows(directory, "steps.jsonl"):
                series.add(row)
                if row.get("kind") == "trajectory":
                    plans.append(row)
                yield row

        timeline, finish = _step_index(rows())
        header = _header(manifest, timeline=timeline, finish=finish, active_ids=active_ids)
        _decorate(directory, header)
        closed = header["state"] != "recording"
        result = {
            **header,
            "trajectoryPath": f"interactive/{take_id}/steps.jsonl",
            "bundlePath": f"/api/recordings/takes/{take_id}/bundle.zip" if closed else None,
            "plans": plans,
            "series": series.result(),
            "singleContract": series.single_contract,
            "timeline": timeline,
            "frames": _frames(directory, take_id),
            "events": list(_rows(directory, "events.jsonl")),
        }
        try:
            video = os.stat("preview.mp4", dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISREG(video.st_mode):
                result["videoPath"] = f"interactive/{take_id}/preview.mp4"
    return result


def _offset(directory, step):
    if step > 0:
        with suppress(FileNotFoundError, OSError, struct.error):
            with _open_read(directory, "steps.idx") as index:
                index.seek((step - 1) * 8)
                return struct.unpack("<Q", index.read(8))[0]
    return 0


def load_take_step(root, take_id, step):
    """Read requested and measured values for one position on the playback timeline."""
    with _take_directory(root, take_id) as directory:
        manifest = _manifest(directory, take_id)
        detail = {"after": manifest["initial"]} if step == 0 else {}
        pending = {}
        rejections = []
        for row in _rows(directory, "steps.jsonl", offset=_offset(directory, step)):
            index = row.get("step")
            kind = row["kind"]
            if kind == "intent" and index > step + 1:
                break
            if index not in (step, step + 1):
                continue
            if kind == "intent":
                pending = {key: row.get(key) for key in ("source", "before", "action")}
                if index == step:
                    detail = pending.copy()
            if kind == "rejected":
                if index == step:
                    detail = {}
                else:
                    rejections.append({**pending, "reason": row["reason"]})
            if index == step and kind in {"result", "uncertain"}:
                detail.update({key: value for key, value in row.items() if key not in {"kind", "step"}})
        if detail:
            if rejections:
                detail["rejectedAttempts"] = rejections
            return detail
        raise FileNotFoundError("The take has no such step.")


def export_take(root, take_id, output, *, active_ids=(), include_frames=True):
    """Write one portable take bundle, including recovered journals and recorded frames."""
    with _take_directory(root, take_id) as directory, ZipFile(output, "w", compression=ZIP_STORED) as bundle:
        manifest = _manifest(directory, take_id)
        header = manifest
        if manifest["state"] == "recording":
            timeline, finish = _step_index(_rows(directory, "steps.jsonl"))
            header = _header(manifest, timeline=timeline, finish=finish, active_ids=active_ids)
        if header["state"] == "recording":
            raise TakeInProgress("Save the take before exporting it.")
        bundle.writestr("manifest.json", _json_bytes(header))
        if case := header["identity"].get("case"):
            bundle.writestr("case.jsonl", _json_bytes(case))

        def copy(source, name, entry):
            with _open_read(source, name) as artifact, bundle.open(entry, "w", force_zip64=True) as target:
                shutil.copyfileobj(artifact, target)

        copy(directory, "steps.jsonl", "steps.jsonl")
        for name in ("events.jsonl", "frames.jsonl"):
            with suppress(FileNotFoundError):
                copy(directory, name, name)
        frames = {
            entry["path"]
            for entry in _rows(directory, "frames.jsonl")
            if FRAME_PATH.fullmatch(entry.get("path", ""))
        }
        if frames and include_frames:
            with _directory("frames", parent=directory) as source:
                for entry in sorted(frames):
                    copy(source, entry.partition("/")[2], entry)


def _video_encoder():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        return shutil.which("ffmpeg")
    try:
        return get_ffmpeg_exe()
    except RuntimeError:
        return None


def _launch_video(take_directory):
    encoder = _video_encoder()
    if encoder is None:
        return
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "tools.replay_take", str(take_directory.absolute()), encoder],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        log.exception("Could not launch the optional take video encoder.")
        return
    Thread(target=process.wait, name="take-video-encoder", daemon=True).start()


def _encode_video(take_directory, encoder):
    """Encode a wall-time preview. Camera selection changes are part of the video."""
    with _directory(take_directory) as directory:
        frames = [entry for entry in _rows(directory, "frames.jsonl") if FRAME_PATH.fullmatch(entry["path"])]
        if not frames:
            return
        items = []
        for left, right in zip(frames, frames[1:]):
            duration = max(0.04, right["timestamp"] - left["timestamp"])
            items.extend((f"file '{left['path']}'", f"duration {duration:.6f}"))
        items.append(f"file '{frames[-1]['path']}'")
        _atomic_write(directory, ".preview-input.txt", ("\n".join(items) + "\n").encode("ascii"))
        try:
            subprocess.run(
                [
                    encoder,
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "1",
                    "-i",
                    ".preview-input.txt",
                    "-vf",
                    "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                    "pad=960:540:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                    "-fps_mode",
                    "vfr",
                    "-c:v",
                    "libx264",
                    "-movflags",
                    "+faststart",
                    ".preview.mp4",
                ],
                cwd=take_directory,
                check=True,
            )
            os.replace(".preview.mp4", "preview.mp4", src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            for name in (".preview-input.txt", ".preview.mp4"):
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=directory)


if __name__ == "__main__":
    _encode_video(*sys.argv[1:])
