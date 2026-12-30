"""One lossless, seekable episode. Each RGB block decodes independently."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from ..datasets.verify import frame_data
from ..execution.observations import CAMERAS
from ..recording.depth import legacy_arrays, read_boundary
from ..recording.frames import MAX_BYTES, aligned_block
from ..recording.space import check_space
from ..util import encode, rows
from .alignment import project, validate
from .codec import codec as _codec
from .codec import decode, decode_depth, encode_depth
from .reflink import episode_file

LEGACY = "alpha_gym.rua/v1"
DELTA_ZSTD = "alpha_gym.rua/v2"
SCHEMA = "alpha_gym.rua/v3"
_MAX_BLOCK = 64 * 1024**2
_DEPTH_KEYS = {"depth", "depth_valid", "intrinsics", "extrinsics", "frame"}


def _member(name):
    # A native ZIP timestamp discloses the host clock and changes the dataset
    # identity on every offline export. Keep headers and permissions canonical.
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o600 << 16
    return info


def _zip_json(archive, name, obj):
    archive.writestr(_member(name), encode(obj).encode(), compress_type=ZIP_DEFLATED, compresslevel=3)


def _shape(shape):
    if (
        len(shape) != 3
        or shape[-1] != 3
        or any(type(k) is not int or k <= 0 for k in shape)
        or math.prod(shape) > _MAX_BLOCK
    ):
        raise ValueError("Unexpected image size")
    return tuple(shape)


def _cameras(raw):
    if not 1 <= len(raw) <= 16 or any(not re.fullmatch(r"[a-zA-Z0-9_]{1,96}", c) for c in raw):
        raise ValueError("Invalid frame stream")
    return {name: _shape(value["shape"]) for name, value in raw.items()}


def _rgb(archive, public, frames, streams, block, target):
    from ..recording.rgb import RGBBlock

    cache: dict = {}
    for begin in range(0, len(frames), block):
        refs = frames[begin : begin + block]
        encoded_blocks = aligned_block(public, refs, streams)
        if encoded_blocks is not None:
            for camera, encoded in encoded_blocks.items():
                check_space(target, len(encoded))
                archive.writestr(_member(f"frames/{begin}/{camera}"), encoded)
            continue
        buffers = {c: np.empty((len(refs), *shape), np.uint8) for c, shape in streams.items()}
        for i, ref in enumerate(refs):
            with frame_data(public, ref, cache=cache) as images:
                if set(images.files) != set(streams):
                    raise ValueError("Camera set changed")
                for name, image in images.items():
                    if image.dtype != np.uint8 or image.shape != streams[name]:
                        raise ValueError("Invalid image")
                    buffers[name][i] = image
        for camera, block_data in buffers.items():
            encoded = RGBBlock(block_data.shape).encode(block_data)
            check_space(target, len(encoded))
            archive.writestr(_member(f"frames/{begin}/{camera}"), encoded)


def _cameras_from_fields(arrays, streams):
    cameras: dict[str, dict] = {c: {} for c in streams}
    for field, value in arrays.items():
        cam, _, key = field.partition("/")
        if cam not in cameras or key not in _DEPTH_KEYS:
            raise ValueError("Unexpected calibration field")
        cameras[cam][key] = value
    return cameras


def _depth(raw, streams, robot, *, legacy):
    cameras = _cameras_from_fields(legacy_arrays(raw), streams) if legacy else decode_depth(raw, streams)
    return _validate_depth(cameras, streams, robot)


def _validate_depth(cameras, streams, robot):
    for cam, fields in cameras.items():
        if not {"depth", "intrinsics", "extrinsics"} <= fields.keys():
            raise ValueError("Missing calibrated camera")
        d = fields["depth"]
        h, w, _ = streams[cam]
        if d.shape != (h, w) or d.dtype.kind != "f":
            raise ValueError("Depth and RGB geometry disagree")
        mask = fields.get("depth_valid")
        if mask is not None and (mask.shape != d.shape or mask.dtype.kind != "b"):
            raise ValueError("Invalid depth mask")
        valid = d if mask is None else d[mask]
        if not np.isfinite(valid).all() or (valid < 0).any():
            raise ValueError("Invalid depth measurements")
        for name, shape in (("intrinsics", (3, 3)), ("extrinsics", (4, 4))):
            m = fields[name]
            if m.shape != shape or not np.isfinite(m).all():
                raise ValueError("Invalid camera matrix")
        if "frame" in fields:
            fields["frame"] = str(np.asarray(fields["frame"]).item())
            if fields["frame"] not in {"world", "robot_base", "base", "camera"}:
                raise ValueError("Unknown camera coordinate frame")
        if robot in ("robocasa365", "behavior_1k") and fields.get("frame") not in ("base", "robot_base"):
            raise ValueError("World camera calibration in mobile observation")
    return cameras


def _write_depth(public, archive, streams, length, robot, target):
    ticks = set()
    for row in rows(public / "calibration.jsonl"):
        step, ref = row["step"], row["artifact"]
        if type(step) is not int or not 0 <= step < length or step in ticks:
            raise ValueError("Invalid depth reference")
        data, encoded = read_boundary(public, ref, step, streams=streams)
        cameras = _validate_depth(_cameras_from_fields(data, streams), streams, robot)
        if encoded is None:
            encoded = encode_depth(cameras, streams)
        check_space(target, len(encoded))
        archive.writestr(_member(f"depth/{step}"), encoded)
        ticks.add(step)
    return sorted(ticks)


def pack(public, path, profile, *, block=16, snapshot=None):
    """Low-level serialization. Training admission is enforced separately by release.export_dataset."""
    public, path = Path(public), Path(path)
    if type(block) is not int or not 1 <= block <= 128:
        raise ValueError("Invalid block size")
    if path.exists():
        raise FileExistsError(path)
    data, native, frames = project(public, profile)
    streams = _cameras(frames[0]["cameras"])
    size = sum(math.prod(s) for s in streams.values())
    block = min(block, max(1, _MAX_BLOCK // size))
    data.update(
        schema=SCHEMA, block=block, cameras=streams, steps=len(native), dtype=native.dtype.str, depth_ticks=[]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with episode_file(path, snapshot) as staging:
        with ZipFile(staging, "w", allowZip64=True) as archive:
            if profile == "robot_rgbd":
                data["depth_ticks"] = _write_depth(
                    public, archive, streams, len(frames), data["robot"], path.parent
                )
                if not {t["step"] for t in data["turns"]} <= set(data["depth_ticks"]):
                    raise ValueError("Missing depth at a decision")
            _rgb(archive, public, frames, streams, block, path.parent)
            archive.writestr(_member("actions"), _codec().encode(np.ascontiguousarray(native)))
            _zip_json(archive, "trajectory.json", data)
    return dict(
        steps=len(native),
        decisions=len(data["turns"]),
        segments=len(data["segments"]),
        bytes=path.stat().st_size,
        contract=data["contract"],
    )


class Episode:
    """Context-managed training reader. Only one decoded time block is cached per camera."""

    def __init__(self, path):
        self._zip = ZipFile(path)
        self._cache: dict = {}
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    def _read(self, name, limit=MAX_BYTES):
        if self._zip.getinfo(name).file_size > limit:
            raise ValueError("Oversized episode member")
        return self._zip.read(name)

    def _open(self):
        data = json.loads(self._read("trajectory.json"))
        if data["schema"] not in (LEGACY, DELTA_ZSTD, SCHEMA):
            raise ValueError("Unknown RUA schema")
        steps, dim, block = data["steps"], data["dimension"], data["block"]
        if (
            not all(type(k) is int and k >= 1 for k in (steps, dim, block))
            or block > 128
            or data["dtype"] not in ("<f4", "<f8")
            or steps * dim * 8 > MAX_BYTES
        ):
            raise ValueError("Invalid action geometry")
        self._frames = {cam: _shape(shape) for cam, shape in data["cameras"].items()}
        if (
            set(self._frames) != set(CAMERAS.get(data["robot"], ()))
            or not self._frames
            or len(self._frames) > 16
            or any(not re.fullmatch(r"[a-zA-Z0-9_]{1,96}", cam) for cam in self._frames)
            or sum(math.prod(s) for s in self._frames.values()) * block > _MAX_BLOCK
        ):
            raise ValueError("Invalid camera dimensions")
        self._depth = set(data["depth_ticks"])
        if (
            any(type(t) is not int or not 0 <= t <= steps for t in self._depth)
            or len(self._depth) != len(data["depth_ticks"])
            or (data["profile"] == "benchmark_rgb" and self._depth)
            or (data["profile"] == "robot_rgbd" and not {t["step"] for t in data["turns"]} <= self._depth)
        ):
            raise ValueError("Inconsistent depth index")
        self._actions = np.empty((steps, dim), dtype=data["dtype"])
        self._decode("actions", self._actions)
        self._actions.flags.writeable = False
        validate(data, self._actions)
        expected = {"trajectory.json", "actions"} | {f"depth/{t}" for t in self._depth}
        expected.update(
            f"frames/{start}/{cam}" for start in range(0, steps + 1, block) for cam in self._frames
        )
        names = self._zip.namelist()
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("Unexpected or missing archive entries")
        self._data = data
        self.profile = data["profile"]
        self.control_hz = data["control_hz"]
        self.contract = data["contract"]
        self.action_dim = dim
        self.robot = data["robot"]

    def _decode(self, name, out):
        decode(self._read(name), out)

    def _depth_at(self, step):
        return _depth(
            self._read(f"depth/{step}"), self._frames, self.robot, legacy=self._data["schema"] == LEGACY
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._cache.clear()
        self._zip.close()

    def __len__(self):
        return len(self._actions)

    @property
    def instruction(self):
        """Read the public instruction without decoding a camera block."""
        return self._data["instruction"]

    @property
    def decision_count(self):
        return len(self._data["turns"])

    @property
    def segment_count(self):
        return len(self._data["segments"])

    def _rgb_block(self, cam, start):
        n = self._data["block"]
        if self._cache.get(cam, (None,))[0] != start:
            chunk = np.empty((min(n, len(self) + 1 - start), *self._frames[cam]), np.uint8)
            name = f"frames/{start}/{cam}"
            if self._data["schema"] == SCHEMA:
                from ..recording.rgb import RGBBlock

                RGBBlock(chunk.shape).decode(self._read(name), out=chunk)
            else:
                self._decode(name, chunk)
                np.add.accumulate(chunk, axis=0, dtype=np.uint8, out=chunk)
            self._cache[cam] = (start, chunk)
        return self._cache[cam][1]

    def _rgb_at(self, cam, step):
        n = self._data["block"]
        start = step // n * n
        # No base pointer to other (including future) frames in the decoded block.
        return self._rgb_block(cam, start)[step - start].copy()

    def upgrade(self, path):
        """Transcode an older archive in bounded blocks. Leave current archives untouched."""
        from ..recording.rgb import RGBBlock

        if self._data["schema"] == SCHEMA:
            return False
        path = Path(path)
        with episode_file(path, None) as staging, ZipFile(staging, "w", allowZip64=True) as out:
            for tick in sorted(self._depth):
                block = encode_depth(self._depth_at(tick), self._frames)
                check_space(path.parent, len(block))
                out.writestr(_member(f"depth/{tick}"), block)
            for start in range(0, len(self) + 1, self._data["block"]):
                for cam in self._frames:
                    pixels = self._rgb_block(cam, start)
                    encoded = RGBBlock(pixels.shape).encode(pixels)
                    check_space(path.parent, len(encoded))
                    out.writestr(_member(f"frames/{start}/{cam}"), encoded)
            out.writestr(_member("actions"), self._read("actions"))
            _zip_json(out, "trajectory.json", dict(self._data, schema=SCHEMA))
        return True

    def observation(self, step):
        if type(step) is not int or not 0 <= step <= len(self):
            raise IndexError(step)
        cameras = self._depth_at(step) if step in self._depth else {}
        for cam in self._frames:
            cameras.setdefault(cam, {})["rgb"] = self._rgb_at(cam, step)
        return dict(
            step=step,
            instruction=self._data["instruction"],
            proprioception=deepcopy(self._data["proprioception"][step]),
            cameras=cameras,
        )

    def decisions(self, *, history_limit=None):
        """History ends at the prior completed turn, not at every call sharing the observation tick."""
        if history_limit is not None and (type(history_limit) is not int or history_limit < 0):
            raise ValueError("Invalid history limit")
        history: list[dict] = []
        for i, turn in enumerate(self._data["turns"]):
            first = max(0, len(history) - history_limit) if history_limit is not None else 0
            model_input = dict(
                observation=self.observation(turn["step"]),
                tools=deepcopy(self._data["tools"]),
                history=deepcopy(history[first:]),
            )
            yield dict(decision_id=i, input=model_input, target=deepcopy(turn["target"]))
            for request, ref in zip(turn["target"]["calls"], turn["ids"]):
                history.append(dict(action=request, receipt=self._data["receipts"][ref]["result"]))

    def tool_calls(self, decision_id=None, *, include_results=False):
        """Iterate the public call tree in dispatch order, including nested skills and servos.

        For inspection only, include_results exposes the corresponding post-call
        evidence. The normal causal training views never use this option.
        """
        if decision_id is not None and (
            type(decision_id) is not int or not 0 <= decision_id < self.decision_count
        ):
            raise IndexError(decision_id)
        for key in sorted(self._data["calls"], key=lambda s: int(s.removeprefix("call_"))):
            call = self._data["calls"][key]
            if decision_id is not None and call["decision_id"] != decision_id:
                continue
            item = deepcopy(call)
            if include_results:
                item["outcome"] = deepcopy(self._data["receipts"][key])
            yield item

    def outcomes(self, decision_id):
        """Post-decision evidence for history construction. Keep it out of the current input."""
        if type(decision_id) is not int or not 0 <= decision_id < self.decision_count:
            raise IndexError(decision_id)
        return [deepcopy(self._data["receipts"][ref]) for ref in self._data["turns"][decision_id]["ids"]]

    def controller_segments(self, decision_id=None):
        """Inspection intervals, including stop evidence unavailable at dispatch."""
        if decision_id is not None and (
            type(decision_id) is not int or not 0 <= decision_id < self.decision_count
        ):
            raise IndexError(decision_id)
        for segment in self._data["segments"]:
            if decision_id is None or segment["decision_id"] == decision_id:
                yield deepcopy(segment)

    def ending(self):
        """Report the last actual control phase. Never infer a release from the task name.

        Inspection only. Terminal measurements are future information for
        every training example in this episode.
        """
        if not self._data["segments"]:
            return {"step": len(self), "phase": None}
        last = self._data["segments"][-1]
        result = dict(
            step=len(self),
            phase=last["phase"],
            stop=last["stop"],
            call_id=last["call_id"],
            decision_id=last["decision_id"],
        )
        for channel in last["channels"]:
            if channel["controller"] == "gripper":
                result["gripper_command"] = deepcopy(channel["target"])
        if self.robot.startswith("libero"):
            left, right = self._data["proprioception"][-1]["robot0_gripper_qpos"]
            result["measured_gripper_width_m"] = float(left - right)
        return result

    def action_windows(self, size=16):
        """Non-overlapping, unpadded windows. Never cross the active controller boundary."""
        if type(size) is not int or size < 1:
            raise ValueError("Invalid window size")
        for seg in self._data["segments"]:
            call = self._data["calls"][seg["call_id"]]
            for step in range(seg["start_step"], seg["end_step"], size):
                end = min(step + size, seg["end_step"])
                model_input = dict(
                    observation=self.observation(step),
                    call=deepcopy({k: call[k] for k in ("tool", "arguments")}),
                    controller=deepcopy({k: seg[k] for k in ("phase", "channels")}),
                )
                yield dict(
                    step=step,
                    decision_id=seg["decision_id"],
                    segment_id=seg["segment_id"],
                    input=model_input,
                    target=self._actions[step:end].copy(),
                )

    def verify(self):
        for step in range(0, len(self) + 1, self._data["block"]):
            for cam in self._frames:
                self._rgb_at(cam, step)
        for t in self._depth:
            self._depth_at(t)
        return dict(steps=len(self), decisions=self.decision_count, segments=self.segment_count)
