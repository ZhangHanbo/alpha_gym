"""Read-only attachment to a caller-owned CAP MCP session. No station constructors."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from copy import deepcopy

GRAPH = "get_capability_graph"
METADATA = "cap_yam_real__get_controller_metadata"
OBSERVE = "observe"
_READS = (GRAPH, METADATA, OBSERVE)


class StationError(RuntimeError):
    """The station cannot attest its identity or provide fresh evidence."""


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


class Station:
    """Only expose observation and attestation, never pass through arbitrary calls."""

    capabilities = ("describe", "preflight", "observe", "close")

    def __init__(self, session, expected, checks):
        self._session = session
        self._expected = deepcopy(expected)
        self._checks = checks
        self._metadata = None
        self._last = {}
        self._schema = {}
        self._requests = {}
        self._providers = {}

    def _check(self, key, actual, expected, valid=None):
        ok = actual == expected if valid is None else bool(valid)
        self._checks.append(
            dict(
                name=key,
                actual=actual,
                expected=expected,
                passed=ok,
                timestamp_s=time.time(),
                reason=None if ok else f"{key} mismatch",
            )
        )
        if not ok:
            raise StationError(f"{key} mismatch")

    def describe(self):
        return dict(
            env_id="real.yam",
            mode="observe",
            capabilities=list(self.capabilities),
            controller=deepcopy(self._metadata),
            providers=deepcopy(self._providers),
            schema_sha256=hashlib.sha256(json.dumps(self._schema, sort_keys=True).encode()).hexdigest(),
        )

    async def _read(self, name, args):
        if not self._session or name not in _READS or name not in self._schema:
            raise StationError("Station detached or unsupported capability")
        result = await self._session.call_tool(name, args)
        value = result.structuredContent
        if result.isError or not isinstance(value, dict) or value.get("ok") is not True:
            raise StationError(f"CAP {name} failed")
        return value, result.content

    async def _attach(self):
        expected = self._expected
        if expected.get("station_kind") not in ("real", "sim"):
            raise StationError("Explicit station_kind required")
        for key in (
            "station",
            "calibration_bundle",
            "config_sha256",
            "version",
            "base_frame",
            "camera_serials",
            "control_frequency_hz",
            "command_stream_hz",
        ):
            if not expected.get(key):
                raise StationError(f"Missing pinned {key}")
        if not isinstance(expected["camera_serials"], dict) or not all(expected["camera_serials"].values()):
            raise StationError("Pin each camera role and serial")
        age = expected.get("max_age_ms", 1000)
        if not _number(age) or not 0 < age <= 1000:
            raise StationError("max_age_ms must be in (0, 1000]")
        listing = await self._session.list_tools()
        self._schema = {t.name: t.inputSchema for t in listing.tools if t.name in _READS}
        self._check("registered_read_tools", sorted(self._schema), sorted(_READS))
        self._check("camera_selection", "cameras" in self._schema[OBSERVE].get("properties", {}), True)
        graph, _ = await self._read(GRAPH, {})
        self._check(
            "capability_graph",
            sorted(t["name"] for t in graph["tools"] if t["name"] in _READS),
            sorted(_READS),
        )
        self._providers = graph.get("configured_providers", {})
        await self.preflight()

    async def preflight(self):
        result, _ = await self._read(METADATA, {})
        data = result["result"]
        expected = self._expected
        contract = data["control_contract"]
        self._check(
            "physical_motion_authorized",
            data.get("physical_motion_authorized"),
            False,
            data.get("physical_motion_authorized") is False,
        )
        for name in ("station_kind", "control_frequency_hz", "camera_serials", "base_frame"):
            self._check(name, data.get(name), expected[name])
        for name in ("station", "calibration_bundle", "config_sha256", "version", "command_stream_hz"):
            self._check(name, contract.get(name), expected[name])
        self._check("arm_names", data.get("arm_names"), ["left", "right"])
        self._check(
            "gripper_action",
            contract.get("gripper_action"),
            "continuous position target in [0, 1]; 0.0=closed, 1.0=open",
        )
        count = data.get("command_rpc_count")
        identity = data.get("runtime_id")
        self._check(
            "runtime_id",
            identity,
            (self._metadata or data).get("runtime_id"),
            isinstance(identity, str) and identity and identity == (self._metadata or data).get("runtime_id"),
        )
        initial = (self._metadata or data).get("command_rpc_count")
        self._check(
            "command_rpc_count", count, initial, type(count) is int and count >= 0 and count == initial
        )
        self._metadata = deepcopy(data)
        return self.describe()

    async def observe(self, request_id):
        if not self._session or not isinstance(request_id, str) or not request_id:
            raise StationError("A live attachment and a nonempty request_id are required")
        if request_id in self._requests:
            return deepcopy(self._requests[request_id])
        cameras = sorted(self._expected["camera_serials"])
        result, content = await self._read(OBSERVE, {"cameras": cameras})
        obs = result["observation"]
        now = time.time()
        limit = self._expected.get("max_age_ms", 1000)
        self._check("idle", obs.get("job_id", "unknown"), None)
        self._check("monitor_error", obs.get("monitor_error", "unknown"), None)
        self._check("fresh", obs.get("stale"), False, obs.get("stale") is False)
        self._check("camera_roles", sorted(obs["camera_metadata"]), cameras)
        self._check("image_cameras", result["image_cameras"], cameras)
        sequences = {}
        for name in [None, *cameras]:
            frame = obs if name is None else obs["camera_metadata"][name]
            stamp = frame.get("timestamp_s")
            sequence = frame.get("observation_seq" if name is None else "sequence")
            age = frame.get("age_ms", 0 if name is None else None)
            valid = (
                _number(stamp)
                and -50 <= (now - stamp) * 1000 <= limit
                and _number(sequence)
                and sequence > self._last.get(name, -1)
                and _number(age)
                and 0 <= age <= limit
                and frame.get("stale") is False
                and (name is None or frame.get("missing") is False)
            )
            self._check(
                f"{name or 'observation'}_freshness",
                [stamp, sequence, age],
                f"new sample, age <= {limit} ms",
                valid,
            )
            sequences[name] = sequence
        for arm in ("left", "right"):
            for signal, size in (("joint_pos", 6), ("gripper_pos", 1)):
                key = f"{arm}_{signal}"
                value = obs["state"].get(key)
                self._check(
                    key,
                    value,
                    f"{size} finite values",
                    isinstance(value, list) and len(value) == size and all(map(_number, value)),
                )
        images = [
            base64.b64decode(b.data, validate=True)
            for b in content
            if b.type == "image" and b.mimeType == "image/jpeg"
        ]
        self._check(
            "jpeg_frames",
            len(images),
            len(cameras),
            len(images) == len(cameras)
            and all(b.startswith(b"\xff\xd8") and b.endswith(b"\xff\xd9") for b in images),
        )
        await self.preflight()
        self._last = sequences
        value = dict(observation=obs, images=dict(zip(cameras, images, strict=True)))
        self._requests[request_id] = deepcopy(value)
        return value

    async def close(self):
        """Audit the final count before releasing the borrowed reference."""
        try:
            if self._session:
                await self.preflight()
        finally:
            self._session = None
            self._requests.clear()


async def attach_station(session, *, expected, checks=None):
    station = Station(session, expected, checks if checks is not None else [])
    await station._attach()
    return station
