"""Replay the decisions from recorded public sensors, using native calls as the action oracle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from alpha_gym.collection.datasets.verify import frame_data, verify
from alpha_gym.collection.harness.contracts import EpisodeEnd
from alpha_gym.collection.rua.context import check_public

from .clock import owners
from .journal import canonical, digest, jsonable
from .timeline import check

_SCHEMA = "alpha.observed/1"
_COMMON = set("schema profile step seq id event prev clock_ns".split())
_INTENT = set("tool arguments goal facts native parent prior observation".split())
_RECEIPT = {"status", "result"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _lines(path):
    with path.open("r", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def read_events(path: Path, *, profile: str, steps: int, expected: str | None = None) -> list[dict]:
    """Read canonical, bounded events and check the hash chain, field scope and clocks."""
    _require(profile in ("robot_rgbd", "benchmark_rgb"), "unknown profile")
    _require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 * 1024**2,
        "require a bounded regular trace",
    )
    events = []
    last = "0" * 64
    previous = -1
    skeleton = []
    with path.open("rb") as stream:
        for i, line in enumerate(stream):
            _require(i < 8192 and len(line) <= 65537, "event limit")
            event = json.loads(line)
            _require(type(event) is dict and line == canonical(event) + b"\n", "noncanonical event")
            intent = i % 2 == 0
            fields = _INTENT if intent else _RECEIPT
            _require(set(event) == _COMMON | fields, "event shape")
            check_public(event, profile)
            _require(
                event["schema"] == _SCHEMA
                and event["prev"] == last
                and event["profile"] == profile
                and type(event["seq"]) is int
                and event["seq"] == i,
                "unbound event",
            )
            tick = event["clock_ns"]
            _require(type(tick) is int and tick >= 0 and tick >= previous, "invalid event clock")
            previous = tick
            last = digest(event)
            events.append(event)
            part = {k: event[k] for k in ("event", "id", "step")}
            if intent:
                p = event["parent"]
                _require(p is None or (type(p) is int and 0 <= p < i // 2), "invalid parent")
                _require(
                    type(event["native"]) is bool
                    and type(event["arguments"]) is dict
                    and type(event["facts"]) is dict
                    and type(event["observation"]) is dict
                    and type(event["goal"]) is str,
                    "invalid intent",
                )
                part.update(tool=event["tool"], prior=event["prior"])
            else:
                _require(type(event["result"]) is dict, "invalid receipt")
                part.update(status=event["status"])
            skeleton.append(part)
    _require(events and (expected is None or last == expected), "missing or unexpected root")
    check(skeleton, steps)
    return events


class _Audit:
    def __init__(self, public, profile, events, missing):
        self.public = public
        self.profile = profile
        self.events = events
        self.views = _lines(public / "observations.jsonl")
        self.calls = _lines(public / "calls.jsonl")
        self.results = _lines(public / "receipts.jsonl")
        self.actions = _lines(public / "actions.jsonl")
        self.missing = missing
        self.step = 0
        self.turn = 0
        self.used = 0
        self.cache = {}
        self.memo = {}

    def see(self):
        if self.step in self.memo:
            return self.memo[self.step]
        view = self.views[self.step]
        with frame_data(self.public, view["frame"], cache=self.cache) as rgb:
            cams = {name: {"rgb": img.copy()} for name, img in rgb.items() if name not in self.missing}
        value = {
            "instruction": view["instruction"],
            "cameras": cams,
            "proprioception": view["proprioception"],
        }
        self.memo[self.step] = value
        return value

    def _reference(self):
        view = self.see()
        return {
            "step": self.step,
            "images": {
                k: hashlib.sha256(np.ascontiguousarray(v["rgb"]).tobytes()).hexdigest()
                for k, v in view["cameras"].items()
            },
            "sensors": digest(view["proprioception"]),
            "request": digest(view["instruction"]),
        }

    def _native(self, tool, arguments):
        _require(self.used < len(self.calls) == len(self.results), "native coverage")
        call = self.calls[self.used]
        result = self.results[self.used]
        _require(
            call["tool"] == tool
            and canonical(call["arguments"]) == canonical(arguments)
            and call["call_id"] == result["call_id"]
            and call["start_step"] == self.step
            and call["decision_id"] == self.used
            and call["observation_step"] == self.step
            and call["parent_call_id"] is None,
            "call mismatch",
        )
        self.used += 1
        n = result["end_step"]
        _require(
            result["steps_executed"] == n - self.step
            and self.step <= n <= len(self.actions)
            and all(a["call_id"] == call["call_id"] for a in self.actions[self.step : n]),
            "action mismatch",
        )
        self.step = n
        return result["result"]

    def native(self, tool, args, goal, facts, parent=None):
        return self.dispatch(
            tool, args, goal, facts, lambda: self._native(tool, args), native=True, parent=parent
        )

    def dispatch(self, tool, args, goal, facts, execute, *, native=False, parent=None):
        i = self.turn * 2
        _require(i + 1 < len(self.events), "missing receipt")
        event, reply = self.events[i : i + 2]
        expected = {
            "tool": tool,
            "arguments": args,
            "goal": goal,
            "facts": facts,
            "native": native,
            "parent": parent,
            "prior": list(range(self.turn)),
            "observation": self._reference(),
        }
        _require(
            event["step"] == self.step
            and canonical({k: event[k] for k in _INTENT}) == canonical(jsonable(expected)),
            f"pre-action mismatch at {self.turn}",
        )
        result = execute()
        end = native and result.get("reason") == "episode_boundary"
        status = "terminal" if end else result["status"]
        if status in {"failed", "unsupported"}:
            status = "uncertain"
        _require(
            reply["step"] == self.step
            and reply["status"] == status
            and canonical(reply["result"]) == canonical(jsonable(result)),
            f"result mismatch at {self.turn}",
        )
        self.turn += 1
        if end:
            raise EpisodeEnd
        return result


def audit(
    episode: Path,
    trace: Path,
    *,
    withhold_fixed_camera: bool = False,
    horizon: int = 300,
    expected: str | None = None,
) -> dict:
    """Run on the grader. Native verification and exact semantic replay are mandatory."""
    from .policy import execute

    _require(
        type(horizon) is int and horizon > 0 and type(withhold_fixed_camera) is bool,
        "invalid replay specification",
    )
    _require(
        episode.resolve() == episode.absolute() and trace.resolve() == trace.absolute(), "indirect input path"
    )
    native = verify(episode)
    meta = json.loads((episode / "metadata.json").read_bytes())
    row = meta["row"]
    _require(
        native["phase"] == "diagnostic"
        and native["public_only"] is False
        and not native.get("freeze_digest")
        and meta["producer"] == "agent"
        and row.get("track") == "train"
        and row.get("role") == "pilot"
        and row["task_ref"] == "libero_classic/libero_goal/8",
        "unsupported scene",
    )
    profile = native["profile"]
    steps = native["steps"]
    events = read_events(trace, profile=profile, steps=steps, expected=expected)
    missing = {"agentview"} if withhold_fixed_camera else set()
    verifier = _Audit(episode / "public", profile, events, missing)
    _require(len(verifier.views) == steps + 1, "observation coverage")
    try:
        execute(verifier, verifier.see, horizon, lambda: verifier.step)
    except EpisodeEnd:
        _require(events[-1]["status"] == "terminal", "end mismatch")
    _require(
        verifier.turn * 2 == len(events)
        and verifier.step == len(verifier.actions) == steps
        and len(verifier.calls) == len(verifier.results) == verifier.used,
        "unused record",
    )
    ranges = [
        {"id": a["id"], "start": a["step"], "end": b["step"], "prior": a["prior"]}
        for a, b in zip(events[::2], events[1::2], strict=True)
    ]
    assigned = owners(ranges, steps, len(verifier.views))
    return {
        "schema": "alpha.observed.audit/1",
        "profile": profile,
        "steps": steps,
        "observations": len(verifier.views),
        "success": native["success"],
        "phase": native["phase"],
        "frozen_program": False,
        "trace": digest(events[-1]),
        "id": native["digest"],
        "ranges": ranges,
        "owners": assigned,
        "native": verifier.used,
        "tools": [a["tool"] for a in events[::2]],
        "verified": True,
    }
