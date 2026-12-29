"""Online sidecar. Receipts are appended only after their operation returns."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import monotonic_ns
from typing import Any

from alpha_gym.collection.harness.contracts import EpisodeEnd
from alpha_gym.collection.rua.context import check_public


def jsonable(value):
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("non-string field")
        return {k: jsonable(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    return value


def canonical(value: object) -> bytes:
    return json.dumps(
        value, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


class Recorder:
    """Single producer. Public clock and visible state come from the host bridge."""

    def __init__(self, path: Path, port):
        self.port = port
        self.output = path.open("xb")
        self.turn = 0
        self.seq = 0
        self.prev = "0" * 64
        self.closed = False

    def close(self):
        self.output.close()

    def _record(self, **row):
        row = jsonable(
            dict(
                schema="alpha.observed/1",
                profile=self.port.profile,
                seq=self.seq,
                id=self.turn,
                step=self.port.tick,
                prev=self.prev,
                clock_ns=monotonic_ns(),
                **row,
            )
        )
        check_public(row, self.port.profile)
        line = canonical(row)
        if len(line) > 65536:
            raise ValueError("oversize event")
        self.output.write(line + b"\n")
        self.output.flush()
        os.fsync(self.output.fileno())
        self.prev = hashlib.sha256(line).hexdigest()
        self.seq += 1

    def dispatch(self, tool: str, args: dict, goal: str, facts: dict, execute, *, native=False, parent=None):
        """Record exactly what was visible before a call, even when interrupted."""
        if self.closed:
            raise RuntimeError("terminal state")
        self._record(
            event="intent",
            tool=tool,
            arguments=args,
            goal=goal,
            facts=facts,
            native=native,
            parent=parent,
            prior=list(range(self.turn)),
            observation=self.port.reference(),
        )
        try:
            result = execute()
        except EpisodeEnd:
            self.closed = True
            result = {"status": "uncertain", "reason": "episode_boundary"}
            self._record(event="receipt", status="terminal", result=result)
            self.turn += 1
            raise
        if type(result) is not dict or result.get("status") not in {
            "success",
            "refused",
            "failed",
            "unsupported",
            "uncertain",
        }:
            raise ValueError("invalid result")
        status = result["status"]
        if status in {"failed", "unsupported"}:
            status = "uncertain"
        self._record(event="receipt", status=status, result=result)
        self.turn += 1
        return result

    def native(
        self, tool: str, args: dict, goal: str, facts: dict, parent: int | None = None
    ) -> dict[str, Any]:
        return self.dispatch(
            tool, args, goal, facts, lambda: self.port.send(tool, args), native=True, parent=parent
        )
