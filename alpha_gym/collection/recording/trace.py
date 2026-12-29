"""One bounded writer per simulation. The write-ahead log is synchronous."""

from __future__ import annotations

import errno
import shutil
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any

from alpha_gym.recording.receipts import applied_action

from ..util import append, write
from . import Recorder
from .frames import STORE, metadata, save_frame
from .journals import compact_world
from .segments import SegmentJournal
from .space import capacity_error, floor_bytes

SCHEMA = "alpha_gym.trace/v2"
_SPACE_TIMEOUT = 30.0
_RESERVE = 64 * 1024**2


class TraceRecorder(Recorder):
    def __init__(self, directory, profile, spec, *, queue_size=4, synchronous=False, block_rgb=False):
        super().__init__(directory, profile, spec)
        if queue_size < 1:
            raise ValueError("Writer must have at least one slot")
        self.shapes: dict = {}
        from .blocks import BlockJournal

        self._rgb = BlockJournal(self.public, self.shapes) if block_rgb else None
        self.timing: dict[str, list[float]] = defaultdict(list)
        self._started = time.monotonic()
        self._pending: deque = deque()
        self._limit = queue_size
        self._writer = None if synchronous else ThreadPoolExecutor(1, thread_name_prefix="trace")
        self._error = None
        self._frame_bytes = 0
        self._disk_floor = floor_bytes()
        self._closed = False
        self._decision: dict[str, Any] | None = None
        self.decisions = 0
        self.segments = SegmentJournal(self.public, self.private)
        (self.public / "decisions.jsonl").touch()
        (self.private / "intents.jsonl").touch()

    def _depth_artifact(self, folder):
        if self._rgb is None or not any(self.calibration.values()):
            return super()._depth_artifact(folder)
        from .depth import save_depth

        return save_depth(folder, self.tick, self.calibration)

    def _submit(self, fn, *args):
        while len(self._pending) >= self._limit:
            self._pending.popleft().result()

        def run():
            if self._error:
                raise self._error
            start = time.monotonic()
            try:
                fn(*args)
            except Exception as exc:
                self._error = exc
                raise
            self.timing["storage"].append(time.monotonic() - start)

        if self._writer is None:
            run()
        else:
            self._pending.append(self._writer.submit(run))

    def _drain(self):
        while self._pending:
            self._pending.popleft().result()
        if self._error:
            raise self._error

    def command(self, ref, requested, *, control=None):
        """Overlap writes with public computation, never with the next physical step."""
        if self._closed or self.pending is not None:
            raise RuntimeError("Closed recorder or unresolved previous action")
        self._drain()
        # Leave room for the next RGB frame, tool boundary and a failure journal.
        required = max(_RESERVE, self._disk_floor) + self._frame_bytes
        deadline = time.monotonic() + _SPACE_TIMEOUT
        while (free := shutil.disk_usage(self.path).free) < required:
            if self._disk_floor:
                raise capacity_error(self.path, required, free)
            if time.monotonic() >= deadline:
                raise OSError(errno.ENOSPC, "Insufficient free space before action dispatch")
            time.sleep(0.5)
        if not self.stack or self.stack[-1] != ref:
            raise ValueError("No owning tool")
        segment_id = self.segments.start(ref, self.tick, control) if ref in self.segments.calls else None
        return self._command(ref, requested, segment_id=segment_id)

    def close(self):
        if not self._closed:
            self._closed = True
            if self._writer is not None:
                self._writer.shutdown(wait=True)
            self._drain()
            if self._rgb is not None:
                self._rgb.flush()

    def observe(self, obs, calibration, world, info):
        self.tick += 1
        self.calibration = calibration
        self._frame_bytes = sum(v["rgb"].nbytes for v in obs["cameras"].values())
        # Some backends reuse image buffers and physics views on the next step.
        entry = dict(
            step=self.tick,
            time_ns=time.time_ns(),
            proprioception=obs["proprioception"],
            instruction=obs["instruction"],
        )
        state = dict(
            step=self.tick,
            world=world,
            time=info.get("sim_time"),
            success=info.get("success"),
            physics_step=info.get("physics_step"),
        )
        if self._writer is None:
            self._submit(self._store, entry, obs["cameras"], state)
            return
        self._submit(
            self._store,
            deepcopy(entry),
            {k: {"rgb": v["rgb"].copy()} for k, v in obs["cameras"].items()},
            deepcopy(state),
        )

    def _store(self, entry, frames, state):
        append(self.private / "world.jsonl", state)
        if self._rgb is not None:
            self._rgb.store(entry, frames)
        else:
            entry["frame"] = save_frame(self.public, entry["step"], frames, self.shapes)
            append(self.public / "observations.jsonl", entry)

    def confirm(self, info, reward, terminated, truncated):
        if not self.pending or self.pending["step"] != self.tick - 1:
            raise ValueError("Missing or out of order dispatch")
        effects = dict(
            step=self.tick - 1,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            success=info.get("success"),
            native_metrics=info.get("native_metrics"),
            applied=applied_action(info, self.spec.contract, self.spec.frame),
        )
        if "dispatched_action" in info:
            effects["dispatched_action"] = info["dispatched_action"]
        self._submit(append, self.private / "effects.jsonl", deepcopy(effects))
        self._submit(append, self.public / "actions.jsonl", deepcopy(self.pending))
        self.pending = None

    def start_decision(self, calls):
        if self._decision or self.stack:
            raise ValueError("Overlapping decisions")
        self._decision = dict(
            decision_id=self.decisions, observation_step=self.tick, calls=calls, executed=[]
        )
        append(self.private / "intents.jsonl", self._decision)

    def begin(self, record):
        if self._decision is None:
            raise ValueError("Tool outside decision")
        if record["parent_call_id"] is None:
            self._decision["executed"].append(record["call_id"])
        call = dict(record, decision_id=self.decisions)
        super().begin(call)
        self.segments.calls[record["call_id"]] = call

    def end(self, receipt):
        super().end(receipt)
        self.segments.close(self.tick, receipt)
        del self.segments.calls[receipt["call_id"]]

    def end_decision(self):
        if not self._decision or self.stack:
            raise ValueError("Unbalanced decision")
        append(self.public / "decisions.jsonl", dict(self._decision, end_step=self.tick))
        self.decisions += 1
        self._decision = None

    def seal(self, summary):
        self.close()
        if self._decision:
            raise ValueError("Unfinished decision")
        for camera, shape in self.shapes.items():
            block = self._rgb.block if self._rgb else 1
            write(self.public / STORE / camera / ".zarray", metadata(shape, self.tick + 1, block))
        self.boundary()
        write(self.private / "timings.json", self.timing)
        if self.segments.current or self.segments.calls:
            raise ValueError("Unfinished controller or call")
        if self._rgb is not None and self.tick >= 0:
            compact_world(self.private)
        return super().seal(
            dict(
                summary,
                decisions=self.decisions,
                controller_segments=self.segments.count,
                seconds=time.monotonic() - self._started,
            )
        )
