"""One append-only trajectory per attempt. Terminal observations precede publication."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from alpha_gym.recording.receipts import applied_action

from ..util import append, digest, write
from ..util import file_hash as sha


def arrays(path, values):
    tmp = path.with_suffix(".tmp")
    if any(np.asarray(x).dtype.hasobject for x in values.values()):
        raise ValueError("Object arrays are not portable")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(tmp, path)
    return dict(file=path.name, sha256=sha(path))


class Recorder:
    def __init__(self, directory, profile, spec):
        self.path = Path(directory)
        self.private = self.path / "private"
        self.public = self.path / "public"
        self.profile = profile
        self.spec = spec
        self.tick = -1
        self.boundary_tick = -1
        self.stack: list[str] = []
        self.count = 0
        self.prediction: tuple[str, str, int, int] | None = None
        self.pending: dict | None = None
        for folder in (self.private, self.public):
            folder.mkdir(parents=True, exist_ok=False)
        for name in ("observations", "calls", "receipts", "actions"):
            (self.public / (name + ".jsonl")).touch()

    def observe(self, obs, calibration, world, info):
        self.tick += 1
        self.calibration = calibration
        stamp = time.time_ns()
        frame = arrays(
            self.public / f"rgb-{self.tick:06d}.npz", {k: v["rgb"] for k, v in obs["cameras"].items()}
        )
        append(
            self.public / "observations.jsonl",
            dict(
                step=self.tick,
                time_ns=stamp,
                frame=frame,
                proprioception=obs["proprioception"],
                instruction=obs["instruction"],
            ),
        )
        append(
            self.private / "world.jsonl",
            dict(
                step=self.tick,
                world=world,
                time=info.get("sim_time"),
                success=info.get("success"),
                physics_step=info.get("physics_step"),
            ),
        )

    def _depth_artifact(self, folder):
        values = {f"{cam}/{k}": v for cam, data in self.calibration.items() for k, v in data.items()}
        return arrays(folder / f"depth-{self.tick:06d}.npz", values)

    def boundary(self):
        if self.boundary_tick == self.tick:
            return
        folder = self.public if self.profile == "robot_rgbd" else self.private
        artifact = self._depth_artifact(folder)
        append(folder / "calibration.jsonl", dict(step=self.tick, artifact=artifact))
        self.boundary_tick = self.tick

    def begin(self, record):
        expected = self.stack[-1] if self.stack else None
        if (
            record["parent_call_id"] != expected
            or record["start_step"] != self.tick
            or (record["caller"] in ("agent", "policy", "human")) != (expected is None)
        ):
            raise ValueError("Invalid call hierarchy")
        self.boundary()
        self.stack.append(record["call_id"])
        self.count += 1
        append(self.public / "calls.jsonl", record)

    def end(self, receipt):
        if self.stack.pop() != receipt["call_id"] or receipt["end_step"] != self.tick:
            raise ValueError("Bad receipt order")
        self.boundary()
        result = receipt["result"]
        if "masks" in result or "model_input" in result:
            payload = {}
            for n, mask in enumerate(result.pop("masks", ())):
                payload[f"mask_{n}"] = mask
            payload.update(result.pop("model_input", {}))
            if "actions" in result:
                payload["actions"] = result.pop("actions")
                if self.stack:
                    self.prediction = (self.stack[-1], receipt["call_id"], self.tick, len(payload["actions"]))
            result["model_io"] = arrays(self.public / f"{receipt['call_id']}.npz", payload)
        append(self.public / "receipts.jsonl", receipt)

    def command(self, ref, requested):
        return self._command(ref, requested, segment_id=None)

    def _command(self, ref, requested, *, segment_id):
        if not self.stack or self.stack[-1] != ref:
            raise ValueError("No owning tool")
        prepared = self.spec.prepare(requested)
        if (self.spec.low is not None and np.any(prepared < self.spec.low)) or (
            self.spec.high is not None and np.any(prepared > self.spec.high)
        ):
            raise ValueError("Action out of bounds")
        self.pending = dict(
            step=self.tick,
            call_id=ref,
            requested=requested,
            action=prepared,
            dtype=str(prepared.dtype),
            contract=self.spec.contract,
        )
        if segment_id is not None:
            self.pending["segment_id"] = segment_id
        if self.prediction:
            parent, call, start, length = self.prediction
            if parent == ref and 0 <= self.tick - start < length:
                self.pending["prediction"] = dict(call_id=call, index=self.tick - start)
        append(self.private / "dispatch.jsonl", self.pending)
        return prepared

    def confirm(self, info, reward, terminated, truncated):
        append(self.public / "actions.jsonl", self.pending)
        append(
            self.private / "effects.jsonl",
            dict(
                step=self.tick - 1,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                success=info.get("success"),
                native_metrics=info.get("native_metrics"),
                applied=applied_action(info, self.spec.contract, self.spec.frame),
            ),
        )
        self.pending = None

    def seal(self, summary):
        if (self.path / "result.json").exists():
            raise ValueError("Episode already sealed")
        self.boundary()
        if self.stack or getattr(self, "pending", None):
            raise ValueError("Incomplete execution")
        summary = dict(summary, steps=self.tick, calls=self.count)
        entries = {
            str(f.relative_to(self.path)): sha(f)
            for f in self.path.rglob("*")
            if f.is_file() and f.suffix in (".jsonl", ".json") and f.name != "result.json"
        }
        summary["checksums"] = entries
        summary["digest"] = digest(summary)
        write(self.path / "result.json", summary)
        return summary
