"""Trusted Gym bridge for an external, diagnostic producer."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alpha_gym.collection.rua.context import check_public

from .journal import Recorder, digest, jsonable


class _PublicPort:
    """Apply observation ablation before handing records to the policy.

    This narrow host adapter only reads the public action count from Context.
    No reset metadata, simulator state or terminal reward is available here.
    """

    def __init__(self, session, blocked: bool):
        self._session = session
        self._blocked = blocked
        info = session.describe()
        self.profile = info["profile"]
        self.horizon = info["horizon"]

    @property
    def tick(self):
        return self._session._ctx.tick

    def observe(self):
        value = self._session.observe()
        check_public(value, self.profile)
        if self._blocked:
            # Drop the entire fixed view, including any aligned depth/calibration.
            value["cameras"].pop("agentview", None)
        return value

    def reference(self):
        obs = self.observe()
        return {
            "step": self.tick,
            "images": {
                k: hashlib.sha256(np.ascontiguousarray(v["rgb"]).tobytes()).hexdigest()
                for k, v in sorted(obs["cameras"].items())
            },
            "sensors": digest(jsonable(obs["proprioception"])),
            "request": digest(obs["instruction"]),
        }

    def send(self, name, args):
        if self._blocked and (name != "observe" or args != {"camera": "robot0_eye_in_hand"}):
            raise ValueError("unavailable sensor dependency")
        return self._session.act([{"tool": name, "arguments": args}])[0]


@dataclass(frozen=True)
class Pilot:
    """The intervention is applied by the bridge, never provided as a policy input."""

    trace: Path
    withhold_fixed_camera: bool = False

    def __call__(self, session):
        from .policy import execute

        if type(self.withhold_fixed_camera) is not bool:
            raise ValueError("invalid sensor configuration")
        port = _PublicPort(session, self.withhold_fixed_camera)
        recorder = Recorder(self.trace, port)
        try:
            execute(recorder, port.observe, port.horizon, lambda: port.tick)
            session.finish()
        finally:
            recorder.close()
