"""A private, process-local snapshot for the built-in deterministic Panda world.

PyBullet saveState identifiers belong to one client. Use the binary snapshot to
transfer the solver and contact manifolds to an independent DIRECT client and
restore the Python controller, supervisor and ordered task trackers separately.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


@dataclass(frozen=True)
class BulletSnapshot:
    physics: bytes
    controller: dict
    progress: Any
    evidence: dict
    supervisor_result: Any
    event_log: list
    observation: dict

    @classmethod
    def capture(cls, env):
        rt = env._backend._runtime
        with TemporaryDirectory() as directory:
            file = Path(directory) / "state.bullet"
            rt.world.p.saveBullet(str(file), physicsClientId=rt.world.client)
            data = file.read_bytes()
        return cls(
            data,
            deepcopy(rt.get_state()),
            deepcopy(getattr(rt, "progress", None)),
            deepcopy(rt._last_evidence),
            deepcopy(rt.supervisor.last_result),
            deepcopy(rt.event_log),
            env.observe(),
        )

    def restore(self, env):
        rt = env._backend._runtime
        rt.set_state(deepcopy(self.controller))
        with TemporaryDirectory() as directory:
            file = Path(directory) / "state.bullet"
            file.write_bytes(self.physics)
            rt.world.p.restoreState(fileName=str(file), physicsClientId=rt.world.client)
        if self.progress is not None:
            rt.progress = deepcopy(self.progress)
        rt._last_evidence = deepcopy(self.evidence)
        rt.event_log = deepcopy(self.event_log)
        rt.supervisor.last_result = deepcopy(self.supervisor_result)
        env._latest = deepcopy(self.observation)
        env._backend._frames.clear()
