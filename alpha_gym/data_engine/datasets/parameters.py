"""Recompute paired controller commands from public receipts and proprioception.

The replay sink consumes the logged measurements after each requested action.
It has no physics client, private paths, state setter or action transport.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..harness.contracts import EpisodeEnd
from ..recording.segments import STREAM, validate_segments
from ..util import digest, rows


class _Replay:
    record_turns = True

    def __init__(self, public):
        self.calls = {r["call_id"]: r for r in rows(public / "calls.jsonl")}
        self.ends = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
        self.segments = list(rows(public / STREAM))
        self.actions = list(rows(public / "actions.jsonl"))
        self.frames = list(rows(public / "observations.jsonl"))
        validate_segments(self.segments, None, self.calls, self.ends, self.actions)
        self.tick = 0

    @property
    def obs(self):
        measured = self.frames[self.tick]["proprioception"]
        if isinstance(measured, dict):
            measured = {key: np.asarray(value) for key, value in measured.items()}
        return {"proprioception": measured}

    def step(self, action, *, control):
        if self.tick >= self.end:
            raise ValueError("Controller prefix exceeds the public receipt")
        record = self.actions[self.tick]
        segment = self.segments[record["segment_id"]]
        if (
            record["call_id"] != self.ref
            or segment["phase"] != control["phase"]
            or digest(segment["channels"]) != digest(control["channels"])
            or np.shape(record["requested"]) != np.shape(action)
            or not np.allclose(action, record["requested"], rtol=0, atol=1e-9)
        ):
            raise ValueError("Controller targets or requests differ from public replay")
        self.tick += 1
        if self.tick == self.end and self.ends[self.ref]["result"].get("reason") == "episode_boundary":
            raise EpisodeEnd

    def run(self, env):
        from ..harness.adapters.franka import Franka
        from ..harness.adapters.libero import Libero

        if env not in {"dual_franka", "libero_classic"}:
            raise ValueError("Controller replay requires a paired environment")
        robot = Franka(self) if env == "dual_franka" else Libero(self)
        for ref, call in self.calls.items():
            name = call["tool"]
            receipt = self.ends[ref]
            if name == "plan_motion" and receipt["result"]["status"] == "success":
                # The public planner already published the entire IK path.
                # Avoid invoking IK, PyBullet or an environment during replay.
                if not isinstance(robot, Franka) or call["start_step"] != self.tick:
                    raise ValueError("Unexpected public motion plan")
                result = receipt["result"]
                args = call["arguments"]
                idx = ("left", "right").index(args["arm"])
                robot._plans[result["plan_id"]] = (
                    result["valid_at_tick"],
                    np.asarray(result["start"]),
                    idx,
                    args["source"]["size"],
                    (np.asarray(result["pick"]), np.asarray(result["place"])),
                )
            # Only the leaf that dispatched the native command owns its path.
            if self.tick >= len(self.actions) or self.actions[self.tick]["call_id"] != ref:
                continue
            if call["start_step"] != self.tick:
                raise ValueError("Discontinuous controller prefix")
            self.ref, self.end = ref, receipt["end_step"]
            if isinstance(robot, Libero):
                if name not in {"move_to_pose", "set_gripper"}:
                    raise ValueError("Unexpected paired servo")
                robot._phase = self.segments[self.actions[self.tick]["segment_id"]]["phase"]
            elif name != "execute_trajectory":
                raise ValueError("Unexpected paired joint motion")
            try:
                status = robot.execute(name, **call["arguments"])["status"]
            except EpisodeEnd:
                status = "uncertain"
            if self.tick != self.end or status != receipt["result"]["status"]:
                raise ValueError("Public controller termination differs from its receipt")
        if self.tick != len(self.actions):
            raise ValueError("Unreplayed control steps")


def public_parameters(public, env_id):
    """Return intended targets only after reproducing the actual command prefix."""
    replay = _Replay(Path(public))
    replay.run(env_id)
    output = []
    joint = env_id == "dual_franka"
    for segment in replay.segments:
        motion = segment["channels"][0]
        target = motion["target"]
        output.append(
            dict(
                segment_id=segment["segment_id"],
                phase=segment["phase"],
                effector=motion["effector"],
                target=target["q_rad" if joint else "position_m"],
                units="rad" if joint else "m",
                start_step=segment["start_step"],
                end_step=segment["end_step"],
                hold=segment["phase"] in {"close", "secure", "release"} if joint else target["hold"],
            )
        )
    return output
