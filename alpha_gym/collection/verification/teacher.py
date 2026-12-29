"""Replay a private teacher solution from the same measured initial state."""

from __future__ import annotations

from pathlib import Path

from alpha_gym.simulations.runtime import EpisodeRuntime

from ..cases import validate
from ..privileged.state import state
from ..util import digest, read, rows


def replay_teacher(row, physical_digest, directory, *, managed=None):
    from ..execution.host import open_case
    from ..tasks import bind_task

    if row["role"] not in ("search", "validation", "pilot"):
        raise ValueError("Teacher evidence unavailable for this split")
    root = Path(directory) / "private/teacher"
    result = read(root / "evaluation.json")
    if result["status"] != "solved":
        return False
    trial = result["trials"][-1]
    case = validate(row)
    plan = read(root / "plan.json")
    if (
        not trial["success"]
        or trial["reset"] != physical_digest
        or plan["row"] != row
        or plan["case"] != case.record()
        or not 1 <= len(result["trials"]) <= 3
    ):
        raise ValueError("Teacher identity mismatch")
    path = root / str(len(result["trials"]) - 1)
    with open_case(case, managed) as env, EpisodeRuntime(bind_task(env, row)) as run:
        _, info = run.reset()
        if digest(state(run.env, info)) != physical_digest or info["success"]:
            raise ValueError("Teacher reset drift")
        for request, receipt in zip(
            rows(path / "dispatch.jsonl"), rows(path / "confirmed.jsonl"), strict=True
        ):
            if request["step"] != run.tick:
                raise ValueError("Missing action prefix")
            _, _, term, trunc, info = run.step(request["action"])
            metrics = info.get("native_metrics") or {}
            if ("progress" in receipt) != ("verified_operations" in metrics):
                raise ValueError("Missing or unexpected teacher progress")
            if "progress" in receipt:
                from ..tasks.handoffs import confirmation

                if digest(receipt["progress"]) != digest(confirmation(metrics)):
                    raise ValueError("Teacher predicate replay diverged")
            if (
                receipt["step"] != run.tick
                or receipt["success"] != info["success"]
                or receipt["terminated"] != term
                or receipt["truncated"] != trunc
                or receipt["state_digest"] != digest(state(run.env, info))
            ):
                raise ValueError("Teacher replay diverged")
        return bool(run.tick == trial["steps"] and info["success"])
