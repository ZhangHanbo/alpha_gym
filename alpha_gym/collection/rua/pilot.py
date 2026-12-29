"""Exercise a development reset with isolated controllers and disposable traces.

This is a simulator acceptance check. It cannot mint a program lock, publish
an episode, consume a production slot or change the evaluation population.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path

from ..cases import ROLES, validate
from ..datasets.verify import quality, verify
from ..execution.host import attempt, open_case
from ..harness.registry import registry
from ..planning.regression import programs, public_goal
from ..privileged.evaluate import evaluate_teacher
from ..tasks import bind_task
from ..tasks.catalog import registered
from ..tasks.language import require_consistent
from ..tasks.manifest import _record
from ..util import digest, read, rows
from ..verification.teacher import replay_teacher
from .archive import Episode, pack
from .coverage import bindings

SCHEMA = "alpha_gym.rua.pilot/v1"


def _teacher(row, root, k):
    result = evaluate_teacher(validate(row), row=row, directory=root, k=k)
    if result["status"] == "rejected":
        return dict(status="rejected", reason=result["reason"], success=False), None
    if result["status"] not in ("solved", "failed", "no_witness"):
        raise RuntimeError(result.get("reason", "Teacher pilot error"))
    plan = read(root / "private/teacher/plan.json")
    reset = plan["reset"]
    if not reset["safe"] or not reset.get("cross_edition_checked", True) or plan["row"] != row:
        raise ValueError("Invalid pilot identity")
    key = reset["physical_digest"]
    if result["success"] and not replay_teacher(row, key, root):
        raise ValueError("Teacher did not replay on the original reset")
    trials = result["trials"]
    return dict(
        status=result["status"],
        success=result["success"],
        replayed=bool(result["success"]),
        attempts=len(trials),
        first_success=bool(trials and trials[0]["success"]),
        steps=sum(t["steps"] for t in trials),
    ), key


def _instruction(row):
    task = registered(row["task_ref"])
    if task["environment"] != "robocasa365":
        return task["instruction"]
    # The RoboCasa catalogue contains class titles. Language, including
    # the intended direction of a turn, is sampled at reset.
    with open_case(validate(row)) as env:
        obs, _ = bind_task(env, row).reset()
        return obs["instruction"]


def _public(row, root, profile, expected, instruction):
    environment = row["case"]["env_id"]
    goal = public_goal(instruction, environment)
    # Only the language and the public tool contract select the pilot.
    program = next(programs(goal, profile, registry(environment, profile), {}), None)
    if program is None:
        raise ValueError("Missing public policy")
    path = root / profile
    result = attempt(
        row, path, phase="pilot", frozen=asdict(program), profile=profile, expected_reset=expected
    )
    if "digest" not in result:
        raise RuntimeError(result.get("reason", "Pilot receipt missing"))
    receipt = verify(path)
    if (
        receipt["digest"] != result["digest"]
        or receipt["reset"] != expected
        or not receipt["public_only"]
        or not receipt["qualified"]
        or receipt["phase"] != "pilot"
        or receipt["freeze_digest"] is not None
    ):
        raise ValueError("Unverified pilot trace")
    public = path / "public"
    if (
        digest(read(public / "program.json")) != digest(asdict(program))
        or next(rows(public / "observations.jsonl"))["instruction"] != instruction
    ):
        raise ValueError("Pilot program or instruction changed")
    summary = dict(
        status=receipt["status"],
        success=bool(receipt["success"] and quality(path)),
        steps=receipt["steps"],
        decisions=receipt["decisions"],
        calls=receipt["calls"],
        program=digest(asdict(program)),
    )
    if summary["success"]:
        target = root / f"{profile}.rua"
        packed = pack(public, target, profile)
        with Episode(target) as episode:
            verified = episode.verify()
            if (
                any(verified[key] != packed[key] for key in verified)
                or len(episode) != receipt["steps"]
                or episode.decision_count != receipt["decisions"]
            ):
                raise ValueError("Pilot archive lost steps or decisions")
        summary["bytes"] = packed["bytes"]
    else:
        calls = list(rows(public / "calls.jsonl"))
        returns = list(rows(public / "receipts.jsonl"))
        if calls and returns:
            summary["last_tool"] = calls[-1]["tool"]
            summary["last_reason"] = returns[-1]["result"].get("reason", returns[-1]["result"]["status"])
    return summary


def pilot(task, root, *, ordinal=3, profile=None, teacher_attempts=1):
    if type(ordinal) is not int or ordinal not in ROLES["pilot"]:
        raise ValueError("Use a development pilot ordinal 0 through 3")
    if type(teacher_attempts) is not int or not 1 <= teacher_attempts <= 3:
        raise ValueError("Use 1 through 3 teacher attempts")
    require_consistent(task)
    if task.partition("/")[0] not in ("libero_classic", "libero_pro", "robocasa365"):
        raise ValueError("Pilot requires a local manipulation simulator")
    controller, available = bindings(task)
    if not available or profile and profile not in available:
        raise ValueError("No controller for this task or observation contract")
    row = _record(task, ordinal, "train")
    if row["role"] != "pilot":
        raise ValueError("Expected a development pilot")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".pilot-") as folder:
        base = Path(folder)
        teacher, reset = _teacher(row, base / "expert", teacher_attempts)
        results = {}
        if reset:
            instruction = _instruction(row)
            for p in [profile] if profile else available:
                results[p] = _public(row, base, p, reset, instruction)
    return dict(
        schema=SCHEMA,
        task=task,
        ordinal=ordinal,
        role="pilot",
        case=row["id"],
        controller=controller,
        reset=reset,
        teacher=teacher,
        public=results,
        paired=[p for p, item in results.items() if item["success"] and teacher["success"]],
    )
