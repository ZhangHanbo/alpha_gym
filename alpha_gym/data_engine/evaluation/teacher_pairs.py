"""Offline audit of private arm E and its links to the public program freeze."""

from __future__ import annotations

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path

from ..datasets.verify import require
from ..execution.pair_teacher import _bundle, _identity
from ..execution.pair_trials import _evidence
from ..planning.paired import SPLITS, TARGETS, fixed_winner, public_programs, qualified
from ..tasks.pairs import FAMILIES
from ..util import digest, encode, read, rows
from .decision_audit import _teacher
from .metrics import _latency, _seconds


def _controls(folder, trial, franka):
    """Confirm dispatch, receipts and final evidence on failures as well as wins."""
    width, period = (18, 12) if franka else (7, 25)
    commands = rows(folder / "dispatch.jsonl")
    confirmations = rows(folder / "confirmed.jsonl")
    last = None
    changes = 0
    for i, (sent, applied) in enumerate(zip(commands, confirmations, strict=True)):
        if last:
            require(not (last["terminated"] or last["truncated"]), "Action after termination")
            require(applied["physics_step"] - last["physics_step"] == period, "Physics cadence drift")
        require(
            sent["step"] == i
            and applied["step"] == i + 1
            and applied["physics_step"] > 0
            and len(applied["state_digest"]) == 64,
            "Missing native confirmation",
        )
        values = applied["applied"]["values"]
        for vector in (sent["request"], sent["action"], values):
            require(len(vector) == width and all(map(isfinite, vector)), "Invalid native command")
        changes += int(values != sent["action"])
        last = applied
    require(
        last
        and all(last[k] == trial[k] for k in ("success", "terminated", "truncated"))
        and last["step"] == trial["steps"],
        "Teacher outcome disagrees with confirmed control journal",
    )
    return changes


def _ranking(evidence):
    return {
        arm: dict(
            n=len(evidence[arm][8:]),
            wins=sum(t["success"] for t in evidence[arm][8:]),
            steps=sum(t["steps"] for t in evidence[arm][8:]),
        )
        for arm in ("B0", "B1")
    }


def _locks(base, manifest, checks, resets, cases):
    """Recompute both development candidates before accepting the selected fixed route."""
    schedule = read(base / "schedule.json")
    discovery = read(base / "discovery.json")
    protocol = read(base / "teacher_protocol.json")
    ref = cases[0]["task_ref"]
    franka = base.name == "dual_franka"
    programs = public_programs(base.name, "robot_rgbd", "placed" if franka else "inside")
    require(
        schedule["task"] == ref
        and schedule["profile"] == "robot_rgbd"
        and schedule["targets"] == TARGETS
        and schedule["manifest"] == manifest["sha256"]
        and schedule["qualification"] == checks["sha256"]
        and schedule["development"] == list(programs)
        and schedule["evaluation"] == list("ABCDE")
        and digest(discovery["programs"]) == digest(programs),
        "Changed public schedule or search candidates",
    )
    require(
        protocol["schedule"] == digest(schedule)
        and protocol["discovery"] == digest(discovery)
        and protocol["implementation"] == _identity(ref)
        and protocol["attempts"] == dict(search=3, validation=3, production=1, test_scene=1),
        "Teacher implementation or protocol drift",
    )
    bundle = _bundle(base, manifest, schedule, resets, discovery)
    represented = set()
    search = [row for row in cases if row["role"] == "search"]
    for row, witness in zip(search, discovery["teachers"], strict=True):
        journal = base / "search/E" / row["id"] / "private/teacher"
        if witness is None:
            require(not read(journal / "evaluation.json")["success"], "Search result missing from discovery")
            continue
        require(
            witness["plan"] == digest(read(journal / "plan.json"))
            and read(journal / "evaluation.json")["success"]
            and witness["case"] == row["id"]
            and witness["member"] == row["member"]
            and witness["effect"] == programs["C"]["goal"]
            and witness["physical_digest"] == resets[row["id"]],
            "Unregistered discovery evidence",
        )
        represented.add(row["member"])
    require(represented == {"A", "B"}, "Discovery omitted an initial condition")
    evidence = {
        key: [
            _evidence(r, base / r["role"] / key / r["id"], resets[r["id"]], program, key, "robot_rgbd")
            for r in cases
            if r["role"] in SPLITS[:2]
        ]
        for key, program in programs.items()
    }
    ranking = _ranking(evidence)
    winner = fixed_winner(ranking)
    for arm in "ABCD":
        lock = read(base / "locks" / f"{arm}.json")
        require(
            lock["code"] == schedule["code"]
            and lock["ranking"] == ranking
            and lock["evidence"] == evidence[winner if arm == "B" else arm],
            "Lock does not reproduce from development journals",
        )
    return dict(bundle=bundle, teacher=digest(protocol), ranking=ranking, fixed=winner)


def _detail(base, row, reset):
    path = base / row["role"] / "E" / row["id"]
    summary = _teacher(path, row, reset)
    root = path / "private/teacher"
    plan = read(root / "plan.json")
    info = read(root / "evaluation.json")
    trials = info["trials"]
    franka = base.name == "dual_franka"
    require(plan["solver"] == "lazy_best_first", "Unexpected teacher solver")
    require(
        {p.name for p in root.iterdir() if p.is_dir()} == {str(i) for i in range(len(trials))}
        and not any(root.rglob("uncertain.json")),
        "Unregistered or uncertain attempt",
    )
    if franka:
        require(
            all(
                move["approach_planner"] == "direct"
                for option in plan["alternatives"]
                for move in option["moves"]
            ),
            "Unexpected Franka approach planner",
        )
    else:
        require(plan["symbolic"]["already_open"] == (row["member"] == "B"), "Incorrect drawer predicate")
    require(
        (summary["status"] == "no_witness") == (not plan["refinement"])
        and (summary["status"] == "no_witness") == (not trials)
        and not any(t["success"] for t in trials[:-1])
        and (not trials or trials[-1]["success"] == summary["success"]),
        "Incomplete teacher search outcome",
    )
    refined = plan["refinement"]
    if summary["status"] == "failed":
        require(len(trials) == min(len(refined), info["k"]), "Unexplained early interruption")
    changes = sum(_controls(root / str(i), trial, franka) for i, trial in enumerate(trials))
    stats = plan["symbolic"]["search"]
    return dict(
        summary=summary,
        member=row["member"],
        first=bool(trials and trials[0]["success"]),
        queries=stats["queries"],
        expansions=stats["expansions"],
        blocked=sorted({v["operator"] for v in stats["infeasible"]}) if not refined else [],
        elapsed_s=_seconds(info["elapsed_s"]),
        planning_s=_seconds(info["planning_s"]),
        applied_differences=changes,
    )


def _summarize(base, split, details):
    outcomes = [r["summary"] for r in details]
    require(outcomes == read(base / "reports" / f"{split}-E.json"), "Teacher aggregate differs from journals")
    return dict(
        environment=base.name,
        role=split,
        registered=len(outcomes),
        successes=sum(s["success"] for s in outcomes),
        first_attempt_successes=sum(r["first"] for r in details),
        by_member={m: sum(r["summary"]["success"] for r in details if r["member"] == m) for m in "AB"},
        outcomes=dict(Counter(s["status"] for s in outcomes)),
        infeasible_op_cases=dict(Counter(k for r in details for k in r["blocked"])),
        attempts=sum(s["attempted"] for s in outcomes),
        steps=sum(s["steps"] for s in outcomes),
        applied_differences=sum(r["applied_differences"] for r in details),
        **{
            key: _latency([r[key] for r in details])
            for key in ("queries", "expansions", "planning_s", "elapsed_s")
        },
    )


def audit(root, environment):
    """A complete family report requires all scheduled rows, with no simulator access."""
    if environment not in {ref.split("/")[0] for ref in FAMILIES}:
        raise ValueError("Expected one registered family")
    root = Path(root)
    manifest = read(root / "manifest.json")
    checks = read(root / "qualification/qualification.json")
    resets = qualified(manifest, checks)
    base = root / environment
    cases = [r for r in manifest["records"] if r["case"]["env_id"] == environment]
    locks = _locks(base, manifest, checks, resets, cases)
    groups = []
    for role in SPLITS:
        group = [row for row in cases if row["role"] == role]
        folder = base / role / "E"
        require(
            {p.name for p in folder.iterdir() if p.is_dir()} == {r["id"] for r in group},
            "Missing or extra private episodes",
        )
        details = [_detail(base, row, resets[row["id"]]) for row in group]
        groups.append(_summarize(base, role, details))
    return dict(
        schema="alpha_gym.paired.teacher_audit/v1", manifest=manifest["sha256"], locks=locks, groups=groups
    )


def main():
    from ..execution.pair_trials import publish

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("environment", choices=("dual_franka", "libero_classic"))
    args = parser.parse_args()
    report = audit(args.root, args.environment)
    publish(args.root / args.environment / "reports/teacher-audit.json", report)
    print(encode(report))


if __name__ == "__main__":
    main()
