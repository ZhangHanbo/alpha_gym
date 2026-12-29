"""Offline pilot gates. A repeated reset counts once per frozen capability."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from ..cases import PILOTS, validate
from ..planning.backtracking import implementation
from ..recording.trace import SCHEMA
from ..util import digest, read, rows
from .metrics import _attempt, _classify, _teacher_status


def _task(row):
    return row.get("task_ref") or f"{row['case']['env_id']}/{row['case']['task_id']}"


def _teachers(roots):
    solved = defaultdict(set)
    for root in map(Path, roots):
        if not root.is_dir():
            raise FileNotFoundError(root)
        for file in root.rglob("teacher/evaluation.json"):
            try:
                if _teacher_status(file.parent, read(file)) != "solved":
                    continue
                plan = read(file.parent / "plan.json")
                row = plan["row"]
                if (
                    row["role"] in ("pilot", "search", "validation")
                    and validate(row).record() == plan["case"]
                    and plan["reset"]["fingerprint"]
                    and (
                        not plan["case"]["env_id"].startswith("libero")
                        or plan["reset"].get("cross_edition_checked")
                    )
                ):
                    solved[_task(row)].add(plan["reset"]["fingerprint"])
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue
    return solved


def _summarize(records, teachers):
    pilots = {f"{env}/{task}": i for i, (env, task) in enumerate(PILOTS)}
    groups = defaultdict(list)
    for item in records:
        groups[item["task"]].append(item)
    tasks: list[dict] = []
    additional: list[dict] = []
    for name in [*pilots, *sorted((groups.keys() | teachers.keys()) - pilots.keys())]:
        entries = groups[name]
        capabilities = []
        scopes = defaultdict(list)
        for row in entries:
            scopes[(row["profile"], row["toolset"], row["program"])].append(row)
        for (profile, toolset, program), batch in sorted(scopes.items(), key=lambda x: str(x[0])):
            production = [r for r in batch if r["released_candidate"] and r["role"] == "production"]
            wins = {r["layout"] for r in production}
            independent_teacher = teachers.get(name, set()) - wins
            evidence = {receipt for r in production for receipt in r["evidence"]}
            locks = {r["lock"] for r in production}
            failures = {
                r["layout"]
                for r in batch
                if r["verified"]
                and r["qualified"]
                and r["public_only"]
                and r["steps"] > 0
                and not r["success"]
                and r["status"] in ("failed", "native_failure")
                and r["layout"]
                and not r["error_type"]
                and r["uncertain_step"] is None
                and (
                    (r["phase"] in ("search", "validation") and r["receipt"] in evidence)
                    or (r["yield_eligible"] and r["first"] and r["frozen"] and r["lock"] in locks)
                )
                and (not name.startswith("libero") or r["cross_edition_checked"])
            } - wins
            capabilities.append(
                dict(
                    profile=profile,
                    toolset=toolset,
                    program=program,
                    wins=len(wins),
                    failures=len(failures),
                    independent_teacher_layouts=len(independent_teacher),
                    ready=bool(wins and failures and independent_teacher),
                )
            )
        eligible = [c for c in capabilities if c["wins"]]
        paired = [c for c in eligible if c["failures"]]
        missing = []
        if not teachers.get(name) or (paired and not any(c["ready"] for c in paired)):
            missing.append("teacher_solve")
        if not eligible:
            missing.append("frozen_production_success")
        if not paired:
            missing.append("confirmed_public_failure")
        env, task = name.split("/", 1)
        target = tasks if name in pilots else additional
        target.append(
            dict(
                pilot=pilots.get(name),
                environment=env,
                task=task,
                ready=not missing,
                missing=missing,
                teacher_layouts=len(teachers.get(name, ())),
                capabilities=capabilities,
            )
        )
    return dict(
        schema="alpha_gym.readiness/v2",
        total=len(tasks),
        ready=sum(t["ready"] for t in tasks),
        tasks=tasks,
        additional=additional,
    )


def _paired_evidence(path, entry):
    """Replay the public routing and control laws without a simulator."""
    from ..datasets.verify import public_parameters
    from .decision_replay import replay

    public = path / "public"
    if not (public / "hardware.json").is_file() or entry["profile"] != "robot_rgbd":
        raise ValueError("Paired sensor evidence missing")
    route = replay(public, entry["environment"])
    if (entry["arm"] == "A") != (route is None):
        raise ValueError("Unexpected paired decision model")
    public_parameters(public, entry["environment"])
    if entry["success"]:
        final = list(rows(path / "private/effects.jsonl"))[-1]["native_metrics"]
        if not final["native_success"] or not all(
            final["training_task"][key] for key in ("initialization", "goal", "constraint", "process")
        ):
            raise ValueError("Missing native or independent success evidence")


def readiness(paths, *, teacher_roots=()):
    """Require a current production lock, a separate failure and private solve."""
    return _readiness(paths, teacher_roots, set())


def _readiness(paths, teacher_roots, accepted):
    records = []
    excluded: Counter[str] = Counter()
    for path in sorted(set(map(Path, paths))):
        meta = read(path / "metadata.json")
        row = meta["row"]
        if (
            meta.get("schema") != SCHEMA
            or meta.get("producer") != "agent"
            or (meta["phase"], row["role"])
            not in {
                ("search", "search"),
                ("validation", "validation"),
                ("collection", "pilot"),
                ("collection", "production"),
            }
        ):
            excluded[meta["phase"]] += 1
            continue
        entry, _ = _attempt(path)
        entry["task"] = _task(row)
        # The same Case can appear with a legacy ordinal or a v2 manifest ID.
        # Paired rows bind an independently registered intervention and seed.
        # Their native Franka case deliberately stays at historical replica 0.
        if not row.get("pair_id"):
            entry["case"] = digest(row["case"])
        if not entry["verified"] or not entry["public_only"] or not entry["qualified"]:
            excluded[entry["status"]] += 1
            continue
        if (path / "private/uncertain.json").exists() or any(
            r["result"].get("reason") == "tool_error" for r in rows(path / "public/receipts.jsonl")
        ):
            excluded["unconfirmed_execution"] += 1
            continue
        outcome = read(path / "result.json")
        entry.update(receipt=outcome["digest"], lock=outcome.get("freeze_digest"), evidence=[])
        if entry["phase"] == "collection":
            try:
                lock = read(path / "private/frozen.json")
                index = row.get("task_ref") or PILOTS.index((entry["environment"], row["case"]["task_id"]))
                if row.get("pair_id"):
                    from ..planning.paired import check_lock
                    from ..tasks import generate_pairs

                    check_lock(lock, generate_pairs(), index, entry["profile"], entry["arm"])
                    if (
                        entry["toolset"] != lock["toolset"]
                        or lock["resets"][row["id"]] != outcome["reset"]
                        or "controller_segments" not in outcome
                    ):
                        raise ValueError("Mismatched paired production evidence")
                elif (
                    lock["task"] != index
                    or lock["code"] != implementation(index)
                    or lock["toolset"] != entry["toolset"]
                    or len(lock["evidence"]) != 20
                ):
                    raise ValueError("Stale lock")
                entry["evidence"] = [trial["receipt"] for trial in lock["evidence"]]
            except (OSError, KeyError, ValueError, TypeError):
                excluded["stale_lock"] += 1
                continue
        if row.get("pair_id"):
            try:
                _paired_evidence(path, entry)
            except (OSError, KeyError, ValueError, TypeError, IndexError, StopIteration):
                excluded["unverified_paired_evidence"] += 1
                continue
        accepted.add(path.resolve())
        records.append(entry)
    _classify(records)
    return dict(_summarize(records, _teachers(teacher_roots)), excluded=dict(excluded))


def require_ready(paths, *, teacher_roots, evidence=()):
    """Fail closed for each actual program and toolset in a publication request.

    Supplementary search trials can establish a negative example. They cannot
    substitute production wins or a different frozen program for the supplied run.
    """
    selected = {Path(p).resolve() for p in paths}
    if not selected or not teacher_roots:
        raise ValueError("Publication requires production episodes and independent teacher evidence")
    extra = {
        Path(p).resolve()
        for p in evidence
        if read(Path(p) / "metadata.json")["phase"] in ("search", "validation")
    }
    accepted: set[Path] = set()
    report = _readiness(selected | extra, teacher_roots, accepted)
    approved = {
        (f"{t['environment']}/{t['task']}", c["profile"], c["toolset"], c["program"])
        for t in report["tasks"] + report["additional"]
        for c in t["capabilities"]
        if c["ready"]
    }
    locks: dict[tuple, str] = {}
    for path in selected:
        meta = read(path / "metadata.json")
        row = meta["row"]
        if (
            meta.get("schema") != SCHEMA
            or meta.get("producer") != "agent"
            or meta["phase"] != "collection"
            or row["role"] != "production"
        ):
            raise ValueError("Only frozen v2 production episodes may be published")
        result = read(path / "result.json")
        scope = (_task(row), meta["profile"], meta["toolset"], result["program"])
        lock = result.get("freeze_digest")
        if path not in accepted or scope not in approved or not lock or locks.setdefault(scope, lock) != lock:
            raise ValueError(f"Capability lacks matching release evidence for {scope[0]}")
