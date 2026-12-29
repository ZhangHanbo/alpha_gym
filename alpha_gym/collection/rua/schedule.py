"""Turn the pinned benchmark inventory into bounded, auditable collection manifests.

This enumerates controllers. Only screening and native execution can admit a
trajectory. Scheduling never reads outcomes or generates a replacement seed.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..harness.contracts import PROFILES
from ..tasks.language import CORRECTIONS, SUFFIX
from ..tasks.restock import REFERENCE as RESTOCK
from ..tasks.service import REFERENCE as SERVICE
from ..tasks.upstream import ENVIRONMENTS, admission, references
from ..util import digest, file_hash, write
from .campaign import SCHEMA, Job
from .coverage import bindings


def _tasks(environments, extensions):
    for env in environments:
        for ref in references(env):
            yield ref, ref, "upstream"
            if extensions and ref in CORRECTIONS:
                yield ref, ref + SUFFIX, "corrected_instruction"
            if extensions:
                for long_ref in (SERVICE, RESTOCK):
                    if long_ref.partition("@")[0] == ref:
                        yield ref, long_ref, "long"


def _inspect(source, task, kind, requested, managed):
    gate = admission(source)
    controller, profiles = bindings(task)
    chosen = [p for p in requested if p in profiles]
    if not gate["training"]:
        reason = gate["restriction"]
    elif task in CORRECTIONS:
        reason = "instruction_goal_conflict"
    elif not controller:
        reason = "no_controller"
    elif not chosen:
        reason = "profile_unavailable"
    elif task.startswith("behavior_1k/") and managed is None:
        reason = "managed_runtime_required"
    else:
        reason = None
    return dict(
        source=source,
        kind=kind,
        controller=controller,
        available=profiles,
        unavailable=[p for p in requested if p not in profiles],
        selected=chosen if reason is None else [],
        skipped=reason,
    )


def _plans(records, size, managed, options):
    # Selection is independent of past success. Keep paired camera profiles
    # of each task together, even at a shard boundary.
    selected = sorted((t for t, row in records.items() if row["selected"]), key=digest)
    for offset in range(0, len(selected), size):
        name = f"campaign-{offset // size:04d}.json"
        jobs = []
        for task in selected[offset : offset + size]:
            record = records[task]
            record["campaign"] = name
            remote = managed if task.startswith("behavior_1k/") else None
            for profile in record["selected"]:
                job = Job(task, profile, **options, managed=remote)
                # Check the population boundary now. The campaign launcher
                # checks installed ABIs and the full requested batch interval.
                job.validate(0, (*ENVIRONMENTS, "host"))
                jobs.append(asdict(job))
        yield name, dict(schema=SCHEMA, jobs=jobs)


def schedule(
    output,
    *,
    environments=None,
    tasks=None,
    profile="robot_rgbd",
    extensions=False,
    tasks_per_plan=8,
    first_slot=0,
    batch_size=4,
    workers=1,
    teacher_attempts=3,
    managed=None,
):
    """Publish complete plans and an exclusion ledger together, without touching a simulator."""
    envs = ENVIRONMENTS if environments is None else tuple(environments)
    if not envs or len(set(envs)) != len(envs) or set(envs) - set(ENVIRONMENTS):
        raise ValueError("Expected distinct benchmark names")
    if profile not in (*PROFILES, "both"):
        raise ValueError("Unknown observation profile")
    if type(tasks_per_plan) is not int or tasks_per_plan < 1:
        raise ValueError("Expected a positive number of tasks per plan")
    if managed is not None:
        path = Path(managed).resolve(strict=True)
        if not path.is_file() or "behavior_1k" not in envs:
            raise ValueError("Expected a managed profile for BEHAVIOR")
        managed = str(path)
    requested = ["robot_rgbd", "benchmark_rgb"] if profile == "both" else [profile]
    selected = set(tasks or ())
    if tasks is not None and (not tasks or len(selected) != len(tasks)):
        raise ValueError("Expected a nonempty list of distinct tasks")
    records = {
        ref: _inspect(source, ref, kind, requested, managed)
        for source, ref, kind in _tasks(envs, extensions)
        if not selected or ref in selected
    }
    if missing := selected.difference(records):
        raise ValueError("Unknown or excluded tasks: " + ", ".join(sorted(missing)))
    options = dict(
        first_slot=first_slot, batch_size=batch_size, workers=workers, teacher_attempts=teacher_attempts
    )
    # Validate numeric flags even for a request with no eligible controller.
    Job("schedule", **options).validate_limits()
    root = Path(output).absolute()
    if root.is_symlink() or root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    plans = {}
    with tempfile.TemporaryDirectory(prefix=".schedule-", dir=root.parent) as scratch:
        stage = Path(scratch) / "plans"
        stage.mkdir(mode=0o700)
        for name, plan in _plans(records, tasks_per_plan, managed, options):
            write(stage / name, plan)
            plans[name] = dict(jobs=len(plan["jobs"]), sha256=file_hash(stage / name))
        counts = Counter(row["skipped"] or "scheduled" for row in records.values())
        total = sum(entry["jobs"] for entry in plans.values())
        summary = dict(
            requested=requested,
            upstream=sum(r["kind"] == "upstream" for r in records.values()),
            extensions=sum(r["kind"] != "upstream" for r in records.values()),
            counts=dict(counts),
            campaigns=len(plans),
            jobs=total,
            jobs_by_profile={p: sum(p in row["selected"] for row in records.values()) for p in requested},
            slots_per_batch=total * batch_size,
        )
        report = dict(
            schema="alpha_gym.rua.schedule/v1", summary=summary, plans=plans, tasks=records, options=options
        )
        write(stage / "schedule.json", dict(**report, sha256=digest(report)))
        if root.is_symlink() or root.exists():
            raise FileExistsError(root)
        os.rename(stage, root)
    return dict(**summary, schedule=str(root / "schedule.json"))
