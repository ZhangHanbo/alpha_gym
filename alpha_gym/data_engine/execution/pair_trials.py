"""A preregistered five-arm run. Each simulator process owns one trial at a time."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from alpha_gym.simulations.pool.threads import configure_worker

from ..cases import validate
from ..datasets.verify import quality, verify
from ..evaluation.metrics import _teacher_status
from ..planning.backtracking import implementation
from ..planning.paired import LOCK, SPLITS, TARGETS, check_lock, fixed_winner, public_programs, qualified
from ..privileged.evaluate import evaluate_teacher
from ..tasks import generate_pairs
from ..util import digest, read, write
from ..verification.teacher import replay_teacher
from .host import attempt


def publish(path, data):
    from ..engine import _publish

    if not path.exists():
        _publish(path, data)
    if digest(read(path)) != digest(data):
        raise ValueError(f"Cannot change a registered run: {path}")


def _teacher(job):
    row, path, reset = job
    evidence = path / "private/teacher"
    if not path.exists():
        evaluate_teacher(validate(row), k=3, row=row, directory=path)
    status = _teacher_status(evidence, read(evidence / "evaluation.json"))
    if status == "solved" and replay_teacher(row, reset, path):
        proposal = read(evidence / "plan.json")
        return dict(
            case=row["id"],
            effect=proposal["refinement"][0]["effect"],
            physical_digest=reset,
            plan=digest(proposal),
            member=row["member"],
        )
    return None


def _run(job):
    row, path, arm, program, lock, reset, profile = job
    if path.exists():
        meta = read(path / "metadata.json")
        if meta["row"] != row or meta.get("arm") != arm or meta["profile"] != profile:
            raise ValueError("Resume identity mismatch")
        if not (path / "result.json").exists():
            return dict(case=row["id"], arm=arm, status="incomplete", success=False)
        result = verify(path)
        if (
            result["reset"] != reset
            or result["program"] != digest(program)
            or (lock and result["freeze_digest"] != digest(read(lock)))
        ):
            raise ValueError("A prior rollout has a different program, lock or initial state")
    else:
        result = attempt(
            row,
            path,
            arm=arm,
            phase=row["role"],
            profile=profile,
            frozen=None if lock else program,
            lock=lock,
            expected_reset=reset,
        )
    print(
        row["role"],
        row["id"],
        arm,
        result.get("status"),
        result.get("success"),
        result.get("steps"),
        result.get("reason", ""),
        flush=True,
    )
    return dict(case=row["id"], arm=arm, status=result["status"], success=result.get("success", False))


def _evidence(row, path, reset, program, arm, profile):
    result = verify(path)
    meta = read(path / "metadata.json")
    audit = read(path / "audit.json")
    if (
        not result["public_only"]
        or not result["qualified"]
        or result["freeze_digest"]
        or result["reset"] != reset
        or result["phase"] != row["role"]
        or meta["row"] != row
        or meta.get("arm") != arm
        or result["profile"] != profile
        or meta["toolset"] != "skills"
        or result["program"] != digest(program)
        or not audit.get("cross_edition_checked", True)
        or "controller_segments" not in result
    ):
        raise ValueError("Changed development evidence")
    return dict(
        case=row["id"],
        receipt=result["digest"],
        reset=reset,
        layout=audit["fingerprint"],
        qualified=True,
        success=bool(result["success"] and quality(path)),
        steps=result["steps"],
    )


def _freeze(base, schedule, rows, programs, resets, profile, approval):
    dev = [r for r in rows if r["role"] in SPLITS[:2]]
    evidence = {
        key: [
            _evidence(r, base / r["role"] / key / r["id"], resets[r["id"]], program, key, profile)
            for r in dev
        ]
        for key, program in programs.items()
    }
    ranking = {
        key: dict(
            n=len(evidence[key][8:]),
            wins=sum(v["success"] for v in evidence[key][8:]),
            steps=sum(v["steps"] for v in evidence[key][8:]),
        )
        for key in ("B0", "B1")
    }
    locks = {}
    for arm in "ABCD":
        name = fixed_winner(ranking) if arm == "B" else arm
        trial = programs[name]
        lock = dict(
            schema=LOCK,
            arm=arm,
            code=schedule["code"],
            task=schedule["task"],
            program=trial,
            manifest=schedule["manifest"],
            approved=approval,
            targets=TARGETS,
            candidate=name,
            effect=trial["goal"],
            toolset="skills",
            ranking=ranking,
            evidence=evidence[name],
            resets={r["id"]: resets[r["id"]] for r in rows if r["role"] in SPLITS[2:]},
        )
        lock["digest"] = digest(lock)
        check_lock(lock, generate_pairs(), schedule["task"], profile, arm)
        publish(base / "locks" / (arm + ".json"), lock)
        locks[arm] = lock
    publish(base / "locks/bundle.json", {k: v["digest"] for k, v in locks.items()})
    return locks


def compare_programs(
    manifest,
    output,
    environment,
    qualification,
    *,
    workers=1,
    profile="robot_rgbd",
    stage="all",
    teachers=None,
):
    """Run the current simulator family in its own Python installation.

    Re-entering the same run validates sealed data, never resends a failed action.
    Diagnostic teacher runs are private. No branch or evaluation state can
    become a candidate program input.
    """
    if environment not in {"dual_franka", "libero_classic"} or workers < 1:
        raise ValueError("Expected a paired environment and positive worker count")
    if profile != "robot_rgbd" or stage not in {"all", "develop", "evaluate"}:
        raise ValueError("Paired comparison requires robot_rgbd and a valid phase")
    if isinstance(qualification, (str, Path)):
        qualification = read(qualification)
    resets = qualified(manifest, qualification)
    root = Path(output)
    publish(root / "manifest.json", manifest)
    base = root / environment
    rows = [r for r in manifest["records"] if r["case"]["env_id"] == environment]
    ref = rows[0]["task_ref"]
    schedule = dict(
        schema="alpha_gym.paired.run/v1",
        task=ref,
        manifest=manifest["sha256"],
        qualification=qualification["sha256"],
        code=implementation(ref),
        profile=profile,
        targets=TARGETS,
        development=["A", "B0", "B1", "C", "D"],
        evaluation=list("ABCDE"),
    )
    publish(base / "schedule.json", schedule)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
    ) as pool:
        if stage != "evaluate":
            teacher_root = Path(teachers) if teachers else base / "teachers"
            discovery = list(
                pool.map(
                    _teacher,
                    [(r, teacher_root / r["id"], resets[r["id"]]) for r in rows if r["role"] == "search"],
                )
            )
            good = [t for t in discovery if t]
            if {t["member"] for t in good} != {"A", "B"} or len({t["effect"] for t in good}) != 1:
                raise ValueError("Both conditions require independent physical teacher evidence")
            programs = public_programs(environment, profile, good[0]["effect"])
            publish(base / "discovery.json", dict(teachers=discovery, programs=programs))
            for role in SPLITS[:2]:
                jobs = [
                    (r, base / role / key / r["id"], key, program, None, resets[r["id"]], profile)
                    for r in rows
                    if r["role"] == role
                    for key, program in programs.items()
                ]
                results = list(pool.map(_run, jobs))
                write(base / "reports" / (role + ".json"), results)
                if any(t["status"] in ("error", "incomplete") for t in results):
                    raise ValueError("Development errors retained. No freeze.")
            locks = _freeze(
                base, schedule, rows, programs, resets, profile, digest([qualification["sha256"], discovery])
            )
            if stage == "develop":
                return base
        else:
            locks = {key: read(base / "locks" / (key + ".json")) for key in "ABCD"}
        # Reject a mixed or stale bundle before the first public reservation.
        from .pair_teacher import _bundle

        _bundle(base, manifest, schedule, resets, read(base / "discovery.json"))
        for role in SPLITS[2:]:
            jobs = [
                (
                    r,
                    base / role / key / r["id"],
                    key,
                    lock["program"],
                    base / "locks" / (key + ".json"),
                    resets[r["id"]],
                    profile,
                )
                for r in rows
                if r["role"] == role
                for key, lock in locks.items()
            ]
            results = list(pool.map(_run, jobs))
            write(base / "reports" / (role + ".json"), results)
    return base
