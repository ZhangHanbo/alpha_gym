"""Private arm E. Import discovery exactly once and evaluate held-out rows only after freeze."""

from __future__ import annotations

import argparse
import ast
import os
import shutil
from pathlib import Path

from alpha_gym import make_env

from ..engine import _publish
from ..evaluation.metrics import _teacher_status
from ..planning.backtracking import implementation
from ..planning.paired import SPLITS, TARGETS, check_lock, qualified
from ..privileged.evaluate import _evaluate
from ..tasks.pairs import validate_pair
from ..util import digest, file_hash, read
from ..verification.teacher import replay_teacher
from .pair_trials import publish


def _identity(ref):
    """Bind private planning and dynamics separately from the frozen public programs."""
    base = Path(__file__).resolve().parents[1]
    files = [
        *base.glob("privileged/*.py"),
        *(base / "planning" / name for name in ("tamp.py", "symbolic.py")),
        Path(__file__),
    ]
    return digest([implementation(ref), {p.name: ast.dump(ast.parse(p.read_text())) for p in files}])


def _bundle(base, manifest, schedule, resets, discovery):
    """Require an intact four-way public freeze bound to this schedule and discovery."""
    ref = schedule["task"]
    independent = {
        r["id"]: resets[r["id"]]
        for r in manifest["records"]
        if r["task_ref"] == ref and r["role"] in SPLITS[2:]
    }
    bundle = read(base / "locks/bundle.json")
    approval = digest([schedule["qualification"], discovery["teachers"]])
    if set(bundle) != set("ABCD"):
        raise ValueError("Missing public comparison arm")
    for arm in "ABCD":
        lock = read(base / "locks" / f"{arm}.json")
        check_lock(lock, manifest, ref, "robot_rgbd", arm)
        if (
            lock["digest"] != bundle[arm]
            or lock["approved"] != approval
            or lock["resets"] != independent
            or any(t["reset"] != resets[t["case"]] for t in lock["evidence"])
        ):
            raise ValueError("Mismatch between teacher and frozen public schedule")
    return digest(bundle)


def _files(root):
    return {str(path.relative_to(root)): file_hash(path) for path in root.rglob("*") if path.is_file()}


def _verify(root, row, reset, k):
    evaluation = read(root / "evaluation.json")
    status = _teacher_status(root, evaluation)
    if (
        status == "invalid"
        or evaluation["k"] != k
        or any(trial["reset"] != reset for trial in evaluation["trials"])
    ):
        raise ValueError("Malformed teacher trial or incorrect reset")
    if status in ("solved", "failed", "no_witness") or (root / "plan.json").exists():
        plan = read(root / "plan.json")
        if (
            plan["row"] != row
            or plan["case"] != row["case"]
            or plan["reset"]["physical_digest"] != reset
            or not plan["reset"]["safe"]
            or not plan["reset"].get("cross_edition_checked", True)
            or [t["witness"] for t in evaluation["trials"]]
            != [t["witness"] for t in plan["refinement"]][: evaluation["attempted"]]
        ):
            raise ValueError("Unregistered teacher plan or trial sequence")
    return dict(
        case=row["id"],
        arm="E",
        status=status,
        success=status == "solved",
        attempted=evaluation["attempted"],
        steps=sum(t["steps"] for t in evaluation["trials"]),
    )


def _run(job):
    base, row, reset, protocol, bundle, source, discovery = job
    case = validate_pair(row)
    role = row["role"]
    path = base / role / "E" / row["id"]
    private = path / "private"
    root = private / "teacher"
    k = protocol["attempts"][role]
    if role in SPLITS[2:] and (not bundle or k != 1):
        raise ValueError("The private held-out comparison requires a freeze and one attempt")
    claim = dict(
        protocol=digest(protocol),
        bundle=bundle,
        case=row["id"],
        role=role,
        reset=reset,
        arm="E",
        k=k,
    )
    if not path.exists():
        # Exclusive reservation precedes every simulator allocation. A crash, timeout
        # or a failed outcome cannot be retried by simply rerunning the command.
        path.mkdir(parents=True, exist_ok=False)
        _publish(private / "claim.json", claim)
        if role == "search":
            shutil.copytree(source / row["id"] / "private/teacher", root)
            status = _verify(root, row, reset, k)
            if status["success"]:
                if not discovery or (
                    discovery["case"] != row["id"]
                    or discovery["physical_digest"] != reset
                    or discovery["plan"] != digest(read(root / "plan.json"))
                    or not replay_teacher(row, reset, path)
                ):
                    raise ValueError("Search evidence was not independently reproduced")
            elif discovery:
                raise ValueError("Unexpected failed search result")
        else:
            _evaluate(case, row, k, path, make_env, expected_reset=reset)
        summary = _verify(root, row, reset, k)
        _publish(private / "seal.json", dict(claim=claim, files=_files(root), summary=summary))
    elif read(private / "claim.json") != claim:
        raise ValueError("Teacher reservation mismatch")
    elif not (private / "seal.json").exists():
        return dict(case=row["id"], arm="E", status="incomplete", success=False)
    else:
        summary = _verify(root, row, reset, k)
        if read(private / "seal.json") != dict(claim=claim, files=_files(root), summary=summary):
            raise ValueError("Sealed teacher evidence changed")
    print(role, row["id"], summary["status"], summary["steps"], flush=True)
    return summary


def run(output, environment, *, stage, source=None, workers=1):
    """Run one simulator family in its own interpreter. No public outputs are written."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from alpha_gym.simulations.pool.threads import configure_worker

    if (
        stage not in ("develop", "evaluate")
        or environment not in ("dual_franka", "libero_classic")
        or workers < 1
        or os.environ.get("ALPHA_GYM_PDDLSTREAM_ROOT")
    ):
        raise ValueError("Expected a paired stage, environment, positive worker count and native solver")
    output = Path(output)
    manifest = read(output / "manifest.json")
    checks = read(output / "qualification/qualification.json")
    resets = qualified(manifest, checks)
    rows = [r for r in manifest["records"] if r["case"]["env_id"] == environment]
    ref = rows[0]["task_ref"]
    base = output / environment
    schedule = read(base / "schedule.json")
    discovery = read(base / "discovery.json")
    if (
        schedule["manifest"] != manifest["sha256"]
        or schedule["qualification"] != checks["sha256"]
        or schedule["code"] != implementation(ref)
        or schedule["profile"] != "robot_rgbd"
        or schedule["targets"] != TARGETS
        or schedule["task"] != ref
        or schedule["evaluation"] != list("ABCDE")
    ):
        raise ValueError("Changed registered schedule")
    protocol = dict(
        schema="alpha_gym.paired.teacher/v1",
        schedule=digest(schedule),
        discovery=digest(discovery),
        implementation=_identity(ref),
        attempts=dict(search=3, validation=3, production=1, test_scene=1),
    )
    identity = base / "teacher_protocol.json"
    bundle = None
    if stage == "evaluate":
        bundle = _bundle(base, manifest, schedule, resets, discovery)
        if read(identity) != protocol:
            raise ValueError("Teacher implementation changed after development")
    else:
        source = Path(source) if source else base / "teachers"
        publish(identity, protocol)
    teachers = {r["id"]: t for r, t in zip(rows[:8], discovery["teachers"], strict=True)}
    reports = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
    ) as pool:
        for role in SPLITS[:2] if stage == "develop" else SPLITS[2:]:
            jobs = [
                (base, r, resets[r["id"]], protocol, bundle, source, teachers.get(r["id"]))
                for r in rows
                if r["role"] == role
            ]
            report = list(pool.map(_run, jobs))
            if _identity(ref) != protocol["implementation"]:
                raise ValueError("Teacher implementation changed during evaluation")
            publish(base / "reports" / f"{role}-E.json", report)
            reports.extend(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("environment", choices=("dual_franka", "libero_classic"))
    parser.add_argument("--stage", required=True, choices=("develop", "evaluate"))
    parser.add_argument("--source", type=Path, help="Directory of original discovery journals")
    parser.add_argument("--workers", type=int, default=1)
    results = run(**vars(parser.parse_args()))
    print(f"Teacher solved {sum(r['success'] for r in results)}/{len(results)}")
    return int(any(r["status"] not in ("solved", "failed", "no_witness") for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
