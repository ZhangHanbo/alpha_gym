"""Freeze one public policy once, before any paired production access."""

from __future__ import annotations

import ast
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from ..engine import DataEngine, _check_evidence
from ..execution.isolation import TRANSIENT, isolated, separate_process
from ..execution.pair_teacher import _identity
from ..harness.contracts import PROFILES
from ..planning.backtracking import implementation, load_frozen
from ..tasks import generate_cases, registered, validate_manifest
from ..tasks.language import require_consistent
from ..util import digest, read, write


@contextmanager
def exclusive(path):
    """An OS lock survives neither a kill nor a reboot. Never decide a lease expired by wall time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate_bundle(path, ref, profile):
    """Check the winning search and validation trials on disk, not just a filename or score."""
    parent = Path(path).parent
    bundle = read(path)
    checksum = bundle.pop("sha256")
    manifest = validate_manifest(read(parent / "manifest.json"))
    if (
        checksum != digest(bundle)
        or bundle["schema"] != "alpha_gym.bundle/v2"
        or bundle["profile"] != profile
        or ref not in bundle["locks"]
        or bundle["manifest"] != manifest["sha256"]
    ):
        raise ValueError("Frozen bundle does not match the task, profile or manifest")
    lock = parent / digest(ref) / "frozen.json"
    frozen = load_frozen(lock, ref, profile)
    if digest(frozen) != bundle["locks"][ref]:
        raise ValueError("Program digest differs from frozen bundle")
    if frozen.get("approved"):
        approval = read(parent / "qualification.json")
        if (
            approval.pop("sha256") != frozen["approved"]
            or digest(approval) != frozen["approved"]
            or approval["manifest_sha256"] != manifest["sha256"]
            or approval["conflicts"]
        ):
            raise ValueError("Qualification changed since freeze")
    from .alignment import project

    # Check context fields, control ownership and observations on successful
    # screening traces before reserving or executing a production slot.
    _check_evidence(lock.parent, frozen, {r["id"]: r for r in manifest["records"]}, check_success=project)
    return lock, frozen


def _source(ref):
    """Pin the training logic and private witnesses as well as the public lock."""
    base = Path(__file__).resolve().parents[1]
    files = [
        *(base / "planning" / name for name in ("goals.py", "bddl_bindings.py", "handoffs.py")),
        *(
            base / "tasks" / name
            for name in ("production.py", "manifest.py", "protection.py", "qualification.py")
        ),
        *(base / "recording").glob("*.py"),
        *(
            base / "rua" / name
            for name in (
                "teacher.py",
                "context.py",
                "alignment.py",
                "schema.py",
                "archive.py",
                "codec.py",
                "qualification.py",
                "slots.py",
                "release.py",
                "pipeline.py",
                "setup.py",
            )
        ),
    ]
    return digest(
        [
            _identity(ref),
            implementation(ref),
            {str(p.relative_to(base)): ast.dump(ast.parse(p.read_text(encoding="utf8"))) for p in files},
        ]
    )


def _prepare(root, ref, profile, workers, branches, managed, source):
    """Resume the same qualified cohort and each sealed trial, even after a native process exit."""
    p = root / "preparation"
    p.mkdir(parents=True, exist_ok=True)
    completed = sorted(p.glob("*/search/bundle.json"))
    if len(completed) > 1:
        raise ValueError("Ambiguous screening runs")
    if completed:
        return completed[0]
    task = registered(ref)
    manifest = generate_cases([task], scenes_per_task=28)
    stage = dict(manifest=manifest["sha256"], source=source, profile=profile, branches=branches)
    run = p / digest(stage)
    toolset = "skills"
    if ref == "behavior_1k/turning_on_radio":
        toolset = "r1pro_toggle" if profile == "robot_rgbd" else "r1pro_stereo"
    engine = DataEngine(
        dict(root=run, profile=profile, workers=workers, branches=branches, managed=managed, toolset=toolset)
    )
    if task["origin"] != "native":
        from .qualification import qualify_curriculum

        approval = run / "qualification_report.json"
        if approval.exists():
            previous = read(approval)
            if (
                previous["shortfalls"]
                and not previous["conflicts"]
                and any(item.get("error_type") in TRANSIENT for item in previous["records"])
            ):
                # Keep the exact failed report. Only a fresh reset and a
                # repeated native replay can qualify a replacement.
                approval.rename(run / f"interrupted-{digest(previous)}.json")
        if not approval.exists():
            # An interrupted pilot is never an approval. Preserve its journal and start afresh.
            pilots = run / "qualification_teacher"
            if pilots.exists():
                pilots.rename(run / f"prior-pilots-{len(list(run.glob('prior-pilots-*')))}")
            if separate_process(task["environment"]):
                isolated(qualify_curriculum, engine, manifest, run)
            else:
                qualify_curriculum(engine, manifest, run)
        engine.qualification = read(approval)
        if engine.qualification["shortfalls"] or engine.qualification["conflicts"]:
            raise RuntimeError(f"Invalid qualification cohort. Inspect {approval}")
    path = engine.search(manifest, resume=True)
    outcome = read(path / "search.json")["results"][ref]
    if outcome["status"] != "frozen":
        raise RuntimeError(
            f"Screening failed for {ref} in {path}: {outcome.get('reason', outcome['status'])}"
        )
    return engine.freeze(path)


def prepare(root, ref, *, profile="robot_rgbd", workers=1, branches=2, bundle=None, k=1, managed=None):
    """A run can grow by index range. It cannot change tasks, code, observation contract or teacher budget."""
    task = registered(ref)
    require_consistent(ref)
    if (
        profile not in PROFILES
        or type(k) is not int
        or not 1 <= k <= 3
        or type(branches) is not int
        or not 1 <= branches <= 8
        or type(workers) is not int
        or workers < 1
        or ref.endswith("@paired")
        or task["environment"] == "dual_franka"
    ):
        raise ValueError("Invalid task, worker count, branch or teacher budget")
    if task["environment"] == "behavior_1k" and (workers != 1 or not managed):
        raise ValueError("A BEHAVIOR run needs one worker and a managed simulator profile")
    if task["environment"] == "behavior_1k" and ref != "behavior_1k/turning_on_radio":
        raise ValueError("No registered BEHAVIOR controller for this task and sensor profile")
    root = Path(root).resolve()
    spec = dict(
        schema="alpha_gym.rua.run/v1",
        task=ref,
        profile=profile,
        k=k,
        source=_source(ref),
        task_sha256=digest(task),
    )
    with exclusive(root / ".locks/prepare"):
        saved = root / "run.json"
        old = read(saved) if saved.exists() else None
        if old is not None:
            if any(old["spec"][key] != v for key, v in spec.items()) or digest(old["spec"]) != old["sha256"]:
                raise ValueError("Run settings or implementation changed. Choose a new output root")
            if bundle is None:
                bundle = root / old["spec"]["bundle"]
        if bundle is None:
            bundle = _prepare(root, ref, profile, workers, branches, managed, spec["source"])
        bundle = Path(bundle).resolve()
        lock, frozen = validate_bundle(bundle, ref, profile)
        spec.update(bundle=os.path.relpath(bundle, root), freeze=digest(frozen))
        record = dict(spec=spec, sha256=digest(spec))
        if old is None:
            write(saved, record)
        elif old != record:
            raise ValueError("Refusing to mix frozen runs")
        return dict(**spec, root=root, lock=lock, managed=managed, identity=record["sha256"])
