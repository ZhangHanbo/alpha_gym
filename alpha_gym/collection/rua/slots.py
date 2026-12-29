"""One resumable production slot. A retry always means a fresh, identical simulator reset."""

from __future__ import annotations

import errno
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from ..datasets.verify import quality, verify
from ..execution.host import attempt
from ..execution.isolation import TRANSIENT
from ..recording.space import check_space
from ..tasks.production import production_row
from ..util import digest, read, write
from .setup import exclusive
from .teacher import pair_teacher, verify_pair


@contextmanager
def _acquiring(path):
    """Keep a capacity interruption for diagnosis without exhausting attempt limits."""
    check_space(path.parent)
    try:
        yield
    except OSError as exc:
        if exc.errno == errno.ENOSPC and path.is_dir():
            path.rename(path.with_name(f".capacity-{path.name}-{uuid4().hex}"))
        raise


def _public(path, run, row):
    if not path.exists():
        with _acquiring(path):
            attempt(row, path, profile=run["profile"], lock=run["lock"], managed=run["managed"])
    if (path / "result.json").is_file():
        result = verify(path)
        if (
            result["freeze_digest"] != run["freeze"]
            or result["profile"] != run["profile"]
            or result["phase"] != "collection"
            or not result["public_only"]
            or read(path / "metadata.json")["row"] != row
        ):
            raise ValueError("Public attempt does not belong to this run")
        return dict(
            status=result["status"],
            digest=result["digest"],
            reset=result["reset"],
            fingerprint=read(path / "audit.json")["fingerprint"],
            steps=result["steps"],
            decisions=result["decisions"],
            qualified=result["qualified"],
            success=result["success"],
            accepted=result["success"] and result["qualified"] and quality(path),
        )
    if (path / "failure.json").is_file():
        failure = read(path / "failure.json")
        if (
            failure["case"] != row["id"]
            or failure["profile"] != run["profile"]
            or failure["phase"] != "collection"
        ):
            raise ValueError("Failure record does not match the production row")
        if failure.get("status") == "reset_exhausted":
            from ..tasks.kitchen_screen import production_receipt

            receipt = production_receipt(path, row, run["profile"])
            return dict(status="reset_exhausted", digest=receipt["receipt"])
        if failure["error_type"] == "PhysicsClockError":
            from ..execution.divergence import artifact_digest

            if failure["artifacts"] != artifact_digest(path):
                raise ValueError("Clock failure journal changed")
        if failure["error_type"] == "TrainingLayoutError" and row["task_ref"].endswith("@restock"):
            return dict(status="layout_rejected", digest=digest(failure))
        return dict(status="error", error_type=failure["error_type"], digest=digest(failure))
    return dict(status="interrupted")


def _expert(path, public, run):
    if not path.exists():
        with _acquiring(path):
            pair_teacher(public, path, k=run["k"], managed=run["managed"])
    if not (path / "pair.json").is_file():
        return dict(status="interrupted")
    witness = verify_pair(public, path, k=run["k"])
    result = read(path / "private/teacher/evaluation.json")
    return dict(
        status=witness["status"],
        steps=witness["steps"],
        training_steps=result["trials"][-1]["steps"] if witness["success"] else 0,
        first_success=bool(result["trials"] and result["trials"][0]["success"]),
        success=witness["success"],
        error_type=result.get("error_type"),
        trials=witness["attempted"],
        digest=read(path / "pair.json")["sha256"],
    )


def _retryable(record):
    return record["status"] in ("interrupted", "uncertain_step") or record.get("error_type") in TRANSIENT


def _collect(folder, run, row, retries):
    public = []
    private = []
    for n in range(retries + 1):
        path = folder / f"rollout-{n}"
        result = _public(path, run, row)
        public.append(result)
        if not _retryable(result):
            break
    if result.get("qualified"):
        for n in range(retries + 1):
            witness = _expert(folder / f"expert-{n}", path, run)
            private.append(witness)
            if not _retryable(witness):
                break
    return dict(identity=run["identity"], row=row, public=public, private=private)


def _verified(folder, run, row):
    record = read(folder / "completed.json")
    if (
        record.pop("sha256") != digest(record)
        or record["identity"] != run["identity"]
        or record["row"] != row
    ):
        raise ValueError("Slot seal does not match the run")
    if not record["public"]:
        raise ValueError("Missing public attempt")
    for n, expected in enumerate(record["public"]):
        path = folder / f"rollout-{n}"
        if not path.is_dir() or _public(path, run, row) != expected:
            raise ValueError("Public receipt changed after completion")
    for n, expected in enumerate(record["private"]):
        teacher = folder / f"expert-{n}"
        if not teacher.is_dir() or _expert(teacher, path, run) != expected:
            raise ValueError("Private receipt changed after completion")
    return record


def _summary(folder, record):
    attempts = record["public"]
    public = attempts[-1]
    private = record["private"]
    teacher = private[-1] if private else {}
    return dict(
        case=record["row"]["id"],
        slot=folder.name,
        digest=digest(record),
        rollout=f"rollout-{len(attempts) - 1}",
        expert=f"expert-{len(private) - 1}" if private else None,
        reset=public.get("reset"),
        fingerprint=public.get("fingerprint"),
        status=public["status"],
        teacher_status=teacher.get("status", "not_run"),
        infrastructure=bool(
            public["status"] in ("error", "interrupted", "uncertain_step")
            or teacher.get("status") in ("error", "interrupted", "uncertain_step")
        ),
        retries=len(attempts) - 1 + max(0, len(private) - 1),
        first_success=attempts[0].get("success", False),
        success=public.get("success", False),
        accepted=public.get("accepted", False),
        steps=public.get("steps", 0),
        decisions=public.get("decisions", 0),
        teacher_steps=teacher.get("steps", 0),
        teacher_training_steps=teacher.get("training_steps", 0),
        teacher_first_success=teacher.get("first_success", False),
        teacher_success=teacher.get("success", False),
    )


def collect_slot(run, index, retries):
    """Exclusive acquisition happens before consulting any prior files or allocating a simulator."""
    folder = Path(run["root"]) / "slots" / f"{index:09d}"
    row = production_row(run["task"], index)
    with exclusive(folder / ".lease"):
        if (folder / "completed.json").exists():
            record = _verified(folder, run, row)
            return dict(_summary(folder, record), resumed=True)
        check_space(folder)
        claim = dict(identity=run["identity"], row=row, retries=retries)
        reservation = folder / "claim.json"
        if reservation.exists():
            if read(reservation) != claim:
                raise ValueError("Cannot resume a different reservation")
        else:
            if set(folder.iterdir()) != {folder / ".lease"}:
                raise ValueError("Unclaimed production files")
            write(reservation, claim)
        record = _collect(folder, run, row, retries)
        write(folder / "completed.json", dict(**record, sha256=digest(record)))
        return dict(_summary(folder, record), resumed=False)
