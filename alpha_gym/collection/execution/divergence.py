"""Evidence for simulator clock failures. Never convert a partial journal to a dataset."""

from __future__ import annotations

import hashlib

from ..util import digest, read, rows


def artifact_digest(folder):
    files = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError("Indirect clock failure artifact")
        if path.is_file() and path != folder / "failure.json":
            with path.open("rb") as stream:
                sha = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(block)
            files[path.relative_to(folder).as_posix()] = sha.hexdigest()
    return digest(files)


def failed_screen(folder, row, program, profile, toolset):
    """Count a lost trial against its program and the original registered reset.

    Qualification belongs to the reset. The failed trial can never count as a
    successful completion or be exported, even when the simulator reports success.
    """
    from ..datasets.verify import partial

    failure = read(folder / "failure.json")
    meta = read(folder / "metadata.json")
    audit = read(folder / "audit.json")
    pending = read(folder / "private/uncertain.json")
    if (
        row["role"] not in ("search", "validation")
        or row["track"] != "train"
        or meta["row"] != row
        or meta["producer"] != "agent"
        or meta["toolset"] != toolset
        or meta["phase"] != row["role"]
        or meta["profile"] != profile
        or failure["profile"] != profile
        or failure["phase"] != row["role"]
        or failure["case"] != row["id"]
        or failure["status"] != "error"
        or failure["error_type"] != "PhysicsClockError"
        or failure["success"] is not False
        or (folder / "result.json").exists()
        or failure["artifacts"] != artifact_digest(folder)
        or digest(read(folder / "public/program.json")) != program
        or not audit["safe"]
        or (row["case"]["env_id"].startswith("libero") and not audit.get("cross_edition_checked"))
    ):
        raise ValueError("Clock failure is not a verified screening loss")
    prefix = partial(folder)
    steps = prefix["confirmed"]
    commands = list(rows(folder / "private/dispatch.jsonl"))
    physical = [frame["physics_step"] for frame in rows(folder / "private/world.jsonl")]
    if (
        prefix["uncertain_step"] != steps
        or pending["step"] != steps
        or pending["current"] > pending["previous"]
        or len(physical) != steps + 1
        or physical[-1] != pending["previous"]
        or any(a >= b for a, b in zip(physical, physical[1:]))
        or len(commands) != steps + 1
        or commands[-1]["step"] != steps
        or commands[-1]["call_id"] != pending["call_id"]
    ):
        raise ValueError("Invalid failed control prefix")
    calls = list(rows(folder / "public/calls.jsonl"))
    return dict(
        case=row["id"],
        parent=row["parent_task"],
        robot=row["case"]["env_id"],
        group=row["scene_template"],
        layout=audit["fingerprint"],
        reset=audit["physical_digest"],
        success=False,
        qualified=True,
        failure=failure["error_type"],
        receipt=digest(failure),
        calls=len(calls),
        steps=steps,
        inferences=sum(c["caller"] == "provider" for c in calls),
        recovered=False,
    )
