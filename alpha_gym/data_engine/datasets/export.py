"""Host-side production of independent, profile-specific public releases."""

from __future__ import annotations

import shutil
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from ..failures import comparable, comparison, recoveries
from ..recording.segments import STREAM
from ..recording.trace import SCHEMA
from ..util import append, digest, read, rows, write
from . import decisions
from .splits import check_inventory, split_inventory
from .verify import quality, verify

VIEWS = (
    "agent_tool_call",
    "agent_recovery",
    "program",
    "skill_execution",
    "controller_segment",
    "policy",
    "preference",
    "feasibility",
    "perception",
)


def records(public, view, *, recoveries_at=()):
    public = Path(public)
    if view == "program":
        yield read(public / "program.json")
    elif view == "controller_segment":
        if (public / STREAM).is_file():
            yield from rows(public / STREAM)
    elif view == "policy":
        for action, obs in zip(rows(public / "actions.jsonl"), rows(public / "observations.jsonl")):
            yield dict(observation=obs, action=action)
    elif view in ("agent_tool_call", "agent_recovery"):
        for i, decision in enumerate(decisions(public)):
            if view == "agent_tool_call" or i in recoveries_at:
                yield decision
    else:
        receipts = {r["call_id"]: r for r in rows(public / "receipts.jsonl")}
        for call in rows(public / "calls.jsonl"):
            receipt = receipts[call["call_id"]]
            if view == "skill_execution" and call["parent_call_id"] is None:
                continue
            if view == "perception" and call["tool"] not in ("locate", "segment", "back_project"):
                continue
            yield dict(call=call, receipt=receipt)


def _copy(public, out):
    out.mkdir(parents=True)
    # Only verified, referenced artifacts. A prefix match could copy stray debug data.
    names = {
        "calls.jsonl",
        "receipts.jsonl",
        "actions.jsonl",
        "observations.jsonl",
        "tools.json",
        "program.json",
    }
    if (public / "decisions.jsonl").exists():
        names.add("decisions.jsonl")
    if (public / STREAM).is_file():
        names.add(STREAM)
    if (public / "decisions.jsonl").exists() and (public / "hardware.json").is_file():
        names.add("hardware.json")
    from ..recording.frames import STORE, frame_files

    for row in rows(public / "observations.jsonl"):
        ref = row["frame"]
        if ref["file"] == STORE:
            names.add(STORE + "/.zgroup")
            for name, chunk, _ in frame_files(ref):
                names.update([str(chunk), STORE + "/" + name + "/.zarray"])
        else:
            names.add(ref["file"])
    for row in rows(public / "receipts.jsonl"):
        if "model_io" in row["result"]:
            names.add(row["result"]["model_io"]["file"])
    if (public / "calibration.jsonl").is_file():
        names.add("calibration.jsonl")
        names.update(row["artifact"]["file"] for row in rows(public / "calibration.jsonl"))
    for name in names:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(public / name, out / name)


def _screen(episodes, profile, *, diagnostic, preference):
    """Consider every supplied attempt before selecting examples, including failures."""
    from ..tasks import split_conflicts

    claims = []
    candidates = []
    signatures = set()
    excluded_layouts = set()
    training_layouts = set()
    for folder in map(Path, episodes):
        result = verify(folder)
        if result["profile"] != profile:
            raise ValueError("Mixed observation contracts")
        meta = read(folder / "metadata.json")
        row = meta["row"]
        audit = read(folder / "audit.json")
        layout = audit["fingerprint"]
        claims.append(dict(row, physical_digest=audit["physical_digest"], fingerprint=layout))
        if row["role"] not in ("pilot", "production") or result["phase"] == "transfer":
            excluded_layouts.add(layout)
        elif result["phase"] == "collection":
            training_layouts.add(layout)
        if not diagnostic and result["phase"] == "collection":
            # Only validated paired records may share the parent Case and
            # the object layout. Their intervention and reset must be distinct.
            key = (
                digest(row["case"]),
                row.get("pair_id"),
                row.get("member"),
                result["program"] if preference else None,
            )
            if key in signatures:
                raise ValueError("Duplicate attempt in release")
            signatures.add(key)
            # The original numbered-pilot archives predate the cross-edition flag.
            if (
                row["case"]["env_id"].startswith("libero")
                and (meta.get("schema") == SCHEMA or "cross_edition_checked" in audit)
                and audit.get("cross_edition_checked") is not True
            ):
                raise ValueError("Unverified peer archives")
        candidates.append((folder, row, result))
    if not diagnostic and training_layouts & excluded_layouts:
        raise ValueError("Release overlaps a supplied search, validation or held-out layout")
    if split_conflicts(claims):
        raise ValueError("Conflicting training and held-out assignments")
    return candidates


def export(
    episodes,
    output,
    view,
    profile,
    *,
    diagnostic=False,
    publish=False,
    teacher_roots=(),
    evidence=(),
    split_paths=None,
):
    """No case identity, native metrics or private plan in the exported directory."""
    if view not in VIEWS:
        raise ValueError("Unknown training view")
    if diagnostic and publish:
        raise ValueError("Diagnostics cannot be published")
    if not publish and (teacher_roots or evidence):
        raise ValueError("Extra release evidence requires --publish")
    if diagnostic and split_paths is not None:
        raise ValueError("Split audit requires a production export")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    candidates = _screen(episodes, profile, diagnostic=diagnostic, preference=view == "preference")
    if publish:
        from ..evaluation.readiness import require_ready

        require_ready([p for p, _, _ in candidates], teacher_roots=teacher_roots, evidence=evidence)
    if any(output.resolve().is_relative_to(path.resolve()) for path, _, _ in candidates):
        raise ValueError("Refusing to write into an episode")
    inventory = split_inventory(split_paths) if split_paths is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as stage:
        pending = Path(stage) / "release"
        pending.mkdir()
        summary = _assemble(candidates, pending, view, profile, diagnostic, publish, inventory)
        pending.rename(output)
    return summary


def _assemble(candidates, output, view, profile, diagnostic, publish, inventory):
    tasks = set()
    checked_locks = set()
    included_layouts = set()
    groups = defaultdict(list)
    sources: dict[Path, str] = {}
    count = 0
    layouts: dict = {}
    roles = set()

    def include(public, role):
        if public not in sources:
            token = f"sample-{len(sources):06d}"
            _copy(public, output / token)
            sources[public] = token
            roles.add(role)
        return sources[public]

    for folder, row, result in candidates:
        branch = diagnostic and view == "preference" and result["phase"] == "branch"
        if (
            row["role"].startswith("test_")
            or row["role"] == "research_test"
            or result["phase"] == "transfer"
            or (not result["qualified"] and not branch)
        ):
            continue
        if not diagnostic and (
            row["role"] not in ("pilot", "production")
            or not result.get("public_only")
            or result["phase"] != "collection"
            or not result.get("freeze_digest")
        ):
            continue
        ok = result["success"] and quality(folder)
        recoveries_at = recoveries(folder, result) if ok and view == "agent_recovery" else set()
        if view == "agent_recovery" and not recoveries_at:
            continue
        if view == "preference" and result["success"] and not ok:
            continue
        if not ok and view not in ("preference", "perception", "feasibility"):
            continue
        layout = read(folder / "audit.json")["fingerprint"]
        if inventory is not None:
            if row.get("task_ref"):
                raise ValueError("Split inventory requires numbered pilot tasks")
            tasks.add(int(row["id"].split("-")[0]))
            included_layouts.add(layout)
            if result["freeze_digest"] not in checked_locks:
                lock = read(folder / "private/frozen.json")
                if any(inventory.get(t["case"]) != t["layout"] for t in lock["evidence"]):
                    raise ValueError("Split inventory disagrees with frozen evidence")
                checked_locks.add(result["freeze_digest"])
        if not diagnostic and view != "preference":
            siblings = layouts.setdefault(layout, [])
            if siblings:
                first, reset = siblings[0]
                if (
                    len(siblings) != 1
                    or not row.get("pair_id")
                    or row["pair_id"] != first.get("pair_id")
                    or {row["member"], first["member"]} != {"A", "B"}
                    or result["reset"] == reset
                ):
                    raise ValueError("Duplicate physical layout in release")
            siblings.append((row, result["reset"]))
        public = folder / "public"
        if view == "preference":
            sequence = comparison(folder, result)
            if sequence:
                groups[sequence[0][0]].append((ok, public, sequence, row["role"]))
            continue
        for record in records(public, view, recoveries_at=recoveries_at):
            append(output / "samples.jsonl", dict(assets=include(public, row["role"]), **record))
            count += 1
    for candidates in groups.values():
        for left, right in combinations(candidates, 2):
            if left[0] != right[0] and comparable(left[2], right[2]):
                winner, loser = (left, right) if left[0] else (right, left)
                chosen = include(winner[1], winner[3])
                rejected = include(loser[1], loser[3])
                append(output / "samples.jsonl", dict(chosen=chosen, rejected=rejected))
                count += 1
    summary = dict(
        schema="alpha_gym.tamp.export/v1",
        profile=profile,
        view=view,
        diagnostic=diagnostic,
        published=publish,
        audit_scope="exact_splits" if inventory is not None else "supplied_roots_only",
        paired_study_eligible=False,
        roles=sorted(roles),
        episodes=len(sources),
        samples=count,
    )
    if inventory is not None:
        summary["split_inventory_digest"] = check_inventory(inventory, tasks, included_layouts)
    (output / "samples.jsonl").touch()
    write(output / "manifest.json", summary)
    return summary
