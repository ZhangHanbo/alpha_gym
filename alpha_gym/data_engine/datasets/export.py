"""Host-side production of independent, profile-specific public releases."""

from __future__ import annotations

import shutil
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from ..util import append, digest, read, rows, write
from . import decisions
from .splits import check_inventory, split_inventory
from .verify import quality, verify

VIEWS = (
    "agent_tool_call",
    "agent_recovery",
    "program",
    "skill_execution",
    "policy",
    "preference",
    "feasibility",
    "perception",
)


def records(public, view):
    public = Path(public)
    if view == "program":
        yield read(public / "program.json")
    elif view == "policy":
        for action, obs in zip(rows(public / "actions.jsonl"), rows(public / "observations.jsonl")):
            yield dict(observation=obs, action=action)
    elif view in ("agent_tool_call", "agent_recovery"):
        for decision in decisions(public):
            history = decision["history"]
            if view == "agent_tool_call" or (
                history and history[-1]["receipt"]["status"] in ("uncertain", "failed", "refused")
            ):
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
    names.update(row["frame"]["file"] for row in rows(public / "observations.jsonl"))
    for row in rows(public / "receipts.jsonl"):
        if "model_io" in row["result"]:
            names.add(row["result"]["model_io"]["file"])
    if (public / "calibration.jsonl").is_file():
        names.add("calibration.jsonl")
        names.update(row["artifact"]["file"] for row in rows(public / "calibration.jsonl"))
    for name in names:
        shutil.copyfile(public / name, out / name)


def export(episodes, output, view, profile, *, diagnostic=False, split_paths=None):
    """No case identity, native metrics or private plan in the exported directory."""
    if view not in VIEWS:
        raise ValueError("Unknown training view")
    if diagnostic and split_paths is not None:
        raise ValueError("Split audit requires a production export")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as stage:
        pending = Path(stage) / "release"
        pending.mkdir()
        inventory = split_inventory(split_paths) if split_paths is not None else None
        summary = _assemble(episodes, pending, view, profile, diagnostic, inventory)
        pending.rename(output)
    return summary


def _assemble(episodes, output, view, profile, diagnostic, inventory):
    groups = defaultdict(list)
    count = 0
    manifest: list = []
    layouts = set()
    roles = set()
    tasks = set()
    checked_locks = set()
    excluded_layouts = set()
    for folder in map(Path, episodes):
        result = verify(folder)
        if result["profile"] != profile:
            raise ValueError("Mixed observation contracts")
        row = read(folder / "metadata.json")["row"]
        layout = read(folder / "audit.json")["fingerprint"]
        if row["role"] not in ("pilot", "production") or result["phase"] == "transfer":
            excluded_layouts.add(layout)
        if row["role"] == "research_test" or result["phase"] == "transfer" or not result["qualified"]:
            continue
        if not diagnostic and (
            row["role"] not in ("pilot", "production")
            or not result.get("public_only")
            or result["phase"] != "collection"
            or not result.get("freeze_digest")
        ):
            continue
        ok = result["success"] and quality(folder)
        if not ok and view not in ("preference", "agent_recovery", "perception", "feasibility"):
            continue
        if not diagnostic and view != "preference" and layout in layouts:
            raise ValueError("Duplicate physical layout in release")
        layouts.add(layout)
        roles.add(row["role"])
        tasks.add(int(row["id"].split("-")[0]))
        if inventory is not None and result["freeze_digest"] not in checked_locks:
            lock = read(folder / "private/frozen.json")
            if any(inventory.get(t["case"]) != t["layout"] for t in lock["evidence"]):
                raise ValueError("Split inventory disagrees with frozen evidence")
            checked_locks.add(result["freeze_digest"])
        token = f"sample-{len(manifest):06d}"
        manifest.append(token)
        public = folder / "public"
        _copy(public, output / token)
        if view == "preference":
            frame = next(rows(public / "observations.jsonl"))
            frame.pop("time_ns")
            groups[(result["reset"], digest(frame))].append((ok, token, result["program"]))
        else:
            for record in records(public, view):
                append(output / "samples.jsonl", dict(assets=token, **record))
                count += 1
    if not diagnostic and layouts & excluded_layouts:
        raise ValueError("Release overlaps a supplied search, validation or held-out layout")
    for candidates in groups.values():
        for left, right in combinations(candidates, 2):
            if left[0] != right[0] and left[2] != right[2]:
                winner, loser = (left, right) if left[0] else (right, left)
                append(output / "samples.jsonl", dict(chosen=winner[1], rejected=loser[1]))
                count += 1
    summary = dict(
        schema="alpha_gym.tamp.export/v1",
        profile=profile,
        view=view,
        diagnostic=diagnostic,
        audit_scope="exact_splits" if inventory is not None else "supplied_roots_only",
        paired_study_eligible=False,
        roles=sorted(roles),
        episodes=len(manifest),
        samples=count,
    )
    if inventory is not None:
        summary["split_inventory_digest"] = check_inventory(inventory, tasks, layouts)
    (output / "samples.jsonl").touch()
    write(output / "manifest.json", summary)
    return summary
