"""Build a local pairs-only corpus after checking the entire fixed cohort and both replay tracks.

Run with the installed collector on PYTHONPATH. The output directory is host-only.
Mount only corpus/public/<profile>/<robot> in a public learner.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path

from alpha_gym.data_engine.recording.space import check_space
from alpha_gym.data_engine.rua import corpus, roundtrip
from alpha_gym.data_engine.util import digest, encode, file_hash, read, write

from . import check_horizon, check_replay


def _reasons(item, replay):
    if not item["paired"]:
        return ["unpaired"]
    if replay is None:
        raise ValueError("Missing replay for successful pair")
    checks = item.get("checks", {})
    reasons = []
    for key in ("median", "lower_bound", "slowest", "same_slot"):
        if key == "same_slot" and key not in checks:
            continue
        if checks.get(key, {}).get("tenfold") is not True:
            reasons.append("below_tenfold_" + key)
    for track in check_horizon.TRACKS:
        if not replay[track]["goal_last_three"]:
            reasons.append(track + "_lost_goal")
        if not replay[track]["retained_last_three"]:
            reasons.append(track + "_unstable")
    return reasons


def _decide(audit, replay):
    """Keep non-pairs and excluded pairs in the audit, outside the training mounts."""
    proofs = {(r["group"], r["slot"]): r for r in replay["records"]}
    if len(proofs) != len(replay["records"]):
        raise ValueError("Duplicate replay result")
    decisions = {}
    slots = range(audit["first_slot"], audit["first_slot"] + audit["count"])
    for group, details in audit["groups"].items():
        trials = details["extended"]["trials"]
        if [int(item["slot"]) for item in trials] != list(slots):
            raise ValueError("Incomplete ordered audit")
        for item in trials:
            slot = int(item["slot"])
            proof = proofs.pop((group, slot), None) if item["paired"] else None
            reasons = _reasons(item, proof)
            key = details["profile"], details["task"], slot
            if key in decisions:
                raise ValueError("Duplicate selection key")
            decisions[key] = dict(
                profile=key[0],
                task=key[1],
                slot=slot,
                reset=item["reset"],
                paired=item["paired"],
                admitted=not reasons,
                excluded_by=reasons,
            )
    if proofs:
        raise ValueError("Unexpected replay outside the paired cohort")
    return decisions


def _contact_filter(doc, audit, contacts, decisions):
    """Apply the optional host-side contact screen after all predeclared tests."""
    from . import check_contacts

    report = check_replay._load(contacts, "alpha_gym.rua.kitchen_contacts/v1")
    if (
        report["source"] != file_hash(audit)
        or report["wheel"] != doc["wheel"]
        or report["checker"] != file_hash(Path(check_contacts.__file__))
    ):
        raise ValueError("Contact audit does not match this review")
    pending = {
        (g["profile"], g["task"], int(trial["slot"])): trial
        for g in doc["groups"].values()
        if g["task"] == check_horizon.RESTOCK
        for trial in g["extended"]["trials"]
    }
    if not pending:
        raise ValueError("No kitchen cohort to screen")
    for record in report["records"]:
        key = record["profile"], check_horizon.RESTOCK, int(record["slot"])
        trial = pending.pop(key, None)
        if not trial or record["reset"] != trial["reset"] or record["paired"] != trial["paired"]:
            raise ValueError("Unexpected contact sample or reset")
        if not trial["paired"]:
            continue
        choice = decisions[key]
        for track, field in (("public", "steps"), ("expert", "teacher_training_steps")):
            data = record[track]
            if not data or data["states"] != trial[field] + 1:
                raise ValueError("Incomplete contact audit")
            counts = data["ticks"]
            if set(counts) - {"drawer", "jar", "scene", "board"} or any(
                type(n) is not int or not 0 < n <= data["states"] for n in counts.values()
            ):
                raise ValueError("Invalid contact count")
            affected = {k for k in ("board", "scene") if k in counts}
            if affected != {r["category"] for r in data["details"]}:
                raise ValueError("Inconsistent contact details")
            for kind in sorted(affected):
                choice["excluded_by"].append(f"{track}_{kind}_contact")
                choice["admitted"] = False
    if pending:
        raise ValueError("Missing contact result")


def _selected(records, decisions):
    pending = decisions.copy()
    groups = {}
    for group, entries in records.items():
        profile = group.split("/")[0]
        allowed = []
        count = 0
        for row in entries:
            _, item, task, _ = row
            key = profile, task, int(item["slot"])
            if key not in decisions:
                # A complete collector batch may straddle the fixed interval.
                continue
            choice = pending.pop(key, None)
            if (
                not choice
                or choice["reset"] != item["reset"]
                or choice["paired"] != (item["accepted"] and item["teacher_success"])
            ):
                raise ValueError("Inconsistent selection provenance")
            count += 1
            if choice["admitted"]:
                allowed.append(row)
        if count:
            groups[group] = count, allowed
    if pending:
        raise ValueError("Missing source slots")
    return groups


def _verify(root, selected):
    """Compare the actual training reader to the original journals, not just to filenames."""
    result = corpus.verify_corpus(root)
    if not result["pairs_only"] or result["groups"].keys() != selected.keys():
        raise ValueError("Incorrect selected corpus groups")
    counts: Counter[str] = Counter()
    for group, (count, entries) in selected.items():
        summary = result["groups"][group]
        if summary["attempts"] != count or summary["paired"] != len(entries):
            raise ValueError("Selected group count differs from frozen decisions")
        if not entries:
            continue
        public, teachers = corpus._read_group(root, group, summary, True)
        pending = {(task, item["reset"]): (slot, item) for slot, item, task, _ in entries}
        for i, record in enumerate(read(root / "private" / group / "manifest.json")["episodes"]):
            slot, item = pending.pop((record["task"], record["reset"]))
            with public.open(teachers.public_index(i)) as episode:
                counts.update(roundtrip.compare(slot / item["rollout"] / "public", episode))
            teacher = slot / item["expert"] / "private/teacher"
            counts["expert_steps"] += roundtrip._teacher(teacher, teachers, i)
        if pending:
            raise ValueError("Selected pair was not exported")
    return dict(counts)


def _materialize(folder, selected):
    root = folder / "corpus"
    with corpus._staging(root) as stage:
        groups = {}
        for group, (count, allowed) in selected.items():
            groups[group] = dict(corpus._build(stage, group, allowed, True), attempts=count)
        corpus._finish(stage, groups, True)
    check_space(folder)


def select(audit, replay, installation, output, *, verify_only=False, contacts=None):
    # Revalidate original reports, their matching wheel, ratings, resets and the native replay summaries.
    doc = check_replay._load(audit, "alpha_gym.rua.long_review/v1")
    native = check_replay.check(audit, installation, replay, verify_only=True)
    long_reports = []
    collections = set()
    for path in map(Path, doc["reports"]):
        collection = next((p for p in path.parents if (p / "collection.json").is_file()), None)
        if collection is None:
            raise ValueError("Missing collection metadata")
        collections.add(collection)
        if read(path)["task"] in check_horizon.EXTENSIONS:
            long_reports.append(path)
    if not collections or any(output.resolve().is_relative_to(p) for p in collections):
        raise ValueError("Keep selection outside source collections")
    proof = check_horizon.audit(
        sorted(collections),
        installation,
        doc["first_slot"],
        doc["count"],
        sorted({r["task"] for r in doc["groups"].values()}),
        sorted({r["profile"] for r in doc["groups"].values()}),
    )
    if digest(proof) != digest(doc):
        raise ValueError("Audit differs from the current source journals")
    decisions = _decide(doc, native)
    if contacts is not None:
        _contact_filter(doc, audit, contacts, decisions)
    selected = _selected(corpus._sources(long_reports, output.resolve()), decisions)

    def receipt(directory):
        root = directory / "corpus"
        data = dict(
            schema="alpha_gym.rua.long_selection/v1",
            wheel=doc["wheel"],
            audit=file_hash(audit),
            replay=digest(native),
            corpus=file_hash(root / "manifest.json"),
            verified=_verify(root, selected),
            attempts=len(decisions),
            paired=native["pairs"],
            selected=sum(c["admitted"] for c in decisions.values()),
            decisions=list(decisions.values()),
        )
        if contacts is not None:
            data["contact_report"] = file_hash(contacts)
        if data["selected"] != data["verified"]["pairs"]:
            raise ValueError("Selection count differs from training reader")
        return dict(**data, sha256=digest(data))

    if verify_only:
        result = receipt(output)
        if result != read(output / "selection.json"):
            raise ValueError("Changed selection receipt")
        return result
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=".rua-select-", dir=output.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir(mode=0o700)
        _materialize(stage, selected)
        result = receipt(stage)
        write(stage / "selection.json", result)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        os.rename(stage, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--contacts",
        type=Path,
        help="Exclude kitchen pairs with board or other scene contacts on either track.",
    )
    summary = select(**vars(parser.parse_args()))
    print(encode({k: v for k, v in summary.items() if k != "decisions"}))
