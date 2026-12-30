"""Publish a verified, wheel-specific review snapshot from live local collections.

Only completed worker receipts qualify. The inspection copy is private host
data. Mount only the selected corpus/public subtree on a public learner.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from alpha_gym.dashboard.data_catalog import DataCatalog
from alpha_gym.data_engine.datasets.verify import verify
from alpha_gym.data_engine.recording.space import check_space, collection_budget
from alpha_gym.data_engine.rua.campaign import SCHEMA, Job
from alpha_gym.data_engine.rua.corpus import assemble
from alpha_gym.data_engine.rua.evidence import verified_report
from alpha_gym.data_engine.rua.receipts import _assignment
from alpha_gym.data_engine.rua.reflink import _clone
from alpha_gym.data_engine.rua.roundtrip import check
from alpha_gym.data_engine.rua.setup import exclusive
from alpha_gym.data_engine.util import digest, encode, file_hash, read, rows, write


def _completed(roots, wheel):
    for root in roots:
        info = read(root / "collection.json")
        if info["schema"] != "alpha_gym.rua.collection/v1" or info["wheel"] != wheel:
            raise ValueError("Use collection directories from the selected installation")
        for run in sorted((root / "runs").glob("campaign-*")):
            if not (run / "campaign.json").is_file():
                continue
            frozen = read(run / "campaign.json")
            spec = frozen["spec"]
            if spec["schema"] != SCHEMA or spec["wheel"] != wheel or digest(spec) != frozen["sha256"]:
                raise ValueError("Changed campaign or deployment")
            jobs = {job.key: job for job in (Job(**j) for j in spec["jobs"])}
            for path in sorted(run.glob("batches/*/*.json")):
                # The atomic writer may still be writing a temporary file.
                if path.stem not in jobs:
                    raise ValueError("Unrecognized batch receipt")
                entry = read(path)
                batch = int(path.parent.name)
                if path.parent.name != f"{batch:08d}":
                    raise ValueError("Invalid batch directory")
                job = jobs[path.stem]
                report, _ = _assignment(run, job, batch, entry)
                yield job, report, entry


def _copy(src, dst):
    src, dst = Path(src), Path(dst)
    if src.is_symlink() or not src.is_file():
        raise ValueError("Unexpected inspection source")
    check_space(dst.parent, src.stat().st_size)
    if not _clone(src, dst):
        shutil.copyfile(src, dst)
    return dst


def _feedback(public):
    """Only an unsuccessful root call followed by another decision is an intervention point."""
    results = {x["call_id"]: x["result"] for x in rows(public / "receipts.jsonl")}
    calls = [x for x in rows(public / "calls.jsonl") if x["parent_call_id"] is None]
    return sorted(
        {
            call["decision_id"] + 1
            for call in calls
            if call["decision_id"] < calls[-1]["decision_id"]
            and results[call["call_id"]]["status"] != "success"
            and results[call["call_id"]].get("reason") != "episode_boundary"
        }
    )


def _display(output, slot, row, item, profile):
    source = slot / item["rollout"]
    environment, *parts = row["task_ref"].split("/")
    folder = output / "episodes" / f"{environment} · {profile}"
    target = folder / ("–".join(parts) + " · " + item["slot"])
    if target.resolve() != target or not target.is_relative_to(output / "episodes"):
        raise ValueError("Indirect episode path")
    if not target.exists():
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "episode"
            shutil.copytree(source, stage, copy_function=_copy, symlinks=True)
            verify(stage)
            os.rename(stage, target)
    else:
        verify(target)
    if read(target / "result.json") != read(source / "result.json"):
        raise ValueError("Inspection copy and production result disagree")
    return dict(
        profile=profile,
        task=row["task_ref"],
        slot=item["slot"],
        reset=item["reset"],
        seed=row["case"]["seed"],
        path=str(target.relative_to(output / "episodes")),
        steps=item["steps"],
        teacher_steps=item["teacher_training_steps"],
        teacher_attempt_steps=item["teacher_steps"],
        after_failure=_feedback(target / "public"),
    )


def _continuation(previous, wheel, roots, extend):
    if previous is None:
        return
    original = {k: v for k, v in previous.items() if k != "sha256"}
    if digest(original) != previous["sha256"] or original["schema"] != "alpha_gym.rua.review/v1":
        raise ValueError("Changed previous snapshot")
    paths = list(map(str, roots))
    prior = previous["collections"]
    if previous["wheel"] != wheel or prior != (paths[: len(prior)] if extend else paths):
        raise ValueError("Keep each release and collection list in a separate review directory")


def publish(collections, output, installation, *, reserve_gib=4, extend=False):
    roots = [Path(root).resolve(strict=True) for root in collections]
    output = Path(output).resolve()
    if (
        not roots
        or len(set(roots)) != len(roots)
        or any(output.is_relative_to(r) or r.is_relative_to(output) for r in roots)
    ):
        raise ValueError("Use distinct input and review directories")
    wheel = read(Path(installation) / "deployment.json")["wheel"]
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    pointer = output / "current.json"
    with collection_budget(output, reserve_gib), exclusive(output / ".snapshot"):
        previous = read(pointer) if pointer.exists() else None
        _continuation(previous, wheel, roots, extend)
        selected = []
        omitted = []
        records = []
        attempts = 0
        for job, report, entry in _completed(roots, wheel):
            if report is None:
                omitted.append({k: entry[k] for k in ("task", "profile", "start", "count", "code")})
                continue
            selected.append(str(report))
            for run, slot, row, item in verified_report(report, job.task):
                if run["profile"] != job.profile:
                    raise ValueError("Worker profile mismatch")
                attempts += 1
                if item["accepted"] and item["teacher_success"]:
                    records.append(_display(output, slot, row, item, job.profile))
        if not records:
            raise ValueError("No completed pairs yet")
        if previous is not None and not set(previous["reports"]).issubset(selected):
            raise ValueError("Previously sealed report disappeared")
        paths = {x["path"]: x for x in records}
        episodes = DataCatalog(output / "episodes").catalog()["episodes"]
        if len(paths) != len(records) or {e["path"] for e in episodes} != paths.keys():
            raise ValueError("Overlapping ranges or stale inspection data")
        for episode in episodes:
            if not episode["success"] or not episode["sealed"] or episode["readError"]:
                raise ValueError("Invalid dashboard episode")
            paths[episode["path"]].update(id=episode["id"], instruction=episode["instruction"])
        key = digest([wheel, selected, records])
        corpus = output / "snapshots" / key
        if not corpus.exists():
            assemble(selected, corpus, pairs_only=True)
        alignment = dict(check(corpus, selected))
        if alignment["pairs"] != len(records):
            raise ValueError("Pair and source counts disagree")
        data = dict(
            schema="alpha_gym.rua.review/v1",
            wheel=wheel,
            collections=list(map(str, roots)),
            reports=selected,
            attempts=attempts,
            omitted=omitted,
            alignment=alignment,
            records=records,
            snapshot=key,
            manifest=file_hash(corpus / "manifest.json"),
        )
        write(pointer, dict(**data, sha256=digest(data)))
        return dict(corpus=str(corpus), attempts=attempts, omitted=len(omitted), **alignment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collections", nargs="+", type=Path)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve-gib", type=int, default=4)
    parser.add_argument(
        "--extend", action="store_true", help="Allow appending collections with the same wheel"
    )
    print(encode(publish(**vars(parser.parse_args()))))
