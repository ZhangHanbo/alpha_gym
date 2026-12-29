"""Run a deterministic shard of public and private simulations and issue a local training snapshot."""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from pathlib import Path
from time import monotonic

from alpha_gym.simulations.pool.threads import configure_worker

from ..execution.isolation import isolated, separate_process
from ..tasks.production import production_row
from ..util import digest, read, write
from .dataset import Dataset
from .release import export_dataset
from .setup import exclusive, prepare
from .slots import collect_slot


def selection(start, count, shard):
    part, total = map(int, shard.split("/"))
    if (
        type(start) is not int
        or type(count) is not int
        or start < 0
        or not 0 <= part < total
        or count <= part
        or count > 100_000
        or start + count > 100_000_000
    ):
        raise ValueError("Expected a non-empty shard and 1–100000 slots per batch")
    return range(start + part, start + count, total)


def _fresh_slot(run, index, retries):
    """Resume after native exits using the slot's existing lease and interruption history."""
    for n in range(retries + 1):
        try:
            return isolated(collect_slot, run, index, retries)
        except BrokenProcessPool:
            if n == retries:
                raise


def _jobs(run, indices, workers, retries):
    if separate_process(run["task"].partition("/")[0]):
        # Keep at most one process per worker. Each owns its GL context for a
        # single slot, even with --workers 1. No native handles enter this pool.
        with ThreadPoolExecutor(max_workers=workers) as supervisors:
            for start in range(0, len(indices), workers):
                group = indices[start : start + workers]
                active = [supervisors.submit(_fresh_slot, run, i, retries) for i in group]
                for result in active:
                    yield result.result()
        return
    if workers == 1:
        for index in indices:
            yield collect_slot(run, index, retries)
        return
    # Bound in-flight jobs. If a native process exits, only unfinished slots are re-opened.
    pending = iter(indices)
    todo: list[int] = []
    restarts = 0
    while True:
        try:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
            ) as pool:
                while True:
                    while len(todo) < 2 * workers:
                        next_index = next(pending, None)
                        if next_index is None:
                            break
                        todo.append(next_index)
                    if not todo:
                        return
                    scheduled = [pool.submit(collect_slot, run, i, retries) for i in todo]
                    for future in scheduled:
                        result = future.result()
                        todo.pop(0)
                        yield result
        except BrokenProcessPool:
            if restarts >= retries:
                raise
            restarts += 1


def _reserve(run, items, name):
    """Different shards must not export one reset or one physical layout twice."""
    screen = read(run["lock"])["evidence"]
    excluded = {x[key] for x in screen for key in ("reset", "layout")}
    with closing(sqlite3.connect(run["root"] / "index.sqlite", timeout=60)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS members (slot TEXT PRIMARY KEY, reset TEXT UNIQUE NOT NULL,"
            "fingerprint TEXT UNIQUE NOT NULL, snapshot TEXT NOT NULL, seal TEXT NOT NULL)"
        )
        for item in items:
            if not item["accepted"]:
                continue
            if item["reset"] in excluded or item["fingerprint"] in excluded:
                raise ValueError("Overlap with search or validation scenes")
            values = (item["slot"], item["reset"], item["fingerprint"], name, item["digest"])
            conn.execute("INSERT OR IGNORE INTO members VALUES(?,?,?,?,?)", values)
            saved = conn.execute("SELECT * FROM members WHERE slot=?", (item["slot"],)).fetchone()
            if saved != values:
                raise ValueError("Reused scene or overlapping training shards. Resume the original range")


def _snapshot(run, name, items):
    accepted = [r for r in items if r["accepted"]]
    if not accepted:
        return None
    root = run["root"]
    target = root / "snapshots" / name
    source = digest([run["identity"], [r["digest"] for r in items]])
    _reserve(run, items, name)
    if target.exists():
        summary = Dataset(target / "training").verify()
        if read(target / "receipt.json") != {"source": source, "training": summary["sha256"]}:
            raise ValueError("Snapshot does not match the current slot receipts")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".building-", dir=target.parent))
        try:
            folders = [root / "slots" / r["slot"] / r["rollout"] for r in items if r["reset"]]
            export_dataset(folders, staging / "training", profile=run["profile"])
            summary = Dataset(staging / "training").summary()
            if summary["episodes"] != len(accepted):
                raise ValueError("Unexpected training shortfall")
            write(staging / "receipt.json", dict(source=source, training=summary["sha256"]))
            os.rename(staging, target)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return dict(**summary, path=str(target / "training"))


def _metrics(items, seconds):
    fresh = [x for x in items if not x["resumed"]]
    paired = sum(x["accepted"] and x["teacher_success"] for x in items)
    return dict(
        total=len(items),
        resumed=len(items) - len(fresh),
        seconds=round(seconds, 3),
        public_success=sum(x["success"] for x in items),
        accepted=sum(x["accepted"] for x in items),
        private_success=sum(x["teacher_success"] for x in items),
        private_first_success=sum(x["teacher_first_success"] for x in items),
        private_steps=sum(x["teacher_steps"] for x in items),
        private_training_steps=sum(x["teacher_training_steps"] for x in items),
        paired_success=paired,
        infrastructure=sum(x["infrastructure"] for x in items),
        retries=sum(x["retries"] for x in items),
        first_success=sum(x["first_success"] for x in items),
        public_status=dict(Counter(x["status"] for x in items)),
        private_status=dict(Counter(x["teacher_status"] for x in items)),
        new_accepted_per_hour=round(sum(x["accepted"] for x in fresh) * 3600 / seconds, 2)
        if seconds
        else 0.0,
        new_pairs_per_hour=round(
            sum(x["accepted"] and x["teacher_success"] for x in fresh) * 3600 / seconds, 2
        )
        if seconds
        else 0.0,
    )


def run_batch(
    root,
    task,
    *,
    start=0,
    count=8,
    shard="0/1",
    workers=1,
    retries=1,
    raw_only=False,
    on_result=None,
    **settings,
):
    """Run or resume a shard. Failed policy outcomes are final, visible in all statistics."""
    started = monotonic()
    indices = selection(start, count, shard)
    if type(retries) is not int or not 0 <= retries <= 3:
        raise ValueError("Expected 0–3 infrastructure retries")
    production_row(task, indices[-1])
    run = prepare(root, task, workers=workers, **settings)
    name = f"{indices.start:09d}-{indices[-1]:09d}-{indices.step}"
    with exclusive(run["root"] / ".locks" / name):
        items = []
        for record in _jobs(run, indices, workers, retries):
            items.append(record)
            if on_result:
                on_result(record)
        path = run["root"] / "reports" / f"{name}.json"
        try:
            summary = None if raw_only else _snapshot(run, name, items)
        except Exception:
            # An export failure must not erase acquisition time or remove the
            # failed slots from the denominator. A resume can fill training.
            if not path.exists():
                write(
                    path,
                    dict(
                        task=task,
                        profile=run["profile"],
                        run=run["identity"],
                        metrics=_metrics(items, monotonic() - started),
                        training=None,
                        items=items,
                    ),
                )
            raise
        metrics = _metrics(items, monotonic() - started)
        report = dict(
            task=task, profile=run["profile"], run=run["identity"], metrics=metrics, training=summary
        )
        record = dict(**report, items=items)
        if path.exists():
            previous = read(path)
            if previous["run"] != report["run"] or [i["digest"] for i in previous["items"]] != [
                i["digest"] for i in items
            ]:
                raise ValueError("Previous report and slot receipts differ")
            if previous["training"] is None and summary is not None:
                write(path, dict(previous, training=summary))
            # Preserve acquisition throughput separately from the latest verification time.
            write(path.with_suffix(".resume.json"), record)
        else:
            write(path, record)
        return dict(**report, report=str(path))
