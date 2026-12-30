"""Bounded batches from pinned plans to training shards with a trusted verification receipt."""

from __future__ import annotations

import sys
from pathlib import Path

from ..recording.space import collection_budget
from ..util import digest, encode, file_hash, read, write
from .campaign import campaign
from .corpus import assemble
from .evidence import verified_report
from .receipts import review
from .roundtrip import check as compare
from .setup import exclusive


def _plans(path, first, count):
    ledger = read(path)
    fingerprint = ledger.pop("sha256")
    if ledger["schema"] != "alpha_gym.rua.schedule/v1" or digest(ledger) != fingerprint:
        raise ValueError("Changed schedule")
    names = [f"campaign-{i:04d}.json" for i in range(len(ledger["plans"]))]
    if set(names) != set(ledger["plans"]) or ledger["summary"]["campaigns"] != len(names):
        raise ValueError("Incomplete schedule")
    if (
        type(first) is not int
        or type(count) is not int
        or first < 0
        or count < 1
        or first + count > len(names)
    ):
        raise ValueError("Requested plan interval outside schedule")
    for name in names[first : first + count]:
        cfg = path.parent / name
        if cfg.is_symlink() or file_hash(cfg) != ledger["plans"][name]["sha256"]:
            raise ValueError(f"Changed plan {name}")
        jobs = read(cfg)["jobs"]
        expected = {
            (key, p)
            for key, row in ledger["tasks"].items()
            if row.get("campaign") == name
            for p in row["selected"]
        }
        if (
            len(jobs) != len(expected)
            or len(jobs) != ledger["plans"][name]["jobs"]
            or {(j["task"], j["profile"]) for j in jobs} != expected
        ):
            raise ValueError("Plan tasks differ from schedule")
    return fingerprint, [path.parent / n for n in names[first : first + count]]


def _seal(root, plan, completed):
    """Publish a receipt only after all completed rows have been compared to original recordings."""
    report = Path(completed["report"])
    status = review(report)
    name = f"{plan}-{report.stem}"
    paths = [str(p) for p in status.reports]
    details = dict(
        plan=plan,
        campaign=str(report),
        reports=paths,
        failed=list(status.failed),
        shortfalls=status.shortfalls,
        attempts=status.attempts,
        paired=status.pairs,
        omitted_failed_slots=status.omitted,
        not_dispatched=status.not_dispatched,
        no_pairs=[
            k for k, value in completed["paired_by_job"].items() if not value and k not in status.failed
        ],
    )
    if status.pairs:
        # A recovered job changes the source set. Never overwrite a previously verified partial shard.
        key = digest([completed["identity"], paths])
        output = root / "corpora" / f"{name}-{key[:16]}"
        if not output.exists():
            assemble(paths, output, pairs_only=True)
        alignment = dict(compare(output, paths))
        if alignment["pairs"] != status.pairs:
            raise ValueError("Wrong number of exported pairs")
        details.update(
            corpus=str(output), manifest_sha256=file_hash(output / "manifest.json"), alignment=alignment
        )
    else:
        # Zero-yield reports are evidence too. Do not publish an empty training directory.
        if sum(1 for path in paths for _ in verified_report(path)) != status.attempts:
            raise ValueError("Wrong number of zero-yield attempts")
    receipt = root / "verified" / f"{name}.json"
    result = dict(schema="alpha_gym.rua.collection_receipt/v1", **details)
    write(receipt, dict(**result, sha256=digest(result)))
    return dict(receipt=str(receipt), **details)


def collect(
    schedule,
    root,
    launcher,
    *,
    first_plan=0,
    plans=1,
    batches=1,
    start_batch=0,
    reserve_gib=4,
    check=False,
    min_pairs=None,
):
    """Run a bounded slice. A nonzero status can still leave individually verified shards."""
    path = Path(schedule).resolve(strict=True)
    root = Path(root).resolve()
    if root.is_relative_to(path.parent) or path.is_relative_to(root):
        raise ValueError("Keep collection and schedule directories separate")
    fingerprint, configs = _plans(path, first_plan, plans)
    options = dict(
        launcher=launcher,
        batches=batches,
        start_batch=start_batch,
        reserve_gib=reserve_gib,
        min_pairs=min_pairs,
    )
    runs = [root / "runs" / cfg.stem for cfg in configs]
    checks = [campaign(cfg, run, **options, check=True) for cfg, run in zip(configs, runs, strict=True)]
    identity = dict(
        schema="alpha_gym.rua.collection/v1",
        schedule=fingerprint,
        wheel=read(Path(launcher).resolve().parent / "deployment.json")["wheel"],
    )
    pin = root / "collection.json"
    if pin.exists() and read(pin) != identity:
        raise ValueError("Collection schedule or wheel changed. Use a new root")
    result = dict(
        **identity,
        first_plan=first_plan,
        plans=plans,
        batches=batches,
        start_batch=start_batch,
        min_pairs=min_pairs,
        reserve_gib=reserve_gib,
        slots=sum(c["slots"] for c in checks),
        above_reserve=all(c["above_reserve"] for c in checks),
    )
    if check:
        return dict(**result, campaigns=checks)
    shards = []
    with collection_budget(root, reserve_gib), exclusive(root / ".collection"):
        if pin.exists():
            if read(pin) != identity:
                raise ValueError("Collection changed before taking the lease")
        else:
            if set(root.iterdir()) != {root / ".collection"}:
                raise ValueError("Use an empty collection directory")
            write(pin, identity)
        for cfg, run, preflight in zip(configs, runs, checks, strict=True):
            completed = campaign(cfg, run, **options, expected_identity=preflight["identity"])
            shard = _seal(root, cfg.stem, completed)
            shards.append(shard)
            print(encode({k: v for k, v in shard.items() if k != "reports"}), file=sys.stderr, flush=True)
    return dict(
        **result,
        shards=shards,
        failed_jobs=sum(len(s["failed"]) for s in shards),
        below_target=sum(len(s["no_pairs"] if min_pairs is None else s["shortfalls"]) for s in shards),
        **{
            k: sum(s[k] for s in shards)
            for k in ("attempts", "paired", "omitted_failed_slots", "not_dispatched")
        },
    )
