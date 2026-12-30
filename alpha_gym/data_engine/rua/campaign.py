"""Round-robin acquisition across isolated interpreters, with stable, extensible batch boundaries."""

from __future__ import annotations

import errno
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from ..harness.contracts import PROFILES
from ..recording.space import CAPACITY_EXIT, GIB, available, capacity_error
from ..tasks.production import production_row
from ..util import digest, encode, read, write
from .setup import exclusive

SCHEMA = "alpha_gym.rua.campaign/v1"


@dataclass(frozen=True)
class Job:
    task: str
    profile: str = "robot_rgbd"
    batch_size: int = 8
    first_slot: int = 0
    workers: int = 1
    branches: int = 1
    teacher_attempts: int = 1
    retries: int = 1
    bundle: str | None = None
    managed: str | None = None

    @property
    def key(self):
        # Never construct a path from an unvalidated manifest string.
        return f"{self.task.replace('/', '-')}-{self.profile}"

    def start(self, batch):
        return self.first_slot + self.batch_size * batch

    def validate_limits(self):
        for attr, lower, upper in (
            ("batch_size", 1, 100000),
            ("first_slot", 0, 99999999),
            ("workers", 1, 4096),
            ("branches", 1, 8),
            ("teacher_attempts", 1, 3),
            ("retries", 0, 3),
        ):
            n = getattr(self, attr)
            if type(n) is not int or not lower <= n <= upper:
                raise ValueError(f"Invalid campaign {attr} for {self.task}")

    def validate(self, last_batch, runtimes):
        self.validate_limits()
        if self.profile not in PROFILES or not isinstance(self.task, str):
            raise ValueError("Invalid task or observation profile")
        name = self.task.partition("/")[0]
        if name == "behavior_1k":
            if not self.managed or self.workers != 1:
                raise ValueError("BEHAVIOR requires a managed profile and one worker")
            name = "host"
        elif self.managed:
            raise ValueError("Only the BEHAVIOR backend accepts a managed profile")
        if name not in runtimes:
            raise ValueError(f"Missing {name} runtime in this installation")
        production_row(self.task, self.start(last_batch + 1) - 1)

    def arguments(self, root, batch, reserve_gib=4):
        args = [
            "run",
            self.task,
            "--root",
            str(root / "jobs" / self.key),
            "--profile",
            self.profile,
            "--start",
            str(self.start(batch)),
            "--count",
            str(self.batch_size),
            "--workers",
            str(self.workers),
            "--branches",
            str(self.branches),
            "--teacher-attempts",
            str(self.teacher_attempts),
            "--retries",
            str(self.retries),
            "--reserve-gib",
            str(reserve_gib),
        ]
        if self.bundle:
            args.extend(["--bundle", self.bundle])
        if self.managed:
            args.extend(["--managed", self.managed])
        return args


def _load(config, last, installation):
    cfg = read(config)
    if (
        set(cfg) != {"schema", "jobs"}
        or cfg["schema"] != SCHEMA
        or not isinstance(cfg["jobs"], list)
        or not cfg["jobs"]
    ):
        raise ValueError("Supply a non-empty alpha_gym.rua.campaign/v1 job list")
    jobs = []
    for raw in cfg["jobs"]:
        entry = dict(raw)
        for key in ("managed", "bundle"):
            if entry.get(key) is not None:
                path = (config.parent / entry[key]).resolve(strict=True)
                if not path.is_file():
                    raise ValueError(f"Expected a file for {key}")
                entry[key] = str(path)
        job = Job(**entry)
        job.validate(last, installation["runtimes"])
        jobs.append(job)
    if len(set(j.key for j in jobs)) != len(jobs):
        raise ValueError("Duplicate campaign job. Use a single growing range per task and profile")
    return jobs


def _invoke(launcher, root, batch, job, reserve_gib):
    folder = root / "batches" / f"{batch:08d}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{job.key}.log"
    with log.open("ab") as handle:
        process = subprocess.run(
            [str(launcher), *job.arguments(root, batch, reserve_gib)],
            cwd=root,
            stderr=handle,
            stdout=subprocess.PIPE,
        )
    if process.returncode == CAPACITY_EXIT:
        raise OSError(errno.ENOSPC, f"Worker stopped at the disk reserve. Resume this range. See {log}")
    entry = dict(
        batch=batch,
        task=job.task,
        profile=job.profile,
        start=job.start(batch),
        count=job.batch_size,
        log=str(log),
        code=process.returncode,
    )
    if process.returncode in {0, 3, 4}:
        try:
            result = json.loads(process.stdout)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Do not guess which line to trust or count an unverified result.
            # Preserve diagnostics and let unrelated jobs finish.
            with log.open("ab") as handle:
                handle.write(b"\nInvalid worker JSON, stdout follows\n")
                handle.write(process.stdout)
            entry.update(code=2, error="invalid_worker_json", worker_code=process.returncode)
        else:
            if (
                result["task"] != job.task
                or result["profile"] != job.profile
                or result["metrics"]["total"] != job.batch_size
            ):
                raise ValueError("Subprocess returned a different job")
            entry.update(report=result["report"], metrics=result["metrics"], training=result["training"])
    write(folder / f"{job.key}.json", entry)
    print(
        encode({k: v for k, v in entry.items() if k not in {"metrics", "training"}}),
        file=sys.stderr,
        flush=True,
    )
    return entry


def campaign(
    config,
    root,
    launcher,
    *,
    batches,
    start_batch=0,
    reserve_gib=4,
    check=False,
    min_pairs=None,
    expected_identity=None,
):
    """Each successful child publishes its own verified snapshot. Failed children retain their journals."""
    if not launcher:
        raise ValueError("Use the installed rua launcher or specify --launcher")
    launcher, root, config = Path(launcher).resolve(), Path(root).resolve(), Path(config).resolve()
    install = read(launcher.parent / "deployment.json")
    if (
        install["schema"] != "alpha_gym.rua.deploy/v1"
        or Path(install["prefix"]) != launcher.parent
        or not launcher.is_file()
        or launcher.name != "rua"
    ):
        raise ValueError("Use an installed RUA deployment")
    if (
        not all(type(x) is int for x in (start_batch, batches, reserve_gib))
        or min(start_batch, reserve_gib) < 0
        or not 1 <= batches <= 100000
    ):
        raise ValueError("Invalid batch interval or free disk reserve")
    jobs = _load(config, start_batch + batches - 1, install)
    if min_pairs is not None and (
        type(min_pairs) is not int or min_pairs < 1 or any(min_pairs > batches * j.batch_size for j in jobs)
    ):
        raise ValueError("Pair target must be positive and reachable for each job within --batches")
    spec = dict(schema=SCHEMA, wheel=install["wheel"], jobs=[asdict(job) for job in jobs])
    identity = digest(spec)
    if expected_identity is not None and expected_identity != identity:
        raise ValueError("Campaign changed after preflight")
    description = dict(spec=spec, sha256=identity)
    saved = root / "campaign.json"
    if saved.exists() and read(saved) != description:
        raise ValueError("Campaign configuration or wheel changed. Choose a new root")
    if check:
        free = available(root)
        return dict(
            identity=identity,
            jobs=len(jobs),
            free_bytes=free,
            reserve_gib=reserve_gib,
            above_reserve=free >= reserve_gib * GIB,
            min_pairs_per_job=min_pairs,
            slots=batches * sum(j.batch_size for j in jobs),
            commands=[job.arguments(root, start_batch, reserve_gib) for job in jobs],
        )
    entries = []
    failed = set()
    counts = {job.key: 0 for job in jobs}
    with exclusive(root / ".coordinator"):
        if saved.exists():
            if read(saved) != description:
                raise ValueError("Campaign changed before taking the lease")
        else:
            if set(root.iterdir()) != {root / ".coordinator"}:
                raise ValueError("Use a fresh campaign root or resume its original configuration")
            write(saved, description)
        for batch in range(start_batch, start_batch + batches):
            dispatched = False
            for job in jobs:
                if job.key in failed or (min_pairs is not None and counts[job.key] >= min_pairs):
                    continue
                free = shutil.disk_usage(root).free
                if free < reserve_gib * GIB:
                    raise capacity_error(root, reserve_gib * GIB, free)
                entry = _invoke(launcher, root, batch, job, reserve_gib)
                dispatched = True
                pairs = entry.get("metrics", {}).get("paired_success", 0)
                if type(pairs) is not int or not 0 <= pairs <= job.batch_size:
                    raise ValueError("Invalid paired success count")
                counts[job.key] += pairs
                entries.append(entry)
                # Never retry a rejected policy to replace an unfavourable result.
                # Other task families can still run on their own installations.
                if entry["code"] not in (0, 4):
                    failed.add(job.key)
            if not dispatched:
                break
        # Count resumed slots once within this interval. Never fill a shortfall
        # by reusing a failed seed, changing a profile or borrowing another job.
        shortfalls = {
            key: min_pairs - n for key, n in counts.items() if min_pairs is not None and n < min_pairs
        }
        state = dict(
            identity=identity,
            expected_jobs=batches * len(jobs),
            jobs=entries,
            paired=sum(counts.values()),
            paired_by_job=counts,
            min_pairs_per_job=min_pairs,
            shortfalls=shortfalls,
            failed=sorted(failed),
        )
        suffix = "" if min_pairs is None else f"-min{min_pairs}"
        path = root / "reports" / f"{start_batch:08d}-{start_batch + batches - 1:08d}{suffix}.json"
        write(path, state)
    return dict(**state, report=str(path))
