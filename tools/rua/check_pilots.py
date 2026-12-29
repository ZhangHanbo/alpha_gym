#!/usr/bin/env python3
"""Run installed controllers on development pilots with bounded scratch usage."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

SCHEMA = "alpha_gym.rua.pilot_grid/v1"
PROFILES = ("benchmark_rgb", "robot_rgbd")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _commit(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        json.dump(data, file, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, path)


def _jobs(catalog, profile, *, controller=None, tasks=()):
    pending = set(tasks)
    if len(pending) != len(tasks):
        raise ValueError("Duplicate pilot task")
    for task, row in sorted(catalog["tasks"].items()):
        alternative = row.get("training_annotation")
        if not row["training"]:
            continue
        if alternative:
            task = alternative["ref"]
            row = alternative
        if controller is not None and controller != row.get("controller"):
            continue
        if tasks and task not in pending:
            continue
        profiles = row["profiles"]
        if profiles and (profile is None or profile in profiles):
            pending.discard(task)
            yield dict(task=task, profiles=[profile] if profile else profiles, annotation=bool(alternative))
    if pending:
        raise ValueError("Unknown or ineligible pilot tasks: " + ", ".join(sorted(pending)))


def _invoke(args, job, base):
    task = job["task"]
    with tempfile.TemporaryDirectory(dir=base, prefix=".test-") as tmp:
        cmd = [
            args.launcher,
            "pilot",
            task,
            "--root",
            tmp,
            "--ordinal",
            str(args.ordinal),
            "--teacher-attempts",
            str(args.teacher_attempts),
            "--reserve-gib",
            str(args.reserve_gib),
        ]
        if args.profile:
            cmd.extend(["--profile", args.profile])
        with tempfile.TemporaryFile(dir=tmp) as logs:
            with subprocess.Popen(
                cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=logs, start_new_session=True
            ) as proc:
                try:
                    data, _ = proc.communicate(timeout=args.timeout)
                except BaseException:
                    # Terminate only the new process group owned by this test.
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    raise
            logs.seek(max(0, logs.tell() - 1024))
            last = logs.read().decode(errors="replace")
            if proc.returncode == 5:
                raise SystemExit(5)
            if proc.returncode:
                raise RuntimeError(f"Worker exited {proc.returncode}. {last}")
            result = json.loads(data)
    if (
        result.get("schema") != "alpha_gym.rua.pilot/v1"
        or result.get("task") != task
        or result["role"] != "pilot"
        or result["ordinal"] != args.ordinal
    ):
        raise ValueError("Mismatched pilot result")
    rejected = result["teacher"]["status"] == "rejected"
    if set(result["public"]) != (set() if rejected else set(job["profiles"])) or result["paired"] != [
        p for p in job["profiles"] if result["teacher"]["success"] and result["public"][p]["success"]
    ]:
        raise ValueError("Inconsistent pilot counts")
    return result


def _summary(jobs, results):
    stats: dict[str, Counter[str]] = {"upstream": Counter(), "annotation": Counter()}
    for job, result in zip(jobs, results, strict=True):
        counts = stats["annotation" if job["annotation"] else "upstream"]
        counts["tasks"] += 1
        for profile in job["profiles"]:
            # Keep timeouts and crashed workers in the original denominator.
            counts[profile + "_eligible"] += 1
        if "error" in result:
            counts["errors"] += 1
            continue
        counts["teacher_success"] += result["teacher"]["success"]
        counts["reset_rejected"] += result["teacher"]["status"] == "rejected"
        counts["paired_any_profile"] += bool(result["paired"])
        for profile in job["profiles"]:
            counts[profile + "_success"] += result["public"].get(profile, {}).get("success", False)
            counts[profile + "_paired"] += profile in result["paired"]
    return stats


def check(args):
    launcher = args.launcher.resolve(strict=True)
    args.launcher = launcher
    install = json.loads((launcher.parent / "deployment.json").read_bytes())
    catalog = json.loads(
        subprocess.check_output(
            [launcher, "coverage", "--environment", args.environment, "--details"], cwd=launcher.parent
        )
    )
    jobs = list(_jobs(catalog, args.profile, controller=args.controller, tasks=args.task))
    if not jobs:
        raise ValueError("No eligible pilots")
    spec = dict(
        schema=SCHEMA,
        wheel=install["wheel"],
        environment=args.environment,
        ordinal=args.ordinal,
        teacher_attempts=args.teacher_attempts,
        upstream=len(catalog["tasks"]),
        jobs=jobs,
    )
    identity = _digest(spec)
    root = args.root.resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (root / ".writer").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = root / "plan.json"
        if plan.exists():
            if json.loads(plan.read_bytes()) != spec:
                raise ValueError("Changed deployment or pilot population. Use a new root")
        else:
            _commit(plan, spec)
        results = []
        for n, job in enumerate(jobs):
            task = job["task"]
            path = root / f"task-{n:04d}.json"
            if path.exists():
                entry = json.loads(path.read_bytes())
                if (
                    entry.pop("sha256") != _digest(entry)
                    or entry["plan"] != identity
                    or entry["task"] != task
                ):
                    raise ValueError("Changed pilot receipt")
                result = entry["result"]
            else:
                start = time.monotonic()
                try:
                    result = _invoke(args, job, root)
                except (ValueError, RuntimeError, subprocess.TimeoutExpired, KeyError) as exc:
                    result = {"error": str(exc)[-1024:]}
                entry = dict(plan=identity, task=task, elapsed_s=time.monotonic() - start, result=result)
                _commit(path, dict(**entry, sha256=_digest(entry)))
                print(
                    json.dumps(
                        dict(
                            n=n + 1,
                            total=len(jobs),
                            task=task,
                            paired=result.get("paired", []),
                            status="error" if "error" in result else result["teacher"]["status"],
                        )
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            results.append(result)
        summary = dict(
            plan=identity,
            environment=args.environment,
            ordinal=args.ordinal,
            upstream=spec["upstream"],
            counts=_summary(jobs, results),
            role="pilot",
        )
        _commit(root / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    parser.add_argument("environment", choices=["libero_classic", "libero_pro", "robocasa365"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--controller", help="Exact controller name from coverage --details")
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="Exact pilot ref, including @language if applicable. Repeatable.",
    )
    parser.add_argument("--ordinal", type=int, choices=range(4), default=3)
    parser.add_argument("--reserve-gib", type=int, default=4)
    parser.add_argument("--teacher-attempts", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.timeout < 1 or args.reserve_gib < 0:
        parser.error("Use a positive timeout and non-negative reserve")
    result = check(args)
    print(json.dumps(result, sort_keys=True))
    if any(c["errors"] for c in result["counts"].values()):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
