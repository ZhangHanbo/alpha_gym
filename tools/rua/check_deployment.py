#!/usr/bin/env python3
"""Acceptance rehearsal for a local install. Only interrupts a process group created by this test."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path


def run(launcher, root, task, profile, start, bundle=None, timeout=900, reserve_gib=4):
    if os.name != "posix":
        raise ValueError("The process-group recovery test requires a POSIX launcher")
    if not task.startswith(("libero_classic/", "libero_pro/")) or "@" in task:
        raise ValueError("Use a short local LIBERO training task for fault injection")
    if not 0 <= start < 99_999_999:
        raise ValueError("Invalid production range")
    if type(reserve_gib) is not int or reserve_gib < 0:
        raise ValueError("Invalid free disk reserve")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    command = [str(Path(launcher).resolve())]
    data = root / "run"
    job = [
        "run",
        task,
        "--profile",
        profile,
        "--root",
        str(data),
        "--start",
        str(start),
        "--count",
        "2",
        "--workers",
        "1",
        "--branches",
        "1",
        "--reserve-gib",
        str(reserve_gib),
    ]
    if bundle:
        job += ["--bundle", str(Path(bundle).resolve())]

    def launch(tag, args, *, expect=0):
        with (root / f"{tag}.log").open("wb") as log:
            child = subprocess.run(
                command + args, cwd=root, stderr=log, stdout=subprocess.PIPE, timeout=timeout
            )
        if child.returncode != expect:
            raise RuntimeError(f"{tag} exited {child.returncode}. Inspect {log.name}")
        if not expect:
            report = json.loads(child.stdout)
            (root / f"{tag}.json").write_bytes(child.stdout)
            return report
        return {}

    def interrupt():
        started = time.monotonic()
        slot = data / "slots" / f"{start:09d}"
        dispatch = slot / "rollout-0/private/dispatch.jsonl"
        with (root / "interruption.log").open("wb") as log:
            child = subprocess.Popen(command + job, cwd=root, start_new_session=True, stderr=log, stdout=log)
            try:
                while child.poll() is None:
                    if dispatch.is_file() and dispatch.stat().st_size > 0:
                        break
                    if time.monotonic() - started > timeout:
                        raise TimeoutError("No confirmed acquisition started")
                    time.sleep(0.02)
                if child.poll() is not None or (slot / "completed.json").exists():
                    raise RuntimeError(f"Did not observe a live slot. Inspect {log.name}")
            finally:
                # The launcher execs the engine. No process outside this private
                # session (including an existing simulator) is a signal target.
                if child.poll() is None and os.getpgid(child.pid) == child.pid:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=20)
        if child.returncode != -signal.SIGKILL:
            raise RuntimeError("Failed to inject the controlled interruption")

    interrupt()
    fresh = launch("recover", job)
    resumed = launch("resume", job)
    if (
        not fresh["metrics"]["paired_success"]
        or not fresh["metrics"]["retries"]
        or resumed["metrics"]["resumed"] != 2
        or resumed["training"] != fresh["training"]
    ):
        raise RuntimeError("Could not restore the two-slot batch exactly once")
    snapshot = Path(fresh["training"]["path"])
    verified = launch("verified", ["verify", str(snapshot)])
    first = launch("inspect", ["inspect", str(snapshot)])
    last = launch("inspect-last", ["inspect", str(snapshot), "--decision", str(first["decision_count"] - 1)])
    if first["prior"]["last_turn"] or first["prior"]["step"] != 0:
        raise RuntimeError("Future history found at reset")
    segments = last["after"]["controller_segments"]
    if not segments or segments[-1]["span"][1] != last["episode_end"]["step"]:
        raise RuntimeError("Last tool receipt is not aligned with the terminal state")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        damaged = Path(temp) / "damaged"
        shutil.copytree(snapshot, damaged)
        episode = next(damaged.glob("*.rua"))
        with episode.open("r+b") as handle:
            handle.seek(-1, os.SEEK_END)
            value = handle.read(1)
            handle.seek(-1, os.SEEK_END)
            handle.write(bytes([value[0] ^ 1]))
        launch("tamper", ["verify", str(damaged)], expect=2)
        if "checksum" not in (root / "tamper.log").read_text().lower():
            raise RuntimeError("The corruption test failed for the wrong reason")
    if launch("verified-again", ["verify", str(snapshot)]) != verified:
        raise RuntimeError("Untouched training snapshot changed")
    return dict(
        resumed=resumed["metrics"]["resumed"],
        paired=fresh["metrics"]["paired_success"],
        retries=fresh["metrics"]["retries"],
        corrupt_copy_rejected=True,
        verified=verified,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    parser.add_argument("--root", type=Path, required=True, help="New, dedicated acceptance directory")
    parser.add_argument("--task", default="libero_classic/libero_goal/8")
    parser.add_argument("--start", type=int, default=50000000)
    parser.add_argument("--profile", default="benchmark_rgb", choices=["robot_rgbd", "benchmark_rgb"])
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--reserve-gib", type=int, default=4)
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
