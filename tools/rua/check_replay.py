"""Replay every paired long trajectory in a check_horizon report using its installed simulator.

Use on the collection host. Each pair runs in an isolated process, without
writing to either the original collection or the training dataset.
"""

from __future__ import annotations

import argparse
import runpy
import subprocess
import tempfile
from math import isclose, isfinite
from pathlib import Path

from alpha_gym.data_engine.rua.setup import exclusive
from alpha_gym.data_engine.tasks.restock import REFERENCE as RESTOCK
from alpha_gym.data_engine.util import digest, encode, file_hash, read, write

from .check_horizon import EXTENSIONS, PROFILES, TRACKS

WORKER = Path(__file__).resolve().with_name("replay_horizon.py")


def _load(path, schema):
    doc = read(path)
    if doc.pop("sha256") != digest(doc) or doc["schema"] != schema:
        raise ValueError("Changed verification result")
    return doc


def _validate_probe(probe, metric, task, ticks):
    duration = ticks * metric["seconds"] / metric["steps"]
    fixture = probe["drawer"]
    if (
        probe["kind"] != "detached_fixed_surroundings"
        or not isclose(probe["seconds"], duration, abs_tol=1e-6)
        or len(probe["checks"]) != ticks
        or probe["ticks"] != ticks
        or (fixture is not None) != (task == RESTOCK)
    ):
        raise ValueError("Invalid settling window")
    if fixture is not None:
        span, terminal = fixture["span_m"], fixture["terminal_opening_m"]
        if (
            not isfinite(span)
            or span <= 0
            or not isfinite(terminal)
            or not isclose(terminal / span, fixture["terminal_fraction"], abs_tol=1e-10)
            or fixture["terminal_fraction"] > 0.05
        ):
            raise ValueError("Inconsistent terminal drawer state")
    holds = []
    for i, check in enumerate(probe["checks"], 1):
        items = check["items"]
        drawer = check["drawer_delta_m"]
        if (
            check["tick"] != i
            or set(items) != {"first", "second", "third"}
            or (drawer is not None) != (task == RESTOCK)
            or (drawer is not None and (not isfinite(drawer) or drawer < 0))
            or (check["opening_m"] is not None) != (task == RESTOCK)
            or any(
                type(p["placed"]) is not bool or not isfinite(p["drift_m"]) or p["drift_m"] < 0
                for p in items.values()
            )
        ):
            raise ValueError("Missing, invalid or repeated probe evidence")
        supported = all(p["placed"] for p in items.values())
        if fixture is not None:
            opening = check["opening_m"]
            if not isfinite(opening) or not isclose(abs(terminal - opening), drawer, abs_tol=1e-10):
                raise ValueError("Inconsistent signed drawer position")
            supported &= opening / span <= 0.05
        holds.append(supported)
        # Preserve the original absolute-motion diagnostic even when travel is
        # toward the closed position. The two verdicts answer separate questions.
        retained = all(p["placed"] for p in items.values()) and (drawer is None or drawer <= 0.005)
        if retained is not check["retained"]:
            raise ValueError("Settling verdict differs from physical evidence")
    if probe["retained_last_three"] is not all(c["retained"] for c in probe["checks"][-3:]) or probe[
        "retained_ticks"
    ] != sum(c["retained"] for c in probe["checks"]):
        raise ValueError("Wrong retained tick count")
    return dict(
        goal_ticks=sum(holds),
        goal_last_three=all(holds[-3:]),
        terminal_fraction=fixture["terminal_fraction"] if fixture else None,
        final_fraction=probe["checks"][-1]["opening_m"] / span if fixture else None,
        closing_travel_m=terminal - probe["checks"][-1]["opening_m"] if fixture else None,
    )


def _validate_teacher(record, metric):
    if record["matched_actions"] != metric["steps"]:
        raise ValueError("Teacher command reconstruction incomplete")
    phases = record["phases"]
    expected = [
        "carry_" + event["effect"].removeprefix("on(").removesuffix(")").replace(",", "_")
        for event in metric["events"]
        if event["effect"] != "native"
    ]
    if sorted(phases, key=lambda k: phases[k]["start"]) != expected:
        raise ValueError("Teacher phases differ from physical order")
    for i, key in enumerate(expected):
        start = phases[key]["start"]
        end = phases[expected[i + 1]]["start"] if i + 1 < len(expected) else metric["steps"]
        mismatch = phases[key]["first_difference"]
        if not 0 <= start < end <= metric["steps"] or (mismatch is not None and not start <= mismatch < end):
            raise ValueError("Invalid fixed-plan comparison")
    return dict(
        matched_actions=record["matched_actions"],
        compared_carries=len(expected),
        different_carries=sum(p["first_difference"] is not None for p in phases.values()),
        search=record["search"],
    )


def _check_result(path, info, trial, report_hash, ticks):
    doc = _load(path, "alpha_gym.rua.horizon_replay/v2")
    expected = dict(
        task=info["task"],
        profile=info["profile"],
        reset=trial["reset"],
        report=report_hash,
        slot=int(trial["slot"]),
        checker=file_hash(WORKER),
    )
    if any(doc[k] != v for k, v in expected.items()):
        raise ValueError("Replay does not belong to this cohort or checker")
    result = {}
    for key in TRACKS:
        data = doc[key]
        metric = trial["measurement"][key]
        probe = data["probe"]
        if data["exact_states"] != metric["steps"] + 1 or data["steps"] != metric["steps"]:
            raise ValueError("Incomplete replay")
        holding = _validate_probe(probe, metric, info["task"], ticks)
        if key == "public" and data["teacher"]:
            raise ValueError("Unexpected teacher command on the public track")
        missing = []
        for event, observed in zip(metric["events"], data["events"], strict=True):
            if event["step"] != observed["step"] or event["effect"] != observed["effect"]:
                raise ValueError("Replay operation differs from recorded transition")
            if event["effect"] == "native":
                continue
            follow = observed["follow_up"]
            if (
                observed["onset"]["placed"] is not True
                or len(follow) != event["following_steps"]
                or sum(p["placed"] for p in follow) != event["supported_steps"]
            ):
                raise ValueError("Contact history disagrees with the recorded episode")
            if any(not p["placed"] for p in follow):
                missing.append(
                    dict(
                        stage=event["stage"],
                        effect=event["effect"],
                        loss_ticks=[i for i, p in enumerate(follow, 1) if not p["placed"]],
                        recovered=follow[-1]["placed"],
                        max_drift_m=max(p["drift_m"] for p in follow),
                    )
                )
        result[key] = dict(
            exact_states=data["exact_states"],
            interruptions=missing,
            probe_ticks=probe["ticks"],
            retained_ticks=probe["retained_ticks"],
            retained_last_three=probe["retained_last_three"],
            max_probe_drift_m=max(p["drift_m"] for c in probe["checks"] for p in c["items"].values()),
            max_drawer_delta_m=max((c["drawer_delta_m"] or 0) for c in probe["checks"]),
            teacher=_validate_teacher(data["teacher"], metric) if key == "expert" else None,
            **holding,
        )
    return result


def verified_installation(installation, wheel=None):
    """Reopen the pinned files when checkout and collector may differ."""
    root = Path(installation).resolve(strict=True)
    cfg = read(root / "deployment.json")
    if wheel is None:
        wheel = cfg["wheel"]
    if cfg["schema"] != "alpha_gym.rua.deploy/v1" or cfg["wheel"] != wheel or Path(cfg["prefix"]) != root:
        raise ValueError("Use the same installed release as the production jobs")
    for rel, expected in cfg["files"].items():
        target = root / rel
        if target.resolve() != target or not target.is_relative_to(root) or file_hash(target) != expected:
            raise ValueError(f"Modified deployment file {rel}")
    archives = [
        k for k, v in cfg["files"].items() if k.startswith("dist/") and k.endswith(".whl") and v == wheel
    ]
    if "rua" not in cfg["files"] or len(archives) != 1 or "site/alpha_gym/__init__.py" not in cfg["files"]:
        raise ValueError("Incomplete installation")
    return root, cfg


def _runtime(installation, wheel):
    root, cfg = verified_installation(installation, wheel)
    launcher = runpy.run_path(str(root / "rua"))

    def replay(name, report, slot, destination, ticks):
        runtime = cfg["runtimes"][name]
        env = launcher["environment"](name, runtime)
        command = launcher["command"](name, runtime)[:2]
        command += [str(WORKER), str(report), str(slot), str(destination), "--ticks", str(ticks)]
        with tempfile.TemporaryDirectory(prefix="rua-native-replay-") as tmp:
            subprocess.run(command, cwd=tmp, env=env, check=True)

    return replay


def _sources(doc):
    lookup = {}
    for name, checksum in doc["reports"].items():
        path = Path(name).resolve(strict=True)
        if file_hash(path) != checksum:
            raise ValueError("Source report changed after horizon audit")
        report = read(path)
        for item in report["items"]:
            key = (report["run"], item["slot"])
            if key in lookup:
                raise ValueError("Overlapping inputs")
            lookup[key] = path, checksum
    return lookup


def check(audit, installation, output, *, ticks=10, verify_only=False):
    if not 3 <= ticks <= 100:
        raise ValueError("Use 3–100 ticks")
    doc = _load(audit, "alpha_gym.rua.long_review/v1")
    out = output.resolve()
    lookup = _sources(doc)
    worker = _runtime(installation, doc["wheel"])
    records = []
    seen = set()
    for group, info in doc["groups"].items():
        task, profile = info["task"], info["profile"]
        if task not in EXTENSIONS or profile not in PROFILES or group != f"{profile}/{task}":
            raise ValueError("Invalid replay group")
        env = task.partition("/")[0]
        for item in info["extended"]["trials"]:
            if not item["paired"]:
                continue
            slot = int(item["slot"])
            path, checksum = lookup[item["run"], item["slot"]]
            target = out / profile / env / f"{slot:09d}.json"
            if target.resolve() != target or target in seen:
                raise ValueError("Indirect or duplicate output")
            seen.add(target)
            if not target.exists() and not verify_only:
                with exclusive(target.with_suffix(".lock")):
                    if not target.exists():
                        worker(env, path, slot, target, ticks)
            result = _check_result(target, info, item, checksum, ticks)
            records.append(
                dict(
                    group=group,
                    slot=slot,
                    file=str(target.relative_to(out)),
                    sha256=file_hash(target),
                    **result,
                )
            )
            print(
                encode(
                    dict(group=group, slot=slot, retained=[result[k]["retained_last_three"] for k in TRACKS])
                ),
                flush=True,
            )
    if not records:
        raise ValueError("No paired samples to replay")
    passed = sum(all(r[k]["retained_last_three"] for k in TRACKS) for r in records)
    goals = sum(all(r[k]["goal_last_three"] for k in TRACKS) for r in records)
    summary = dict(
        schema="alpha_gym.rua.replay_summary/v2",
        audit=file_hash(audit),
        wheel=doc["wheel"],
        checker=file_hash(WORKER),
        pairs=len(records),
        retained=passed,
        goal_retained=goals,
        ticks=ticks,
        states=sum(r[k]["exact_states"] for r in records for k in TRACKS),
        records=records,
    )
    if not verify_only:
        write(out / f"{audit.stem}.json", dict(**summary, sha256=digest(summary)))
    else:
        if summary != _load(out / f"{audit.stem}.json", summary["schema"]):
            raise ValueError("Summary differs from the individual native replays")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=10)
    parser.add_argument("--verify-only", action="store_true")
    result = check(**vars(parser.parse_args()))
    print(encode({k: v for k, v in result.items() if k != "records"}))
    if result["pairs"] != result["retained"] or result["pairs"] != result["goal_retained"]:
        raise SystemExit(3)
