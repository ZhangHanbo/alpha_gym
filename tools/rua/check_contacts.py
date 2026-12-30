"""Inspect logged RoboCasa robot contacts on a trusted host, outside the training mounts.

Uses the recorded state at each control tick. A contact point is not a force
or an impact. This supplemental audit never changes selection or actor inputs.
"""

from __future__ import annotations

import argparse
import math
import runpy
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from alpha_gym.data_engine.tasks.restock import REFERENCE
from alpha_gym.data_engine.util import digest, encode, file_hash, read, rows, write


def _geometry(env):
    """Use the actual moving drawer subtree, not the entire cabinet."""
    model = env.model
    kitchen = env._backend._native.unwrapped.env
    slide = model.joint(kitchen.drawer.name + "_slidejoint")
    labels = {int(model.jnt_bodyid[slide.id]): "drawer", env.table: "board"}
    labels.update(dict.fromkeys(env.bodies.values(), "jar"))
    names = [model.body(i).name for i in range(model.nbody)]
    for i, name in enumerate(names):
        if name.startswith(("gripper", "robot0_")):
            labels[i] = "robot"
        if i:
            labels.setdefault(i, labels.get(int(model.body_parentid[i]), "scene"))
    return [(labels.get(int(i), "scene"), names[int(i)] or f"body-{i}") for i in model.geom_bodyid]


def _track(worlds, steps, reset, geometry):
    """Count distinct ticks as well as points. Multiple points can describe a single touch."""
    if steps <= 0:
        raise ValueError("Expected a recorded trajectory")
    categories = defaultdict(set)
    details: dict[tuple[str, str, str], dict] = {}
    tick = -1
    for tick, event in enumerate(worlds):
        world = event["world"]
        if event["step"] != tick or (tick == 0 and digest(world) != reset):
            raise ValueError("Different reset or missing control tick")
        for a, b, separation, _ in world["contacts"]:
            if min(a, b) < 0 or max(a, b) >= len(geometry) or not math.isfinite(separation):
                raise ValueError("Invalid logged contact")
            robot, other = geometry[a], geometry[b]
            if other[0] == "robot":
                robot, other = other, robot
            if robot[0] != "robot" or other[0] == "robot":
                continue
            category = other[0]
            categories[category].add(tick)
            if category not in {"scene", "board"}:
                continue
            key = category, robot[1], other[1]
            record = details.setdefault(
                key,
                dict(
                    category=category,
                    link=robot[1],
                    body=other[1],
                    first=tick,
                    last=-1,
                    ticks=0,
                    points=0,
                    max_overlap_mm=0.0,
                ),
            )
            if record["last"] != tick:
                record["ticks"] += 1
                record["last"] = tick
            record["points"] += 1
            record["max_overlap_mm"] = max(record["max_overlap_mm"], round(-separation * 1000, 5))
    if tick != steps:
        raise ValueError("Incomplete world journal")
    return dict(
        states=tick + 1,
        ticks={k: len(v) for k, v in categories.items()},
        details=[details[k] for k in sorted(details)],
    )


def _observe(case, geometry):
    from alpha_gym.data_engine.rua.teacher import _states

    root, item = Path(case["folder"]), case["item"]
    report = dict(
        slot=item["slot"],
        profile=case["profile"],
        reset=item["reset"],
        paired=case["paired"],
        public=None,
        expert=None,
    )
    if item["rollout"] and item["steps"]:
        worlds = rows(root / item["rollout"] / "private/world.jsonl")
        report["public"] = _track(worlds, item["steps"], item["reset"], geometry)
    if item["expert"] and item["teacher_steps"]:
        teacher = root / item["expert"] / "private/teacher"
        trials = read(teacher / "evaluation.json")["trials"]
        # The last attempt is the execution exported on success. Keep failed
        # attempts separate from any earlier planning or discarded resets.
        report["expert"] = _track(
            _states(teacher / str(len(trials) - 1)), trials[-1]["steps"], item["reset"], geometry
        )
    if report["paired"] and (report["public"] is None or report["expert"] is None):
        raise ValueError("Missing paired trajectory")
    return report


def _rejection(case, reason):
    """Account for a native layout refusal without fabricating a first state."""
    item = case["item"]
    if (
        item["status"] != "layout_rejected"
        or item["reset"] is not None
        or item["steps"]
        or item["teacher_steps"]
        or item["expert"] is not None
        or item["accepted"]
        or item["teacher_success"]
        or case["paired"]
    ):
        raise ValueError("Unexpected native layout rejection")
    failure = read(Path(case["folder"]) / item["rollout"] / "failure.json")
    if (
        failure["case"] != item["case"]
        or failure["profile"] != case["profile"]
        or failure["phase"] != "collection"
        or failure["error_type"] != "TrainingLayoutError"
        or failure["before_reset"] is not True
        or failure["reason"] != reason
    ):
        raise ValueError("Native layout rejection changed")
    return dict(
        slot=item["slot"],
        profile=case["profile"],
        reset=None,
        paired=False,
        public=None,
        expert=None,
        rejection=reason,
    )


def _worker(job):
    from alpha_gym import make_env
    from alpha_gym.data_engine.privileged.state import state
    from alpha_gym.data_engine.tasks.bindings import bind_task, camera_case
    from alpha_gym.data_engine.tasks.production import production_row, validate_production
    from alpha_gym.data_engine.tasks.restock import TrainingLayoutError

    row = production_row(REFERENCE, job["slot"])
    with make_env(camera_case(validate_production(row), "state_only")) as raw:
        env = bind_task(raw, row, sensor_profile="state_only")
        try:
            env.reset()
        except TrainingLayoutError as exc:
            return [_rejection(c, str(exc)) for c in job["cases"]]
        identity = digest(state(env))
        if any(c["item"]["reset"] != identity for c in job["cases"]):
            raise ValueError("Cannot match the native model to the recorded reset")
        geometry = _geometry(env)
        return [_observe(c, geometry) for c in job["cases"]]


def _inputs(audit):
    from alpha_gym.data_engine.rua.evidence import verified_report

    from . import check_replay

    pending = {}
    for group in audit["groups"].values():
        if group["task"] == REFERENCE:
            for row in group["extended"]["trials"]:
                key = group["profile"], row["slot"]
                if key in pending:
                    raise ValueError("Duplicate contact input")
                pending[key] = row
    if not pending:
        raise ValueError("No RoboCasa long tracks")
    cases = defaultdict(list)
    reports = check_replay._sources(audit)
    for path in sorted({path for path, _ in reports.values()}):
        if read(path)["task"] != REFERENCE:
            continue
        for run, folder, _, item in verified_report(path, REFERENCE):
            key = run["profile"], item["slot"]
            if key not in pending:
                continue
            row = pending.pop(key)
            paired = item["accepted"] and item["teacher_success"]
            if (
                run["identity"] != row["run"]
                or item["reset"] != row["reset"]
                or paired != row["paired"]
                or item["status"] != row["status"]
                or (item["reset"] is None) != (item["status"] == "layout_rejected")
            ):
                raise ValueError("Unmatched slot or reset")
            cases[int(item["slot"])].append(
                dict(profile=key[0], folder=str(folder), item=item, paired=paired)
            )
    if pending:
        raise ValueError("Missing contact inputs")
    return cases


def audit(source, installation):
    from . import check_replay

    doc = check_replay._load(source, "alpha_gym.rua.long_review/v1")
    prefix, cfg = check_replay.verified_installation(installation, doc["wheel"])
    launcher = runpy.run_path(str(prefix / "rua"))
    name = "robocasa365"
    runtime = cfg["runtimes"][name]
    command = launcher["command"](name, runtime)[:2] + [str(Path(__file__).resolve()), "--worker"]
    environment = launcher["environment"](name, runtime)
    records = []
    for slot, cases in sorted(_inputs(doc).items()):
        with tempfile.TemporaryDirectory(prefix="rua-contacts-") as tmp:
            job = Path(tmp) / "input.json"
            write(job, dict(slot=slot, cases=cases))
            subprocess.run([*command, str(job)], cwd=tmp, env=environment, check=True)
            result = read(job.with_name("output.json"))
            if len(result) != len(cases):
                raise ValueError("Incomplete contact result")
            records.extend(result)
            print(encode(dict(slot=slot, profiles=len(cases))), flush=True)
    body = dict(
        schema="alpha_gym.rua.kitchen_contacts/v1",
        wheel=doc["wheel"],
        source=file_hash(source),
        checker=file_hash(Path(__file__)),
        records=records,
    )
    return dict(**body, sha256=digest(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--horizon", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.output.is_symlink() or (args.output.exists() and not args.verify_only):
        raise FileExistsError(args.output)
    if args.output.resolve().parent != args.horizon.resolve().parent:
        raise ValueError("Save the host-only audit beside the private horizon report")
    report = audit(args.horizon, args.installation)
    if args.verify_only:
        if read(args.output) != report:
            raise ValueError("Contact audit changed")
    else:
        write(args.output, report)
    print(encode(dict(records=len(report["records"]), sha256=report["sha256"])))


if __name__ == "__main__":
    if __package__:
        main()
    else:
        # Isolated installed-runtime entrypoint. No repository modules needed.
        parser = argparse.ArgumentParser()
        parser.add_argument("--worker", type=Path, required=True)
        job = parser.parse_args().worker
        write(job.with_name("output.json"), _worker(read(job)))
