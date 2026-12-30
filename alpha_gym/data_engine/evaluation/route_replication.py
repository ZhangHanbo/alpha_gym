"""Compare raw and calibrated public images under native shadows on two fresh families."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

from ..cases.franka_intervention import scenes
from ..cases.franka_replication import FAMILIES, scene
from ..cases.franka_shift import clearance
from ..cases.route_cohort import CONDITIONS, SEEDS, TASK, history
from ..datasets.geometry import bottleneck
from ..harness.adapters.franka_photometry import calibrate, correct
from ..harness.adapters.franka_route import INSTRUCTION
from ..recording import sha
from ..util import digest, write
from .route_acquisition import image, image_pin, map_jobs, pinned
from .route_analysis import assess
from .route_controls import code
from .route_execution import execute_decision
from .route_study import load_models, policy

VIEWS = ("raw", "calibrated")


def layout(family, seed, condition):
    base = scene(family, seed)
    variant = scenes(seed)[condition]
    return replace(
        variant,
        geometry_version=f"{base.geometry_version}_{variant.geometry_version}",
        initial_positions=tuple(
            (x, y, z) for (x, y, _), z in zip(base.initial_positions, variant.half_extents_m)
        ),
    )


def schedule():
    records = []
    for i, family in enumerate(FAMILIES):
        for j in range(8):
            seed = 20266000 + 16 * (8 * i + j) + 8 * (j % 2) + i
            for condition in CONDITIONS:
                spec = layout(family, seed, condition)
                clearance(spec, spec.initial_positions)
                target = int(np.argmax(spec.half_extents_m))
                side = spec.initial_sources[target]
                if side != 2 * ((j % 2) ^ (condition == "swap")):
                    raise ValueError("Unexpected intervention assignment")
                records.append(
                    dict(
                        key=f"{family}-{j}-{condition}",
                        family=family,
                        parent=seed,
                        condition=condition,
                        scene=spec.sha256,
                        target=target,
                        route={0: "direct_left", 2: "stage_right"}[side],
                    )
                )
    return records


def separation(records, xy, refs):
    if len(xy) != len(records) or not refs:
        raise ValueError("Missing exposure or reset")
    cross = min(
        bottleneck(xy[i], xy[j])
        for i, j in combinations(range(len(records)), 2)
        if records[i]["family"] != records[j]["family"]
    )
    previous = min(bottleneck(points, other) for points in xy for other in refs.values())
    return dict(cross_m=cross, previous_m=previous, passed=min(cross, previous) > 0.05)


def _runtime(row):
    from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv

    spec = layout(row["family"], row["parent"], row["condition"])
    if row["scene"] != spec.sha256:
        raise ValueError("Replication scene drift")
    task = next(t for t in build_task_definitions() if t.task_id == TASK and t.split == "train")
    return CompositionProgramEnv(scene=spec, program=task.program)


def _start(runtime, row):
    obs = runtime.reset()["policy"]
    support, robot = runtime.object_contact_forces()
    xyz = np.array([runtime.entity_state(f"block_{i}").pose_wxyz[:3] for i in range(9)])
    if (
        runtime.world.control_step != 0
        or obs["language"] != INSTRUCTION
        or runtime.progress.report()["success"]
        or not np.all(support > 0)
        or not np.all(robot == 0)
        or np.argmax(xyz[:, 2]) != row["target"]
    ):
        raise ValueError("Invalid physical start")
    clearance(runtime.composition_scene, xyz)
    rgb = runtime.render("base_0_rgb").rgb
    return (
        obs,
        rgb,
        dict(key=row["key"], xy=xyz[:, :2].tolist(), state=digest([xyz, obs["proprio"]]), rgb=image_pin(rgb)),
    )


def _capture(job):
    row, path = job
    try:
        with _runtime(row) as runtime:
            _, rgb, audit = _start(runtime, row)
            np.save(path, rgb, allow_pickle=False)
            return audit
    except Exception as exc:
        return dict(key=row["key"], error=type(exc).__name__, reason=str(exc))


class _PublicCamera:
    def __init__(self, runtime, pairs):
        self.runtime = runtime
        self.pairs = pairs

    def render(self, name):
        frame = self.runtime.render(name)
        return replace(frame, rgb=correct(frame.rgb, self.pairs))

    def step(self, action):
        return self.runtime.step(action)


def _execute(job):
    row, audit, name, model, pairs, path = job
    path.touch(exist_ok=False)
    try:
        with _runtime(row) as runtime:
            obs, rgb, observed = _start(runtime, row)
            if observed != audit:
                raise ValueError("Native reset or RGB drift")
            view = _PublicCamera(runtime, pairs) if name == "calibrated" else runtime
            frame = view.render("base_0_rgb").rgb
            expected = correct(rgb, pairs) if name == "calibrated" else rgb
            if not np.array_equal(frame, expected):
                raise ValueError("Inconsistent observation transformation")
            choice = policy(frame, model)
            result = execute_decision(view, obs, choice, path)
            result.update(initial=image_pin(frame), choice=choice, score=assess(row, audit, choice))
    except Exception as exc:
        result = dict(status="error", error=type(exc).__name__, reason=str(exc))
    trial = dict(key=row["key"], arm=name, trace=sha(path), **result)
    write(path.with_suffix(".json"), trial)
    return trial


def implementation():
    engine = Path(__file__).resolve().parents[1]
    return dict(
        **code(),
        **{
            p: sha(engine / p)
            for p in (
                "cases/franka_replication.py",
                "evaluation/route_replication.py",
                "evaluation/route_evidence.py",
                "harness/adapters/franka_photometry.py",
            )
        },
    )


def prepare(root, pin, census, workers):
    plan, old, frozen, _ = load_models(root, pin)
    refs = history(census)
    if digest(refs) != plan["history"]:
        raise ValueError("Wrong exposure history")
    refs.update({r["key"]: r["xy"] for r in old})
    pairs = calibrate(
        image(root / "acquisition/train" / f"{i:03d}.npy", rgb)
        for i, rgb in enumerate(frozen["training_frames"])
    )
    records = schedule()
    xy = [
        np.asarray(layout(r["family"], r["parent"], r["condition"]).initial_positions)[:, :2] for r in records
    ]
    folder = root / "replication"
    folder.mkdir()
    manifest = dict(
        frozen=pin,
        code=implementation(),
        calibration=pairs,
        schedule=records,
        proposed=separation(records, xy, refs),
        history=digest(refs),
    )
    write(folder / "plan.json", manifest)
    if not manifest["proposed"]["passed"]:
        raise ValueError("Overlapping proposals")
    audits = map_jobs(_capture, [(r, folder / f"{r['key']}.npy") for r in records], workers)
    errors = [r for r in audits if "error" in r]
    settled = {} if errors else separation(records, [r["xy"] for r in audits], refs)
    data = dict(plan=digest(manifest), audits=audits, settled=settled)
    write(folder / "acquired.json", data)
    if errors or not settled["passed"]:
        raise ValueError("Incomplete or overlapping reset inventory")
    return digest(data)


def run(root, pin, workers):
    folder = root / "replication"
    capture = pinned(folder / "acquired.json", pin)
    plan = pinned(folder / "plan.json", capture["plan"])
    records = plan["schedule"]
    if (
        records != schedule()
        or plan["code"] != implementation()
        or not capture["settled"]["passed"]
        or not plan["proposed"]["passed"]
    ):
        raise ValueError("Replication checks failed")
    _, _, frozen, _ = load_models(root, plan["frozen"])
    model = next(m for m in frozen["models"] if m["arm"] == "rgb" and m["seed"] == SEEDS[0])
    out = folder / "rollouts"
    jobs = []
    for r, audit in zip(records, capture["audits"], strict=True):
        if audit["key"] != r["key"]:
            raise ValueError("Misaligned capture")
        image(folder / f"{r['key']}.npy", audit["rgb"])
        for name in VIEWS:
            jobs.append((r, audit, name, model, plan["calibration"], out / f"{r['key']}-{name}.jsonl"))
    out.mkdir()
    results = map_jobs(_execute, jobs, workers)
    data = dict(acquisition=pin, model=digest(model), results=results)
    write(out / "results.json", data)
    return digest(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "execute"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-digest", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--census", type=Path)
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        if not args.census:
            parser.error("Use --census to verify previous exposures")
        print(prepare(args.root, args.expected_digest, args.census, args.workers))
    else:
        print(run(args.root, args.expected_digest, args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
