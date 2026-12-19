"""Run the three fixed, exposed Franka v2 development trials locally in PyBullet."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
from alpha_gym.simulations.controllers import JOINT_POSITION
from alpha_gym.simulations.runtime_v2 import ActionCommand

from ..cases.franka_shift import SHOULDER_VERSION, proposal
from ..harness.adapters.franka import Franka
from ..harness.contracts import EpisodeEnd
from ..util import append, digest, encode, write

SCHEDULE = (
    ("train_atomic_18", 20261224, "7c4b44d36d2c1e156f41a2a70505055dbde49b0beeade95727c2b163945f8217"),
    ("train_any_00", 20261225, "9eeb0d81bc87f144ff603cc6c387787a965d76a6d72c9865335c8127d5f5fd9c"),
    ("train_pair_00", 20261226, "a6265549c12a9b87ef6b14742cbce71b9077d25cd107d7ab068b5c85f824567f"),
)


def _carry(runtime, journal):
    actions = []
    last = None

    class Cameras:
        def __getitem__(self, name):
            if name != "base_0_rgb":
                raise KeyError(name)
            return {"rgb": runtime.render(name).rgb}

    def publish(observation):
        policy = observation["policy"]
        ctx.obs = dict(
            instruction=policy["language"], proprioception=policy["proprio"].copy(), cameras=Cameras()
        )

    def step(action):
        nonlocal last
        values = np.asarray(action, dtype=np.float64).copy()
        if values.shape != (18,) or not np.isfinite(values).all():
            raise ValueError("Invalid native action")
        last = runtime.step(ActionCommand(values, JOINT_POSITION, "joint"))
        actions.append(values)
        ctx.tick += 1
        append(journal, dict(step=ctx.tick, action=values, success=last.info["success"]))
        if last.info["control_step"] != ctx.tick:
            raise RuntimeError("Unexpected control clock")
        if last.terminated or last.truncated:
            raise EpisodeEnd
        publish(last.observation)

    ctx = SimpleNamespace(profile="benchmark_rgb", tick=0, step=step)
    publish(runtime.reset())
    ctx.call = Franka(ctx).execute
    try:
        outcome = ctx.call("carry")
    except EpisodeEnd:
        outcome = dict(status="native_boundary")
    info = last.info if last is not None else {}
    program = info.get("program", {})
    completed = bool(
        last is not None
        and last.terminated
        and info["success"]
        and program["ordered_coverage_complete"]
        and not info["safety_violation"]
    )
    return dict(
        completed=completed,
        steps=ctx.tick,
        actions_digest=digest(actions),
        controller_status=outcome["status"],
        reason=outcome.get("reason"),
        native_success=info.get("success"),
        safety_violation=info.get("safety_violation"),
        ordered_coverage=program.get("ordered_coverage_complete"),
        failure_code=program.get("failure_code"),
        terminated=last.terminated if last is not None else False,
        truncated=last.truncated if last is not None else False,
    )


def _trial(task, seed, expected, journal):
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv

    scene = proposal(seed, shoulder_clearance=True)
    if scene.sha256 != expected or scene.geometry_version != SHOULDER_VERSION:
        raise ValueError("Scene differs from the prespecified development layout")
    definition = next(t for t in build_task_definitions() if t.task_id == task and t.split == "train")
    with CompositionProgramEnv(scene=scene, program=definition.program) as runtime:
        return _carry(runtime, journal)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args(argv).output
    root.mkdir(parents=True, exist_ok=False)
    rows = [
        dict(task=task, seed=seed, scene_digest=expected, status="pending")
        for task, seed, expected in SCHEDULE
    ]
    report: dict = dict(
        schema="alpha_gym.franka.development-dynamics/v1",
        generator=SHOULDER_VERSION,
        controller="benchmark_rgb/carry",
        trials=rows,
        scheduled=len(rows),
        completed=0,
    )
    path = root / "report.json"
    write(path, report)
    for row in rows:
        try:
            trial = _trial(row["task"], row["seed"], row["scene_digest"], root / f"{row['seed']}.jsonl")
            row.update(trial, status="completed" if trial["completed"] else "incomplete")
            report["completed"] += int(trial["completed"])
        except Exception as exc:
            row.update(status="error", error_type=type(exc).__name__, reason=str(exc))
        write(path, report)
    print(encode(report))
    return int(report["completed"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
