"""Native development rollouts with a frozen policy and an independent repeat subset."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alpha_gym.simulations.controllers import JOINT_POSITION
from alpha_gym.simulations.runtime_v2 import ActionCommand

from ..cases.route_cohort import ARMS, SEEDS
from ..harness.adapters.franka import Franka
from ..harness.adapters.franka_route import execute
from ..harness.contracts import EpisodeEnd
from ..recording import sha
from ..util import append, digest, write
from .route_acquisition import check_reset, image_pin, map_jobs, pinned, runtime_for
from .route_study import load_choices, policy

POLICIES = (*ARMS, "teacher")


def _rollout(runtime, row, audit, model, expected, path):
    """Use only the current camera, language and measured proprioception in the controller."""
    obs = runtime.reset()["policy"]
    if check_reset(runtime, row, obs)["state"] != audit["state"]:
        raise ValueError("Reset state changed")
    initial = runtime.render("base_0_rgb").rgb
    if image_pin(initial) != audit["rgb"]:
        raise ValueError("Initial frame mismatch")
    decision = policy(initial, model)
    if digest(decision) != digest(expected):
        raise ValueError("Live decision differs from frozen prediction")
    return execute_decision(runtime, obs, decision, path)


def execute_decision(runtime, obs, decision, path):
    """Drive the common skill after an evaluator has checked the initial state and decision."""
    last = None
    safety = False
    calls = []
    pictures = []

    class Cameras:
        def __getitem__(self, name):
            if name != "base_0_rgb":
                raise KeyError(name)
            rgb = runtime.render(name).rgb
            pictures.append([ctx.tick, image_pin(rgb)])
            return {"rgb": rgb}

    def publish(observation):
        ctx.obs = dict(
            instruction=observation["language"],
            proprioception=observation["proprio"].copy(),
            cameras=Cameras(),
        )

    def step(action):
        nonlocal last, safety
        values = np.asarray(action, dtype=np.float64).copy()
        if values.shape != (18,) or not np.isfinite(values).all():
            raise ValueError("Malformed command")
        append(path, dict(step=ctx.tick, command=values))
        last = runtime.step(ActionCommand(values, JOINT_POSITION, "joint"))
        ctx.tick += 1
        info = last.info
        safety |= bool(info["safety_violation"])
        if info["control_step"] != ctx.tick:
            raise ValueError("Native clock mismatch")
        publish(last.observation["policy"])
        append(
            path,
            dict(
                step=ctx.tick,
                proprio=ctx.obs["proprioception"],
                success=info["success"],
                terminated=last.terminated,
                truncated=last.truncated,
                safety=info["safety_violation"],
                ordered=info["program"]["ordered_coverage_complete"],
                failure=info["program"].get("failure_code"),
            ),
        )
        if last.terminated or last.truncated or safety:
            raise EpisodeEnd

    ctx = SimpleNamespace(tick=0, profile="benchmark_rgb", step=step)
    publish(obs)
    controller = Franka(ctx)

    def call(name, **arguments):
        calls.append([ctx.tick, name])
        return controller.execute(name, **arguments)

    ctx.call = call
    try:
        outcome = execute(ctx, decision)
    except EpisodeEnd:
        outcome = dict(status="native_boundary")
    info = last.info if last is not None else {}
    program = info.get("program", {})
    success = bool(
        last and last.terminated and info["success"] and program["ordered_coverage_complete"] and not safety
    )
    return dict(
        success=success,
        steps=ctx.tick,
        safety=safety,
        decision=digest(decision),
        calls=calls,
        frames=pictures,
        status="observed",
        controller=outcome["status"],
        reason=outcome.get("reason"),
        stage=outcome.get("stage"),
        native_success=info.get("success"),
        failure=program.get("failure_code"),
        ordered=program.get("ordered_coverage_complete"),
        terminated=bool(last and last.terminated),
        truncated=bool(last and last.truncated),
    )


def _job(job):
    row, audit, arm, model, expected, path = job
    path.touch(exist_ok=False)
    try:
        with runtime_for(row) as runtime:
            result = _rollout(runtime, row, audit, model, expected, path)
    except Exception as exc:
        result = dict(status="error", error=type(exc).__name__, reason=str(exc))
    value = dict(key=row["key"], arm=arm, trace=sha(path), **result)
    write(path.with_suffix(".json"), value)
    return value


def select(schedule, replay):
    dev = [r for r in schedule if r["split"] == "development"]
    return dev[:1] if replay else dev


def validate_results(schedule, results, folder, replay):
    expected = [(r["key"], a) for r in select(schedule, replay) for a in POLICIES]
    if [(r["key"], r["arm"]) for r in results] != expected:
        raise ValueError("Execution schedule mismatch")
    for trial in results:
        path = folder / f"{trial['key']}-{trial['arm']}.jsonl"
        if not path.is_file() or sha(path) != trial["trace"]:
            raise ValueError("Execution journal changed")


def run(root, pin, workers, *, replay=False):
    if replay:
        original = pinned(root / "execution/results.json", pin)
        if original["code"] != sha(Path(__file__)):
            raise ValueError("Runner changed after execution")
        predictions = original["predictions"]
    else:
        predictions = pin
    plan, rows, frozen, _, choices = load_choices(root, predictions)
    if replay:
        validate_results(plan["schedule"], original["results"], root / "execution", False)
    models = {m["arm"]: m for m in frozen["models"] if m["seed"] == SEEDS[0]}
    expected = {(c["key"], c["arm"]): c["decision"] for c in choices if c["seed"] in (SEEDS[0], None)}
    audits = {r["key"]: r for r in rows}
    folder = root / ("replay" if replay else "execution")
    folder.mkdir()
    jobs = [
        (r, audits[r["key"]], a, models.get(a), expected[r["key"], a], folder / f"{r['key']}-{a}.jsonl")
        for r in select(plan["schedule"], replay)
        for a in POLICIES
    ]
    manifest = dict(
        predictions=predictions,
        code=sha(Path(__file__)),
        seed=SEEDS[0],
        slots=[[j[0]["key"], j[2]] for j in jobs],
        replay_of=pin if replay else None,
    )
    write(folder / "schedule.json", manifest)
    results = map_jobs(_job, jobs, workers)
    validate_results(plan["schedule"], results, folder, replay)
    data = dict(**manifest, results=results)
    if replay:
        data["matched"] = [
            r["status"] == "observed" and r == old for r, old in zip(results, original["results"])
        ]
    write(folder / "results.json", data)
    return digest(data)
