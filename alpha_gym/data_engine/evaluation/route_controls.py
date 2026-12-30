"""Post-hoc route and shadow interventions on the frozen E0.6 development population."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..cases.route_cohort import SEEDS
from ..recording import sha
from ..util import digest, write
from .route_acquisition import check_reset, image_pin, map_jobs, pinned, runtime_for
from .route_analysis import assess
from .route_execution import _rollout, select, validate_results
from .route_study import load_choices, policy

CELLS = ("native", "direct", "unshadowed", "unshadowed_direct")


class _ShadowOff:
    """A render-only delegate for one world, never a process-wide PyBullet modification."""

    def __init__(self, backend):
        self.backend = backend
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def getCameraImage(self, *args, **kwargs):
        if kwargs.get("shadow") != 1:
            raise ValueError("Unexpected native shadow setting")
        self.calls += 1
        return self.backend.getCameraImage(*args, **dict(kwargs, shadow=0))


class _View:
    def __init__(self, runtime, initial, shadows):
        self.initial = initial
        self.runtime = runtime
        self.shadows = shadows

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def reset(self):
        """Consume the verified initial observation once without re-stepping a settled world."""
        if self.initial is None or self.runtime.world.control_step != 0:
            raise RuntimeError("Expected one unconsumed initial observation")
        obs, self.initial = self.initial, None
        return obs

    def render(self, camera):
        if self.shadows:
            return self.runtime.render(camera)
        world = self.runtime.world
        backend = world.p
        proxy = _ShadowOff(backend)
        world.p = proxy
        try:
            frame = self.runtime.render(camera)
        finally:
            world.p = backend
        if proxy.calls != 1:
            raise ValueError("The shadow change did not reach the renderer exactly once")
        return frame


def direct(model):
    """Keep candidate logits bit-identical. Select direct on every nonempty candidate set."""
    weights = np.array(model["weights"], dtype=float)
    weights[:, 1:] = 0
    weights[0, 1] = 1
    return dict(model, weights=weights.tolist())


def matches_source(left, right):
    return all(left.get(k) == right.get(k) for k in ("source", "target")) and (
        right["tool"] == ("abstain" if left["tool"] == "abstain" else "direct_left")
    )


def _cell(job):
    row, audit, model, cell, path = job
    path.touch(exist_ok=False)
    try:
        with runtime_for(row) as runtime:
            initial = runtime.reset()
            state = check_reset(runtime, row, initial["policy"])
            if (
                state["state"] != audit["state"]
                or image_pin(runtime.render("base_0_rgb").rgb) != audit["rgb"]
            ):
                raise ValueError("Native baseline changed before intervention")
            view = _View(runtime, initial, shadows=not cell.startswith("unshadowed"))
            frame = view.render("base_0_rgb").rgb
            pin = image_pin(frame)
            condition = direct(model) if cell.endswith("direct") else model
            decision = policy(frame, condition)
            # Check the same initial frame, state and decision again before dispatch.
            result = _rollout(view, row, dict(audit, rgb=pin), condition, decision, path)
            result.update(initial=pin, choice=decision, score=assess(row, audit, decision))
    except Exception as exc:
        result = dict(status="error", error=type(exc).__name__, reason=str(exc))
    trial = dict(key=row["key"], arm=cell, trace=sha(path), **result)
    write(path.with_suffix(".json"), trial)
    return trial


def upstream(root, pin):
    result = pinned(root / "report.json", pin)
    repeat = pinned(root / "replay/results.json", result["replay_digest"])
    original = pinned(root / "execution/results.json", repeat["replay_of"])
    plan, audits, frozen, _, choices = load_choices(root, original["predictions"])
    if original["code"] != sha(Path(__file__).with_name("route_execution.py")) or result["provisional"]:
        raise ValueError("Original execution is provisional or changed")
    validate_results(plan["schedule"], original["results"], root / "execution", False)
    return plan, audits, frozen, choices, original


def code():
    engine = Path(__file__).resolve().parents[1]
    package = engine.parent
    paths = [
        "data_engine/evaluation/route_controls.py",
        "data_engine/evaluation/route_analysis.py",
        "data_engine/evaluation/route_execution.py",
        "benchmarks/franka_dual_pnp_compose/runtime.py",
        "benchmarks/franka_dual_pnp_compose/scene.py",
        "benchmarks/franka_dual_pnp_compose/plans.py",
        "simulations/pybullet/world.py",
        "simulations/pybullet/config.py",
        "simulations/pybullet/franka.py",
    ]
    return {p: sha(package / p) for p in paths}


def run(root, pin, workers):
    plan, audits, frozen, _, _ = upstream(root, pin)
    model = next(m for m in frozen["models"] if m["arm"] == "rgb" and m["seed"] == SEEDS[0])
    folder = root / "controls-v2"
    folder.mkdir()
    states = {r["key"]: r for r in audits}
    jobs = [
        (row, states[row["key"]], model, cell, folder / f"{row['key']}-{cell}.jsonl")
        for row in select(plan["schedule"], False)
        for cell in CELLS
    ]
    manifest = dict(
        report=pin,
        model=digest(model),
        direct_model=digest(direct(model)),
        code=code(),
        slots=[[j[0]["key"], j[3]] for j in jobs],
    )
    write(folder / "schedule.json", manifest)
    results = map_jobs(_cell, jobs, workers)
    data = dict(**manifest, results=results)
    write(folder / "results.json", data)
    return digest(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected-digest", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    print(run(args.root, args.expected_digest, args.workers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
