"""Matched interventions on the first public Franka pickup request. No action dispatch."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alpha_gym.data_engine.cases.franka_intervention import scenes
from alpha_gym.data_engine.cases.franka_shift import build_task_definitions, clearance
from alpha_gym.data_engine.harness.adapters.franka import Franka
from alpha_gym.data_engine.util import digest, encode, write

SEEDS = range(20262000, 20262016)
CONDITIONS = ("base", "swap", "sham")
TASK = "train_atomic_18"
INSTRUCTION = "move the largest 1 blocks to the left target zone."


def first_request(rgb):
    """The controller sees only RGB, a constant instruction and the public clock at zero."""
    ctx = SimpleNamespace(
        profile="benchmark_rgb",
        tick=0,
        obs={"instruction": INSTRUCTION, "cameras": {"base_0_rgb": {"rgb": rgb}}},
    )
    controller = Franka(ctx)
    requests: list[dict] = []

    def intercept(tool, **arguments):
        if tool == "locate" and not requests:
            return controller.locate()
        if tool != "plan_motion" or requests:
            raise RuntimeError("Unexpected decision before the first plan")
        requests.append(arguments)
        return dict(status="refused", reason="diagnostic_boundary")

    ctx.call = intercept
    result = controller.carry()
    if not requests:
        return dict(status="no_request", reason=result.get("reason", result["status"]))
    source = requests[0]["source"]
    return dict(status="requested", arm=requests[0]["arm"], xy=source["xy"], size_m=source["size"])


def assess(request, target, arm, xy):
    picked = None
    if request["status"] == "requested":
        point = np.asarray(request["xy"], dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all() or request["arm"] not in ("left", "right"):
            raise ValueError("Invalid public request")
        matches = np.flatnonzero(np.linalg.norm(xy - point, axis=1) <= 0.01)
        if len(matches) == 1:
            picked = int(matches[0])
    return dict(
        request=request,
        picked=picked,
        arm_hit=request.get("arm") == arm,
        hit=picked == target and request.get("arm") == arm,
    )


def observe(scene, program, target, arm):
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv

    clearance(scene, scene.initial_positions)
    with CompositionProgramEnv(scene=scene, program=program) as runtime:
        policy = runtime.reset()["policy"]
        if policy["language"] != INSTRUCTION or runtime.progress.report()["success"]:
            raise ValueError("Unexpected goal or initially solved")
        support, robot = runtime.object_contact_forces()
        if not (np.all(support > 0) and np.all(robot == 0)):
            raise ValueError("Unsupported object or robot contact")
        rgb = np.ascontiguousarray(runtime.render("base_0_rgb").rgb)
        request = first_request(rgb.copy())
        settled = np.asarray([runtime.entity_state(f"block_{i}").pose_wxyz[:3] for i in range(9)])
        clearance(scene, settled)
        if runtime.world.control_step != 0 or np.argmax(settled[:, 2]) != target:
            raise ValueError("Changed clock or invalid settled target")
        return dict(
            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            settled_xy_m=settled[:, :2].tolist(),
            **assess(request, target, arm, settled[:, :2]),
        )


def summarize(rows):
    expected = [(seed, condition) for seed in SEEDS for condition in CONDITIONS]
    if [(r["seed"], r["condition"]) for r in rows] != expected:
        raise ValueError("Expected the complete fixed intervention schedule")
    triplets = [rows[i : i + 3] for i in range(0, len(rows), 3)]
    for a, b, c in triplets:
        if (
            a["target"] == b["target"]
            or a["target"] != c["target"]
            or a["arm"] == b["arm"]
            or a["arm"] != c["arm"]
        ):
            raise ValueError("Invalid matched targets")
    return dict(
        scheduled=len(rows),
        errors=sum(r["status"] == "error" for r in rows),
        no_request=sum(r.get("request", {}).get("status") == "no_request" for r in rows),
        hits={name: sum(r["hit"] for r in rows if r["condition"] == name) for name in CONDITIONS},
        paired_arm_hits=sum(a["arm_hit"] + b["arm_hit"] for a, b, _ in triplets),
        both_correct=sum(a["hit"] and b["hit"] for a, b, _ in triplets),
        all_correct=sum(a["hit"] and b["hit"] and c["hit"] for a, b, c in triplets),
        sham_stable=sum(
            a.get("picked") is not None and a["picked"] == c.get("picked") for a, _, c in triplets
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args(argv).output
    output.mkdir(parents=True, exist_ok=False)
    definition = next(t for t in build_task_definitions() if t.task_id == TASK and t.split == "train")
    population = {seed: scenes(seed) for seed in SEEDS}
    rows = []
    for seed, triplet in population.items():
        for condition in CONDITIONS:
            scene = triplet[condition]
            target = int(np.argmax(scene.half_extents_m))
            side = {0: "left", 2: "right"}[scene.initial_sources[target]]
            rows.append(dict(seed=seed, condition=condition, target=target, arm=side, scene=scene.sha256))
    plan = dict(task=TASK, instruction=INSTRUCTION, schedule=rows)
    write(output / "plan.json", plan)
    report = dict(
        plan_digest=digest(plan), rows=[dict(r, status="pending", hit=False, arm_hit=False) for r in rows]
    )
    report_path = output / "report.json"
    write(report_path, report)
    for row in report["rows"]:
        scene = population[row["seed"]][row["condition"]]
        try:
            result = observe(scene, definition.program, row["target"], row["arm"])
            row.update(result, status="observed")
        except Exception as exc:
            row.update(status="error", error_type=type(exc).__name__, reason=str(exc))
        write(report_path, report)
    summary = summarize(report["rows"])
    report["summary"] = summary
    write(report_path, report)
    print(encode(dict(summary=summary, report_digest=digest(report), plan_digest=report["plan_digest"])))
    return int(summary["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
