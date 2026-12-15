"""Reset-only physical qualification. Never call a policy or use expert rollouts."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp_compose import protocol
from alpha_gym.benchmarks.franka_dual_pnp_compose.format import canonical_json_sha256
from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import (
    EpisodePlan,
    build_episode_plans,
    build_task_definitions,
)
from alpha_gym.benchmarks.franka_dual_pnp_compose.rollout import composition_sim_config
from alpha_gym.benchmarks.franka_dual_pnp_compose.scene import make_composition_scene
from alpha_gym.benchmarks.reproducibility import dependency_identity, file_sha256, loaded_source_root
from alpha_gym.simulations.controllers import JOINT_POSITION

REFERENCE = Path(protocol.__file__).with_name("qualification.json")


def qualify_reset(plan: EpisodePlan) -> dict[str, Any]:
    """Exercise the actual v1 runtime at step zero, checking all policy sensors."""
    from alpha_gym.benchmarks.franka_dual_pnp_compose.runtime import CompositionProgramEnv

    row: dict[str, Any] = {"episode_id": plan.episode_id}
    try:
        scene = make_composition_scene(plan.scene_seed)
        with CompositionProgramEnv(scene=scene, program=plan.program, instruction=plan.task_name_en) as env:
            state = env.reset(seed=plan.scene_seed)
            policy = state["policy"]
            if policy["language"] != plan.task_name_en or policy["proprio"].shape != (16,):
                raise ValueError("Wrong initial observation")
            if (
                not np.isfinite(policy["proprio"]).all()
                or env.progress.active_clause != 0
                or env.progress.required != [3, 3, 3]
                or env.progress.allowed_ids != set(range(9))
            ):
                raise ValueError("Invalid initial state")
            row["reset_sha256"] = protocol.physical_digest(state["debug"])
            for camera, shape in zip(
                protocol.CAMERAS, ((288, 384, 3), (384, 288, 3), (384, 288, 3)), strict=True
            ):
                rgb = env.render(camera).rgb
                if rgb.shape != shape or rgb.dtype != np.uint8 or rgb.min() == rgb.max():
                    raise ValueError(f"Invalid {camera} RGB frame: {rgb.shape}, {rgb.dtype}")
            if env.world.control_step != 0:
                raise ValueError("Qualification advanced the episode")
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    return row


def audit(workers: int) -> list[dict[str, Any]]:
    """Keep failed resets in the audit, with exactly one row per declared episode."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(qualify_reset, protocol.population(), chunksize=2))


def engine_identity() -> dict[str, Any]:
    """Capture relative asset and implementation hashes without leaking local paths."""
    identity = dependency_identity()
    for package in identity["packages"].values():
        package.pop("loaded_file", None)
        package["implementation_sha256"] = canonical_json_sha256(package.pop("implementation_files_sha256"))
    identity["panda_assets_sha256"] = canonical_json_sha256(identity.pop("panda_asset_sha256"))
    return identity


def source_identity() -> dict[str, str]:
    """Bind protocol, evaluator and simulation code independently of the checkout."""
    package = loaded_source_root() / "alpha_gym"
    paths = ["scenes/library/franka_dual_pnp_v1.yaml"]
    for directory, names in (
        ("evaluation", "franka qualification"),
        ("benchmarks", "placement reproducibility"),
        (
            "benchmarks/franka_dual_pnp_compose",
            "protocol holdout legacy_schema plans rollout runtime scene format",
        ),
        ("benchmarks/franka_dual_pnp", "env programs scene"),
        ("simulations", "controllers runtime_v2"),
        ("simulations/pybullet", "action collision config franka grasp supervisor world"),
        ("scenes", "spec"),
        ("playground", "presets"),
    ):
        paths.extend(f"{directory}/{name}.py" for name in names.split())
    return {path: file_sha256(package / path) for path in paths}


def _layout(seed: int, domain: str) -> str:
    # Exclude every identifier and retain only physical geometry and appearance.
    scene = make_composition_scene(seed, domain=domain)
    return canonical_json_sha256(
        [scene.initial_positions, scene.initial_yaws, scene.half_extents_m, scene.legacy_colors]
    )


def leakage_checks() -> dict[str, Any]:
    """Compare against all historical replicas, including validation and old test sets."""
    tasks = protocol.definitions()
    plans = protocol.population()
    previous_tasks = build_task_definitions()
    previous_plans = build_episode_plans()

    def semantics(task):
        return tuple(c.key for c in task.program.clauses)

    historical = {semantics(t) for t in previous_tasks}
    dev = {semantics(t) for t in tasks if t.split == "dev"}
    evaluation = {semantics(t) for t in tasks if t.split == "eval"}
    train_atoms = {a for t in previous_tasks if t.split == "train" for a in semantics(t)}
    eval_atoms = {a for program in evaluation for a in program}
    instruction_overlap = {t.task_name_en for t in tasks if t.split == "eval"} & {
        t.task_name_en for t in (*previous_tasks, *tasks) if t.split != "eval"
    }
    if (
        len(tasks) != 48
        or len(dev) != 24
        or len(evaluation) != 24
        or not dev <= historical
        or evaluation & (dev | historical)
        or eval_atoms - train_atoms
        or instruction_overlap
        or len({t.task_name_en for t in tasks}) != len(tasks)
        or Counter((t.split, t.program.family) for t in tasks)
        != {(s, f): 12 for s in ("dev", "eval") for f in ("color", "source")}
    ):
        raise ValueError("Incorrect program balance, ordered program leakage or unseen atomic clause")
    old_scenes = {(p.scene_seed, p.scene_domain) for p in previous_plans}
    old_seeds = {s for s, _ in old_scenes}
    seeds = {p.scene_seed for p in plans}
    if (
        Counter(p.split for p in plans) != {"dev": 120, "eval": 1200}
        or len({p.episode_id for p in plans}) != len(plans)
        or len(seeds) != len(plans)
        or seeds & old_seeds
    ):
        raise ValueError("Incorrect split counts, repeated episode or scene seed leakage")
    layouts = {_layout(p.scene_seed, p.scene_domain) for p in plans}
    if len(layouts) != len(plans) or any(_layout(s, d) in layouts for s, d in old_scenes):
        raise ValueError("Repeated physical scene layout")
    return {
        "historical_tasks": len(previous_tasks),
        "historical_episodes": len(previous_plans),
        "historical_distinct_seeds": len(old_seeds),
        "historical_order_overlap": {"dev": len(dev & historical), "eval": len(evaluation & historical)},
        "eval_instruction_overlap": len(instruction_overlap),
        "eval_unseen_train_atoms": len(eval_atoms - train_atoms),
        "distinct_new_scene_seeds": len(seeds),
        "distinct_new_layouts": len(layouts),
        "historical_seed_overlap": 0,
        "historical_layout_overlap": 0,
    }


def specification() -> dict[str, Any]:
    """Everything needed to identify a v1 run, separate from engine qualification."""
    plans = protocol.population()
    return {
        "protocol_id": protocol.PROTOCOL_ID,
        "env_id": "dual_franka",
        "attempts_per_case": 1,
        "runtime": "CompositionProgramEnv",
        "initial_configuration": "sampled_deterministic",
        "selection": "2 families x 6 target permutations x 2 selector orders per split",
        "selector_orders": {"dev": ["012", "210"], "eval": ["021", "120"]},
        "scene_namespaces": {s: protocol.scene_namespace(s) for s in protocol.REPLICAS},
        "primary_metric": "full ordered native success rate across all attempts",
        "historical_test_role": "development_regression",
        "eval_exclusions": ["training", "model selection", "tuning", "retry", "case replacement"],
        "action_contract": JOINT_POSITION,
        "observation": {
            "cameras": protocol.CAMERAS,
            "channels": "rgb",
            "proprioception": 16,
            "language": "en",
        },
        "config": asdict(replace(composition_sim_config(), terminate_on_success=True)),
        "tasks": [
            {
                "task_id": f"composition/{t.task_id}",
                "split": t.split,
                "family": t.program.family,
                "clauses": [clause.key for clause in t.program.clauses],
                "instruction": t.task_name_en,
                "scene_seeds": [p.scene_seed for p in plans if p.task_id == t.task_id],
            }
            for t in protocol.definitions()
        ],
        "files_sha256": source_identity(),
    }


def _validate_resets(resets: dict[str, str]) -> None:
    expected = {p.episode_id for p in protocol.population()}
    if (
        set(resets) != expected
        or len(set(resets.values())) != len(expected)
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in resets.values())
    ):
        raise ValueError("Missing, malformed or repeated measured reset fingerprint")


def qualified_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != len(protocol.population()) or any("error" in row for row in rows):
        raise ValueError("Incomplete physical qualification or failed reset")
    resets = {row["episode_id"]: row["reset_sha256"] for row in rows}
    _validate_resets(resets)
    report = {
        "schema": 1,
        "specification": specification(),
        "leakage_checks": leakage_checks(),
        "engine": engine_identity(),
        "qualification": {
            "resets": len(rows),
            "rgb_frames": 3 * len(rows),
            "policy_steps": 0,
            "failures": 0,
            "reset_sha256": resets,
        },
    }
    return {**report, "content_sha256": canonical_json_sha256(report)}


def verify(path: Path = REFERENCE) -> dict[str, Any]:
    """Offline integrity check. Compare the installed protocol and scoring sources."""
    report = json.loads(path.read_bytes())
    expected = report.pop("content_sha256")
    if (
        expected != canonical_json_sha256(report)
        or report["schema"] != 1
        or report["qualification"]["failures"] != 0
        or report["qualification"]["policy_steps"] != 0
        or report["qualification"]["resets"] != 1320
        or report["qualification"]["rgb_frames"] != 3960
    ):
        raise ValueError("Damaged qualification manifest")
    if canonical_json_sha256(report["specification"]) != canonical_json_sha256(specification()):
        raise ValueError("Installed protocol, engine sources or scoring rules differ from qualification")
    _validate_resets(report["qualification"]["reset_sha256"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Run a fresh physical audit and write a new file")
    args = parser.parse_args()
    if args.output is None:
        report = verify()
        if report["leakage_checks"] != leakage_checks():
            raise ValueError("Historical leakage check failed")
        print(f"Verified {protocol.PROTOCOL_ID} {file_sha256(REFERENCE)}")
        return
    if args.output.exists() or args.workers < 1:
        parser.error("Select a new output file and a positive worker count")
    rows = audit(args.workers)
    failures = [r for r in rows if "error" in r]
    report = qualified_manifest(rows) if not failures else {"failed_resets": failures}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    if failures:
        raise SystemExit(f"{len(failures)} failed resets. See {args.output}")
    print(f"Qualified {len(rows)} cases {file_sha256(args.output)}")


if __name__ == "__main__":
    main()
