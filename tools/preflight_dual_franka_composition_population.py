"""Run one physical episode for every task definition and collect all failures."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import validate_rollout
from alpha_gym.benchmarks.causal_dual_franka_composition.format import atomic_write_json
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
    DEFAULT_SEED_NAMESPACE,
    MAX_GENERATION_ATTEMPTS,
    EpisodePlan,
    build_episode_plans,
    corrective_seed_for_attempt,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
    ROLLOUT_RECIPE,
    generate_program_rollout,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene


def _run(arguments: tuple[EpisodePlan, int]) -> dict[str, Any]:
    plan, max_generation_attempts = arguments
    started = time.time()
    scene = make_composition_scene(plan.scene_seed, domain=plan.scene_domain)
    rejected_attempts: list[dict[str, Any]] = []
    for attempt in range(max_generation_attempts):
        try:
            rollout = generate_program_rollout(
                scene,
                plan.program,
                expert_seed=plan.expert_seed,
                recipe=ROLLOUT_RECIPE,
                corrective_seed=corrective_seed_for_attempt(plan, attempt),
            )
            audit = validate_rollout(scene, plan, rollout)
            return {
                "passed": True,
                "episode_id": plan.episode_id,
                "task_id": plan.task_id,
                "split": plan.split,
                "elapsed_seconds": time.time() - started,
                "generation_attempt": attempt,
                "rejected_attempts": rejected_attempts,
                "routes": [segment.route for segment in rollout.segments],
                "actions": audit["actions"],
                "segments": audit["segments"],
            }
        except Exception as error:
            rejected_attempts.append(
                {
                    "attempt": attempt,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
    return {
        "passed": False,
        "episode_id": plan.episode_id,
        "task_id": plan.task_id,
        "split": plan.split,
        "elapsed_seconds": time.time() - started,
        "generation_attempt": max_generation_attempts,
        "rejected_attempts": rejected_attempts,
        "error_type": rejected_attempts[-1]["error_type"],
        "error": rejected_attempts[-1]["error"],
        "traceback": rejected_attempts[-1]["traceback"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed-namespace", default=DEFAULT_SEED_NAMESPACE)
    parser.add_argument(
        "--replica-index",
        type=int,
        default=0,
        help="Run this zero-based replica for every task definition.",
    )
    parser.add_argument(
        "--replica-stop",
        type=int,
        help="Run replicas in [replica-index, replica-stop); defaults to one replica.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        help="Restrict to this exact task id; repeat to select multiple tasks.",
    )
    parser.add_argument(
        "--episode-id",
        action="append",
        help="Restrict to this exact episode id; repeat to select multiple episodes.",
    )
    parser.add_argument(
        "--max-generation-attempts",
        type=int,
        default=1,
        help=f"Corrective attempts per episode (formal generator default: {MAX_GENERATION_ATTEMPTS}).",
    )
    args = parser.parse_args()
    if args.replica_index < 0:
        parser.error("--replica-index must be non-negative")
    replica_stop = args.replica_index + 1 if args.replica_stop is None else args.replica_stop
    if replica_stop <= args.replica_index:
        parser.error("--replica-stop must be greater than --replica-index")
    plans = build_episode_plans(
        train_replicas=replica_stop,
        eval_replicas=replica_stop,
        seed_namespace=args.seed_namespace,
    )
    selected_tasks = set(args.task_id or ())
    selected_episodes = set(args.episode_id or ())
    plans = tuple(
        plan
        for plan in plans
        if args.replica_index <= plan.replica_index < replica_stop
        and (not selected_tasks or plan.task_id in selected_tasks)
        and (not selected_episodes or plan.episode_id in selected_episodes)
    )
    results: list[dict[str, Any]] = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(_run, (plan, args.max_generation_attempts))
            for plan in plans
        ]
        for future in as_completed(futures):
            results.append(future.result())
            passed = sum(int(row["passed"]) for row in results)
            print(f"preflight {len(results)}/{len(plans)}: {passed} passed", flush=True)
            atomic_write_json(
                args.output,
                {
                    "status": "running",
                    "completed": len(results),
                    "total": len(plans),
                    "passed": passed,
                    "failed": len(results) - passed,
                    "results": sorted(results, key=lambda row: row["episode_id"]),
                },
            )
    passed = sum(int(row["passed"]) for row in results)
    report = {
        "status": "PASS" if passed == len(plans) else "FAIL",
        "completed": len(results),
        "total": len(plans),
        "passed": passed,
        "failed": len(results) - passed,
        "elapsed_seconds": time.time() - started,
        "results": sorted(results, key=lambda row: row["episode_id"]),
    }
    atomic_write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
