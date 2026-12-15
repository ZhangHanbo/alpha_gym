"""Score one full frozen split of Dual Franka ordered composition v1."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import EpisodePlan
from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import (
    CAMERAS,
    HORIZON,
    PROTOCOL_ID,
    REPLICAS,
    population,
)
from alpha_gym.benchmarks.reproducibility import file_sha256
from alpha_gym.envs.rollout import Policy
from alpha_gym.evaluation import qualification
from alpha_gym.simulations.controllers import JOINT_POSITION

Row = dict[str, Any]


def _open(plan: EpisodePlan):
    import alpha_gym as gym

    case = gym.resolve_case(
        PROTOCOL_ID, task=f"composition/{plan.task_id}", instance=plan.replica_index, split=plan.split
    )
    return gym.make_env(case)


def _identity(plan: EpisodePlan) -> Row:
    return {
        "episode_id": plan.episode_id,
        "env_id": "dual_franka",
        "task_id": f"composition/{plan.task_id}",
        "instance": plan.replica_index,
        "split": plan.split,
        "family": plan.program.family,
        "seed": plan.scene_seed,
    }


def _policy_input(obs: Row) -> Row:
    # A positive field list keeps depth, extrinsics and future diagnostics private.
    return {
        "instruction": obs["instruction"],
        "proprioception": obs["proprioception"].copy(),
        "cameras": {name: {"rgb": obs["cameras"][name]["rgb"].copy()} for name in CAMERAS},
    }


def _attempt(plan: EpisodePlan, policy: Policy, *, manifest: str, reset_sha256: str) -> Row:
    result: Row = {
        **_identity(plan),
        "success": False,
        "terminated": False,
        "truncated": False,
        "control_steps": 0,
        "stages_completed": 0,
        "safety_violation": None,
        "failure_code": None,
        "reset_sha256": None,
        "reference_reset_match": False,
    }
    phase = "reset"
    try:
        with _open(plan) as env:
            observation, info = env.reset()
            expected = {
                "env_id": "dual_franka",
                "protocol_id": PROTOCOL_ID,
                "manifest_sha256": manifest,
                "task_id": f"composition/{plan.task_id}",
                "program_id": plan.task_id,
                "replica_index": plan.replica_index,
                "seed": plan.scene_seed,
                "split": plan.split,
                "horizon": HORIZON,
                "control_step": 0,
            }
            if any(info.get(k) != v for k, v in expected.items()):
                raise ValueError("Resolved episode does not match the frozen case")
            result["reset_sha256"] = info["reset_sha256"]
            result["reference_reset_match"] = info["reset_sha256"] == reset_sha256
            spec = env.action_spec
            if spec.contract != JOINT_POSITION or spec.shape != (18,) or spec.frame != "joint":
                raise ValueError("Unexpected control contract")
            if (
                observation["instruction"] != plan.task_name_en
                or observation["proprioception"].shape != (16,)
                or tuple(observation["cameras"]) != CAMERAS
            ):
                raise ValueError("Unexpected policy observation")
            phase = "policy_reset"
            reset = getattr(policy, "reset", None)
            if reset is not None:
                reset()
            for step in range(1, HORIZON + 1):
                phase = "policy"
                action = policy(_policy_input(observation), {}, spec)
                phase = "step"
                observation, _, terminated, truncated, info = env.step(action)
                if info["control_step"] != step:
                    raise ValueError("Nonsequential simulator control steps")
                native = info["program"]
                result.update(
                    control_steps=step,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    safety_violation=bool(info["safety_violation"]),
                    failure_code=native["failure_code"],
                )
                if not native["failure_code"]:
                    stages = 0
                    for ids, required in zip(
                        native["covered_objects"], native["required_counts"], strict=True
                    ):
                        if len(ids) != required:
                            break
                        stages += 1
                    result["stages_completed"] = stages
                if bool(truncated) != (step == HORIZON):
                    raise ValueError("Truncation outside the fixed horizon")
                if terminated or truncated:
                    if bool(info["success"]) != bool(native["success"]) or (
                        bool(native["success"])
                        and (
                            not terminated
                            or result["safety_violation"]
                            or result["stages_completed"] != 3
                            or native["failure_code"]
                            or not native["ordered_coverage_complete"]
                            or not native["final_released_stable"]
                        )
                    ):
                        raise ValueError("Inconsistent native outcome")
                    result.update(success=bool(info["success"]), program=native)
                    break
            else:
                raise ValueError("Simulator did not end at the frozen horizon")
            phase = "close"
    except Exception as error:
        # An uncertain or rejected action always consumes this episode's single attempt.
        result.update(success=False, error_phase=phase, error=f"{type(error).__name__}: {error}")
        if phase == "step" and not result["safety_violation"]:
            result["safety_violation"] = None
    return result


def _metrics(rows: list[Row], rates: np.ndarray) -> Row:
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    violations = sum(r["safety_violation"] is True for r in rows)
    unknown = sum(r["safety_violation"] is None for r in rows)
    return {
        "cases": n,
        "successes": successes,
        "success_rate": successes / n,
        "success_rate_ci95": np.quantile(rates, [0.025, 0.975]).tolist(),
        "stage_completion_rates": [sum(r["stages_completed"] >= i for r in rows) / n for i in (1, 2, 3)],
        "mean_control_steps": sum(r["control_steps"] for r in rows) / n,
        "safety_violations": violations,
        "safety_unknown": unknown,
        "safety_violation_rate": violations / (n - unknown) if n > unknown else None,
        "terminated": sum(r["terminated"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "errors": sum("error" in r for r in rows),
        "reset_mismatches": sum(not r["reference_reset_match"] for r in rows),
    }


def _summary(rows: list[Row], engine_match: bool) -> Row:
    """Resample whole programs within each equally represented family."""
    rng = np.random.default_rng(0)
    families = {}
    replicates = []
    for family in ("color", "source"):
        subset = [r for r in rows if r["family"] == family]
        programs: dict[str, list[bool]] = defaultdict(list)
        for row in subset:
            programs[row["task_id"]].append(row["success"])
        if not programs or len({len(group) for group in programs.values()}) != 1:
            raise ValueError("Missing or unbalanced family")
        rates = [np.mean(group) for group in programs.values()]
        samples = rng.choice(rates, size=(10_000, len(rates))).mean(axis=1)
        replicates.append(samples)
        families[family] = _metrics(subset, samples)
    overall = _metrics(rows, np.mean(replicates, axis=0))
    return {
        "type": "summary",
        "split": rows[0]["split"],
        "protocol_id": PROTOCOL_ID,
        "comparable": engine_match and not overall["errors"] and not overall["reset_mismatches"],
        "overall": overall,
        "families": families,
        "interval": "95% percentile bootstrap, 10000 draws of whole programs within family, seed 0",
    }


def _write(stream: TextIO, row: Row) -> None:
    stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def evaluate(*, split: str, policy: Policy, policy_name: str, policy_version: str, output: Path) -> Row:
    """Run the complete split. An interrupted file remains evidence of every started attempt."""
    if split not in REPLICAS or not policy_name.strip() or not policy_version.strip() or not callable(policy):
        raise ValueError("Choose dev/eval and identify a callable policy and version")
    if output.exists():
        raise FileExistsError(output)
    reference = qualification.verify()
    manifest = file_sha256(qualification.REFERENCE)
    engine = qualification.engine_identity()
    engine_match = engine == reference["engine"]
    plans = [p for p in population() if p.split == split]
    with output.open("x", encoding="utf-8") as stream:
        _write(
            stream,
            {
                "type": "run",
                "schema": 1,
                "protocol_id": PROTOCOL_ID,
                "manifest_sha256": manifest,
                "split": split,
                "cases": len(plans),
                "policy": policy_name,
                "policy_version": policy_version,
                "engine": engine,
                "reference_engine_match": engine_match,
                "attempts_per_case": 1,
            },
        )
        rows = []
        for plan in plans:
            _write(stream, {"type": "start", **_identity(plan)})
            result = _attempt(
                plan,
                policy,
                manifest=manifest,
                reset_sha256=reference["qualification"]["reset_sha256"][plan.episode_id],
            )
            _write(stream, {"type": "result", **result})
            rows.append(result)
        summary = _summary(rows, engine_match)
        _write(stream, summary)
        return summary


def main(argv: Sequence[str] | None = None) -> int:
    from alpha_gym.envs._rollout_cli import _policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, help="Importable module:callable")
    parser.add_argument("--policy-version", required=True, help="Frozen model and code revision")
    parser.add_argument("--split", choices=tuple(REPLICAS), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL path")
    args = parser.parse_args(argv)
    try:
        summary = evaluate(
            split=args.split,
            policy=_policy(args.policy),
            policy_name=args.policy,
            policy_version=args.policy_version,
            output=args.output,
        )
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        parser.error(f"{type(error).__name__}: {error}")
    print(json.dumps(summary, indent=2))
    return 0 if summary["comparable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
