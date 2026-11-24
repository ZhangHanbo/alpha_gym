"""A separate, unrun composition holdout; historical test_* stays development."""

from __future__ import annotations

import itertools
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    atomic_write_json,
    canonical_json_sha256,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.legacy_schema import Clause, ProgramSpec, stable_int
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import build_task_definitions
from alpha_gym.benchmarks.reproducibility import dependency_identity, source_identity


def _semantics(program: ProgramSpec) -> tuple[str, ...]:
    return tuple(clause.key for clause in program.clauses)


def independent_composition_programs() -> tuple[ProgramSpec, ...]:
    """24 new ordered three-clause programs with seen atomic marginals.

    Legacy macros execute selectors 0,1,2 or 2,1,0. The new population fixes
    orders 0,2,1 and 1,2,0, crossed with all six target permutations and both
    color/source families. No historical program has either ordered tuple.
    """
    programs = []
    for family in ("color", "source"):
        for targets in itertools.permutations(range(3)):
            for order in ((0, 2, 1), (1, 2, 0)):
                programs.append(
                    ProgramSpec(
                        f"holdout3_{family}_t{''.join(map(str, targets))}_o{''.join(map(str, order))}",
                        tuple(Clause(family, targets[selector], selector) for selector in order),
                        family,
                    )
                )
    definitions = build_task_definitions()
    old_semantics = {_semantics(item.program) for item in definitions}
    if any(_semantics(program) in old_semantics for program in programs):
        raise AssertionError("independent holdout overlaps a historical development program")
    train_atoms = {
        clause.key for item in definitions if item.split == "train" for clause in item.program.clauses
    }
    if any(clause.key not in train_atoms for program in programs for clause in program.clauses):
        raise AssertionError("holdout introduces an unseen atomic marginal")
    return tuple(programs)


def freeze_composition_holdout(
    path: Path,
    *,
    namespace: str,
    replicas: int = 50,
    horizon: int = 20_000,
) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError("independent holdout manifests cannot be overwritten")
    if not namespace.strip() or replicas < 1:
        raise ValueError("holdout requires a fresh namespace and positive replica count")
    from alpha_gym.benchmarks.causal_dual_franka_composition.plans import DEFAULT_SEED_NAMESPACE

    if namespace == DEFAULT_SEED_NAMESPACE:
        raise ValueError("holdout must use a fresh scene namespace")
    programs = independent_composition_programs()
    from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config

    config = replace(composition_sim_config(), max_control_steps=horizon, terminate_on_success=True)
    cases = [
        {
            "episode_id": f"{program.program_id}_r{replica:02d}",
            "program": program.to_dict(),
            "instruction": program.text_en,
            "scene_seed": stable_int(f"{namespace}:{program.program_id}:scene:{replica}"),
            "expert_seed": stable_int(f"{namespace}:{program.program_id}:expert:{replica}"),
        }
        for program in programs
        for replica in range(replicas)
    ]
    value = {
        "schema_version": 1,
        "role": "unrun_independent_ordered_composition_holdout",
        "historical_test_role": "development_regression",
        "namespace": namespace,
        "selection": "two unused selector orders x all target permutations x color/source",
        "program_count": len(programs),
        "case_count": len(cases),
        "attempts_per_case": 1,
        "implementation": source_identity(),
        "engine": dependency_identity(include_data=True),
        "config": asdict(config),
        "runtime": "CompositionProgramEnv",
        "initial_configuration": "sampled_deterministic",
        "safety_profile": "historical_composition_1um_0.5um_with_unchanged_2mm_actual_contact_gate",
        "never_use_for": ["training", "normalization", "model_selection", "controller_debugging"],
        "failure_policy": (
            "retain every outcome; any subsequent adaptation retires this version to development"
        ),
        "cases": cases,
    }
    value["protocol_sha256"] = canonical_json_sha256(value)
    atomic_write_json(path, value)
    return value
