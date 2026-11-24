import pytest

from alpha_gym.benchmarks.causal_dual_franka_composition.holdout import (
    freeze_composition_holdout,
    independent_composition_programs,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import build_task_definitions


def test_independent_compositions_are_unseen_tuples_with_seen_atoms():
    old = build_task_definitions()
    old_tuples = {tuple(clause.key for clause in item.program.clauses) for item in old}
    train_atoms = {clause.key for item in old if item.split == "train" for clause in item.program.clauses}
    programs = independent_composition_programs()
    assert len(programs) == len({p.program_id for p in programs}) == 24
    assert {p.family for p in programs} == {"color", "source"}
    for program in programs:
        assert tuple(clause.key for clause in program.clauses) not in old_tuples
        assert {clause.key for clause in program.clauses} <= train_atoms


def test_holdout_freezes_once_without_executing_or_training(tmp_path):
    path = tmp_path / "holdout.json"
    result = freeze_composition_holdout(path, namespace="unit-test-only", replicas=2)
    assert result["case_count"] == 48
    assert len({case["episode_id"] for case in result["cases"]}) == 48
    assert result["attempts_per_case"] == 1
    assert result["config"]["min_safe_distance_m"] == 0.000001
    assert result["config"]["handover_min_safe_distance_m"] == 0.0000005
    assert result["config"]["allowed_finger_penetration_m"] == 0.002
    assert result["runtime"] == "CompositionProgramEnv"
    assert "training" in result["never_use_for"]
    with pytest.raises(FileExistsError):
        freeze_composition_holdout(path, namespace="unit-test-only", replicas=2)
