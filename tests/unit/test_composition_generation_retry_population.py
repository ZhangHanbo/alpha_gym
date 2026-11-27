import json
from types import SimpleNamespace

import pytest

from alpha_gym.benchmarks.causal_dual_franka.errors import ExpertFailure
from alpha_gym.benchmarks.causal_dual_franka_composition import dataset
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
    build_episode_plans,
    corrective_seed_for_attempt,
)


def checkpoint_arguments(tmp_path):
    root = tmp_path / "dataset/checkpoints/shard_00000"
    root.mkdir(parents=True)
    plan = next(iter(build_episode_plans(train_replicas=1, eval_replicas=1)))
    return {
        "checkpoint_root": root,
        "shard_name": "shard_00000",
        "episode_index": 0,
        "plan": plan,
        "stride": 4,
        "recipe": "franka_corrective_v8",
        "max_generation_attempts": 2,
    }


def test_rejected_attempts_survive_resume_without_extra_seeds(tmp_path, monkeypatch):
    args = checkpoint_arguments(tmp_path)
    calls = []

    def fail(*unused, **kwargs):
        calls.append(kwargs["corrective_seed"])
        raise ExpertFailure("FIXED_FAILURE", "preserve this rejected candidate")

    monkeypatch.setattr(dataset, "generate_program_rollout", fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="exhausted 2 audited attempts"):
            dataset._checkpoint_episode(**args)
    assert calls == [corrective_seed_for_attempt(args["plan"], i) for i in range(2)]
    journal = json.loads((tmp_path / "dataset/attempts/episode_00000.json").read_text())
    assert len(journal["rejected_attempts"]) == 2
    assert [row["attempt"] for row in journal["rejected_attempts"]] == [0, 1]


def test_disk_floor_stops_before_simulation_and_before_attempt_journal(tmp_path, monkeypatch):
    args = checkpoint_arguments(tmp_path)
    monkeypatch.setattr(dataset.shutil, "disk_usage", lambda root: SimpleNamespace(free=100))
    monkeypatch.setattr(
        dataset,
        "generate_program_rollout",
        lambda *args, **kwargs: pytest.fail("simulation ran below reserve"),
    )
    with pytest.raises(RuntimeError, match="low-water"):
        dataset._checkpoint_episode(**args, min_free_bytes=101)
    assert not (tmp_path / "dataset/attempts/episode_00000.json").exists()


def test_windows_copy_fallback_obeys_reserve_before_file_growth(tmp_path, monkeypatch):
    source = tmp_path / "source.npz"
    source.write_bytes(b"frozen trajectory")
    destination = tmp_path / "shard/trajectory.npz"

    def unsupported(*args):
        raise OSError("hardlinks unavailable on this volume")

    monkeypatch.setattr(dataset.os, "link", unsupported)
    monkeypatch.setattr(dataset.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match="before payload publication"):
        dataset._link_or_copy(source, destination, root=tmp_path, min_free_bytes=1)
    assert not destination.exists()


@pytest.mark.parametrize(
    "stage,error_type",
    [
        ("control", RuntimeError),
        ("control", OSError),
        ("control", MemoryError),
        ("control", PermissionError),
        ("control", AssertionError),
        ("validation", RuntimeError),
        ("validation", OSError),
        ("validation", MemoryError),
    ],
)
def test_infrastructure_and_unknown_software_failures_preserve_same_attempt(
    tmp_path, monkeypatch, stage, error_type
):
    args = checkpoint_arguments(tmp_path)
    calls = []

    def generate(*unused, **kwargs):
        calls.append(kwargs["corrective_seed"])
        if stage == "control":
            raise error_type("synthetic engineering fault")
        return object()

    def validate(*unused):
        raise error_type("synthetic engineering fault")

    monkeypatch.setattr(dataset, "generate_program_rollout", generate)
    monkeypatch.setattr(dataset, "validate_rollout", validate)
    for _ in range(2):
        with pytest.raises(error_type, match="synthetic engineering fault"):
            dataset._checkpoint_episode(**args)
    assert calls == [corrective_seed_for_attempt(args["plan"], 0)] * 2
    journal = json.loads((tmp_path / "dataset/attempts/episode_00000.json").read_text())
    assert journal["rejected_attempts"] == []
    assert journal["attempt"] == 0
    assert journal["corrective_seed"] == calls[0]
    assert not list(tmp_path.rglob("*.npz"))
