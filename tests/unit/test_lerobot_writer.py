"""LeRobot v2 dataset writer + reader round-trip."""

import json
from pathlib import Path

import numpy as np

from alpha_gym.baselines.dataset_io import (
    CODEBASE_VERSION,
    AlphaGymDataset,
    Episode,
)


def _make_episode(T: int = 4, qdim: int = 7, adim: int = 8, ep_idx: int = 0) -> Episode:
    return Episode(
        qpos=(np.arange(T * qdim, dtype=np.float32).reshape(T, qdim) + ep_idx),
        action=(np.arange(T * adim, dtype=np.float32).reshape(T, adim) + ep_idx),
        rewards=np.arange(T, dtype=np.float32),
        terminated=np.array([False] * (T - 1) + [True]),
        success=True,
        task_id="object_centric.causal_dual_franka_v1",
        embodiment="franka",
        sim_backend="pybullet",
        seed=ep_idx,
        language_instruction="pick the cube",
    )


def test_roundtrip_two_episodes(tmp_dataset_root: Path):
    ds = AlphaGymDataset(root=tmp_dataset_root)
    ds.add(_make_episode(ep_idx=0))
    ds.add(_make_episode(ep_idx=1))
    ds.meta["robot_type"] = "panda"
    ds.save()

    # Layout assertions
    assert (tmp_dataset_root / "meta" / "info.json").exists()
    assert (tmp_dataset_root / "meta" / "episodes.jsonl").exists()
    assert (tmp_dataset_root / "meta" / "tasks.jsonl").exists()
    assert (tmp_dataset_root / "meta" / "stats.json").exists()
    chunk0 = tmp_dataset_root / "data" / "chunk-000"
    assert chunk0.is_dir()
    assert any(chunk0.iterdir()), "no episode files written"

    info = json.loads((tmp_dataset_root / "meta" / "info.json").read_text())
    assert info["codebase_version"] == CODEBASE_VERSION
    assert info["total_episodes"] == 2
    assert info["robot_type"] == "panda"

    # Roundtrip
    loaded = AlphaGymDataset.load(tmp_dataset_root)
    assert len(loaded.episodes) == 2
    np.testing.assert_allclose(loaded.episodes[0].qpos, ds.episodes[0].qpos)
    np.testing.assert_allclose(loaded.episodes[1].action, ds.episodes[1].action)
    assert loaded.episodes[0].language_instruction == "pick the cube"
    assert loaded.episodes[0].seed == 0


def test_episodes_jsonl_one_line_per_ep(tmp_dataset_root: Path):
    ds = AlphaGymDataset(root=tmp_dataset_root)
    for i in range(3):
        ds.add(_make_episode(ep_idx=i))
    ds.save()

    lines = (tmp_dataset_root / "meta" / "episodes.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert {p["episode_index"] for p in parsed} == {0, 1, 2}
    assert all(p["task_id"] == "object_centric.causal_dual_franka_v1" for p in parsed)


def test_tasks_jsonl_dedups(tmp_dataset_root: Path):
    ds = AlphaGymDataset(root=tmp_dataset_root)
    e1 = _make_episode(ep_idx=0)
    e1.task_id = "A"
    e1.language_instruction = "do A"
    e2 = _make_episode(ep_idx=1)
    e2.task_id = "A"
    e2.language_instruction = "do A"
    e3 = _make_episode(ep_idx=2)
    e3.task_id = "B"
    e3.language_instruction = "do B"
    ds.add(e1)
    ds.add(e2)
    ds.add(e3)
    ds.save()
    lines = (tmp_dataset_root / "meta" / "tasks.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    rows = [json.loads(line) for line in lines]
    assert sorted(r["task_id"] for r in rows) == ["A", "B"]
