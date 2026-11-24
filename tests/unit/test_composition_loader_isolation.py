# ruff: noqa: E402 -- optional torch/Arrow dependencies must be checked before imports
"""Split enforcement uses interleaved rows in one real Parquet row group."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from alpha_gym.benchmarks.causal_dual_franka_composition.format import EXACT_STATE_FIELDS, FORMAT_VERSION
from alpha_gym.benchmarks.causal_dual_franka_composition.loader import (
    DualFrankaSampleDataset,
    assert_disjoint,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.samples import SAMPLE_SCHEMA
from alpha_gym.simulations.controllers import JOINT_POSITION


def fixture(root, *, version=FORMAT_VERSION, fingerprint_overlap=False):
    shard = root / "shards/shard_000"
    shard.mkdir(parents=True)
    episodes = [
        dict(
            episode_id=e,
            split=s,
            task_name_en="move block",
            initial_state_fingerprint="same" if fingerprint_overlap else e,
            trajectory=f"shards/shard_000/{e}.npz",
            num_frames=1,
        )
        for e, s in [("train_a", "train"), ("eval_a", "test_id")]
    ]
    for row in episodes:
        shapes = {
            "arm_qpos": (1, 2, 7),
            "arm_qvel": (1, 2, 7),
            "finger_qpos": (1, 2, 2),
            "finger_qvel": (1, 2, 2),
            "ee_pose_wxyz": (1, 2, 7),
            "gripper_width_m": (1, 2),
            "object_pose_wxyz": (1, 9, 7),
            "object_velocity": (1, 9, 6),
        }
        arrays = {key: np.zeros(shapes[key], dtype=np.float64) for key in EXACT_STATE_FIELDS}
        arrays["native_command_fixed_point"] = np.ones(0, dtype=np.bool_)
        np.savez(shard / (row["episode_id"] + ".npz"), **arrays)
    (shard / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in episodes))
    (shard / "segment_labels.jsonl").write_text(
        "\n".join(
            json.dumps(
                dict(
                    episode_id=r["episode_id"], segment_index=0, teacher_input={"history": ["oracle answer"]}
                )
            )
            for r in episodes
        )
    )
    rows = []
    for i in range(6):
        e = episodes[i % 2]
        rows.append(
            dict(
                schema_version=version,
                action_contract=JOINT_POSITION,
                sample_key=str(i),
                episode_index=i % 2,
                episode_id=e["episode_id"],
                task_id="task",
                split=e["split"],
                segment_index=0,
                route_stage_id=0,
                frame_index=i,
                observation_frame_index=i,
                proprioception=np.zeros(16).tolist(),
                action_chunk=np.zeros(16 * 18).tolist(),
                action_mask=np.ones(16 * 18, dtype=bool).tolist(),
                valid_steps=16,
                audit_motion_phase="phase",
                observation_reference_json="{}",
            )
        )
    pq.write_table(
        pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA), shard / "samples.parquet", row_group_size=6
    )


def test_interleaved_split_and_episode_allowlist_are_enforced(tmp_path):
    fixture(tmp_path)
    with pytest.raises(ValueError, match="explicit split"):
        DualFrankaSampleDataset(tmp_path)
    train = DualFrankaSampleDataset(tmp_path, split="train", require_complete=False)
    evaluation = DualFrankaSampleDataset(
        tmp_path, split="test_id", episode_ids={"eval_a"}, require_complete=False
    )
    assert [train[i]["sample_key"] for i in range(len(train))] == ["0", "2", "4"]
    assert [evaluation[i]["sample_key"] for i in range(len(evaluation))] == ["1", "3", "5"]
    assert evaluation[-1]["split"] == "test_id"
    assert evaluation[0]["policy_input"]["history"] == []
    assert set(evaluation[0]["policy_input"]) == {
        "task",
        "history",
        "observation_reference",
        "proprioception",
    }
    assert_disjoint(train, evaluation)
    audit = DualFrankaSampleDataset(tmp_path, audit_all=True)
    assert len(audit) == 6
    with pytest.raises(ValueError):
        assert_disjoint(audit, evaluation)
    with pytest.raises(ValueError):
        DualFrankaSampleDataset(tmp_path, split="test_id", teacher_forcing=True)


def test_legacy_actions_fail_closed(tmp_path):
    fixture(tmp_path, version="causal_pybullet_dual_franka_composition_v1.0_sharded")
    with pytest.raises(ValueError, match="incompatible action schema"):
        DualFrankaSampleDataset(tmp_path, split="train", require_complete=False)


def test_fingerprint_leakage_is_detected_even_when_ids_differ(tmp_path):
    fixture(tmp_path, fingerprint_overlap=True)
    with pytest.raises(ValueError, match="share a trajectory"):
        DualFrankaSampleDataset(tmp_path, split="train", require_complete=False)


def test_content_overlap_across_roots_is_rejected(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    fixture(first)
    fixture(second)
    shard = second / "shards/shard_000"
    episodes = [json.loads(line) for line in (shard / "episodes.jsonl").read_text().splitlines()]
    episodes[0].update(episode_id="train_b", initial_state_fingerprint="different")
    episodes[1].update(episode_id="eval_b", initial_state_fingerprint="train_a")
    (shard / "episodes.jsonl").write_text("\n".join(json.dumps(row) for row in episodes))
    rows = pq.read_table(shard / "samples.parquet").to_pylist()
    for row in rows:
        row["episode_id"] = "train_b" if row["split"] == "train" else "eval_b"
    pq.write_table(pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA), shard / "samples.parquet")
    train = DualFrankaSampleDataset(first, split="train", require_complete=False)
    evaluation = DualFrankaSampleDataset(second, split="test_id", require_complete=False)
    with pytest.raises(ValueError, match="content overlap across roots"):
        assert_disjoint(train, evaluation)
