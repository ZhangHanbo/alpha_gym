"""Allowlist-only PyTorch loader for sharded H16 samples."""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    FORMAT_VERSION,
    read_jsonl,
    validate_trajectory_state_header,
)
from alpha_gym.simulations.controllers import JOINT_POSITION, JOINT_VELOCITY


class DualFrankaSampleDataset(Dataset):
    """Read policy-visible inputs and supervised targets, never privileged state."""

    def __init__(
        self,
        root: Path,
        *,
        split: str | None = None,
        episode_ids: set[str] | None = None,
        audit_all: bool = False,
        teacher_forcing: bool = False,
        action_contract: str | None = None,
        require_complete: bool = True,
    ) -> None:
        if (split is None) == (not audit_all):
            raise ValueError("choose an explicit split, or audit_all=True for auditing only")
        if teacher_forcing and (split != "train" or audit_all):
            raise ValueError("teacher history is training-only, never an evaluation input")
        self.root = Path(root)
        self.integrity: dict[str, Any] | None
        if require_complete and not audit_all:
            from alpha_gym.benchmarks.causal_dual_franka_composition.integrity import verify_completed_dataset

            self.integrity = verify_completed_dataset(self.root)
        else:
            self.integrity = None
        self.audit_all = audit_all
        self.split = split
        self.teacher_forcing = teacher_forcing
        self.files = sorted(self.root.glob("shards/shard_*/samples.parquet"))
        if not self.files:
            raise FileNotFoundError(f"no sample shards below {self.root}")
        self.tasks: dict[str, str] = {}
        self.histories: dict[tuple[str, int], list[str]] = {}
        episode_splits: dict[str, str] = {}
        fingerprints: dict[str, set[str]] = {}
        episode_fingerprints: dict[str, set[str]] = {}
        for shard in sorted(self.root.glob("shards/shard_*")):
            for episode in read_jsonl(shard / "episodes.jsonl"):
                validate_trajectory_state_header(
                    self.root / episode["trajectory"], frames=int(episode["num_frames"])
                )
                key, membership = episode["episode_id"], episode["split"]
                if key in episode_splits:
                    raise ValueError(f"duplicate episode identity: {key}")
                episode_splits[key] = membership
                self.tasks[key] = episode["task_name_en"]
                episode_fingerprints[key] = set()
                for field in ("trajectory_sha256", "initial_state_fingerprint"):
                    if episode.get(field):
                        fingerprint = field + episode[field]
                        fingerprints.setdefault(fingerprint, set()).add(membership)
                        episode_fingerprints[key].add(fingerprint)
            for segment in read_jsonl(shard / "segment_labels.jsonl"):
                self.histories[(segment["episode_id"], int(segment["segment_index"]))] = list(
                    segment["teacher_input"]["history"]
                )
        if any("train" in memberships and len(memberships) > 1 for memberships in fingerprints.values()):
            raise ValueError("training and evaluation share a trajectory or initial-state fingerprint")
        if episode_ids is not None and not episode_ids <= set(episode_splits):
            raise ValueError("episode allowlist contains unknown identities")
        if split is not None and split not in set(episode_splits.values()):
            raise ValueError(f"unknown or empty split {split!r}")
        self.row_groups: list[tuple[Path, int, list[int]]] = []
        self.offsets = [0]
        self.episode_ids: set[str] = set()
        selected_contracts: set[str] = set()
        for path in self.files:
            parquet = pq.ParquetFile(path)
            required = {"episode_id", "split", "schema_version", "action_contract"}
            if not required <= set(parquet.schema_arrow.names):
                raise ValueError("legacy ambiguous action labels are not trainable; regenerate v2 data")
            for row_group in range(parquet.num_row_groups):
                rows = parquet.read_row_group(row_group, columns=sorted(required)).to_pylist()
                indices = []
                for i, row in enumerate(rows):
                    key, membership = row["episode_id"], row["split"]
                    if episode_splits.get(key) != membership:
                        raise ValueError(f"sample/episode split mismatch: {key}")
                    if row["schema_version"] != FORMAT_VERSION or row["action_contract"] not in (
                        JOINT_POSITION,
                        JOINT_VELOCITY,
                    ):
                        raise ValueError("incompatible action schema; regenerate v2 data")
                    if action_contract is not None and row["action_contract"] != action_contract:
                        continue
                    if (audit_all or membership == split) and (episode_ids is None or key in episode_ids):
                        indices.append(i)
                        selected_contracts.add(row["action_contract"])
                        self.episode_ids.add(key)
                if indices:
                    self.row_groups.append((path, row_group, indices))
                    self.offsets.append(self.offsets[-1] + len(indices))
        if not self.episode_ids:
            raise ValueError("selection has no samples")
        if len(selected_contracts) > 1 and not audit_all:
            raise ValueError("mixed position/velocity labels: select an explicit action_contract")
        self.fingerprints = set().union(*(episode_fingerprints[key] for key in self.episode_ids))
        self.action_contract = action_contract or next(iter(selected_contracts))
        self._cache_key: tuple[Path, int] | None = None
        self._cache: Any = None

    def __len__(self) -> int:
        return self.offsets[-1]

    def _row(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        group_index = bisect.bisect_right(self.offsets, index) - 1
        path, row_group, indices = self.row_groups[group_index]
        key = (path, row_group)
        if self._cache_key != key:
            self._cache = pq.ParquetFile(path).read_row_group(row_group)
            self._cache_key = key
        local_index = indices[index - self.offsets[group_index]]
        return {name: self._cache[name][local_index].as_py() for name in self._cache.column_names}

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._row(index)
        episode_id = row["episode_id"]
        segment_index = int(row["segment_index"])
        policy_input = {
            "task": self.tasks[episode_id],
            "history": self.histories[(episode_id, segment_index)] if self.teacher_forcing else [],
            "observation_reference": json.loads(row["observation_reference_json"]),
            "proprioception": torch.from_numpy(np.asarray(row["proprioception"], dtype=np.float32)),
        }
        target = {
            "action_chunk": torch.from_numpy(
                np.asarray(row["action_chunk"], dtype=np.float32).reshape(16, 18)
            ),
            "action_mask": torch.from_numpy(np.asarray(row["action_mask"], dtype=np.bool_).reshape(16, 18)),
        }
        return {
            "sample_key": row["sample_key"],
            "split": row["split"],
            "episode_id": episode_id,
            "action_contract": row["action_contract"],
            "evaluation_role": (
                "audit_only"
                if self.audit_all
                else "development_regression"
                if self.integrity is not None
                else "unsealed_development_fixture"
            ),
            "policy_input": policy_input,
            "target": target,
        }


def collate_policy_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_key": [row["sample_key"] for row in rows],
        "split": [row["split"] for row in rows],
        "episode_id": [row["episode_id"] for row in rows],
        "action_contract": [row["action_contract"] for row in rows],
        "policy_input": {
            "task": [row["policy_input"]["task"] for row in rows],
            "history": [row["policy_input"]["history"] for row in rows],
            "observation_reference": [row["policy_input"]["observation_reference"] for row in rows],
            "proprioception": torch.stack([row["policy_input"]["proprioception"] for row in rows]),
        },
        "target": {
            "action_chunk": torch.stack([row["target"]["action_chunk"] for row in rows]),
            "action_mask": torch.stack([row["target"]["action_mask"] for row in rows]),
        },
    }


__all__ = ["DualFrankaSampleDataset", "collate_policy_batch"]


def assert_disjoint(train: DualFrankaSampleDataset, evaluation: DualFrankaSampleDataset) -> None:
    """Guard training entrypoints against accidentally passing the audit view."""
    if train.audit_all or evaluation.audit_all or train.split != "train" or evaluation.split == "train":
        raise ValueError("require explicit training and evaluation splits")
    if train.fingerprints & evaluation.fingerprints:
        raise ValueError("training/evaluation content overlap across roots")
    if train.episode_ids & evaluation.episode_ids:
        raise ValueError("training/evaluation episode overlap")
