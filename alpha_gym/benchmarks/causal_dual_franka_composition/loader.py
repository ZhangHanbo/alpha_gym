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

from alpha_gym.benchmarks.causal_dual_franka_composition.format import read_jsonl


class DualFrankaSampleDataset(Dataset):
    """Read policy-visible inputs and supervised targets, never privileged state."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.files = sorted(self.root.glob("shards/shard_*/samples.parquet"))
        if not self.files:
            raise FileNotFoundError(f"no sample shards below {self.root}")
        self.row_groups: list[tuple[Path, int, int]] = []
        self.offsets = [0]
        for path in self.files:
            parquet = pq.ParquetFile(path)
            for row_group in range(parquet.num_row_groups):
                count = parquet.metadata.row_group(row_group).num_rows
                self.row_groups.append((path, row_group, count))
                self.offsets.append(self.offsets[-1] + count)
        self.tasks: dict[str, str] = {}
        self.histories: dict[tuple[str, int], list[str]] = {}
        for shard in sorted(self.root.glob("shards/shard_*")):
            for episode in read_jsonl(shard / "episodes.jsonl"):
                self.tasks[episode["episode_id"]] = episode["task_name_en"]
            for segment in read_jsonl(shard / "segment_labels.jsonl"):
                self.histories[(segment["episode_id"], int(segment["segment_index"]))] = list(
                    segment["teacher_input"]["history"]
                )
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
        path, row_group, _ = self.row_groups[group_index]
        key = (path, row_group)
        if self._cache_key != key:
            self._cache = pq.ParquetFile(path).read_row_group(row_group)
            self._cache_key = key
        local_index = index - self.offsets[group_index]
        return {name: self._cache[name][local_index].as_py() for name in self._cache.column_names}

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._row(index)
        episode_id = row["episode_id"]
        segment_index = int(row["segment_index"])
        policy_input = {
            "task": self.tasks[episode_id],
            "history": self.histories[(episode_id, segment_index)],
            "observation_reference": json.loads(row["observation_reference_json"]),
            "proprioception": torch.from_numpy(np.asarray(row["proprioception"], dtype=np.float32)),
        }
        target = {
            "action_chunk": torch.from_numpy(
                np.asarray(row["action_chunk"], dtype=np.float32).reshape(16, 14)
            ),
            "action_mask": torch.from_numpy(np.asarray(row["action_mask"], dtype=np.bool_).reshape(16, 14)),
        }
        return {
            "sample_key": row["sample_key"],
            "policy_input": policy_input,
            "target": target,
        }


def collate_policy_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_key": [row["sample_key"] for row in rows],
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
