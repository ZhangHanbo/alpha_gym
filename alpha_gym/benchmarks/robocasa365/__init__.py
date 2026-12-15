"""Portable RoboCasa365 task, kitchen and Alpha Gym scenario metadata.

No simulator or local dataset is required to enumerate these choices.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from itertools import product
from typing import Any

from alpha_gym.catalog import rows

SCENARIO_COUNT = 50
SCENARIO_VERSION = "alpha_gym.robocasa365.scenario.v1"
EXPLORATION_HORIZON = 1000
SPLITS = ("pretrain", "target")


@lru_cache(maxsize=1)
def _catalog() -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in rows("robocasa365")}


def _record(task: str) -> dict[str, Any]:
    if task not in _catalog():
        raise ValueError(f"Unknown RoboCasa365 task {task!r}")
    return _catalog()[task]


def list_tasks(*, task_set: str | None = None) -> list[str]:
    """List all 365 tasks or a named upstream dataset set in its native order."""
    if task_set is None:
        return list(_catalog())
    members = [
        (row["task_set_positions"][row["task_sets"].index(task_set)], task)
        for task, row in _catalog().items()
        if task_set in row["task_sets"]
    ]
    if not members:
        raise ValueError(f"Unknown RoboCasa365 task set {task_set!r}")
    return [task for _, task in sorted(members)]


def dataset_horizon(task: str) -> int | None:
    """Return the benchmark horizon, or None for exploration-only tasks."""
    return _record(task)["horizon"]


def scenario_seed(task: str, split: str, instance: int) -> int:
    """Derive a versioned reset seed, independent of Python's hash function."""
    if split not in SPLITS:
        raise ValueError("RoboCasa365 requires a pretrain or target kitchen split")
    if dataset_horizon(task) is None:
        raise ValueError(f"Exploration-only task {task} has no frozen scenarios")
    if type(instance) is not int or not 0 <= instance < SCENARIO_COUNT:
        raise ValueError(f"RoboCasa365 scenario instance must be an integer from 0 to {SCENARIO_COUNT - 1}")
    key = f"{SCENARIO_VERSION}/{task}/{split}/{instance}".encode("ascii")
    return int.from_bytes(sha256(key).digest()[:4], "big")


def kitchen_pairs(task: str, split: str) -> tuple[tuple[int, int], ...]:
    """Return compatible (layout_id, style_id) pairs, after native exclusions."""
    if split not in SPLITS:
        raise ValueError("RoboCasa365 requires a pretrain or target kitchen split")
    row = _record(task)
    pairs = ((i, i) for i in range(1, 11)) if split == "target" else product(range(11, 61), repeat=2)
    return tuple(
        (layout, style)
        for layout, style in pairs
        if layout not in row["exclude_layouts"] and style not in row["exclude_styles"]
    )
