"""Evaluation splits — honest, machine-enforced.

Every registered task supports two seed-partition splits:

    train : episode seeds in [0, 1000)   — demo collection lives here
    test  : episode seeds in [1000, 2000) — held-out initial states

The protocol invariant is that demonstration collection (the Recorder's
default seeds) draws from the train range only, so `--split test` evaluates
on initial states no demo ever saw.

Richer axes (novel_object / novel_instance / novel_scene /
novel_instruction / novel_embodiment) require per-task definitions — an
object-set partition, a scene list, an instruction generator. None of the
currently registered runtime factories exposes those hooks through reset options, so
NO task registers them yet; requesting one raises `UnsupportedSplitError`
and the eval runner exits non-zero. A split name must never silently fall
back to train numbers — that is a research-integrity hazard (a paper could
report a "generalization gap" that is pure noise).

To add a per-task split, register it in ``_PER_TASK_EXTRA``:

    register_split("object_centric.causal_dual_franka_v1", Split(
        name="novel_object", seed_lo=2000, seed_hi=3000,
        reset_options={"object_set": "test"},
        description="held-out object configurations"))
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

SPLIT_NAMES = (
    "train",
    "test",
    "novel_object",
    "novel_instance",
    "novel_scene",
    "novel_instruction",
    "novel_embodiment",
)


class UnsupportedSplitError(ValueError):
    """Raised when a task does not implement the requested split."""


@dataclass(frozen=True)
class Split:
    name: str
    seed_lo: int
    seed_hi: int                # exclusive: seeds drawn from [lo, hi)
    reset_options: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""


TRAIN = Split("train", 0, 1000, description="demo-collection seed range")
TEST = Split("test", 1000, 2000, description="held-out initial-state seeds")

# task_id → {split_name: Split} for task-specific axes beyond train/test.
_PER_TASK_EXTRA: dict[str, dict[str, Split]] = {}


def register_split(task_id: str, split: Split) -> None:
    if split.name in ("train", "test"):
        raise ValueError("train/test are universal; register only novel_* splits")
    _PER_TASK_EXTRA.setdefault(task_id, {})[split.name] = split


def available_splits(task_id: str) -> list[str]:
    return ["train", "test", *sorted(_PER_TASK_EXTRA.get(task_id, {}))]


def get_split(task_id: str, name: str) -> Split:
    if name == "train":
        return TRAIN
    if name == "test":
        return TEST
    extra = _PER_TASK_EXTRA.get(task_id, {})
    if name in extra:
        return extra[name]
    if name in SPLIT_NAMES:
        raise UnsupportedSplitError(
            f"task {task_id!r} does not implement split {name!r}; "
            f"available: {available_splits(task_id)}. Refusing to silently "
            "report train-distribution numbers as a generalization split."
        )
    raise UnsupportedSplitError(
        f"unknown split {name!r}; valid names: {list(SPLIT_NAMES)}"
    )


__all__ = [
    "SPLIT_NAMES",
    "Split",
    "TRAIN",
    "TEST",
    "UnsupportedSplitError",
    "available_splits",
    "get_split",
    "register_split",
]
