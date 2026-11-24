"""Frozen MobilePush task metadata with scene and snapshot identity."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class TaskType(str, Enum):
    SAME_ROOM = "same_room"
    CROSS_ROOM = "cross_room"


@dataclass(frozen=True)
class TaskSpec:
    """Lightweight descriptor; full frozen metadata is resolved by ArchivedTask."""

    task_group_id: str
    task_type: TaskType
    scene_model: str
    room_instances: tuple[str, ...]
    object_ids: tuple[str, ...]
    initial_state_path: Path
    goal_state_path: Path
