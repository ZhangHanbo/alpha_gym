"""Boundary-safe H16/stride-4 sample transformation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa

from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    FORMAT_VERSION,
    observation_reference,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.plans import EpisodePlan
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import (
    ACTION_HORIZON,
    SAMPLE_STRIDE,
    ProgramRollout,
)

ACTION_DIM = 18
PROPRIO_DIM = 16

SAMPLE_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("action_contract", pa.string(), nullable=False),
        pa.field("sample_key", pa.string(), nullable=False),
        pa.field("episode_index", pa.int32(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("task_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("segment_index", pa.int16(), nullable=False),
        pa.field("route_stage_id", pa.int8(), nullable=False),
        pa.field("frame_index", pa.int32(), nullable=False),
        pa.field("observation_frame_index", pa.int32(), nullable=False),
        pa.field("proprioception", pa.list_(pa.float32(), PROPRIO_DIM), nullable=False),
        pa.field(
            "action_chunk",
            pa.list_(pa.float32(), ACTION_HORIZON * ACTION_DIM),
            nullable=False,
        ),
        pa.field(
            "action_mask",
            pa.list_(pa.bool_(), ACTION_HORIZON * ACTION_DIM),
            nullable=False,
        ),
        pa.field("valid_steps", pa.int16(), nullable=False),
        pa.field("audit_motion_phase", pa.string(), nullable=False),
        pa.field("observation_reference_json", pa.string(), nullable=False),
    ]
)


def route_stage_id(phase: str) -> int:
    if phase.startswith("recovery") or phase == "approach_nominal_bridge":
        return 0
    if "relay_stage" in phase:
        return 2
    if "center_staging" in phase:
        return 3
    if "target_" in phase:
        return 4
    if phase == "segment_return_home" or phase.endswith("_dock"):
        return 5
    if any(token in phase for token in ("pregrasp", "approach", "close", "secure", "lift")):
        return 1
    return 6


def _stage_runs(
    start: int, stop: int, phases: np.ndarray, contracts: np.ndarray
) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    cursor = start
    while cursor < stop:
        stage = route_stage_id(str(phases[cursor]))
        end = cursor + 1
        while (
            end < stop and route_stage_id(str(phases[end])) == stage and contracts[end] == contracts[cursor]
        ):
            end += 1
        result.append((cursor, end, stage))
        cursor = end
    return result


def sample_rows(
    plan: EpisodePlan,
    rollout: ProgramRollout,
    *,
    episode_index: int,
    trajectory: str,
    scene_sha256: str,
    stride: int = SAMPLE_STRIDE,
    horizon: int = ACTION_HORIZON,
) -> list[dict[str, Any]]:
    """Build chunks that cross neither semantic segments nor route stages."""

    if horizon != ACTION_HORIZON:
        raise ValueError(f"format freezes action horizon at {ACTION_HORIZON}")
    if stride < 1:
        raise ValueError("stride must be positive")
    import json

    arrays = rollout.arrays
    phases = arrays["phase"]
    rows: list[dict[str, Any]] = []
    for segment in rollout.segments:
        for run_start, run_stop, stage_id in _stage_runs(
            segment.action_start,
            segment.action_end,
            phases,
            arrays["executed_action_contract"],
        ):
            for action_index in range(run_start, run_stop, stride):
                stop = min(action_index + horizon, run_stop)
                valid_steps = stop - action_index
                action_chunk = np.zeros((horizon, ACTION_DIM), dtype=np.float32)
                action_chunk[:valid_steps] = arrays["executed_action"][action_index:stop]
                action_mask = np.zeros((horizon, ACTION_DIM), dtype=np.bool_)
                action_mask[:valid_steps] = True
                reference = observation_reference(
                    episode_id=plan.episode_id,
                    trajectory=trajectory,
                    frame_index=action_index,
                    scene_sha256=scene_sha256,
                )
                rows.append(
                    {
                        "schema_version": FORMAT_VERSION,
                        "action_contract": str(arrays["executed_action_contract"][action_index]),
                        "sample_key": f"{plan.episode_id}:{segment.segment_index}:{action_index}",
                        "episode_index": int(episode_index),
                        "episode_id": plan.episode_id,
                        "task_id": plan.task_id,
                        "split": plan.split,
                        "segment_index": int(segment.segment_index),
                        "route_stage_id": stage_id,
                        "frame_index": action_index,
                        "observation_frame_index": action_index,
                        "proprioception": arrays["proprioception"][action_index].tolist(),
                        "action_chunk": action_chunk.reshape(-1).tolist(),
                        "action_mask": action_mask.reshape(-1).tolist(),
                        "valid_steps": valid_steps,
                        "audit_motion_phase": str(phases[action_index]),
                        "observation_reference_json": json.dumps(
                            reference,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    }
                )
    return rows


__all__ = [
    "ACTION_DIM",
    "PROPRIO_DIM",
    "SAMPLE_SCHEMA",
    "route_stage_id",
    "sample_rows",
]
