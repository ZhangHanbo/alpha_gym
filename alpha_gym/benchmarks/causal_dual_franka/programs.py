"""Small simulator-free task ontology for the dual-Franka example."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka.scene import (
    COLOR_NAMES,
    COLOR_NAMES_ZH,
    CausalSceneSpec,
    instruction_for,
    target_position,
)


@dataclass(frozen=True)
class MoveBlockTask:
    instruction: str
    physical_object_id: int
    semantic_object_id: int
    object_name: str
    source_id: int
    target_id: int
    target_position: np.ndarray
    target_tolerance_m: float = 0.045

    @property
    def requires_handover(self) -> bool:
        return (self.source_id == 0 and self.target_id == 2) or (self.source_id == 2 and self.target_id == 0)


def make_cross_table_task(scene: CausalSceneSpec, *, direction: str = "left_to_right") -> MoveBlockTask:
    if direction not in {"left_to_right", "right_to_left"}:
        raise ValueError("direction must be left_to_right or right_to_left")
    source_id, target_id = (0, 2) if direction == "left_to_right" else (2, 0)
    candidates = [index for index, source in enumerate(scene.initial_sources) if source == source_id]
    # A source pad is wider than the high-confidence Panda workspace.  Pick
    # the semantic task nearest an embodiment-safe acquisition anchor; all
    # three supported cube sizes are independently covered by the grasp
    # matrix, so reachability must dominate size preference here.
    acquisition_anchor = np.asarray(((-0.34 if source_id == 0 else 0.34), 0.22))
    physical_id = min(
        candidates,
        key=lambda index: (
            float(np.linalg.norm(np.asarray(scene.initial_positions[index][:2]) - acquisition_anchor))
            + 4.0 * scene.half_extents_m[index] * 2.0,
            index,
        ),
    )
    semantic_id = scene.semantic_object_ids[physical_id]
    extent = scene.half_extents_m[physical_id]
    return MoveBlockTask(
        instruction=instruction_for(semantic_id, source_id, target_id),
        physical_object_id=physical_id,
        semantic_object_id=semantic_id,
        object_name=f"block_{physical_id}",
        source_id=source_id,
        target_id=target_id,
        target_position=target_position(semantic_id, target_id, extent),
    )


def parse_instruction(scene: CausalSceneSpec, instruction: str) -> MoveBlockTask:
    """Resolve the controlled Chinese/English instruction without slot leakage."""

    text = instruction.strip().lower()
    source_map = {"左侧": 0, "中央": 1, "右侧": 2, "left": 0, "center": 1, "right": 2}
    source_id = next(
        (value for token, value in source_map.items() if f"{token}源" in text or f"{token} source" in text),
        None,
    )
    target_id = next(
        (value for token, value in source_map.items() if f"{token}目标" in text or f"{token} target" in text),
        None,
    )
    color_id = next(
        (
            index
            for index, (en, zh) in enumerate(zip(COLOR_NAMES, COLOR_NAMES_ZH, strict=True))
            if en in text or zh in text
        ),
        None,
    )
    rank_tokens = ((0, ("最大的", "largest")), (1, ("中等大小", "medium")), (2, ("最小的", "smallest")))
    rank = next((value for value, tokens in rank_tokens if any(token in text for token in tokens)), None)
    if None in {source_id, target_id, color_id, rank}:
        raise ValueError(f"instruction is outside causal_dual_franka_v1 grammar: {instruction!r}")
    assert source_id is not None
    assert target_id is not None
    assert color_id is not None
    assert rank is not None
    semantic_id = int(color_id) * 3 + int(rank)
    physical_id = scene.physical_index_for_semantic_id(semantic_id)
    if scene.initial_sources[physical_id] != source_id:
        raise ValueError("instruction selects an object that is not in the stated source region")
    extent = scene.half_extents_m[physical_id]
    return MoveBlockTask(
        instruction=instruction,
        physical_object_id=physical_id,
        semantic_object_id=semantic_id,
        object_name=f"block_{physical_id}",
        source_id=int(source_id),
        target_id=int(target_id),
        target_position=target_position(semantic_id, int(target_id), extent),
    )


__all__ = ["MoveBlockTask", "make_cross_table_task", "parse_instruction"]
