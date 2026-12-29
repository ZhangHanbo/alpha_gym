"""Collation utilities for verified observed decision samples."""

from typing import Any

import numpy as np


def _is_plain_int(value: object) -> bool:
    """Return True only for plain, non-boolean integers."""
    return type(value) is int


def pack(rows: list[dict[str, Any]], *, max_steps: int = 4096) -> dict[str, Any]:
    """Validate rows and pack them into right-padded, contiguous arrays."""
    if not _is_plain_int(max_steps) or not 1 <= max_steps <= 4096:
        raise ValueError("max_steps must be a plain int in 1..4096")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
        raise ValueError("rows must be a list of 1..64 samples")

    required = {"input", "target", "span", "actions"}
    checked: list[tuple[int, np.ndarray]] = []
    longest = 0
    for row in rows:
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("each row must have exactly the required keys")
        if not isinstance(row["input"], dict) or not isinstance(row["target"], dict):
            raise ValueError("input and target must be dicts")
        span = row["span"]
        if type(span) is not tuple or len(span) != 2:
            raise ValueError("span must be a plain two-int tuple")
        start, stop = span
        if not _is_plain_int(start) or not _is_plain_int(stop):
            raise ValueError("span bounds must be plain ints")
        if start < 0 or start > stop:
            raise ValueError("span must satisfy 0 <= a <= b")
        length = stop - start
        if length > max_steps:
            raise ValueError("span length exceeds max_steps")
        actions = row["actions"]
        if (
            not isinstance(actions, np.ndarray)
            or actions.dtype != np.float64
            or actions.shape != (length, 7)
            or not bool(np.isfinite(actions).all())
        ):
            raise ValueError("actions must be finite float64 with shape (b-a, 7)")
        checked.append((length, actions))
        longest = max(longest, length)

    count = len(rows)
    lengths = np.empty(count, dtype=np.int64)
    actions_out = np.zeros((count, longest, 7), dtype=np.float64)
    mask = np.zeros((count, longest), dtype=bool)
    for index, (length, actions) in enumerate(checked):
        lengths[index] = length
        if length:
            actions_out[index, :length] = actions
            mask[index, :length] = True

    return {
        "input": [row["input"] for row in rows],
        "target": [row["target"] for row in rows],
        "lengths": lengths,
        "actions": actions_out,
        "mask": mask,
    }
