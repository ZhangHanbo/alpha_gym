"""Streaming collation planning for supervised control labels."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

__all__ = ["batches"]

_MAX_WIDTH = 4096
_MAX_BATCH_SIZE = 64
_MAX_CELLS = 262_144


def _checked_limit(value: object, name: str, high: int) -> int:
    """Return a validated positive plain-int limit."""
    if type(value) is not int or not 1 <= value <= high:
        raise ValueError(f"{name} must be a plain int in 1..{high}")
    return value


def _row_width(row: object, max_cells: int) -> int:
    """Validate one row and return its padded width."""
    if not isinstance(row, dict):
        raise ValueError("each row must be a dict")
    try:
        span = row["span"]
    except KeyError as exc:
        raise ValueError("row is missing span") from exc
    if type(span) is not tuple or len(span) != 2:
        raise ValueError("span must be an exact 2-tuple")
    a, b = span
    if type(a) is not int or type(b) is not int or a < 0 or a > b:
        raise ValueError("span must contain plain ints with 0 <= a <= b")
    width = max(1, b - a)
    if width > _MAX_WIDTH or width > max_cells:
        raise ValueError("row width exceeds 4096 or max_cells")
    return width


def _stream(
    rows: Iterable[dict[str, Any]], batch_size: int, max_cells: int
) -> Iterator[list[dict[str, Any]]]:
    """Yield greedy, order-preserving batches lazily."""
    batch: list[dict[str, Any]] = []
    max_width = 0
    for row in rows:
        width = _row_width(row, max_cells)
        new_max = max(max_width, width)
        if batch and (len(batch) + 1) * new_max > max_cells:
            yield batch
            batch = []
            max_width = 0
        if not batch:
            batch = [row]
            max_width = width
        else:
            batch.append(row)
            max_width = new_max
        if len(batch) == batch_size:
            yield batch
            batch = []
            max_width = 0
    if batch:
        yield batch


def batches(
    iterable: Iterable[dict[str, Any]], *, batch_size: int, max_cells: int
) -> Iterator[list[dict[str, Any]]]:
    """Yield greedy rectangular batches of the original row objects."""
    batch_size = _checked_limit(batch_size, "batch_size", _MAX_BATCH_SIZE)
    max_cells = _checked_limit(max_cells, "max_cells", _MAX_CELLS)
    return _stream(iterable, batch_size, max_cells)
