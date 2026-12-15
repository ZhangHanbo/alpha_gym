"""Read the same ordered action receipts from a live directory or take bundle."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

Row = dict[str, Any]


def read_rows(stream: Iterable[bytes], *, partial: bool) -> Iterator[Row]:
    for raw in stream:
        if not raw.endswith(b"\n"):
            if not partial:
                raise ValueError("Incomplete row in a saved take.")
            break
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError("Invalid interactive take row.")
        yield row


def attempts(rows: Iterable[Row], manifest: Row, *, start_step: int = 0) -> Iterator[tuple[Row, Row | None]]:
    """Yield contiguous attempts. Only a matching result advances control time.

    Explicit rejections leave the same step available. An uncertain receipt or
    dangling intent is display-only and ends a partial or live journal.
    """
    state = manifest["state"]
    expected = None if state == "recording" else manifest["steps"]
    if state not in {"recording", "partial", "saved"} or (
        state != "recording" and (type(expected) is not int or expected < 0)
    ):
        raise ValueError("Invalid take state or confirmed step count.")
    pending = None
    confirmed = start_step
    closed = False
    for row in rows:
        kind = row.get("kind")
        if kind in {"reset", "trajectory"}:
            continue
        if kind == "finish":
            closed = True
            continue
        if closed:
            raise ValueError("Unexpected action after the end of the take.")
        step = row.get("step")
        if type(step) is not int:
            raise ValueError("A take step must be an integer.")
        if kind == "intent":
            if pending is not None or step != confirmed + 1:
                raise ValueError("The take has overlapping or non-contiguous step intents.")
            pending = row
            continue
        if pending is None or step != pending["step"]:
            raise ValueError("A step receipt does not match the take's intent.")
        if kind == "result":
            confirmed += 1
            if expected is not None and confirmed > expected:
                raise ValueError("More confirmed steps than the manifest declares.")
        elif kind == "uncertain":
            if state == "saved":
                raise ValueError("A saved take contains an uncertain step.")
            closed = True
        elif kind != "rejected":
            raise ValueError(f"Unrecognized step receipt {kind!r}.")
        yield pending, row
        pending = None
    if pending is not None:
        if state == "saved":
            raise ValueError("A saved take contains an unfinished step.")
        yield pending, None
    if expected is not None and confirmed != expected:
        raise ValueError("The take manifest does not match the confirmed step count.")
