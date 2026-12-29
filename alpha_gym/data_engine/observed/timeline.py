"""Validation for serial intent/receipt timelines (stdlib only, pure)."""

from __future__ import annotations

import re

__all__ = ["check"]

_MAX_STEPS = 1_000_000
_TOOL_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,47}")
_INTENT_KEYS = frozenset({"event", "id", "step", "tool", "prior"})
_RECEIPT_KEYS = frozenset({"event", "id", "step", "status"})
_STATUSES = frozenset({"success", "uncertain", "refused", "terminal"})


def _plain_int(value: object) -> bool:
    """Return True only for plain ints; bools never count."""
    return type(value) is int


def check(events: list[dict], steps: int) -> None:
    """Validate paired intent/receipt ``events`` against a clock of ``steps``.

    Args:
        events: Alternating ``intent``/``receipt`` dicts in strict serial order.
        steps: Nonnegative plain int, at most 1_000_000, equal to the final clock.

    Raises:
        ValueError: If steps, any event, the pairing, or the clock chain is invalid.
    """
    if not _plain_int(steps) or not 0 <= steps <= _MAX_STEPS:
        raise ValueError("steps must be a plain int in [0, 1000000]")
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    if len(events) % 2:
        raise ValueError("events must be complete intent/receipt pairs")

    clock = 0
    last_pair = len(events) // 2 - 1
    for pair in range(len(events) // 2):
        intent = events[2 * pair]
        receipt = events[2 * pair + 1]
        if not isinstance(intent, dict) or set(intent) != _INTENT_KEYS:
            raise ValueError(f"intent {pair}: needs exact intent keys")
        if (
            intent["event"] != "intent"
            or not _plain_int(intent["id"])
            or intent["id"] != pair
            or not _plain_int(intent["step"])
            or intent["step"] != clock
        ):
            raise ValueError(f"intent {pair}: bad event, id, or step")
        tool = intent["tool"]
        if not isinstance(tool, str) or _TOOL_PATTERN.fullmatch(tool) is None:
            raise ValueError(f"intent {pair}: bad tool identifier")
        prior = intent["prior"]
        if not isinstance(prior, list):
            raise ValueError(f"intent {pair}: prior must be a list")
        floor = -1
        for older in prior:
            if not _plain_int(older) or not floor < older < pair:
                raise ValueError(f"intent {pair}: prior must increase among older ids")
            floor = older

        if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_KEYS:
            raise ValueError(f"receipt {pair}: needs exact receipt keys")
        status = receipt["status"]
        if (
            receipt["event"] != "receipt"
            or not _plain_int(receipt["id"])
            or receipt["id"] != pair
            or not isinstance(status, str)
            or status not in _STATUSES
            or not _plain_int(receipt["step"])
            or not intent["step"] <= receipt["step"] <= steps
        ):
            raise ValueError(f"receipt {pair}: bad event, id, step, or status")
        if status == "refused":
            if receipt["step"] != intent["step"]:
                raise ValueError(f"receipt {pair}: refusal cannot advance the clock")
        else:
            clock = receipt["step"]
        if status == "terminal" and pair != last_pair:
            raise ValueError("terminal receipt must be the last event")

    if clock != steps:
        raise ValueError(f"final clock {clock} does not equal steps {steps}")
