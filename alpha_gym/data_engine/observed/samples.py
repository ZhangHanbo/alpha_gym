"""Construction of observed examples from an audited intent/receipt stream."""

from collections import deque
from typing import Any

_MAX_PAIRS = 4096
_HISTORY_SIZE = 8


def _is_int(value: Any) -> bool:
    """Return True for integers, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def _clone(value: Any) -> Any:
    """Return a deep copy of JSON-like data by rebuilding every dict and list."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return value


def _field(event: dict, key: str) -> Any:
    """Return the required root field ``key`` of an event."""
    if key not in event:
        raise ValueError(f"event is missing required field {key!r}")
    return event[key]


def _as_int(event: dict, key: str) -> int:
    """Return a required integer root field; booleans are rejected."""
    value = _field(event, key)
    if not _is_int(value):
        raise ValueError(f"field {key!r} must be an int")
    return value


def _as_str(event: dict, key: str, *, nonempty: bool = False) -> str:
    """Return a required string root field, optionally nonempty."""
    value = _field(event, key)
    if not isinstance(value, str):
        raise ValueError(f"field {key!r} must be a str")
    if nonempty and not value:
        raise ValueError(f"field {key!r} must be a nonempty str")
    return value


def _as_dict(event: dict, key: str) -> dict:
    """Return a required dict root field; nested content is already vetted."""
    value = _field(event, key)
    if not isinstance(value, dict):
        raise ValueError(f"field {key!r} must be a dict")
    return value


def _read_intent(event: dict, index: int) -> dict:
    """Validate one intent event and return its contract fields."""
    if _as_str(event, "event") != "intent":
        raise ValueError(f"pair {index}: expected an intent event")
    if _as_int(event, "id") != index:
        raise ValueError(f"pair {index}: intent id must equal the pair index")
    step = _as_int(event, "step")
    if step < 0:
        raise ValueError(f"pair {index}: step must be nonnegative")
    observation = _as_dict(event, "observation")
    observation_step = observation.get("step")
    if not _is_int(observation_step) or observation_step != step:
        raise ValueError(f"pair {index}: observation step must equal the intent step")
    prior = _field(event, "prior")
    if not isinstance(prior, list) or not all(_is_int(item) for item in prior):
        raise ValueError(f"pair {index}: prior must be a list of int pair ids")
    if prior != list(range(index)):
        raise ValueError(f"pair {index}: prior must list all earlier pair ids in order")
    return {
        "step": step,
        "observation": observation,
        "tool": _as_str(event, "tool", nonempty=True),
        "arguments": _as_dict(event, "arguments"),
        "goal": _as_str(event, "goal"),
        "facts": _as_dict(event, "facts"),
    }


def _read_receipt(event: dict, index: int, intent_step: int) -> dict:
    """Validate the receipt event of pair ``index`` and return its fields."""
    if _as_str(event, "event") != "receipt":
        raise ValueError(f"pair {index}: expected a receipt event")
    if _as_int(event, "id") != index:
        raise ValueError(f"pair {index}: receipt id must equal the pair index")
    step = _as_int(event, "step")
    if step < intent_step:
        raise ValueError(f"pair {index}: receipt step must not precede the intent step")
    return {
        "step": step,
        "status": _as_str(event, "status", nonempty=True),
        "result": _as_dict(event, "result"),
    }


def examples(events: list[dict]) -> list[dict]:
    """Return one example per intent/receipt pair of an audited event stream.

    ``events`` alternates intent and receipt dicts covering ``1..4096`` pairs;
    pair ``i`` carries ``id == i``.  Each sample holds the intent's public
    observation, a window of the last ``8`` already completed pairs in order,
    the intent's target fields, and the ``[start, end]`` step span.  The current
    receipt and any later pair stay out of ``input`` and ``target``.  Extra root
    metadata on events is ignored, and every nested dict or list handed out is a
    fresh copy, so samples share no references with the source stream or with
    each other.  Violations of the contract raise ``ValueError``; memory stays
    bounded by the fixed history window.
    """
    if not isinstance(events, list):
        raise ValueError("events must be a list of event dicts")
    if not events or len(events) % 2:
        raise ValueError("events must hold one or more complete intent/receipt pairs")
    pair_count = len(events) // 2
    if pair_count > _MAX_PAIRS:
        raise ValueError(f"events must cover at most {_MAX_PAIRS} pairs")

    window: deque = deque(maxlen=_HISTORY_SIZE)
    samples: list[dict] = []
    previous_step = 0
    for index in range(pair_count):
        intent_event = events[2 * index]
        receipt_event = events[2 * index + 1]
        if not isinstance(intent_event, dict) or not isinstance(receipt_event, dict):
            raise ValueError(f"pair {index}: both events must be dicts")
        intent = _read_intent(intent_event, index)
        expected_step = 0 if index == 0 else previous_step
        if intent["step"] != expected_step:
            raise ValueError(f"pair {index}: intent step must continue the previous receipt step")
        receipt = _read_receipt(receipt_event, index, intent["step"])
        previous_step = receipt["step"]
        samples.append(
            {
                "input": {
                    "observation": _clone(intent["observation"]),
                    "history": [_clone(entry) for entry in window],
                },
                "target": {
                    "tool": intent["tool"],
                    "arguments": _clone(intent["arguments"]),
                    "goal": intent["goal"],
                    "facts": _clone(intent["facts"]),
                },
                "span": [intent["step"], receipt["step"]],
            }
        )
        window.append(
            {
                "id": index,
                "tool": intent["tool"],
                "arguments": _clone(intent["arguments"]),
                "status": receipt["status"],
                "result": _clone(receipt["result"]),
            }
        )
    return samples
