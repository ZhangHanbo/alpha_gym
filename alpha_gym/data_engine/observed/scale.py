"""Performance scaling comparison against a baseline."""

from math import isfinite

__all__ = ["compare"]

_METRICS = ("operations", "public_s", "expert_s")
_KEYS = frozenset((*_METRICS, "terminal"))
_MAX_OPERATIONS = 10_000
_MAX_SECONDS = 10_000_000


def _validate_row(row: object, *, require_success: bool) -> None:
    if type(row) is not dict or set(row) != _KEYS:
        raise ValueError("row must be a dict with the exact required keys")

    terminal = row["terminal"]
    if type(terminal) is not bool or (require_success and terminal is not True):
        raise ValueError("terminal must be a strict bool and true for baseline rows")

    operations = row["operations"]
    if type(operations) is not int or not 0 < operations <= _MAX_OPERATIONS:
        raise ValueError("operations must be a positive plain int up to 10000")

    for name in ("public_s", "expert_s"):
        value = row[name]
        if type(value) not in (int, float):
            raise ValueError(f"{name} must be an int or float")
        if value <= 0 or value > _MAX_SECONDS:
            raise ValueError(f"{name} must be positive and at most 1e7")
        if type(value) is float and not isfinite(value):
            raise ValueError(f"{name} must be finite")


def compare(baseline: list[dict], sample: dict) -> dict:
    """Compare sample metrics with baseline medians and report qualification."""
    if type(baseline) is not list or not baseline:
        raise ValueError("baseline must be a nonempty list")
    if type(sample) is not dict:
        raise ValueError("sample must be a dict")

    for row in baseline:
        _validate_row(row, require_success=True)
    _validate_row(sample, require_success=False)

    n = len(baseline)
    ratios: dict[str, float] = {}
    for name in _METRICS:
        ordered = sorted(row[name] for row in baseline)
        middle = n // 2
        median = ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        ratio = sample[name] / median
        if not isfinite(ratio) or ratio == 0.0:
            raise ValueError("ratio overflow or underflow")
        ratios[name] = ratio

    qualified = sample["terminal"] and n >= 4 and all(ratio >= 10 for ratio in ratios.values())
    return {"ratios": ratios, "qualified": qualified, "n": n}
