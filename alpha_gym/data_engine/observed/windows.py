"""Utilities for selecting replay frames and locating their owning actions."""

_MAX_STEPS = 1_000_000
_MIN_LIMIT = 2
_MAX_LIMIT = 128


def _bounded_int(name: str, value: object, low: int, high: int) -> int:
    """Return value when it is an exact int within the inclusive bounds."""
    if type(value) is not int or value < low or value > high:
        raise ValueError(f"{name} must be an int in [{low}, {high}]")
    return value


def view_steps(
    steps: int,
    start: int,
    end: int,
    *,
    limit: int = 9,
) -> tuple[int, ...]:
    """Return evenly sampled frame indices for an inclusive episode span."""
    steps = _bounded_int("steps", steps, 0, _MAX_STEPS)
    start = _bounded_int("start", start, 0, steps)
    end = _bounded_int("end", end, 0, steps)
    limit = _bounded_int("limit", limit, _MIN_LIMIT, _MAX_LIMIT)
    if start > end:
        raise ValueError("start must not exceed end")

    span = end - start
    if span == 0:
        return (start,)

    count = min(limit, span + 1)
    divisor = count - 1
    return tuple(start + (span * k) // divisor for k in range(count))


def owner_step(steps: int, frame: int) -> int | None:
    """Return the action beginning at frame, or None for the terminal frame."""
    steps = _bounded_int("steps", steps, 0, _MAX_STEPS)
    frame = _bounded_int("frame", frame, 0, steps)
    return None if frame == steps else frame
