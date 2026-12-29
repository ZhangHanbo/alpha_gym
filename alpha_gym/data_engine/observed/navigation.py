"""Index observed robot frames against the calls that start at each frame."""

_MAX_STEPS = 1_000_000
_MAX_SPANS = 100_000


def _require_int(value: object, name: str) -> int:
    """Return ``value`` when it is an exact built-in int, else raise ValueError."""
    if isinstance(value, bool) or type(value) is not int:
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _validate(spans: object, steps: int) -> None:
    """Raise ValueError unless ``spans`` partitions ``[0, steps)`` exactly."""
    if type(spans) is not list:
        raise ValueError(f"spans must be a list, got {type(spans).__name__}")
    if len(spans) > _MAX_SPANS:
        raise ValueError(f"spans must hold at most {_MAX_SPANS} intervals")

    previous_end = 0
    for index, span in enumerate(spans):
        if type(span) is not tuple or len(span) != 2:
            raise ValueError(f"spans[{index}] must be a (start, end) tuple")
        start = _require_int(span[0], f"spans[{index}][0]")
        end = _require_int(span[1], f"spans[{index}][1]")
        if start != previous_end:
            raise ValueError(f"spans[{index}] must start at {previous_end}, got {start}")
        if end < start:
            raise ValueError(f"spans[{index}] must not end before it starts")
        if end > steps:
            raise ValueError(f"spans[{index}] must not end after {steps}")
        previous_end = end

    if previous_end != steps:
        raise ValueError(f"spans must end at {steps}, got {previous_end}")


def index_calls(spans: list[tuple[int, int]], steps: int) -> dict:
    """Map frames to their owning call and start frames to the calls starting there.

    ``spans`` holds ``(start, end)`` intervals of exact ints partitioning
    ``[0, steps)`` in list order; zero-width intervals stay meaningful starts.
    Returns ``{'owners': list[int], 'at': dict[int, list[int]], 'next': list[int | None]}``
    in O(steps + len(spans)) time, validating everything before building output
    and never mutating the inputs.
    """
    steps = _require_int(steps, "steps")
    if not 0 <= steps <= _MAX_STEPS:
        raise ValueError(f"steps must be in 0..{_MAX_STEPS}, got {steps}")
    _validate(spans, steps)

    owners: list[int] = [0] * steps
    at: dict[int, list[int]] = {}
    for index, (start, end) in enumerate(spans):
        at.setdefault(start, []).append(index)
        for frame in range(start, end):
            owners[frame] = index

    following: list[int | None] = [None] * len(spans)
    later: int | None = None
    for index in range(len(spans) - 1, -1, -1):
        following[index] = later
        start, end = spans[index]
        if end > start:
            later = index

    return {"owners": owners, "at": at, "next": following}
