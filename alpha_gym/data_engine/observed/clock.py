"""Action ownership clock validation for the robot training pipeline."""

_MAX_STEPS = 1_000_000
_TURN_KEYS = frozenset(("id", "start", "end", "prior"))


def owners(turns: list[dict], steps: int, observations: int) -> list[int]:
    """Return the owning turn ID for each action in a validated clock.

    Turn ranges are contiguous, zero-based, half-open action intervals that
    together cover ``steps`` actions. Empty turns are retained as zero-length
    intervals. Raises ``ValueError`` for any malformed clock or turn data.
    """
    if type(steps) is not int or steps < 0 or steps > _MAX_STEPS:
        raise ValueError("steps must be a plain integer from 0 to 1000000")
    if type(observations) is not int or observations < 0 or observations != steps + 1:
        raise ValueError("observations must equal steps + 1")
    if type(turns) is not list:
        raise ValueError("turns must be a list")
    if not turns and steps != 0:
        raise ValueError("turns may be empty only when steps is zero")

    result: list[int] = []
    cursor = 0

    for expected_id, turn in enumerate(turns):
        if type(turn) is not dict or frozenset(turn) != _TURN_KEYS:
            raise ValueError("each turn must be a dict with the exact turn keys")

        turn_id = turn["id"]
        start = turn["start"]
        end = turn["end"]
        prior = turn["prior"]

        if type(turn_id) is not int or turn_id < 0 or turn_id != expected_id:
            raise ValueError("turn IDs must be consecutive from zero")
        if type(start) is not int or start < 0:
            raise ValueError("turn starts must be plain nonnegative integers")
        if type(end) is not int or end < 0:
            raise ValueError("turn ends must be plain nonnegative integers")
        if start != cursor:
            raise ValueError("turn ranges must be contiguous without gaps or overlaps")
        if end < start or end > steps:
            raise ValueError("turn ranges must be ordered and within steps")
        if type(prior) is not list:
            raise ValueError("prior must be a list")

        previous_prior = -1
        for prior_id in prior:
            if type(prior_id) is not int or prior_id < 0 or prior_id >= turn_id or prior_id <= previous_prior:
                raise ValueError("prior must contain strictly increasing earlier turn IDs")
            previous_prior = prior_id

        result.extend([turn_id] * (end - start))
        cursor = end

    if cursor != steps:
        raise ValueError("turn ranges must end at steps")

    return result
