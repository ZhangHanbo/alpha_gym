"""Select the next action from a visible pre-action signal."""

_REQUIRED_FIELDS = frozenset({"step", "observed", "visible", "reachable", "remaining", "pending"})


def _is_plain_nonnegative_int(value: object) -> bool:
    """Return whether value is a nonnegative int, excluding bools."""
    return type(value) is int and value >= 0


def choose(signal: dict) -> str:
    """Return the action dictated by a validated pre-action signal.

    The signal must contain exactly the keys ``step``, ``observed``, ``visible``,
    ``reachable``, ``remaining``, and ``pending``. Invalid or malformed input
    raises ``ValueError`` without modifying the input.

    Args:
        signal: Mapping describing the current pre-action state.

    Returns:
        One of ``"verify"``, ``"stop"``, ``"observe"``, ``"preview"``,
        ``"replan"``, or ``"commit"``.

    Raises:
        ValueError: If the signal is not a dict or any field is malformed.
    """
    if not isinstance(signal, dict) or signal.keys() != _REQUIRED_FIELDS:
        raise ValueError("signal must be a dict with exactly the required fields")

    step = signal["step"]
    observed = signal["observed"]
    visible = signal["visible"]
    reachable = signal["reachable"]
    remaining = signal["remaining"]
    pending = signal["pending"]

    if not _is_plain_nonnegative_int(step):
        raise ValueError("step must be a plain nonnegative int")
    if not _is_plain_nonnegative_int(observed) or observed > step:
        raise ValueError("observed must be a plain nonnegative int no greater than step")
    if type(visible) is not bool:
        raise ValueError("visible must be a strict bool")
    if reachable is not None and type(reachable) is not bool:
        raise ValueError("reachable must be a strict bool or None")
    if not _is_plain_nonnegative_int(remaining):
        raise ValueError("remaining must be a plain nonnegative int")
    if type(pending) is not bool:
        raise ValueError("pending must be a strict bool")

    if pending:
        return "verify"
    if remaining == 0:
        return "stop"
    if not visible or observed != step:
        return "observe"
    if reachable is None:
        return "preview"
    if reachable is False:
        return "replan"
    return "commit"
