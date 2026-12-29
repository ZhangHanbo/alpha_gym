"""Aggregate public and expert success rates for evaluation scenes.

A summary counts every supplied row, retaining failed and unpaired results,
and accumulates steps across all rows rather than only successful ones.
"""

from __future__ import annotations

_REQUIRED_FIELDS = frozenset({"scene", "public", "expert", "steps"})
_HEX_DIGITS = frozenset("0123456789abcdef")


def summarize(rows: list[dict]) -> dict:
    """Validate ``rows`` and return aggregate scene statistics.

    Args:
        rows: Nonempty list of dictionaries, each containing exactly the
            fields ``scene``, ``public``, ``expert``, and ``steps``.

    Returns:
        A dictionary with exactly ``total``, ``paired``, ``failed``, and
        ``public_steps``. ``paired`` counts rows where both ``public`` and
        ``expert`` are true; ``failed`` counts all other rows.
        ``public_steps`` sums ``steps`` over every row.

    Raises:
        ValueError: If ``rows`` is empty or any row violates the schema,
            contains an invalid digest, repeats a scene digest, has a
            non-strict boolean success flag, has a non-plain or negative
            step count, or records zero steps for a public success.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty list")

    seen_scenes: set[str] = set()
    paired = 0
    public_steps = 0

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dictionary")
        if len(row) != len(_REQUIRED_FIELDS) or set(row.keys()) != _REQUIRED_FIELDS:
            raise ValueError("each row must contain exactly the required fields")

        scene = row["scene"]
        public = row["public"]
        expert = row["expert"]
        steps = row["steps"]

        if (
            not isinstance(scene, str)
            or len(scene) != 64
            or any(character not in _HEX_DIGITS for character in scene)
        ):
            raise ValueError("scene must be a 64-character lowercase hex digest")
        if scene in seen_scenes:
            raise ValueError("scene digests must be unique")
        if type(public) is not bool:
            raise ValueError("public must be a strict bool")
        if type(expert) is not bool:
            raise ValueError("expert must be a strict bool")
        if type(steps) is not int or steps < 0:
            raise ValueError("steps must be a plain nonnegative int")
        if public and steps == 0:
            raise ValueError("a public success must record positive steps")

        seen_scenes.add(scene)
        if public and expert:
            paired += 1
        public_steps += steps

    total = len(rows)
    return {
        "total": total,
        "paired": paired,
        "failed": total - paired,
        "public_steps": public_steps,
    }
