"""Scorecard for the frozen paired ``structure`` versus ``replay`` experiment.

A table holds one row per ``(scene, profile, repeat, arm, condition)`` product,
120 rows in all; ``score`` validates it whole and returns panels plus a verdict.
"""

from __future__ import annotations

from itertools import product
from statistics import median
from typing import Final

__all__ = ["score"]

SCENES: Final = (1, 2, 3)
PROFILES: Final = ("robot_rgbd", "benchmark_rgb")
REPEATS: Final = (0, 1)
STRUCTURE, REPLAY = "structure", "replay"
ARMS: Final = (REPLAY, STRUCTURE)  # lexical order, as panels require
HONEST: Final = ("clear", "withheld")
SEMANTIC: Final = ("image_reference", "tool_value")
MISSING: Final = "missing_receipt"
CONDITIONS: Final = HONEST + SEMANTIC + (MISSING,)
OUTCOMES: Final = ("accept", "reject", "error")
FIELDS: Final = frozenset("scene profile repeat arm condition outcome reason elapsed_ns".split())
MAX_NS: Final = 10**15
EXPECTED_ROWS, HONEST_ROWS, SEMANTIC_ROWS, MISSING_ROWS = 120, 12, 12, 6  # total and per panel

ProductKey = tuple[int, str, int, str, str]


def _int_field(value: object, low: int, high: int, field: str) -> int:
    """Return ``value`` as a plain ``int`` within ``low``..``high`` or raise."""
    if type(value) is not int:
        raise ValueError(f"row field {field!r} must be a plain int, got {value!r}")
    if not low <= value <= high:
        raise ValueError(f"row field {field!r} must be in {low}..{high}, got {value!r}")
    return value


def _str_field(value: object, allowed: tuple[str, ...] | None, field: str) -> str:
    """Return ``value`` when it is an exact ``str`` and, if given, one of ``allowed``."""
    if type(value) is not str or (allowed is not None and value not in allowed):
        raise ValueError(f"row field {field!r} rejected as {value!r}")
    return value


def _validate(row: object) -> tuple[ProductKey, str, int]:
    """Validate one raw row and return its product key, outcome and elapsed time."""
    if type(row) is not dict:
        raise ValueError(f"each row must be a dict, got {type(row).__name__}")
    if set(row) != FIELDS:
        raise ValueError(f"row keys must be exactly {sorted(FIELDS)}, got {sorted(map(repr, row))}")
    key: ProductKey = (
        _int_field(row["scene"], SCENES[0], SCENES[-1], "scene"),
        _str_field(row["profile"], PROFILES, "profile"),
        _int_field(row["repeat"], REPEATS[0], REPEATS[-1], "repeat"),
        _str_field(row["arm"], ARMS, "arm"),
        _str_field(row["condition"], CONDITIONS, "condition"),
    )
    outcome = _str_field(row["outcome"], OUTCOMES, "outcome")
    _str_field(row["reason"], None, "reason")
    return key, outcome, _int_field(row["elapsed_ns"], 0, MAX_NS, "elapsed_ns")


def _replay_finds_missed_fault(table: dict[ProductKey, tuple[str, int]]) -> bool:
    """Return whether replay recovers a structure miss for every scene/profile/repeat."""
    for scene, profile, repeat in product(SCENES, PROFILES, REPEATS):
        recovered = False
        for condition in SEMANTIC:
            structure_outcome = table[(scene, profile, repeat, STRUCTURE, condition)][0]
            replay_outcome = table[(scene, profile, repeat, REPLAY, condition)][0]
            if structure_outcome == "accept" and replay_outcome == "reject":
                recovered = True
        if not recovered:
            return False
    return True


def score(rows: list[dict[str, object]]) -> dict[str, object]:
    """Validate a frozen paired experiment table and compute its scorecard.

    ``rows`` must be a list holding exactly one dict per ``(scene, profile,
    repeat, arm, condition)`` product, 120 rows in all.  Row order is irrelevant,
    the input is never mutated, and any malformed, duplicated, unknown or
    omitted row raises ``ValueError``.  Returns ``{"eligible": bool, "panels":
    [...]}``: panels run by repeat then arm and count accepted honest rows,
    rejected semantic rows, rejected missing-receipt rows, errors, and the
    median ``elapsed_ns`` of the panel's 30 rows.  Eligibility requires no
    errors, no rejected honest sample, perfect missing-receipt detection for
    both arms and repeats, replay rejecting every semantic fault, and replay
    catching a semantic fault that structure missed for each scene/profile/
    repeat triple.
    """
    if type(rows) is not list:
        raise ValueError(f"rows must be a list of dicts, got {type(rows).__name__}")
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} rows, got {len(rows)}")

    table: dict[ProductKey, tuple[str, int]] = {}
    for raw in rows:
        key, outcome, elapsed_ns = _validate(raw)
        if key in table:
            raise ValueError(f"duplicate row for product {key!r}")
        table[key] = (outcome, elapsed_ns)
    if table.keys() != set(product(SCENES, PROFILES, REPEATS, ARMS, CONDITIONS)):
        raise ValueError("rows must cover every frozen product exactly once")

    groups: dict[tuple[int, str], list[tuple[str, str, int]]] = {}
    for (_scene, _profile, repeat, arm, condition), (outcome, elapsed_ns) in table.items():
        groups.setdefault((repeat, arm), []).append((condition, outcome, elapsed_ns))

    panels: list[dict[str, object]] = []
    eligible = _replay_finds_missed_fault(table)
    for repeat in REPEATS:
        for arm in ARMS:
            members = groups[(repeat, arm)]
            honest = sum(1 for c, o, _ in members if c in HONEST and o == "accept")
            semantic = sum(1 for c, o, _ in members if c in SEMANTIC and o == "reject")
            missing = sum(1 for c, o, _ in members if c == MISSING and o == "reject")
            errors = sum(1 for _, o, _ in members if o == "error")
            clean = errors == 0 and honest == HONEST_ROWS and missing == MISSING_ROWS
            if not clean or (arm == REPLAY and semantic != SEMANTIC_ROWS):
                eligible = False
            panels.append(
                {
                    "repeat": repeat,
                    "arm": arm,
                    "honest": honest,
                    "semantic": semantic,
                    "missing": missing,
                    "errors": errors,
                    "median_ns": float(median([e for _, _, e in members])),
                }
            )
    return {"eligible": bool(eligible), "panels": panels}
