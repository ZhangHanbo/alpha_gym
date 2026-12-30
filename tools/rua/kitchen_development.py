"""Supplemental kitchen development cases outside held-out layouts and registered collection seeds.

These resets are for diagnosis only. They cannot be submitted as screening,
validation, production, evaluation or training examples. The public policy
continues to receive only the normal robot projection.
"""

from __future__ import annotations

from alpha_gym import resolve_case
from alpha_gym.data_engine.cases import frozen_kitchens
from alpha_gym.data_engine.tasks.kitchen_screen import DEVELOPMENT, kitchen_groups
from alpha_gym.data_engine.util import digest

SCHEMA = DEVELOPMENT
# Above the screening reserves' last seed (2,012,999,999) and below
# the first production seed (2,020,000,000). Use disjoint halves.
_BASE = 2_013_000_000
_SPAN = 3_000_000


def diagnostic_case(task, index, *, holdout=False):
    if type(index) is not int or not 0 <= index < 4096 or type(holdout) is not bool:
        raise ValueError("Invalid diagnostic draw")
    fitting, held, _ = kitchen_groups(task)
    cohort = held if holdout else fitting
    cycle, i = divmod(index, len(cohort))
    layout, styles = cohort[i]
    key = int(digest([SCHEMA, task, layout])[:12], 16)
    style = styles[(key + cycle) % len(styles)]
    # Each index owns a separate stripe, even after skipping reserved seeds.
    start = _BASE + int(holdout) * _SPAN + index * 700
    reserved = frozen_kitchens()
    seed = next(
        (start + (key + k) % 700 for k in range(700) if start + (key + k) % 700 not in reserved), None
    )
    if seed is None:
        raise ValueError("Diagnostic seed stripe exhausted")
    case = resolve_case(
        "robocasa365", task=task, layout_id=layout, style_id=style, split="pretrain", seed=seed
    )
    if case.protocol_id or case.instance is not None:
        raise ValueError("Unexpected benchmark identity")
    return case
