"""Random-access training population for an already screened v2 program.

Keep the protocol, held-out and legacy seeded populations unchanged. A slot's
identity is independent of how many other families or workers are present.
"""

from __future__ import annotations

import math
from copy import deepcopy
from functools import lru_cache

from alpha_gym import Case, resolve_case

from ..cases import frozen_kitchens
from ..util import digest
from .catalog import registered
from .language import require_consistent
from .manifest import _kitchens, _record

SCHEMA = "alpha_gym.production/v1"
# v2 hashes are below 2,012,000,000. Leave room below the signed 32-bit limit.
_FIRST = 2_020_000_000
_LIMIT = 100_000_000


@lru_cache(maxsize=1)
def _reserved():
    return tuple(sorted(s for s in frozen_kitchens() if _FIRST <= s < 2**31))


@lru_cache(maxsize=512)
def _permutation(ref):
    """Coprime affine map. Sampling without replacement costs O(1) per seed."""
    key = digest([SCHEMA, ref])
    stride = int(key[:12], 16) % _LIMIT
    while math.gcd(stride, _LIMIT) != 1:
        stride += 1
    return stride, int(key[12:24], 16) % _LIMIT


@lru_cache(maxsize=300)
def _pairs(native):
    return tuple(sorted(_kitchens(native, False), key=lambda pair: digest([SCHEMA, native, pair])))


def production_row(ref, index):
    """Build a production-only row. Finite BEHAVIOR instances use the existing split exactly once."""
    if type(index) is not int or not 0 <= index < _LIMIT:
        raise ValueError("Production index outside the population")
    task = registered(ref)
    require_consistent(ref)
    env, native = task["environment"], task["task_id"]
    if ref.endswith("@paired") or env not in {"behavior_1k", "robocasa365", "libero_classic", "libero_pro"}:
        raise ValueError("Use the registered protocol for this task")
    if env == "behavior_1k":
        return deepcopy(_record(ref, index + 28, "train"))
    stride, start = _permutation(ref)
    seed = _FIRST + (stride * index + start) % _LIMIT
    scene = task["scene_template"]
    if env == "robocasa365":
        for protected in _reserved():
            if protected > seed:
                break
            seed += 1
        pairs = _pairs(native)
        if not pairs or seed >= 2**31:
            raise ValueError("No eligible kitchen seed or pretraining layout")
        layout, style = pairs[index % len(pairs)]
        options = dict(layout_id=layout, style_id=style, split="pretrain")
        scene = f"layout{layout}/style{style}"
    else:
        options = dict(init_mode="seeded")
        if env == "libero_pro":
            options.update(cameras=["agentview", "robot0_eye_in_hand"], camera_depths=True)
    case = resolve_case(env, task=native, seed=seed, **options)
    if case.protocol_id or case.instance is not None:
        raise ValueError("Protected benchmark case")
    return dict(
        id="rua-" + digest([SCHEMA, ref, index])[:20],
        task_ref=ref,
        task_sha256=digest(task),
        ordinal=index,
        track="train",
        pilot_index=task["pilot_index"],
        case=case.record(),
        parent_task=task["parent_task"],
        scene_template=scene,
        role="production",
        goal_family=task["family"],
    )


def validate_production(row):
    original = production_row(row.get("task_ref"), row.get("ordinal"))
    if digest(row) != digest(original):
        raise ValueError("Production identity or split changed")
    return Case.from_record(row["case"])
