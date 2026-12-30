"""Pre-registered matched training scenes. Only the host receives these records."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache

from alpha_gym import Case, resolve_case

from ..util import digest

SCHEMA = "alpha_gym.training.pairs/v1"
FAMILIES = ("dual_franka/composition/train_atomic_18", "libero_classic/libero_goal/3")
COUNTS = {"search": 4, "validation": 16, "production": 16, "test_scene": 16}


def paired_task(ref):
    from .catalog import registered

    parent = ref.removesuffix("@paired")
    if parent not in FAMILIES or parent == ref:
        raise ValueError("Unknown paired task")
    base = registered(parent)
    common = dict(id=ref, origin="generated", pilot_index=None, scene_template=ref + "/v1")
    if parent == FAMILIES[0]:
        return dict(base, **common, verifier="paired_largest/v1", constraints=["safe"])
    return dict(
        base,
        **common,
        verifier="paired_insertion/v1",
        instruction="Put the bowl inside the top drawer and leave it open.",
        roles={"drawer": "articulated_container", "object": "movable"},
        bindings={"drawer": "top", "object": "bowl"},
        initial=["!native"],
        goal=["inside(object,drawer)", "open(drawer)", "native"],
        constraints=["intact(object)", "safe"],
    )


@lru_cache(maxsize=208)
def _row(ref, ordinal, member):
    task = paired_task(ref)
    if type(ordinal) is not int or not 0 <= ordinal < sum(COUNTS.values()) or member not in ("A", "B"):
        raise ValueError("Unknown scene pair or member")
    role = [name for name, count in COUNTS.items() for _ in range(count)][ordinal]
    pair_id = digest([SCHEMA, ref, ordinal])[:20]
    # The v2 Case is the unmodified native task binding. The immutable training
    # recipe below, never a synthetic historical replica number, owns the layout.
    seed = 2_100_000_000 + int(pair_id[:8], 16) % 1_500_000_000
    if task["environment"] == "dual_franka":
        options = dict(instance=0)  # type: dict
        intervention = dict(seed=seed, largest_side="left" if member == "A" else "right")  # type: dict
    else:
        options = dict(init_mode="seeded", seed=seed)
        intervention = dict(seed=seed, top_drawer_joint_m=0.0 if member == "A" else -0.150)
    case = resolve_case(task["environment"], task=task["task_id"], **options)
    return dict(
        id="pair-" + digest([pair_id, member])[:20],
        case=case.record(),
        task_ref=ref,
        task_sha256=digest(task),
        track="train",
        ordinal=ordinal,
        pilot_index=None,
        pair_id=pair_id,
        member=member,
        intervention=intervention,
        scene_template=task["scene_template"],
        parent_task=task["parent_task"],
        goal_family=task["family"],
        role=role,
    )


def validate_pair(row):
    try:
        expected = _row(row["task_ref"], row["ordinal"], row["member"])
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("Malformed pair record") from exc
    if digest(row) != digest(expected):
        raise ValueError("Paired scene or split changed")
    return Case.from_record(row["case"])


def generate_pairs():
    """Return the locked schedule, independent of simulator/model availability."""
    tasks = [paired_task(parent + "@paired") for parent in FAMILIES]
    records = [
        deepcopy(_row(task["id"], i, member))
        for task in tasks
        for i in range(sum(COUNTS.values()))
        for member in ("A", "B")
    ]
    if len({row["intervention"]["seed"] for row in records}) * 2 != len(records):
        raise ValueError("Duplicate scene seed")
    manifest = dict(
        schema=SCHEMA,
        tasks=tasks,
        counts=dict(COUNTS),
        records=records,
        holdout=[],
        transfer=[],
        shortfalls={},
    )
    return dict(manifest, sha256=digest(manifest))


def validate_pairs(manifest):
    if digest(manifest) != digest(generate_pairs()):
        raise ValueError("Expected the complete pre-registered pair schedule")
    return manifest


def check_pairs(records):
    """Detect repeated physical states and mismatches beyond the assigned intervention."""
    from collections import defaultdict

    members = defaultdict(list)
    owners = defaultdict(set)
    errors = []
    for record in records:
        pair = record["pair_id"]
        members[pair].append(record)
        if record["status"] == "valid":
            owners[record["base_layout"]].add(pair)
    for pair, rows in members.items():
        fields = ("base_layout", "instruction", "role", "task_ref", "matched_state")
        if len(rows) != 2 or {r["member"] for r in rows} != {"A", "B"}:
            reason = "incomplete_members"
        elif any(r["status"] != "valid" for r in rows):
            reason = "invalid_member"
        elif len(owners[rows[0]["base_layout"]]) > 1:
            reason = "duplicate_base_layout"
        elif rows[0]["physical_digest"] == rows[1]["physical_digest"]:
            reason = "unchanged_state"
        elif any(rows[0][k] != rows[1][k] for k in fields):
            reason = "unmatched_pair"
        else:
            continue
        errors.append(dict(kind=reason, value=pair, ids=[r["id"] for r in rows]))
    return errors
