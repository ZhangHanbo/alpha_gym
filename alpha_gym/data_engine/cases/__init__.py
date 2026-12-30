"""The training population is an allowlist, reconstructed before every run."""

from __future__ import annotations

from functools import lru_cache

from alpha_gym import Case, list_instances, resolve_case
from alpha_gym.benchmarks.robocasa365 import kitchen_pairs, scenario_seed
from alpha_gym.catalog import rows, task_entry

from ..util import digest

# Large, disjoint production population for use with an already frozen program.
PRODUCTION = "production"
PILOTS = (
    ("dual_franka", "composition/train_atomic_18"),
    ("dual_franka", "composition/train_any_00"),
    ("dual_franka", "composition/train_pair_00"),
    ("libero_classic", "libero_goal/0"),
    ("libero_classic", "libero_goal/8"),
    ("libero_pro", "libero_goal_swap/0"),
    ("libero_pro", "libero_goal_swap/8"),
    ("robocasa365", "CloseDrawer"),
    ("robocasa365", "PickPlaceCounterToDrawer"),
    ("behavior_1k", "turning_on_radio"),
)
ROLES = {"pilot": range(4), "search": range(4, 8), "validation": range(8, 24), "research_test": range(24, 28)}


@lru_cache(maxsize=1)
def frozen_kitchens():
    return frozenset(
        scenario_seed(row["id"], split, i)
        for row in rows("robocasa365")
        if row["horizon"]
        for split in ("target", "pretrain")
        for i in range(50)
    )


@lru_cache(maxsize=1)
def training_tasks():
    return {
        "dual_franka": tuple(x["id"] for x in rows("dual_franka") if x.get("split") == "train"),
        "robocasa365": tuple(
            x["id"]
            for x in rows("robocasa365")
            if x["horizon"] and "pretrain300" in x["task_sets"] and "target50" not in x["task_sets"]
        ),
    }


@lru_cache(maxsize=1024)
def _example(index: int, ordinal: int):
    if type(index) is not int or index not in range(len(PILOTS)) or type(ordinal) is not int:
        raise ValueError("Unknown pilot")
    role = next((key for key, values in ROLES.items() if ordinal in values), None)
    if ordinal in production_ordinals(index):
        role = PRODUCTION
    if not role:
        raise ValueError("No split for this ordinal")
    env, task = PILOTS[index]
    parent = f"{env}/{task}"
    template = task_entry(env, task).get("scene", env)
    seed = 320000 + (index - 3) * 1000 + ordinal
    options: dict = {}
    if env == "dual_franka":
        if task not in training_tasks()[env]:
            raise ValueError("Only historical training programs are eligible")
        options.update(instance=ordinal)
    elif env.startswith("libero"):
        parent = f"libero/goal/{task.split('/')[-1]}"
        options.update(init_mode="seeded", seed=seed)
        if env == "libero_pro":
            options.update(cameras=["agentview", "robot0_eye_in_hand"], camera_depths=True)
    elif env == "robocasa365":
        if task not in training_tasks()[env] or seed in frozen_kitchens():
            raise ValueError("Protected kitchen scenario")
        layout = 11 if ordinal < 4 else (56 + ordinal % 5 if role == "research_test" else 12 + ordinal)
        style = 11 if ordinal < 4 else 11 + ordinal
        if role == PRODUCTION:
            layout = 11 + (ordinal - 28) % 45
            style = 11 + (ordinal - 28) // 45
        if (layout, style) not in kitchen_pairs(task, "pretrain"):
            raise ValueError("Excluded kitchen")
        template = f"layout{layout}/style{style}"
        options.update(layout_id=layout, style_id=style, split="pretrain", seed=seed)
    else:
        instances = sorted(list_instances(env, task=task, split="train"), key=lambda n: digest([task, n]))
        rank = ordinal if ordinal < 8 else (240 + ordinal - 8 if ordinal < 24 else 270 + ordinal - 24)
        if role == PRODUCTION:
            rank = ordinal - 20
        options.update(split="train", instance=instances[rank])
    case = resolve_case(env, task=task, **options)
    if case.protocol_id is not None or (env.startswith("libero") and case.instance is not None):
        raise ValueError("Refusing to collect a benchmark case")
    return dict(
        id=f"{index:02d}-{ordinal:03d}",
        case=case.record(),
        parent_task=parent,
        scene_template=template,
        role=role,
        goal_family=task_entry(env, task).get("family", parent),
    )


def example(index: int, ordinal: int):
    from copy import deepcopy

    return deepcopy(_example(index, ordinal))


def validate(row):
    import re

    if str(row["id"]).startswith("rua-"):
        from ..tasks.production import validate_production

        return validate_production(row)
    if str(row["id"]).startswith("pair-"):
        from ..tasks.pairs import validate_pair

        return validate_pair(row)
    if str(row["id"]).startswith("v2-"):
        from ..tasks.manifest import validate_record

        return validate_record(row)
    if not re.fullmatch(r"[0-9]{2}-[0-9]{3}", row["id"]):
        raise ValueError("Invalid case ID")
    original = example(*map(int, row["id"].split("-")))
    if digest(row) != digest(original):
        raise ValueError("Case identity or split changed")
    return Case.from_record(row["case"])


def production_ordinals(index):
    # Leave the historical 0..27 pilot, search, validation and test assignments unchanged.
    return range(28, 50 if index < 3 else 260 if index == 9 else 1000)


def build_manifest(role="pilot"):
    records = [
        example(i, j)
        for i in range(len(PILOTS))
        for j in (production_ordinals(i) if role == PRODUCTION else ROLES[role])
    ]
    return dict(schema="alpha_gym.tamp.cases/v1", role=role, records=records, sha256=digest(records))
