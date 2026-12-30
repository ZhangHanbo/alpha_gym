"""Build and reconstruct training-only Case v2 identities, independent of simulators."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from functools import lru_cache

from alpha_gym import Case, list_instances, resolve_case
from alpha_gym.benchmarks.robocasa365 import kitchen_pairs

from ..cases import ROLES, example, frozen_kitchens
from ..util import digest
from .catalog import check_task, generate_tasks, registered

SCHEMA = "alpha_gym.training.cases/v2"
TEST_ROLES = frozenset(("test_scene", "test_task", "test_transfer"))
_CAP = {"dual_franka": 50, "behavior_1k": 300}


def _limit(task):
    if task["pilot_index"] == 9:
        return 260  # v1 ranks have gaps reserved for evaluation
    return _CAP.get(task["environment"], 1000)


def _role(index, track):
    if track != "train":
        return track
    legacy = next((name for name, ordinals in ROLES.items() if index in ordinals), "production")
    return "test_scene" if legacy == "research_test" else legacy


@lru_cache(maxsize=300)
def _kitchens(task, test):
    # Disjoint layout IDs across seen and unseen scenes. Native exclusions still apply.
    pairs = kitchen_pairs(task, "pretrain")
    layouts = sorted({pair[0] for pair in pairs})
    held = layouts[-max(1, len(layouts) // 10) :]
    return tuple(pair for pair in pairs if (pair[0] in held) == test)


@lru_cache(maxsize=100)
def _instances(task):
    return sorted(list_instances("behavior_1k", task=task, split="train"), key=lambda n: digest([task, n]))


def _case(task, index, role):
    if task["id"].endswith("@paired"):
        raise ValueError("Use generate_pairs() to keep the two scene members together")
    env, native, pilot = task["environment"], task["task_id"], task["pilot_index"]
    if pilot is not None:
        return example(pilot, index)["case"]
    if env == "dual_franka":
        options = {"instance": index}
    elif env == "behavior_1k":
        options = {"instance": _instances(native)[index], "split": "train"}
    else:
        # Indexed hash stream is stable as families are added. Keep v1 seeds reserved.
        seed = 12_000_000 + int(digest([SCHEMA, task["id"], index])[:8], 16) % 2_000_000_000
        if env.startswith("libero"):
            options = dict(init_mode="seeded", seed=seed)
            if env == "libero_pro":
                options.update(cameras=["agentview", "robot0_eye_in_hand"], camera_depths=True)
        else:
            while seed in frozen_kitchens():
                seed += 1
            pairs = _kitchens(native, role == "test_scene")
            if not pairs:
                raise ValueError(f"{native}: no eligible pretraining kitchen")
            layout, style = pairs[index % len(pairs)]
            options = dict(layout_id=layout, style_id=style, split="pretrain", seed=seed)
    case = resolve_case(env, task=native, **options)
    if case.protocol_id or (env.startswith("libero") and case.instance is not None):
        raise ValueError("Protected benchmark case")
    return case.record()


@lru_cache(maxsize=1)
def _semantic_groups():
    # Close the equivalence relation over both native ID and identical goal text.
    # This captures reordered Pro tasks and repeated goals in the long suites.
    by_instruction = defaultdict(set)
    for edition in ("libero_classic", "libero_pro"):
        for task in generate_tasks(edition, "all"):
            text = " ".join(task["instruction"].lower().split())
            if text:
                by_instruction[text].add(task["parent_task"])
    from .language import CORRECTIONS, SUFFIX

    for source in CORRECTIONS:
        training = registered(source + SUFFIX)
        by_instruction[training["instruction"]].add(training["parent_task"])

    neighbors = defaultdict(set)
    for parents in by_instruction.values():
        for parent in parents:
            neighbors[parent].update(parents)
    components: dict[str, frozenset[str]] = {}
    for root in neighbors:
        if root in components:
            continue
        members = set()
        pending = {root}
        while pending:
            current = pending.pop()
            members.add(current)
            pending.update(neighbors[current] - members)
        group = frozenset(members)
        components.update({key: group for key in members})
    return components


def related_parents(parent):
    """Conservative closure of native parents, perturbations and identical goals."""
    return _semantic_groups().get(parent, frozenset({parent}))


@lru_cache(maxsize=1)
def _used():
    # The drawer-to-bowl task was used to develop the v2 teacher.
    return {example(n, 0)["parent_task"] for n in range(10)} | {"libero/goal/3"}


@lru_cache(maxsize=8192)
def _record(task_ref, index, track):
    task = registered(task_ref)
    if type(index) is not int or not 0 <= index < _limit(task):
        raise ValueError("Training ordinal outside registered population")
    if track not in {"train", "test_task", "test_transfer"}:
        raise ValueError("Invalid training track")
    if "annotation" in task and track != "train":
        raise ValueError("Alternate language is only available on the training track")
    if track != "train" and related_parents(task["parent_task"]) & _used():
        raise ValueError("Task with development history cannot be an unseen parent")
    role = _role(index, track)
    case = _case(task, index, role)
    scene = task["scene_template"]
    if case["env_id"] == "robocasa365":
        options = case["options"]
        scene = f"layout{options['layout_id']}/style{options['style_id']}"
    # Preserve existing training identities, pin held-out assignments separately.
    identity = [task_ref, index] if track == "train" else [task_ref, index, track]
    row = dict(
        id="v2-" + digest(identity)[:20],
        task_ref=task_ref,
        task_sha256=digest(task),
        ordinal=index,
        track=track,
        pilot_index=task["pilot_index"],
        case=case,
        parent_task=task["parent_task"],
        scene_template=scene,
        role=role,
        goal_family=task["family"],
    )
    if "annotation" in task:
        from .language import screening_draw

        return screening_draw(row)
    return row


def validate_record(row):
    original = _record(row.get("task_ref"), row.get("ordinal"), row.get("track"))
    if "kitchen_draw" in row:
        from .kitchen_screen import reserve

        original = reserve(original, row["kitchen_draw"])
    if digest(row) != digest(original):
        raise ValueError("Registered training identity or split changed")
    return Case.from_record(row["case"])


def _selectors(tasks, values):
    # An explicit task ID reserves the entire canonical parent across all editions.
    refs = {task["id"]: task["parent_task"] for task in tasks}
    known = set(refs.values())
    result = {refs.get(value, value) for value in values}
    if extra := result - known:
        raise ValueError(f"Unknown holdout parents {extra}")
    return known.intersection(set().union(*(related_parents(parent) for parent in result)))


def generate_cases(tasks, scenes_per_task=100, *, holdout=(), transfer=()):
    """Pin parent splits before sampling. Finite populations report shortfalls, never wrap."""
    if type(scenes_per_task) is not int or scenes_per_task <= 0:
        raise ValueError("scenes_per_task must be a positive integer")
    tasks = [check_task(t) for t in tasks]
    if not tasks or len(set(t["id"] for t in tasks)) != len(tasks):
        raise ValueError("Provide nonempty, distinct tasks")
    holdout, transfer = _selectors(tasks, holdout), _selectors(tasks, transfer)
    if holdout & transfer:
        raise ValueError("Overlapping task holdouts")
    records = []
    shortfalls = {}
    seen = set()
    for task in tasks:
        parent = task["parent_task"]
        track = "test_task" if parent in holdout else "test_transfer" if parent in transfer else "train"
        n = min(_limit(task), scenes_per_task)
        if n < scenes_per_task or (track != "train" and n < 16):
            shortfalls[task["id"]] = {
                "requested": max(scenes_per_task, 16 if track != "train" else 0),
                "available": n,
            }
        for index in range(n):
            row = deepcopy(_record(task["id"], index, track))
            key = digest(row["case"])
            if key in seen:
                raise ValueError("Duplicate physical case recipe")
            seen.add(key)
            records.append(row)
    manifest = dict(
        schema=SCHEMA,
        tasks=deepcopy(tasks),
        records=records,
        scenes_per_task=scenes_per_task,
        holdout=sorted(holdout),
        transfer=sorted(transfer),
        shortfalls=shortfalls,
    )
    manifest["sha256"] = digest(manifest)
    return manifest


def validate_manifest(manifest):
    from .pairs import SCHEMA as PAIRS
    from .pairs import validate_pairs

    if isinstance(manifest, dict) and manifest.get("schema") == PAIRS:
        return validate_pairs(manifest)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    try:
        expected = generate_cases(
            manifest["tasks"],
            manifest["scenes_per_task"],
            holdout=manifest["holdout"],
            transfer=manifest["transfer"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed training manifest") from error
    if digest(manifest) != digest(expected):
        raise ValueError("Training manifest changed, incomplete or out of order")
    return manifest


def split_conflicts(records):
    """Audit one or more batches together, including realized states when attached."""
    claims = defaultdict(set)
    members = defaultdict(set)
    for row in records:
        role = row["role"]
        if role == "research_test":
            role = "test_scene"
        group = role if role in ("test_task", "test_transfer") else "seen"
        keys = [(("parent", min(related_parents(row["parent_task"]))), group)]
        for field in ("physical_digest", "fingerprint"):
            if row.get(field):
                keys.append(((field, row[field]), role))
        for key, assignment in keys:
            claims[key].add(assignment)
            members[key].add(row["id"])
    return [
        dict(kind=key[0], value=key[1], assignments=sorted(groups), ids=sorted(members[key]))
        for key, groups in claims.items()
        if len(groups) > 1
    ]
