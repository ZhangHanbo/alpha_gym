"""Versioned catalog. Discovery never starts a simulator or contacts a worker."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from alpha_gym.catalog.mobile import mobile_archive as mobile_archive
from alpha_gym.catalog.native import AUTOLIFE, BEHAVIOR, CLASSIC_LIBERO, FLEXIV, FRANKA, LIBERO, ROBOCASA

DATA = Path(__file__).with_name("data")
ALIASES = {
    "dual_franka": FRANKA,
    "dual_flexiv": FLEXIV,
    "autolife": AUTOLIFE,
    "libero_classic": CLASSIC_LIBERO,
    "libero_pro": LIBERO,
    "robocasa365": ROBOCASA,
    "behavior_1k": BEHAVIOR,
}
CANONICAL = {old: new for new, old in ALIASES.items()}
COMPOSE = "franka_dual_pnp_compose/v1"
PROTOCOLS = {
    COMPOSE: "dual_franka",
    "libero_classic/v1": "libero_classic",
    "libero_pro/v1": "libero_pro",
    "robocasa365/v1": "robocasa365",
    "behavior_1k/2026": "behavior_1k",
}
EXTERNAL = {env: protocol for protocol, env in PROTOCOLS.items() if protocol != COMPOSE}
PLAYGROUNDS = ("dual_franka", "dual_flexiv", "autolife")


def canonical_id(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Expected an environment or protocol ID")
    key = CANONICAL.get(name, PROTOCOLS.get(name, name))
    if key not in ALIASES:
        raise ValueError(f"Unknown Alpha Gym environment or protocol {name!r}")
    return key


def list_envs(*, kind: str | None = None, legacy: bool = False) -> list[str]:
    if kind not in (None, "playground", "benchmark"):
        raise ValueError("kind must be playground or benchmark")
    if legacy and kind is None:
        from .native import BENCHMARKS
        from .native import PLAYGROUNDS as presets

        return [*presets, *BENCHMARKS]
    names = (
        list(ALIASES) if kind is None else list(PLAYGROUNDS if kind == "playground" else PROTOCOLS.values())
    )
    return [ALIASES[key] for key in names] if legacy else names


def list_benchmarks() -> list[str]:
    return list(PROTOCOLS)


@lru_cache(maxsize=12)
def _entries(name: str) -> tuple[dict[str, Any], ...]:
    if name in EXTERNAL:
        data = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
        return tuple(data)
    if name == COMPOSE or name == "dual_franka":
        from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
        from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import REPLICAS, definitions

        tasks = definitions() if name == COMPOSE else build_task_definitions()
        return tuple(
            dict(
                id=f"composition/{t.task_id}",
                label=t.task_name_en,
                family=t.program.family,
                split=t.split,
                instances=REPLICAS.get(t.split, 50),
            )
            for t in tasks
        )
    return ()


def _rows(name: str) -> tuple[dict[str, Any], ...]:
    env = canonical_id(name)
    if name == COMPOSE or env in EXTERNAL:
        return _entries(COMPOSE if name == COMPOSE else env)
    from alpha_gym.catalog.native import describe_task
    from alpha_gym.envs import list_tasks as legacy_tasks

    entries: list[dict[str, Any]] = []
    for task in legacy_tasks(ALIASES[env]):
        if task == "composition" and env == "dual_franka":
            entries.extend(_entries(env))
        else:
            entries.append(dict(id=task, label=describe_task(ALIASES[env], task)["label"]))
    return tuple(entries)


def rows(name: str) -> tuple[dict[str, Any], ...]:
    """Return detached descriptors. Frozen definitions cannot be edited by callers."""
    return deepcopy(_rows(name))


def list_tasks(
    name: str,
    *,
    split: str | None = None,
    suite: str | None = None,
    perturbation: str | None = None,
    family: str | None = None,
    task_set: str | None = None,
    category: str | None = None,
    scene: str | None = None,
    room: str | None = None,
    search: str = "",
) -> list[str]:
    if suite == "long":
        suite = "10"
    if name == "behavior_1k/2026" and split not in (None, "public_test"):
        raise ValueError("The reporting split is public_test")
    if name == COMPOSE and split is None:
        split = "eval"
    if canonical_id(name) in ("robocasa365", "behavior_1k") and split:
        if split not in (
            ("pretrain", "target") if canonical_id(name) == "robocasa365" else ("public_test", "train")
        ):
            raise ValueError("Invalid split")
        split = None
    if task_set is not None and canonical_id(name) != "robocasa365":
        raise ValueError("Task sets apply only to RoboCasa365")
    fields = dict(
        split=split, suite=suite, perturbation=perturbation, family=family, category=category, scene=scene
    )
    result = []
    for item in _rows(name):
        if name == "robocasa365/v1" and item["horizon"] is None:
            continue
        if any(v is not None and item.get(k) != v for k, v in fields.items()):
            continue
        if room and room not in item.get("rooms", ()):
            continue
        haystack = " ".join(
            str(item.get(k, ""))
            for k in (
                "id",
                "native_name",
                "label",
                "scene",
                "instruction",
                "rooms",
                "activity",
                "suite",
                "perturbation",
            )
        )
        if all(
            word in haystack.lower().replace("_", " ") for word in search.lower().replace("_", " ").split()
        ):
            result.append(item["id"])
    if task_set:
        from alpha_gym.benchmarks.robocasa365 import list_tasks as kitchen_tasks

        matches = set(result)
        return [t for t in kitchen_tasks(task_set=task_set) if t in matches]
    return result


def task_entry(name: str, task: str) -> dict[str, Any]:
    for item in _rows(name):
        if item["id"] == task:
            return deepcopy(item)
    raise ValueError(f"Unknown task {task!r} for {name!r}")


def list_instances(name: str, *, task: str, split: str | None = None) -> list[int | str]:
    """Enumerate finite native IDs. An empty list denotes a fixed or user-seeded reset."""
    env = canonical_id(name)
    if env == "dual_franka" and task.startswith("composition/"):
        from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import is_protocol_task

        if is_protocol_task(task.split("/", 1)[1]):
            name = COMPOSE
    row = task_entry(name, task)
    if env == "behavior_1k":
        if name == "behavior_1k/2026":
            if split not in (None, "public_test"):
                raise ValueError("The reporting split is public_test")
            return list(range(10))
        if split == "train":
            start = row["train_start"]
            return list(range(start, start + 300))
        if split not in (None, "public_test"):
            raise ValueError("Expected train or public_test")
        return list(range(20))
    if env == "autolife":
        if split not in (None, "same_room", "cross_room") or (task != "mobile_push" and split):
            raise ValueError("Invalid layout group")
        if task != "mobile_push":
            return []
        return [x["id"] for x in mobile_archive()["instances"] if split is None or split == x["group"]]
    if env == "robocasa365":
        if name in PROTOCOLS and not row["horizon"]:
            raise ValueError("Exploration only. Use the environment ID.")
        if split not in (None, "target", "pretrain"):
            raise ValueError("Expected pretrain or target")
        return list(range(50)) if row["horizon"] else []
    if split and row.get("split") != split:
        raise ValueError(f"{task} does not belong to {split}")
    return list(range(row.get("instances", 0)))


@lru_cache(maxsize=12)
def manifest_digest(name: str) -> str:
    """Content-address the catalog independently of machine paths."""
    if name == "autolife" and mobile_archive()["sha256"]:
        return mobile_archive()["sha256"]
    data = _entries(name)
    if name == COMPOSE:
        qualified = DATA.parents[1] / "benchmarks/franka_dual_pnp_compose/qualification.json"
        if qualified.exists():
            return sha256(qualified.read_bytes()).hexdigest()
    if name == "robocasa365":
        from alpha_gym.benchmarks.robocasa365 import SCENARIO_COUNT, SCENARIO_VERSION

        data = (*data, dict(version=SCENARIO_VERSION, count=SCENARIO_COUNT))
    return sha256(json.dumps([name, data], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
