"""Outcome-blind cohort custody for paired RGB studies, including prior exposures."""

from __future__ import annotations

import re
from pathlib import Path

from ..cases import example, validate
from ..evaluation.selection import audit_selection
from ..planning.backtracking import load_frozen
from ..util import digest, read
from .geometry import screen
from .splits import census_ordinals

SCHEMA = "alpha_gym.tamp.cohort/v1"


def checked(data, expected_digest):
    """Require an independently retained pin. A self-reported digest alone is insufficient."""
    payload = {k: v for k, v in data.items() if k != "digest"}
    if data.get("digest") != expected_digest or digest(payload) != expected_digest:
        raise ValueError("Cohort digest mismatch")
    if data.get("schema") != SCHEMA:
        raise ValueError("Unknown cohort schema")
    return data


def _inventory(paths, tasks, production_count):
    expected = {example(i, j)["id"] for i in tasks for j in census_ordinals(i, production_count)}
    cases = {}
    for path in paths:
        meta = read(path / "metadata.json")
        if meta.get("schema") != "alpha_gym.tamp.reset/v1":
            raise ValueError("Use dedicated reset-only inventories")
        row = meta["row"]
        case = validate(row)
        key = row["id"]
        if key in cases or key not in expected:
            raise ValueError(f"Duplicate or unscheduled reset {key}")
        audit = read(path / "audit.json")
        if audit["safe"] is not True or not re.fullmatch("[0-9a-f]{64}", audit["physical_digest"]):
            raise ValueError("Invalid physical reset")
        cases[key] = dict(
            env=case.env_id,
            role=row["role"],
            assignment=digest(row),
            reset=audit["physical_digest"],
            fingerprint=audit["fingerprint"],
            object_xy_m=audit.get("object_xy_m"),
        )
    if missing := expected - cases.keys():
        raise ValueError(f"Incomplete census: {len(missing)} missing, first {min(missing)}")
    return cases


def _locks(paths, tasks, cases):
    freezes = {}
    acquisition = {}
    for path in paths:
        task = read(path)["task"]
        if type(task) is not int or task not in tasks or str(task) in freezes:
            raise ValueError("Unexpected or duplicate freeze")
        lock = load_frozen(path, task, "benchmark_rgb")
        for trial in lock["evidence"]:
            item = cases[trial["case"]]
            if (
                trial["layout"] != item["fingerprint"]
                or trial.get("reset") != item["reset"]
                or not re.fullmatch("[0-9a-f]{64}", trial.get("receipt", ""))
            ):
                raise ValueError("Freeze disagrees with audited reset or lacks evidence")
        acquisition[str(task)] = audit_selection(Path(path).parent, lock, cases)
        freezes[str(task)] = digest(lock)
    if paths and len(freezes) != len(tasks):
        raise ValueError("Require one freeze per declared task")
    return freezes, acquisition


def cohort(paths, tasks, production_count, *, freezes=(), ancestors=(), collect_count=None):
    """Pin expected cases *before* filtering outcomes. Without freezes this is a census only."""
    tasks = list(tasks)
    if (
        not tasks
        or any(type(i) is not int or i not in range(7) for i in tasks)
        or tasks != sorted(set(tasks))
    ):
        raise ValueError("Expected sorted unique RGB task IDs 0–6")
    cases = _inventory(paths, tasks, production_count)
    take = production_count if collect_count is None else collect_count
    if type(take) is not int or not 1 <= take <= production_count:
        raise ValueError("Invalid collection prefix")
    history: dict[str, dict] = {}
    parents = []
    for path, pin in ancestors:
        previous = checked(read(Path(path)), pin)
        if pin in parents:
            raise ValueError("Repeated ancestor")
        parents.append(pin)
        for key, item in previous["inventory"].items():
            if history.setdefault(key, item) != item:
                raise ValueError("Conflicting ancestor assignments")
    for key, item in cases.items():
        if history.setdefault(key, item) != item:
            raise ValueError(f"Historical reset changed for {key}")
    for field in ("fingerprint", "reset"):
        if len({item[field] for item in history.values()}) != len(history):
            raise ValueError(f"Repeated {field} across current or historical cases")
    geometry = screen(history)
    pins, acquisition = _locks(freezes, tasks, cases)
    payload = dict(
        schema=SCHEMA,
        tasks=tasks,
        profile="benchmark_rgb",
        production_count=production_count,
        scheduled=[example(i, j)["id"] for i in tasks for j in range(28, 28 + take)],
        inventory=history,
        ancestors=sorted(parents),
        freezes=pins,
        acquisition=acquisition,
        geometry=geometry,
        scope="within_layout" if geometry["closest_at_2cm"] else "geometry_screen_passed",
    )
    return dict(payload, digest=digest(payload))
