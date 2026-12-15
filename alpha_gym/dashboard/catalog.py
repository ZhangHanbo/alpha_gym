"""Presentation metadata and strict browser selection boundary for Case v2."""

from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from alpha_gym.catalog import (
    ALIASES,
    COMPOSE,
    PLAYGROUNDS,
    canonical_id,
    manifest_digest,
    mobile_archive,
    rows,
)
from alpha_gym.catalog.native import describe_task
from alpha_gym.core import Case, iter_cases, resolve_case

_LABELS = {
    "dual_franka": ("Dual Franka", "Dual Franka Panda"),
    "dual_flexiv": ("Dual Flexiv", "Dual Flexiv R1 + UMI3"),
    "autolife": ("Autolife", "Autolife"),
    COMPOSE: ("Franka Dual PnP Compose", "Dual Franka Panda"),
    "libero_classic": ("LIBERO Classic", "Franka Panda"),
    "libero_pro": ("LIBERO-Pro", "Franka Panda"),
    "robocasa365": ("RoboCasa365", "PandaOmron"),
    "behavior_1k": ("BEHAVIOR-1K 2026", "R1Pro"),
}
EXPLORATION = ("explore/libero_pro", "explore/robocasa365")
_index_lock = Lock()


def _index_source():
    # The browser can request a refresh but cannot choose the host, file, digest or cache.
    profile = os.getenv("ALPHA_GYM_MANAGED_PROFILE")
    if not profile or os.getenv("ALPHA_GYM_MOBILE_PUSH_INDEX") or os.getenv("ALPHA_GYM_MOBILE_PUSH_CONFIG"):
        return None
    path = Path(profile).expanduser()
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    keys = ("host", "mobile_manifest", "mobile_sha256")
    if (
        not isinstance(settings, dict)
        or settings.get("archive")
        or not all(isinstance(settings.get(k), str) and settings[k] for k in keys)
    ):
        return None
    return path.with_suffix(".mobile-index.json"), settings


def refresh_layouts() -> int:
    """Refresh a pinned, operator-configured index on explicit request, without starting Isaac."""
    from alpha_gym.catalog.index_mobile import read_manifest
    from alpha_gym.catalog.mobile import parse_manifest

    source = _index_source()
    if not source:
        raise ValueError("Configure the MobilePush manifest in the managed profile.")
    cache, settings = source
    if not _index_lock.acquire(blocking=False):
        raise ValueError("A layout refresh is already in progress.")
    try:
        try:
            payload = read_manifest(settings["mobile_manifest"], settings["host"])
            archive = parse_manifest(payload)
        except (subprocess.SubprocessError, OSError):
            raise ValueError(
                "Cannot reach the archive. Check SSH and retry. Saved layouts are unchanged."
            ) from None
        except (KeyError, TypeError, ValueError):
            raise ValueError("Expected a complete MobilePush v1 manifest with 40 layouts.") from None
        if archive["sha256"] != settings["mobile_sha256"]:
            raise ValueError("Archive version changed. Review the managed profile before refreshing.")
        with NamedTemporaryFile(dir=cache.parent, delete=False) as temp:
            tmp = Path(temp.name)
            temp.write(json.dumps(archive).encode())
        try:
            tmp.replace(cache)
        finally:
            tmp.unlink(missing_ok=True)
        mobile_archive.cache_clear()
        manifest_digest.cache_clear()
        profiles.cache_clear()
        return len(archive["instances"])
    except OSError:
        raise ValueError("Cannot save the local layout index next to the managed profile.") from None
    finally:
        _index_lock.release()


def _integer(name, label, maximum, default=0):
    return dict(
        type="integer",
        name=name,
        label=label,
        min=0,
        max=maximum,
        default=default,
        required=default is not None,
    )


def _select(name, label, *values):
    choices = [dict(id=key, label=key.replace("_", " ").capitalize()) for key in values]
    return dict(name=name, label=label, type="select", choices=choices, required=True, default=values[0])


def _task(profile, row):
    key = profile.removeprefix("explore/")
    task = row["id"]
    seed = _integer("seed", "Scene seed", 2**32 - 1)
    if task.startswith("composition/"):
        row["preset"] = "composition"
        fields = [_integer("instance", "Replica", row["instances"] - 1)]
        if key != COMPOSE:
            fields.append(_select("control_mode", "Control mode", "position", "velocity"))
    elif key in PLAYGROUNDS:
        row.update(describe_task(ALIASES[key], task))
        fields = row["fields"]
        if task == "mobile_push":
            row["can_index"] = _index_source() is not None
            try:
                archive = mobile_archive()
            except (KeyError, TypeError, OSError, ValueError):
                row.update(
                    fields=[], runtime={"error": "Check the server's MobilePush archive configuration."}
                )
                return row
            choices = [{**c, "group": c["group"].replace("_", " ").title()} for c in archive["instances"]]
            fields = (
                [
                    dict(
                        type="select",
                        name="instance",
                        label="Layout" if archive["complete"] else f"Layout · {len(choices)} of 40 indexed",
                        choices=choices,
                        required=True,
                        default=choices[0]["id"],
                    )
                ]
                if choices
                else []
            )
            if not choices:
                row["runtime"] = {"error": "Index the MobilePush archive with alpha-gym-index-mobile."}
    elif key == "behavior_1k":
        fields = [_select("split", "Split", "public_test", "train"), _integer("instance", "Instance", 19, 10)]
    elif key == "robocasa365":
        row["exploration_only"] = row["horizon"] is None
        fields = [_select("split", "Kitchen split", "target", "pretrain")]
        if profile in EXPLORATION or row["exploration_only"]:
            fields.extend(
                [seed, _integer("layout_id", "Layout", 60, None), _integer("style_id", "Style", 60, None)]
            )
        else:
            fields.append(_integer("instance", "Scenario", 49))
    else:
        fields = (
            [seed]
            if profile in EXPLORATION
            else [_integer("instance", "Initial state", row["instances"] - 1)]
        )
    return dict(row, fields=fields)


@lru_cache(maxsize=1)
def profiles():
    result = []
    for profile in (*_LABELS, *EXPLORATION):
        key = profile.removeprefix("explore/")
        label, robot = _LABELS[key]
        remote = key in ("autolife", "behavior_1k")
        category = "playground" if key in PLAYGROUNDS or profile in EXPLORATION else "benchmark"
        result.append(
            dict(
                id=profile,
                label=label,
                category=category,
                shared=True,
                remote=remote,
                robot=dict(id=canonical_id(key), label=robot),
                location="5090" if remote else "Local",
                tasks=[_task(profile, r) for r in rows(key)],
            )
        )
    return result


def selection(profile):
    return next((item for item in profiles() if item["id"] == profile), None)


def _selection(profile: str, task: str, options: dict) -> tuple[str, dict]:
    card = selection(profile)
    row = next((row for row in card["tasks"] if row["id"] == task), None) if card else None
    if not row or not isinstance(options, dict):
        raise ValueError("Choose a listed task and launch options.")
    if error := row.get("runtime", {}).get("error"):
        raise ValueError(error)
    fields = {field["name"]: field for field in row["fields"]}
    if options.keys() - fields.keys():
        raise ValueError("Only options listed on this task can be configured.")
    values = {key: options.get(key, field.get("default")) for key, field in fields.items()}
    for key, value in values.items():
        field = fields[key]
        if value is None and not field.get("required"):
            continue
        if field["type"] == "integer" and type(value) is not int:
            raise ValueError(f"{field['label']} requires an integer.")
        if field["type"] == "select" and not any(c["id"] == value for c in field["choices"]):
            raise ValueError(f"Choose a listed {field['label']}.")
    if profile == "explore/libero_pro":
        values["init_mode"] = "seeded"
    if profile == "behavior_1k" and values["split"] == "train" and "instance" not in options:
        values["instance"] = row["train_start"]
    return profile.removeprefix("explore/"), {k: v for k, v in values.items() if v is not None}


def resolve(profile: str, task: str, options: dict) -> Case:
    name, settings = _selection(profile, task, options)
    return resolve_case(name, task=task, **settings)


def export(profile: str, task: str, options: dict, *, scope="all"):
    name, settings = _selection(profile, task, options)
    for case in iter_cases(name, task=task, scope=scope, **settings):
        yield case.record()
