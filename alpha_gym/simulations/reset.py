"""Canonical validation and merging for declarative episode resets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

RESET_OPTION_KEYS = frozenset(
    {"placements", "qpos_overrides", "object_placements", "randomization_keys"}
)


def merge_reset_options(
    defaults: Mapping[str, Any] | None,
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Deep-copy default options and overlay per-call options."""

    result = deepcopy(dict(defaults or {}))
    result.update(deepcopy(dict(overrides or {})))
    return result


def normalize_object_placements(records: object) -> dict[str, dict[str, Any]]:
    """Convert ResetSpec placement records into interpreter placement entries."""

    if records is None:
        return {}
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TypeError("object_placements must be a sequence of mappings")
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise TypeError(f"object_placements[{index}] must be a mapping")
        name = raw.get("name", raw.get("entity", raw.get("object")))
        if not isinstance(name, str) or not name:
            raise ValueError(f"object_placements[{index}] requires a non-empty name")
        if name in result:
            raise ValueError(f"duplicate object placement for {name!r}")
        if "pose" in raw:
            pose = np.asarray(raw["pose"], dtype=np.float64).reshape(-1)
        else:
            position = np.asarray(raw.get("position"), dtype=np.float64).reshape(-1)
            orientation = np.asarray(
                raw.get("orientation_wxyz", raw.get("quaternion_wxyz", (1.0, 0.0, 0.0, 0.0))),
                dtype=np.float64,
            ).reshape(-1)
            if position.size != 3 or orientation.size != 4:
                raise ValueError(
                    f"object_placements[{index}] needs position[3] and orientation_wxyz[4]"
                )
            pose = np.concatenate((position, orientation))
        if pose.size != 7 or not np.isfinite(pose).all():
            raise ValueError(f"object_placements[{index}].pose must be finite shape (7,)")
        entry: dict[str, Any] = {"pose": pose.copy()}
        if "qpos" in raw:
            entry["qpos"] = deepcopy(raw["qpos"])
        result[name] = entry
    return result


def select_robot_qpos(
    overrides: object,
    *,
    robot_names: Sequence[str],
    embodiment_name: str,
) -> np.ndarray | None:
    """Resolve a single-robot qpos override with strict name validation."""

    if overrides is None:
        return None
    if not isinstance(overrides, Mapping):
        raise TypeError("qpos_overrides must be a mapping")
    if not overrides:
        return None
    aliases = set(robot_names) | {embodiment_name, "robot"}
    unknown = sorted(str(name) for name in overrides if name not in aliases)
    if unknown:
        raise KeyError(f"unknown qpos override robots {unknown}; known={sorted(aliases)}")
    values = list(overrides.values())
    first = np.asarray(values[0], dtype=np.float64).reshape(-1)
    if any(not np.array_equal(first, np.asarray(value).reshape(-1)) for value in values[1:]):
        raise ValueError("aliases for the same robot contain conflicting qpos overrides")
    if not first.size or not np.isfinite(first).all():
        raise ValueError("qpos override must be a non-empty finite vector")
    return first.copy()


def validate_randomization_keys(keys: object) -> tuple[str, ...]:
    if keys is None:
        return ()
    if not isinstance(keys, Sequence) or isinstance(keys, (str, bytes)):
        raise TypeError("randomization_keys must be a sequence of strings")
    result = tuple(str(key) for key in keys)
    if any(not key for key in result) or len(set(result)) != len(result):
        raise ValueError("randomization_keys must be unique non-empty strings")
    from alpha_gym.simulations.domain_randomization import KNOWN_KEYS

    unknown = sorted(set(result) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"unknown randomization_keys {unknown}; known={sorted(KNOWN_KEYS)}")
    return result


__all__ = [
    "RESET_OPTION_KEYS",
    "merge_reset_options",
    "normalize_object_placements",
    "select_robot_qpos",
    "validate_randomization_keys",
]
