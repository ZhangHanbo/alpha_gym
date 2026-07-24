"""Per-direction success predicates.

A `TaskSpec.success.name` resolves to one of the callables here. Predicates
take the latest ``(obs, info, extras)`` triple and return a bool. They are
side-effect-free and pure-Python so they can be evaluated either inside the
sim step or after the fact on a recorded `Episode`.

Each predicate signature:
    predicate(obs: dict, info: dict, extras: dict) -> bool

`extras` carries the ``SuccessSpec.extras`` dict (per-task thresholds,
target zones, etc.). `obs` is whatever the sim backend returns; `info` is
the gymnasium info dict.

All predicates are conservative: missing keys → False (never crash),
since the eval runner must keep going even with malformed observations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

Predicate = Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], bool]

REGISTRY: dict[str, Predicate] = {}


def register(name: str, predicate: Predicate) -> None:
    if name in REGISTRY:
        raise ValueError(f"success predicate already registered: {name}")
    REGISTRY[name] = predicate


def get(name: str) -> Predicate:
    if name not in REGISTRY:
        raise KeyError(f"unknown success predicate {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]


def evaluate(name: str, obs: dict[str, Any], info: dict[str, Any], extras: dict[str, Any]) -> bool:
    """Look up + invoke a predicate by name. Missing predicate → False."""
    if name not in REGISTRY:
        return False
    try:
        return bool(REGISTRY[name](obs, info, extras))
    except Exception:  # noqa: BLE001 — predicates must never crash the runner
        return False


def evaluate_step(
    success_spec: Any,
    obs: Any,
    info: Any,
    *,
    reward: float,
    terminated: bool,
) -> bool:
    """Canonical per-step success decision, shared by demo generators and
    the eval runner (one definition of success across the framework).

    Ordering:
      1. ``success_spec`` given → its inline ``predicate`` if set, else the
         registry predicate named by ``success_spec.name``;
      2. ``info["success"]`` present → that flag;
      3. legacy last resort: ``terminated and reward > 0``. This is the ONLY
         place the old reward heuristic survives.
    """
    obs_d = obs if isinstance(obs, dict) else {}
    info_d = info if isinstance(info, dict) else {}
    if success_spec is not None:
        predicate = getattr(success_spec, "predicate", None)
        if predicate is not None:
            try:
                return bool(predicate(obs_d, info_d, success_spec.extras or {}))
            except Exception:  # noqa: BLE001 — never crash the caller
                return False
        return evaluate(success_spec.name, obs_d, info_d, success_spec.extras or {})
    if "success" in info_d:
        val = info_d["success"]
        if hasattr(val, "item") and getattr(val, "ndim", 1) == 0:
            val = val.item()
        try:
            return bool(np.asarray(val).reshape(-1)[0])
        except Exception:  # noqa: BLE001
            return bool(val)
    return bool(terminated) and float(reward) > 0


# ─── Helpers ─────────────────────────────────────────────────────────────


def _get(d: dict[str, Any], key: str, default: Any = None) -> Any:
    """Tolerant getter: dict.get + tensor.item() if it's a 0-d tensor."""
    val = d.get(key, default)
    if val is None:
        return default
    if hasattr(val, "item") and getattr(val, "ndim", 1) == 0:
        return val.item()
    return val


def _first_non_none(*candidates: Any) -> Any:
    """Return the first argument that is not None.

    Avoids the ``a or b`` pattern when ``a`` may be a numpy array (which
    raises on bool() with len > 1).
    """
    for c in candidates:
        if c is not None:
            return c
    return None


# ─── generic ─────────────────────────────────────────────────────────────


def native_success(obs, info, extras) -> bool:
    """The simulator's own success flag IS the task criterion.

    For tasks whose upstream env already implements the intended success
    check (e.g. ManiSkill's RotateSingleObjectInHand cumulative-rotation
    criterion), declaring `native_success` states that explicitly instead
    of relying on a silent fallback.
    """
    return bool(_get(info, "success", False))


# ─── object_centric ──────────────────────────────────────────────────────


def cube_lifted_to_target(obs, info, extras) -> bool:
    """Cube z-position above lift threshold AND within target xy radius.

    extras: {lift_threshold_m: float = 0.05, target_xy_radius_m: float = 0.05}
    """
    lift = float(extras.get("lift_threshold_m", 0.05))
    radius = float(extras.get("target_xy_radius_m", 0.05))
    pose = _first_non_none(_get(obs, "cube_pose"), _get(info, "cube_pose"))
    target = _first_non_none(_get(obs, "target_xy"), _get(info, "target_xy"), (0.0, 0.0))
    if pose is None:
        return bool(_get(info, "success", False))
    pose = np.asarray(pose).reshape(-1)
    if pose.shape[0] < 3:
        return False
    z = float(pose[2])
    dx = float(pose[0]) - float(target[0])
    dy = float(pose[1]) - float(target[1])
    return z >= lift and (dx * dx + dy * dy) ** 0.5 <= radius


def object_in_target_zone(obs, info, extras) -> bool:
    """Generic distance-to-target check.

    extras: {distance_threshold_m: float = 0.05}
    """
    threshold = float(extras.get("distance_threshold_m", 0.05))
    dist = _first_non_none(_get(obs, "object_to_target_dist"), _get(info, "object_to_target_dist"))
    if dist is None:
        return bool(_get(info, "success", False))
    return float(dist) <= threshold


def object_in_target_zone_after_navigation(obs, info, extras) -> bool:
    """Mobile pick-place: object placed AND base near final target pose."""
    obj_ok = object_in_target_zone(obs, info, extras)
    base_dist_max = float(extras.get("base_distance_threshold_m", 0.20))
    base_dist = _first_non_none(_get(obs, "base_to_target_dist"), _get(info, "base_to_target_dist"))
    base_ok = base_dist is None or float(base_dist) <= base_dist_max
    return bool(obj_ok and base_ok)


def peg_inserted(obs, info, extras) -> bool:
    """Peg-in-hole: peg z within hole AND no excessive force.

    extras: {z_threshold_m: float = 0.02, max_force_N: float = 50.0}
    """
    z_thresh = float(extras.get("z_threshold_m", 0.02))
    max_force = float(extras.get("max_force_N", 50.0))
    z = _first_non_none(_get(obs, "peg_z_in_hole"), _get(info, "peg_z_in_hole"))
    if z is None:
        return bool(_get(info, "success", False))
    f = float(_first_non_none(_get(obs, "max_contact_force_N"), _get(info, "max_contact_force_N"), 0.0))
    return float(z) <= z_thresh and f <= max_force


# ─── articulated ─────────────────────────────────────────────────────────


def door_open_threshold(obs, info, extras) -> bool:
    """Revolute door joint angle exceeds threshold.

    extras: {door_qpos_threshold: float = 0.5}
    """
    threshold = float(extras.get("door_qpos_threshold", 0.5))
    qpos = _first_non_none(_get(obs, "door_qpos"), _get(info, "door_qpos"))
    if qpos is None:
        return bool(_get(info, "success", False))
    return float(qpos) >= threshold


def cabinet_door_open_threshold(obs, info, extras) -> bool:
    """Alias retained for legacy spec ``dexterous.cabinet_open``."""
    return door_open_threshold(obs, info, {"door_qpos_threshold": extras.get("door_qpos_threshold", 0.6)})


def drawer_qpos_above_threshold(obs, info, extras) -> bool:
    """Prismatic drawer joint extension exceeds threshold."""
    threshold = float(extras.get("drawer_qpos_threshold", 0.30))
    qpos = _first_non_none(_get(obs, "drawer_qpos"), _get(info, "drawer_qpos"))
    if qpos is None:
        return bool(_get(info, "success", False))
    return float(qpos) >= threshold


def faucet_turned(obs, info, extras) -> bool:
    threshold = float(extras.get("faucet_qpos_threshold", 0.50))
    qpos = _first_non_none(_get(obs, "faucet_qpos"), _get(info, "faucet_qpos"))
    if qpos is None:
        return bool(_get(info, "success", False))
    return float(qpos) >= threshold


# ─── dexterous ───────────────────────────────────────────────────────────


def cube_rotated_to_target_within_tol(obs, info, extras) -> bool:
    """In-hand cube reorientation success.

    extras: {angle_tol_rad: float = 0.087, drop_threshold_m: float = 0.05}
    """
    tol = float(extras.get("angle_tol_rad", 0.087))   # ~5°
    drop = float(extras.get("drop_threshold_m", 0.05))
    err = _first_non_none(_get(obs, "rot_error_rad"), _get(info, "rot_error_rad"))
    z = _first_non_none(_get(obs, "cube_z_in_palm"), _get(info, "cube_z_in_palm"))
    if err is None:
        return bool(_get(info, "success", False))
    if z is not None and float(z) < -drop:
        return False  # dropped
    return float(err) <= tol


def force_closure_satisfied(obs, info, extras) -> bool:
    """Static grasp synthesis: contact wrench rank ≥ 4."""
    rank = _first_non_none(_get(obs, "contact_wrench_rank"), _get(info, "contact_wrench_rank"))
    if rank is None:
        return bool(_get(info, "success", False))
    return int(rank) >= 4


def task_label_matches(obs, info, extras) -> bool:
    """Functional grasp: downstream tool-use predicate fired."""
    return bool(_get(info, "task_label_matched", False))


def handover_completed(obs, info, extras) -> bool:
    """Object successfully transferred to robot hand and held > N steps."""
    held_steps = int(_first_non_none(_get(info, "robot_held_steps"), 0))
    min_held = int(extras.get("min_held_steps", 30))
    return held_steps >= min_held


# ─── long_horizon ────────────────────────────────────────────────────────


def all_subtasks_completed(obs, info, extras) -> bool:
    """Every subtask in the task graph fired in order."""
    completed = _first_non_none(_get(info, "subtasks_completed"), _get(obs, "subtasks_completed"))
    if completed is None:
        return bool(_get(info, "success", False))
    completed = np.asarray(completed).reshape(-1)
    n_required = int(extras.get("n_subtasks", completed.shape[0]))
    return bool(completed.shape[0] >= n_required and bool(np.all(completed[:n_required])))


# ─── Registration ────────────────────────────────────────────────────────


for _name, _fn in [
    ("native_success", native_success),
    ("cube_lifted_to_target", cube_lifted_to_target),
    ("object_in_target_zone", object_in_target_zone),
    ("object_in_target_zone_after_navigation", object_in_target_zone_after_navigation),
    ("peg_inserted", peg_inserted),
    ("door_open_threshold", door_open_threshold),
    ("cabinet_door_open_threshold", cabinet_door_open_threshold),
    ("drawer_qpos_above_threshold", drawer_qpos_above_threshold),
    ("faucet_turned", faucet_turned),
    ("cube_rotated_to_target_within_tol", cube_rotated_to_target_within_tol),
    ("force_closure_satisfied", force_closure_satisfied),
    ("task_label_matches", task_label_matches),
    ("handover_completed", handover_completed),
    ("all_subtasks_completed", all_subtasks_completed),
]:
    register(_name, _fn)


__all__ = ["REGISTRY", "Predicate", "register", "get", "evaluate", "evaluate_step"]
