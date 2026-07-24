"""Per-env-id state projection: task-relevant scalars → ``info``.

The success predicates in ``alpha_gym.benchmarks.success_registry`` read
semantic keys (``door_qpos``, ``cube_pose``, ``peg_z_in_hole``, …) that no
simulator emits natively. This module maps a ManiSkill ``env_id`` to a
*projector* that extracts those quantities from the unwrapped env after each
step; ``ManiSkillBackend.step`` merges the result into ``info`` (never obs —
obs may be a flat tensor under ``obs_mode="state"``).

Projectors are registered for the envs alpha_gym's implemented tasks use.
Placeholder tasks (specs wired to PickCube-v1 as a smoke fallback) get NO
fake projection: their predicates fall through to the env's own
``info["success"]``, keeping the mismatch visible instead of papering over
it. See ``PROJECTED_PREDICATES`` for the audited coverage table.

All attribute paths below were verified against mani_skill 3.0.0b22 source.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

Projector = Callable[[Any], Dict[str, Any]]

MANISKILL_PROJECTORS: Dict[str, Projector] = {}
MANISKILL_PREFIX_PROJECTORS: List[Tuple[str, Projector]] = []

# Predicate keys made REAL per env id (documentation + test oracle).
PROJECTED_PREDICATES: Dict[str, Tuple[str, ...]] = {
    "PickCube-v1": ("cube_pose", "target_xy", "object_to_target_dist"),
    "StackCube-v1": ("cube_pose", "target_xy", "object_to_target_dist"),
    "PegInsertionSide-v1": ("peg_z_in_hole", "max_contact_force_N"),
    "OpenCabinetDoor-v1": ("door_qpos", "door_qpos_target", "door_open_frac"),
    "OpenCabinetDrawer-v1": ("drawer_qpos", "drawer_qpos_target", "drawer_open_frac"),
    "TurnFaucet-v1": ("faucet_qpos", "faucet_qpos_target", "faucet_turn_frac"),
    "TriFingerRotateCube*": ("rot_error_rad", "cube_z_in_palm", "object_to_target_dist"),
}


def register(env_id: str, fn: Projector, *, prefix: bool = False) -> None:
    if prefix:
        MANISKILL_PREFIX_PROJECTORS.append((env_id, fn))
    else:
        if env_id in MANISKILL_PROJECTORS:
            raise ValueError(f"projector already registered for {env_id!r}")
        MANISKILL_PROJECTORS[env_id] = fn


def get_projector(env_id: str) -> Optional[Projector]:
    fn = MANISKILL_PROJECTORS.get(env_id)
    if fn is not None:
        return fn
    for pre, pfn in MANISKILL_PREFIX_PROJECTORS:
        if env_id.startswith(pre):
            return pfn
    return None


def project(env_id: str, unwrapped_env: Any) -> Dict[str, Any]:
    """Run the projector for ``env_id``; never raises, ``{}`` on any miss.

    Tolerance mirrors ``success_registry.evaluate`` — the eval matrix must
    keep going even if an env's internals change shape.
    """
    fn = get_projector(env_id)
    if fn is None:
        return {}
    try:
        return fn(unwrapped_env)
    except Exception:  # noqa: BLE001 — projection is best-effort by contract
        log.debug("state projection failed for %s", env_id, exc_info=True)
        return {}


# ── conversion helpers (batch dim [0] of num_envs=1 tensors) ─────────────────


def _f(t: Any) -> float:
    """torch tensor of any [1]/[1,1]/scalar shape → python float."""
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    return float(np.asarray(t, dtype=np.float64).reshape(-1)[0])


def _v3(t: Any) -> np.ndarray:
    """torch [1,3] (or [3]) tensor → np.float64 (3,)."""
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    arr = np.asarray(t, dtype=np.float64).reshape(-1)
    return arr[:3]


# ── projectors ────────────────────────────────────────────────────────────────


def _pick_cube(u: Any) -> Dict[str, Any]:
    # cube actor: mani_skill/envs/tasks/tabletop/pick_cube.py (evaluate uses
    # obj.pose.p and goal_site.pose.p).
    import torch

    cube_p = u.cube.pose.p
    goal_p = u.goal_site.pose.p
    return {
        "cube_pose": _v3(cube_p),
        "target_xy": _v3(goal_p)[:2],
        "object_to_target_dist": _f(torch.linalg.norm(goal_p - cube_p, dim=1)),
        "goal_thresh": float(u.goal_thresh),
    }


def _stack_cube(u: Any) -> Dict[str, Any]:
    # cubeA must sit on cubeB: goal = cubeB top face center (half size 0.02,
    # mirroring stack_cube.py's reward/evaluate geometry).
    import torch

    goal = u.cubeB.pose.p.clone()
    goal[:, 2] += 2 * 0.02
    return {
        "object_to_target_dist": _f(torch.linalg.norm(goal - u.cubeA.pose.p, dim=1)),
        "cube_pose": _v3(u.cubeA.pose.p),
        "target_xy": _v3(u.cubeB.pose.p)[:2],
    }


def _peg_insertion(u: Any) -> Dict[str, Any]:
    # has_peg_inserted() returns (flags, peg_head_pos_at_hole) where the pos
    # is the peg head in the hole frame; its norm → distance from hole
    # center. NOTE the env's insertion axis is x — alpha_gym's
    # `peg_z_in_hole` key is therefore "distance of peg head from hole
    # center", threshold `z_threshold_m` = max distance (stricter than the
    # env's own per-axis criterion; documented in EVAL_PROTOCOL).
    import torch

    flags, head_at_hole = u.has_peg_inserted()
    out = {
        "peg_z_in_hole": _f(torch.linalg.norm(head_at_hole, dim=1)),
        "peg_inserted_ms": bool(_f(flags)),
    }
    try:
        forces = u.peg.get_net_contact_forces()
        out["max_contact_force_N"] = _f(torch.linalg.norm(forces, dim=1))
    except Exception:  # noqa: BLE001 — CPU contact query can be unavailable
        pass
    return out


def _open_cabinet(kind: str) -> Projector:
    """kind: "door" (revolute, rad) or "drawer" (prismatic, m)."""

    def _proj(u: Any) -> Dict[str, Any]:
        q = _f(u.handle_link.joint.qpos)
        limits = u.handle_link.joint.limits  # [b, 1, 2]
        qmin = _f(limits[..., 0])
        qmax = _f(limits[..., 1])
        return {
            f"{kind}_qpos": q,
            f"{kind}_qpos_target": _f(u.target_qpos),
            f"{kind}_open_frac": (q - qmin) / max(qmax - qmin, 1e-6),
        }

    return _proj


def _turn_faucet(u: Any) -> Dict[str, Any]:
    q = _f(u.current_angle)
    init = _f(u.init_angle)
    return {
        "faucet_qpos": q,
        "faucet_qpos_target": _f(u.target_angle),
        "faucet_qpos_init": init,
        "faucet_turn_frac": (q - init) / max(_f(u.target_angle_diff), 1e-6),
    }


def _trifinger_rotate_cube(u: Any) -> Dict[str, Any]:
    import torch
    from mani_skill.utils import common

    return {
        "rot_error_rad": _f(common.quat_diff_rad(u.obj.pose.q, u.obj_goal.pose.q)),
        # height of the cube center above its resting half-size; the ground
        # blocks a real "drop", so the predicate's drop-check never fires —
        # kept for API parity with in-hand tasks.
        "cube_z_in_palm": _f(u.obj.pose.p[:, 2]) - float(u.size) / 2,
        "object_to_target_dist": _f(
            torch.linalg.norm(u.obj.pose.p - u.obj_goal.pose.p, dim=1)
        ),
    }


register("PickCube-v1", _pick_cube)
register("StackCube-v1", _stack_cube)
register("PegInsertionSide-v1", _peg_insertion)
register("OpenCabinetDoor-v1", _open_cabinet("door"))
register("OpenCabinetDrawer-v1", _open_cabinet("drawer"))
register("TurnFaucet-v1", _turn_faucet)
register("TriFingerRotateCube", _trifinger_rotate_cube, prefix=True)


__all__ = [
    "MANISKILL_PROJECTORS",
    "MANISKILL_PREFIX_PROJECTORS",
    "PROJECTED_PREDICATES",
    "Projector",
    "get_projector",
    "project",
    "register",
]
