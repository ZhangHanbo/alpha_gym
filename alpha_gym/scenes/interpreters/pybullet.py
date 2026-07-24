"""PyBullet interpreter: build a SceneSpec by direct construction.

Returns a `PyBulletSceneHandles` mapping entity names to body ids plus the
uniform accessors the middleware state API needs. Conventions handled at
this boundary:

- quaternions: PyBullet is xyzw; specs/middleware are wxyz — converted here
  and ONLY here;
- static bodies: baseMass=0; kinematic: mass 0 + per-reset repositioning;
- sites: visual-only bodies (collisionShapeIndex=-1);
- meshes: obj/stl/dae only (the capability gate pre-validates and produces
  the actionable error — PyBullet's own message is just "Cannot load URDF
  file.").
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import (
    DEFAULT_TABLE,
    EntitySpec,
    SceneSpec,
    canonicalize_quat_wxyz,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
)

log = logging.getLogger(__name__)


def _resolve_asset(uri: str) -> Path:
    if "://" in str(uri):
        from alpha_gym.assets import registry as asset_registry

        return Path(asset_registry.resolve(str(uri)))
    return Path(uri)


class PyBulletSceneHandles:
    """name → body id, plus articulation joint metadata."""

    def __init__(self, p, client: int):
        self._p = p
        self._client = client
        self.bodies: dict[str, int] = {}
        self.articulations: dict[str, int] = {}      # subset of bodies with joints
        self.joint_index: dict[str, dict[str, int]] = {}   # name -> joint_name -> idx
        self.joint_limits: dict[str, dict[str, tuple[float, float]]] = {}

    def register(self, name: str, body_id: int) -> None:
        self.bodies[name] = body_id
        n_joints = self._p.getNumJoints(body_id, physicsClientId=self._client)
        movable: dict[str, int] = {}
        limits: dict[str, tuple[float, float]] = {}
        for j in range(n_joints):
            info = self._p.getJointInfo(body_id, j, physicsClientId=self._client)
            joint_name = info[1].decode() if isinstance(info[1], bytes) else str(info[1])
            joint_type = info[2]
            if joint_type != self._p.JOINT_FIXED:
                movable[joint_name] = j
                limits[joint_name] = (float(info[8]), float(info[9]))  # lo, hi
        if movable:
            self.articulations[name] = body_id
            self.joint_index[name] = movable
            self.joint_limits[name] = limits

    # ── uniform accessors (wxyz world poses) ──────────────────────────

    def entity_pose(self, name: str) -> np.ndarray:
        body = self.bodies[name]
        pos, quat_xyzw = self._p.getBasePositionAndOrientation(
            body, physicsClientId=self._client)
        return np.concatenate([
            np.asarray(pos, dtype=np.float64),
            canonicalize_quat_wxyz(quat_xyzw_to_wxyz(quat_xyzw)),
        ])

    def set_entity_pose(self, name: str, pose7_wxyz: np.ndarray) -> None:
        pose = np.asarray(pose7_wxyz, dtype=np.float64).reshape(7)
        self._p.resetBasePositionAndOrientation(
            self.bodies[name], pose[:3].tolist(),
            quat_wxyz_to_xyzw(pose[3:]).tolist(), physicsClientId=self._client)

    def joint_qpos(self, name: str, joint: str | None = None):
        body = self.articulations[name]
        jmap = self.joint_index[name]
        if joint is None:
            states = self._p.getJointStates(
                body, list(jmap.values()), physicsClientId=self._client)
            return np.asarray([s[0] for s in states], dtype=np.float64)
        if joint not in jmap:
            raise KeyError(f"{name!r} has no movable joint {joint!r}; known: {sorted(jmap)}")
        return float(self._p.getJointState(
            body, jmap[joint], physicsClientId=self._client)[0])

    def joint_open_frac(self, name: str, joint: str | None = None) -> float:
        jmap = self.joint_index[name]
        jname = joint if joint is not None else next(iter(jmap))
        q = self.joint_qpos(name, jname)
        lo, hi = self.joint_limits[name][jname]
        return (float(q) - lo) / max(hi - lo, 1e-6)

    def set_joint_qpos(self, name: str, qpos) -> None:
        body = self.articulations[name]
        jmap = self.joint_index[name]
        arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
        for i, j_idx in enumerate(jmap.values()):
            if i < arr.size:
                self._p.resetJointState(body, j_idx, float(arr[i]),
                                        physicsClientId=self._client)


def build_scene(p, client: int, spec: SceneSpec) -> PyBulletSceneHandles:
    """Construct every workspace + entity body (robots are loaded by the
    backend, which registers them into the returned handles)."""
    handles = PyBulletSceneHandles(p, client)

    if spec.workspace.ground:
        ground_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[5, 5, 0.01], physicsClientId=client)
        ground_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[5, 5, 0.01], rgbaColor=[0.35, 0.35, 0.35, 1],
            physicsClientId=client)
        ground = p.createMultiBody(
            0, ground_col, ground_vis, [0, 0, spec.workspace.ground_z - 0.01],
            physicsClientId=client)
        handles.register("ground", ground)

    if spec.workspace.table:
        hs = list(DEFAULT_TABLE["half_size"])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=hs, physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=hs,
                                  rgbaColor=[*DEFAULT_TABLE["color"], 1],
                                  physicsClientId=client)
        table = p.createMultiBody(0, col, vis, list(DEFAULT_TABLE["center"]),
                                  physicsClientId=client)
        handles.register("table", table)

    for entity in spec.entities:
        _build_entity(p, client, handles, entity)
    return handles


def _build_entity(p, client: int, handles: PyBulletSceneHandles, e: EntitySpec) -> None:
    rgba = [*e.color, 1.0]
    if e.type == "urdf":
        path = _resolve_asset(e.uri)
        body = p.loadURDF(str(path), useFixedBase=bool(e.fix_root),
                          globalScaling=float(e.scale), physicsClientId=client)
        handles.register(e.name, body)
        return

    mass = float(e.mass) if e.mass is not None else (1.0 if e.body == "dynamic" else 0.0)
    if e.body in ("static", "kinematic"):
        mass = 0.0

    if e.type == "box":
        hs = e.box_half_sizes().tolist()
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=hs, physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=hs, rgbaColor=rgba,
                                  physicsClientId=client)
    elif e.type == "sphere":
        r = float(e.radius or 0.02)
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=r, physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba,
                                  physicsClientId=client)
    elif e.type == "cylinder":
        r, h = float(e.radius or 0.02), 2 * float(e.half_length or 0.02)
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h,
                                     physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, rgbaColor=rgba,
                                  physicsClientId=client)
    elif e.type == "site":
        # Visual-only marker: no collision shape at all.
        r = float(e.radius or 0.02)
        col = -1
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba,
                                  physicsClientId=client)
        mass = 0.0
    elif e.type == "mesh":
        path = _resolve_asset(e.uri)
        collision_path = _resolve_asset(e.collision_uri) if e.collision_uri else path
        scale = [float(e.scale)] * 3
        col = p.createCollisionShape(p.GEOM_MESH, fileName=str(collision_path),
                                     meshScale=scale, physicsClientId=client)
        vis = p.createVisualShape(p.GEOM_MESH, fileName=str(path), meshScale=scale,
                                  rgbaColor=rgba, physicsClientId=client)
    else:  # pragma: no cover — EntitySpec validates types
        raise ValueError(f"unknown entity type {e.type!r}")

    body = p.createMultiBody(mass, col, vis, [0, 0, 0], physicsClientId=client)
    handles.register(e.name, body)


def apply_placements(p, client: int, handles: PyBulletSceneHandles,
                     spec: SceneSpec, placements: dict[str, Any]) -> None:
    """Apply middleware-sampled per-episode placements + articulation qpos."""
    for name, placement in placements.items():
        if name not in handles.bodies:
            log.warning("placement for unknown scene entity %r", name)
            continue
        handles.set_entity_pose(name, placement["pose"])
        qpos = placement.get("qpos")
        if qpos is not None and name in handles.articulations:
            if isinstance(qpos, str):
                jmap = handles.joint_index[name]
                if qpos == "zeros":
                    arr = np.zeros(len(jmap))
                elif qpos == "lower":
                    arr = np.asarray([handles.joint_limits[name][j][0] for j in jmap])
                else:
                    raise ValueError(f"unknown qpos_init {qpos!r}")
            else:
                arr = np.asarray(qpos, dtype=np.float64)
            handles.set_joint_qpos(name, arr)
        # zero out velocities for dynamic bodies
        p.resetBaseVelocity(handles.bodies[name], [0, 0, 0], [0, 0, 0],
                            physicsClientId=client)


__all__ = ["PyBulletSceneHandles", "apply_placements", "build_scene"]
