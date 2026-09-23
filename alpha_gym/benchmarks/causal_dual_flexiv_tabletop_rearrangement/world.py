"""High-quality PyBullet scene for compact dual-Flexiv rearrangement.

Geometry follows the approved 1.2 m x 0.8 m top-view layout.  Household
objects use licensed YCB meshes and textures when the local audited cache is
available, while collision geometry remains deliberately simple and stable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.assets import (
    VISUAL_ASSETS,
    asset_cache_root,
    asset_manifest,
    resolve_collision_parts,
    resolve_visual_asset,
    table_texture_path,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.layout import (
    CONTAINERS,
    TABLE_CENTER_M,
    TABLE_HALF_EXTENTS_M,
    TABLE_SURFACE_Z_M,
    layout_manifest,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.scene import (
    DEFAULT_SCENE,
    ObjectKind,
    RearrangementScene,
    validate_scene,
)
from alpha_gym.simulations.pybullet.flexiv_config import DualFlexivConfig
from alpha_gym.simulations.pybullet.flexiv_world import DualFlexivWorld
from alpha_gym.simulations.runtime_v2 import ActionCommand, CameraFrame, StepResult


@dataclass(frozen=True)
class BoxPart:
    half_extents: tuple[float, float, float]
    position: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    collision: bool = True


@dataclass(frozen=True)
class DrawerState:
    position_m: float
    velocity_mps: float
    open_fraction: float


def default_rearrangement_config(base: DualFlexivConfig | None = None) -> DualFlexivConfig:
    """Return the canonical visual configuration without mutating a caller config."""

    source = base or DualFlexivConfig()
    return replace(
        source,
        enable_robot_scene_collisions=True,
        gripper_force_n=120.0,
        gripper_lateral_friction=4.0,
        table_center=TABLE_CENTER_M,
        table_half_extents=TABLE_HALF_EXTENTS_M,
        table_rgba=(0.98, 0.98, 0.98, 1.0),
        ground_rgba=(0.78, 0.80, 0.82, 1.0),
        render_ground=False,
        background_rgb=(0.94, 0.95, 0.96),
        camera_width=960,
        camera_height=720,
        camera_fov_deg=52.0,
        head_camera_eye=(1.15, -2.08, 1.64),
        head_camera_target=(0.0, -1.05, 0.76),
        head_camera_up=(0.0, 0.0, 1.0),
        light_direction=(1.8, -2.5, 4.2),
        light_ambient_coeff=0.34,
        light_diffuse_coeff=0.56,
        light_specular_coeff=0.16,
        render_shadows=True,
        max_control_steps=4_000,
    )


class TabletopRearrangementWorld(DualFlexivWorld):
    """Three-container scene exposing only pick/place and drawer open/close."""

    CAMERA_NAMES: tuple[str, ...] = (*DualFlexivWorld.CAMERA_NAMES, "topdown_rgb")
    DRAWER_TRAVEL_M = 0.18

    def __init__(
        self,
        *,
        gui: bool = False,
        config: DualFlexivConfig | None = None,
        asset_root: str | Path | None = None,
        scene: RearrangementScene = DEFAULT_SCENE,
    ) -> None:
        self.rearrangement_asset_root = asset_cache_root(asset_root)
        self._texture_ids: dict[str, int] = {}
        self.container_bodies: dict[str, int] = {}
        self.drawer_body_id = -1
        self.drawer_joint_id = -1
        self._episode_object_ids: dict[str, int] = {}
        self._scene: RearrangementScene | None = None
        super().__init__(objects=(), config=default_rearrangement_config(config), gui=gui)
        self.configure_scene(scene)

    @property
    def scene(self) -> RearrangementScene:
        if self._scene is None:
            raise RuntimeError("no rearrangement scene is configured")
        return self._scene

    @property
    def task_object_body_ids(self) -> Mapping[str, int]:
        """Read-only IDs for audit/recording integrations."""

        return MappingProxyType(dict(self._episode_object_ids))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if options:
            raise ValueError(f"unsupported reset options: {sorted(options)}")
        self._rng = np.random.default_rng(seed)
        return self.configure_scene(self.scene)

    def _drawer_local_position(self, object_name: str) -> np.ndarray:
        state = self.p.getLinkState(
            self.drawer_body_id,
            self.drawer_joint_id,
            computeForwardKinematics=True,
            physicsClientId=self.client,
        )
        inverse_position, inverse_orientation = self.p.invertTransform(state[4], state[5])
        position = self.entity_state(object_name).pose_wxyz[:3]
        local, _ = self.p.multiplyTransforms(
            inverse_position,
            inverse_orientation,
            position,
            (0.0, 0.0, 0.0, 1.0),
        )
        return np.asarray(local, dtype=np.float64)

    def goal_predicates(self) -> dict[str, bool]:
        """Public geometric T08 goal evaluation independent of the executor."""

        placement = {item.name: item for item in CONTAINERS}
        plate = self.entity_state("plate_0").pose_wxyz[:3]
        bowl = self.entity_state("bowl_0").pose_wxyz[:3]
        mug_local = self._drawer_local_position("mug_0")
        return {
            "in(plate_0,open_tray)": placement["open_tray"].footprint.contains_disc(
                tuple(plate[:2]), 0.050
            ),
            "in(bowl_0,open_bin)": placement["open_bin"].footprint.contains_disc(
                tuple(bowl[:2]), max(VISUAL_ASSETS["bowl"].extents_m[:2]) / 2.0
            ),
            "in(mug_0,drawer)": bool(
                abs(mug_local[0]) <= 0.105
                and abs(mug_local[1]) <= 0.060
                and 0.035 <= mug_local[2] <= 0.175
            ),
            "closed(drawer)": self.drawer_state().position_m <= 0.015,
            "objects_above_table": bool(
                min(plate[2], bowl[2], self.entity_state("mug_0").pose_wxyz[2])
                >= TABLE_SURFACE_Z_M
            ),
        }

    def step(self, command: ActionCommand) -> StepResult:
        result = super().step(command)
        predicates = self.goal_predicates()
        success = all(predicates.values())
        return StepResult(
            observation=result.observation,
            reward=1.0 if success else 0.0,
            terminated=success,
            truncated=result.truncated,
            info={
                **result.info,
                "success": success,
                "subtasks_completed": list(predicates.values()),
                "goal_predicates": predicates,
            },
        )

    def _load_texture(self, name: str, path: Path | None) -> int | None:
        if path is None or not path.is_file():
            return None
        if name not in self._texture_ids:
            self._texture_ids[name] = int(
                self.p.loadTexture(str(path), physicsClientId=self.client)
            )
        return self._texture_ids[name]

    def _apply_texture(
        self,
        body: int,
        texture_id: int | None,
        *,
        link: int = -1,
        specular: tuple[float, float, float] = (0.12, 0.12, 0.12),
    ) -> None:
        kwargs: dict[str, Any] = {
            "objectUniqueId": body,
            "linkIndex": link,
            "specularColor": specular,
            "physicsClientId": self.client,
        }
        if texture_id is not None:
            kwargs["textureUniqueId"] = texture_id
        self.p.changeVisualShape(**kwargs)

    def _compound_shapes(self, parts: tuple[BoxPart, ...]) -> tuple[int, int]:
        collision_parts = tuple(part for part in parts if part.collision)
        collision = -1
        if collision_parts:
            collision = self.p.createCollisionShapeArray(
                shapeTypes=[self.p.GEOM_BOX] * len(collision_parts),
                halfExtents=[part.half_extents for part in collision_parts],
                collisionFramePositions=[part.position for part in collision_parts],
                collisionFrameOrientations=[(0.0, 0.0, 0.0, 1.0)] * len(collision_parts),
                physicsClientId=self.client,
            )
        visual = self.p.createVisualShapeArray(
            shapeTypes=[self.p.GEOM_BOX] * len(parts),
            halfExtents=[part.half_extents for part in parts],
            rgbaColors=[part.rgba for part in parts],
            visualFramePositions=[part.position for part in parts],
            visualFrameOrientations=[(0.0, 0.0, 0.0, 1.0)] * len(parts),
            physicsClientId=self.client,
        )
        return int(collision), int(visual)

    def _fixed_compound(
        self,
        *,
        name: str,
        origin: tuple[float, float, float],
        parts: tuple[BoxPart, ...],
    ) -> int:
        collision, visual = self._compound_shapes(parts)
        body = int(
            self.p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=origin,
                physicsClientId=self.client,
            )
        )
        return self._register_body(name, body)

    def _build_workspace(self) -> None:
        super()._build_workspace()
        tabletop_texture = self._load_texture(
            "polyhaven_painted_wood",
            table_texture_path(root=self.rearrangement_asset_root),
        )
        self._apply_texture(self.table_id, tabletop_texture, specular=(0.08, 0.07, 0.05))

        self._build_containers()

    def _build_containers(self) -> None:
        surface = TABLE_SURFACE_Z_M
        placement = {item.name: item for item in CONTAINERS}
        tray_center = placement["open_tray"].footprint.center
        tray = self._fixed_compound(
            name="container_open_tray",
            origin=(*tray_center, surface),
            parts=(
                BoxPart((0.158, 0.158, 0.009), (0.0, 0.0, 0.009), (0.26, 0.55, 0.72, 1.0)),
                BoxPart((0.158, 0.007, 0.028), (0.0, 0.151, 0.037), (0.20, 0.43, 0.59, 1.0)),
                BoxPart((0.158, 0.007, 0.028), (0.0, -0.151, 0.037), (0.20, 0.43, 0.59, 1.0)),
                BoxPart((0.007, 0.144, 0.028), (-0.151, 0.0, 0.037), (0.20, 0.43, 0.59, 1.0)),
                BoxPart((0.007, 0.144, 0.028), (0.151, 0.0, 0.037), (0.20, 0.43, 0.59, 1.0)),
            ),
        )
        self._apply_texture(tray, None, specular=(0.22, 0.24, 0.26))

        bin_center = placement["open_bin"].footprint.center
        open_bin = self._fixed_compound(
            name="container_open_bin",
            origin=(*bin_center, surface),
            parts=(
                BoxPart((0.158, 0.158, 0.009), (0.0, 0.0, 0.009), (0.30, 0.64, 0.48, 1.0)),
                BoxPart((0.158, 0.008, 0.052), (0.0, 0.150, 0.061), (0.22, 0.51, 0.37, 1.0)),
                BoxPart((0.158, 0.008, 0.052), (0.0, -0.150, 0.061), (0.22, 0.51, 0.37, 1.0)),
                BoxPart((0.008, 0.142, 0.052), (-0.150, 0.0, 0.061), (0.22, 0.51, 0.37, 1.0)),
                BoxPart((0.008, 0.142, 0.052), (0.150, 0.0, 0.061), (0.22, 0.51, 0.37, 1.0)),
                BoxPart((0.052, 0.003, 0.016), (0.0, -0.159, 0.061), (0.78, 0.90, 0.83, 1.0), False),
            ),
        )
        self._apply_texture(open_bin, None, specular=(0.20, 0.22, 0.20))

        drawer_center = placement["drawer"].footprint.center
        drawer, joint = self._make_drawer(
            (*drawer_center, surface),
            yaw_rad=placement["drawer"].yaw_rad,
        )
        self.container_bodies = {
            "open_tray": tray,
            "open_bin": open_bin,
            "drawer": drawer,
        }
        self.drawer_body_id = drawer
        self.drawer_joint_id = joint

    def _make_drawer(
        self,
        origin: tuple[float, float, float],
        *,
        yaw_rad: float,
    ) -> tuple[int, int]:
        cabinet_parts = (
            BoxPart((0.170, 0.110, 0.012), (0.0, 0.0, 0.012), (0.66, 0.62, 0.55, 1.0)),
            BoxPart((0.012, 0.110, 0.092), (-0.158, 0.0, 0.104), (0.58, 0.55, 0.50, 1.0)),
            BoxPart((0.012, 0.110, 0.092), (0.158, 0.0, 0.104), (0.58, 0.55, 0.50, 1.0)),
            BoxPart((0.146, 0.010, 0.092), (0.0, 0.100, 0.104), (0.58, 0.55, 0.50, 1.0)),
            BoxPart((0.170, 0.035, 0.014), (0.0, 0.075, 0.196), (0.58, 0.55, 0.50, 1.0)),
        )
        drawer_parts = (
            BoxPart((0.142, 0.086, 0.009), (0.0, 0.0, 0.032), (0.78, 0.82, 0.84, 1.0)),
            BoxPart((0.142, 0.007, 0.048), (0.0, 0.079, 0.080), (0.66, 0.72, 0.76, 1.0)),
            BoxPart((0.142, 0.010, 0.070), (0.0, -0.088, 0.082), (0.48, 0.57, 0.64, 1.0)),
            BoxPart((0.007, 0.072, 0.048), (-0.135, 0.0, 0.080), (0.66, 0.72, 0.76, 1.0)),
            BoxPart((0.007, 0.072, 0.048), (0.135, 0.0, 0.080), (0.66, 0.72, 0.76, 1.0)),
            BoxPart((0.065, 0.012, 0.010), (0.0, -0.112, 0.096), (0.18, 0.22, 0.25, 1.0)),
            BoxPart((0.010, 0.012, 0.025), (-0.055, -0.106, 0.096), (0.18, 0.22, 0.25, 1.0), False),
            BoxPart((0.010, 0.012, 0.025), (0.055, -0.106, 0.096), (0.18, 0.22, 0.25, 1.0), False),
        )
        cabinet_collision, cabinet_visual = self._compound_shapes(cabinet_parts)
        drawer_collision, drawer_visual = self._compound_shapes(drawer_parts)
        body = int(
            self.p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=cabinet_collision,
                baseVisualShapeIndex=cabinet_visual,
                basePosition=origin,
                baseOrientation=self.p.getQuaternionFromEuler((0.0, 0.0, yaw_rad)),
                linkMasses=[0.62],
                linkCollisionShapeIndices=[drawer_collision],
                linkVisualShapeIndices=[drawer_visual],
                linkPositions=[(0.0, 0.0, 0.0)],
                linkOrientations=[(0.0, 0.0, 0.0, 1.0)],
                linkInertialFramePositions=[(0.0, 0.0, 0.070)],
                linkInertialFrameOrientations=[(0.0, 0.0, 0.0, 1.0)],
                linkParentIndices=[0],
                linkJointTypes=[self.p.JOINT_PRISMATIC],
                linkJointAxis=[(0.0, -1.0, 0.0)],
                physicsClientId=self.client,
            )
        )
        body = self._register_body("container_drawer", body)
        self.p.changeDynamics(
            body,
            0,
            lateralFriction=0.55,
            linearDamping=0.12,
            angularDamping=0.12,
            physicsClientId=self.client,
        )
        self.p.setJointMotorControl2(
            body,
            0,
            self.p.POSITION_CONTROL,
            targetPosition=0.0,
            force=80.0,
            positionGain=0.32,
            velocityGain=1.0,
            physicsClientId=self.client,
        )
        self._apply_texture(body, None, specular=(0.16, 0.17, 0.18))
        self._apply_texture(body, None, link=0, specular=(0.20, 0.22, 0.24))
        return body, 0

    def _build_objects(self) -> None:
        # Episode objects are installed by configure_scene after the robot loads.
        return

    def _procedural_visual(self, kind: ObjectKind, extents: tuple[float, float, float]) -> int:
        sx, sy, sz = extents
        if kind is ObjectKind.PLATE:
            return int(
                self.p.createVisualShapeArray(
                    shapeTypes=[self.p.GEOM_CYLINDER, self.p.GEOM_CYLINDER],
                    radii=[sx * 0.50, sx * 0.40],
                    lengths=[sz * 0.62, sz * 0.48],
                    rgbaColors=[(0.92, 0.93, 0.94, 1.0), (0.78, 0.84, 0.89, 1.0)],
                    visualFramePositions=[(0.0, 0.0, 0.0), (0.0, 0.0, sz * 0.30)],
                    visualFrameOrientations=[(0.0, 0.0, 0.0, 1.0)] * 2,
                    physicsClientId=self.client,
                )
            )
        color = (0.43, 0.68, 0.83, 1.0) if kind is ObjectKind.BOWL else (0.82, 0.35, 0.25, 1.0)
        radius = min(sx, sy) * (0.48 if kind is ObjectKind.BOWL else 0.42)
        return int(
            self.p.createVisualShape(
                self.p.GEOM_CYLINDER,
                radius=radius,
                length=sz,
                rgbaColor=color,
                specularColor=(0.24, 0.24, 0.24),
                physicsClientId=self.client,
            )
        )

    def _create_household_object(self, item) -> int:
        asset = VISUAL_ASSETS[item.kind.value]
        sx, sy, sz = asset.extents_m
        resolved = resolve_visual_asset(item.kind.value, root=self.rearrangement_asset_root)
        texture_id: int | None = None
        mesh_scale = np.asarray(asset.mesh_scale_xyz, dtype=np.float64)
        bounds_min = mesh_scale * np.asarray(asset.source_bounds_min_m, dtype=np.float64)
        bounds_max = mesh_scale * np.asarray(asset.source_bounds_max_m, dtype=np.float64)
        center_xy = (bounds_min[:2] + bounds_max[:2]) / 2.0
        geometry_offset = (-center_xy[0], -center_xy[1], -sz / 2.0 - bounds_min[2])
        collision_parts = resolve_collision_parts(item.kind.value, root=self.rearrangement_asset_root)
        plate_link_collision = -1
        if item.kind is ObjectKind.PLATE:
            # T08 uses a visible, graspable plate carrier.  The lower cylinder
            # is the carrier and the fixed child cylinder is the plate rim;
            # both collision shapes have matching visible geometry below.
            collision = self.p.createCollisionShape(
                self.p.GEOM_CYLINDER,
                radius=0.039,
                height=0.050,
                physicsClientId=self.client,
            )
            plate_link_collision = self.p.createCollisionShape(
                self.p.GEOM_CYLINDER,
                radius=0.046,
                height=0.022,
                physicsClientId=self.client,
            )
        elif item.kind is ObjectKind.BOWL:
            # The visual scan remains a true concave bowl.  Its conservative
            # physics proxy is fully enclosed by that mesh and supplies a
            # stable vertical sidewall for a standard external pinch grasp.
            collision = self.p.createCollisionShape(
                self.p.GEOM_BOX,
                halfExtents=(0.030, 0.030, 0.025),
                physicsClientId=self.client,
            )
        elif item.kind is ObjectKind.MUG:
            # Approximate the lower cup body while leaving the
            # scanned handle and upper rim in the visual layer.  The proxy is
            # fully contained by the opaque ceramic body, avoids spurious
            # multi-hull handle contacts, and exposes the same reproducible
            # low external pinch grasp used for the bowl.
            collision = self.p.createCollisionShape(
                self.p.GEOM_BOX,
                halfExtents=(0.032, 0.032, 0.025),
                collisionFramePosition=(0.0, 0.0, -0.027),
                physicsClientId=self.client,
            )
        elif collision_parts:
            collision = self.p.createCollisionShapeArray(
                shapeTypes=[self.p.GEOM_MESH] * len(collision_parts),
                fileNames=[str(path) for path in collision_parts],
                meshScales=[asset.mesh_scale_xyz] * len(collision_parts),
                collisionFramePositions=[geometry_offset] * len(collision_parts),
                collisionFrameOrientations=[(0.0, 0.0, 0.0, 1.0)] * len(collision_parts),
                physicsClientId=self.client,
            )
        else:
            radius = max(sx, sy) * (0.47 if item.kind is not ObjectKind.MUG else 0.31)
            collision = self.p.createCollisionShape(
                self.p.GEOM_CYLINDER,
                radius=radius,
                height=sz,
                physicsClientId=self.client,
            )
        if resolved is None:
            visual = self._procedural_visual(item.kind, asset.extents_m)
        else:
            mesh, texture = resolved
            visual = int(
                self.p.createVisualShape(
                    self.p.GEOM_MESH,
                    fileName=str(mesh),
                    meshScale=asset.mesh_scale_xyz,
                    visualFramePosition=geometry_offset,
                    rgbaColor=(1.0, 1.0, 1.0, 1.0),
                    specularColor=(0.24, 0.24, 0.24),
                    physicsClientId=self.client,
                )
            )
            texture_id = self._load_texture(asset.asset_id, texture)
        base_position = (
            *item.initial_xy_m,
            TABLE_SURFACE_Z_M
            + (0.025 if item.kind is ObjectKind.PLATE else sz / 2.0)
            + 0.003,
        )
        base_orientation = self.p.getQuaternionFromEuler((0.0, 0.0, item.yaw_rad))
        if item.kind is ObjectKind.PLATE:
            carrier_visual = self.p.createVisualShape(
                self.p.GEOM_CYLINDER,
                radius=0.039,
                length=0.050,
                rgbaColor=(0.30, 0.35, 0.39, 1.0),
                specularColor=(0.12, 0.14, 0.16),
                physicsClientId=self.client,
            )
            body = int(
                self.p.createMultiBody(
                    baseMass=asset.mass_kg,
                    baseCollisionShapeIndex=collision,
                    baseVisualShapeIndex=carrier_visual,
                    basePosition=base_position,
                    baseOrientation=base_orientation,
                    linkMasses=[0.0],
                    linkCollisionShapeIndices=[plate_link_collision],
                    linkVisualShapeIndices=[visual],
                    linkPositions=[(0.0, 0.0, 0.038)],
                    linkOrientations=[(0.0, 0.0, 0.0, 1.0)],
                    linkInertialFramePositions=[(0.0, 0.0, 0.0)],
                    linkInertialFrameOrientations=[(0.0, 0.0, 0.0, 1.0)],
                    linkParentIndices=[0],
                    linkJointTypes=[self.p.JOINT_FIXED],
                    linkJointAxis=[(0.0, 0.0, 0.0)],
                    physicsClientId=self.client,
                )
            )
        else:
            body = int(
                self.p.createMultiBody(
                    baseMass=asset.mass_kg,
                    baseCollisionShapeIndex=collision,
                    baseVisualShapeIndex=visual,
                    basePosition=base_position,
                    baseOrientation=base_orientation,
                    physicsClientId=self.client,
                )
            )
        self._register_body(item.object_id, body)
        self._object_ids[item.object_id] = body
        self._episode_object_ids[item.object_id] = body
        self.p.changeDynamics(
            body,
            -1,
            lateralFriction=1.20,
            spinningFriction=0.012,
            rollingFriction=0.001,
            frictionAnchor=1,
            restitution=0.0,
            linearDamping=0.08,
            angularDamping=0.10,
            physicsClientId=self.client,
        )
        self._apply_texture(
            body,
            texture_id,
            link=0 if item.kind is ObjectKind.PLATE else -1,
            specular=(0.26, 0.26, 0.26),
        )
        if item.kind is ObjectKind.PLATE:
            self.p.changeDynamics(
                body,
                0,
                lateralFriction=1.20,
                spinningFriction=0.012,
                rollingFriction=0.001,
                frictionAnchor=1,
                restitution=0.0,
                physicsClientId=self.client,
            )
        if not self.config.enable_robot_scene_collisions:
            for robot_link in range(
                -1,
                self.p.getNumJoints(self.model.body_id, physicsClientId=self.client),
            ):
                self.p.setCollisionFilterPair(
                    self.model.body_id,
                    body,
                    robot_link,
                    -1,
                    enableCollision=0,
                    physicsClientId=self.client,
                )
        return body

    def _remove_episode_objects(self) -> None:
        for name, body in tuple(self._episode_object_ids.items()):
            self.p.removeBody(body, physicsClientId=self.client)
            self._body_name.pop(body, None)
            self._object_ids.pop(name, None)
            if body in self._scene_body_ids:
                self._scene_body_ids.remove(body)
        self._episode_object_ids.clear()

    def configure_scene(self, scene: RearrangementScene) -> dict[str, Any]:
        validate_scene(scene)
        self._remove_episode_objects()
        self._scene = scene
        self.p.resetJointState(
            self.drawer_body_id,
            self.drawer_joint_id,
            targetValue=self.DRAWER_TRAVEL_M if scene.drawer_initially_open else 0.0,
            targetVelocity=0.0,
            physicsClientId=self.client,
        )
        self.command_drawer(opened=scene.drawer_initially_open)
        for item in scene.objects:
            self._create_household_object(item)
        self.model.reset()
        self.physics_step = 0
        self.control_step = 0
        self.step_physics(120)
        return self.observe()

    def command_drawer(self, *, opened: bool) -> None:
        target = self.DRAWER_TRAVEL_M if opened else 0.0
        self.p.setJointMotorControl2(
            self.drawer_body_id,
            self.drawer_joint_id,
            self.p.POSITION_CONTROL,
            targetPosition=target,
            targetVelocity=0.0,
            force=80.0,
            positionGain=0.32,
            velocityGain=1.0,
            physicsClientId=self.client,
        )

    def drawer_state(self) -> DrawerState:
        state = self.p.getJointState(
            self.drawer_body_id,
            self.drawer_joint_id,
            physicsClientId=self.client,
        )
        position = float(np.clip(state[0], 0.0, self.DRAWER_TRAVEL_M))
        return DrawerState(position, float(state[1]), position / self.DRAWER_TRAVEL_M)

    @staticmethod
    def _aabb_surface_points(
        lower: tuple[float, float, float],
        upper: tuple[float, float, float],
        *,
        spacing: float = 0.035,
    ) -> np.ndarray:
        """Sample a conservative obstacle point cloud on an AABB surface."""

        axes = tuple(
            np.linspace(lo, hi, max(2, int(math.ceil((hi - lo) / spacing)) + 1))
            for lo, hi in zip(lower, upper, strict=True)
        )
        faces: list[np.ndarray] = []
        for fixed_axis in range(3):
            variable_axes = tuple(axis for axis in range(3) if axis != fixed_axis)
            first, second = np.meshgrid(
                axes[variable_axes[0]], axes[variable_axes[1]], indexing="ij"
            )
            for fixed_value in (lower[fixed_axis], upper[fixed_axis]):
                face = np.empty((first.size, 3), dtype=np.float64)
                face[:, fixed_axis] = fixed_value
                face[:, variable_axes[0]] = first.reshape(-1)
                face[:, variable_axes[1]] = second.reshape(-1)
                faces.append(face)
        return np.concatenate(faces, axis=0)

    def planning_point_cloud(
        self,
        *,
        include_names: frozenset[str] | None = None,
        exclude_names: frozenset[str] = frozenset(),
    ) -> np.ndarray:
        """Return static scene geometry for MPlib point-cloud collision checks."""

        ignored_bodies = {self.model.body_id}
        clouds: list[np.ndarray] = []
        for body in range(self.p.getNumBodies(physicsClientId=self.client)):
            body_id = int(self.p.getBodyUniqueId(body, physicsClientId=self.client))
            name = self._body_name.get(body_id)
            if (
                body_id in ignored_bodies
                or name in exclude_names
                or (include_names is not None and name not in include_names)
            ):
                continue
            for link in range(-1, self.p.getNumJoints(body_id, physicsClientId=self.client)):
                lower, upper = self.p.getAABB(body_id, link, physicsClientId=self.client)
                extent = np.asarray(upper, dtype=np.float64) - np.asarray(
                    lower, dtype=np.float64
                )
                if not np.isfinite(extent).all() or np.any(extent <= 0.0) or np.any(extent > 3.0):
                    continue
                clouds.append(self._aabb_surface_points(lower, upper))
        if not clouds:
            return np.empty((0, 3), dtype=np.float64)
        return np.concatenate(clouds, axis=0)

    def render_topdown(self, *, width: int = 960, height: int = 720) -> CameraFrame:
        eye = np.asarray((0.0, -1.05, 2.30), dtype=np.float64)
        target = np.asarray((0.0, -1.05, TABLE_SURFACE_Z_M), dtype=np.float64)
        up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        near, far, fov = 0.05, 5.0, 47.0
        rgb, depth_m, view = self._render_raw(
            width=width,
            height=height,
            eye=eye,
            target=target,
            up=up,
            near=near,
            far=far,
            fov_deg=fov,
        )
        focal = 0.5 * height / math.tan(math.radians(fov) / 2.0)
        intrinsics = np.asarray(
            ((focal, 0.0, (width - 1.0) / 2.0), (0.0, focal, (height - 1.0) / 2.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        view_matrix = np.asarray(view, dtype=np.float64).reshape(4, 4, order="F")
        return CameraFrame(
            name="topdown_rgb",
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            extrinsics_world_from_camera=np.linalg.inv(view_matrix),
            physics_step=self.physics_step,
            control_step=self.control_step,
        )

    def render(self, camera: str = "base_0_rgb") -> CameraFrame:
        return self.render_topdown() if camera == "topdown_rgb" else super().render(camera)

    def scene_manifest(self) -> dict[str, object]:
        return {
            "scene_id": self.scene.scene_id,
            "instruction_zh": self.scene.instruction_zh,
            "skills": sorted(skill.value for skill in self.scene.skills),
            "layout": layout_manifest(),
            "assets": asset_manifest(root=self.rearrangement_asset_root),
            "robot_asset": {
                "variant": self.model.manifest.get("asset_variant", "source_cad"),
                "urdf_sha256": self.model.model_sha256,
            },
            "containers": sorted(self.container_bodies),
            "objects": [
                {
                    "object_id": item.object_id,
                    "kind": item.kind.value,
                    "target": item.target.value,
                }
                for item in self.scene.objects
            ],
            "renderer": {
                "backend": "ER_TINY_RENDERER",
                "shadows": self.config.render_shadows,
                "light_direction": self.config.light_direction,
                "ambient": self.config.light_ambient_coeff,
                "diffuse": self.config.light_diffuse_coeff,
                "specular": self.config.light_specular_coeff,
            },
        }


__all__ = [
    "DrawerState",
    "TabletopRearrangementWorld",
    "default_rearrangement_config",
]
