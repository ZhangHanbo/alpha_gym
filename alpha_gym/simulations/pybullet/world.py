"""Deterministic PyBullet world containing two independent Panda robots."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import (
    SceneSpec,
    canonicalize_quat_wxyz,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
)
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.pybullet.franka import FrankaRobotRuntime
from alpha_gym.simulations.runtime_v2 import CameraFrame, Contact, EntityState


def _import_pybullet():
    try:
        import pybullet as p
        import pybullet_data
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("DualFrankaWorld requires alpha_gym[pybullet]") from exc
    return p, pybullet_data


def _float3(values: Any) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _rgba(values: Sequence[float], opacity: float) -> tuple[float, float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]), float(opacity))


def _bilinear_sample(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Sample a 2-D or 3-D image without adding an OpenCV runtime dependency."""

    height, width = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    x0 = np.clip(x0, 0, width - 1)
    y0 = np.clip(y0, 0, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = map_x - x0
    wy = map_y - y0
    if image.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    sampled = (
        image[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + image[y0, x1] * wx * (1.0 - wy)
        + image[y1, x0] * (1.0 - wx) * wy
        + image[y1, x1] * wx * wy
    )
    return sampled


@dataclass(frozen=True)
class BoxObjectSpec:
    name: str
    half_extent_m: float
    position: tuple[float, float, float]
    yaw: float
    rgba: tuple[float, float, float, float]
    mass_kg: float = 0.08
    lateral_friction: float = 1.2
    spinning_friction: float = 0.05
    rolling_friction: float = 0.001
    restitution: float = 0.0
    linear_damping: float = 0.04
    angular_damping: float = 0.04


@dataclass(frozen=True)
class PadSpec:
    name: str
    center_xy: tuple[float, float]
    half_size_xy: tuple[float, float]
    rgba: tuple[float, float, float, float]


class DualFrankaWorld:
    """One CPU PyBullet world with named robots, objects, contacts, and cameras."""

    CAMERA_NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    def __init__(
        self,
        *,
        objects: Iterable[BoxObjectSpec] = (),
        pads: Iterable[PadSpec] = (),
        config: DualFrankaConfig | None = None,
        gui: bool = False,
        visual_domain: str = "id",
        _query_only: bool = False,
    ) -> None:
        if visual_domain not in {"id", "visual_ood"}:
            raise ValueError(f"unsupported visual domain {visual_domain!r}")
        self.config = config or DualFrankaConfig()
        self.visual_domain = visual_domain
        self.p, self.pybullet_data = _import_pybullet()
        self.client = self.p.connect(self.p.GUI if gui else self.p.DIRECT)
        if self.client < 0:
            raise RuntimeError("could not connect to PyBullet")
        self.physics_step = 0
        self.control_step = 0
        self._closed = False
        self._query_only = _query_only
        self._query_world: DualFrankaWorld | None = None
        self._query_sync_token: tuple[int, int] | None = None
        self.last_render_diagnostics: dict[str, dict[str, Any]] = {}
        self._initial_object_specs = tuple(objects)
        self._pad_specs = tuple(pads)
        self._body_name: dict[int, str] = {}
        self._object_ids: dict[str, int] = {}
        self._wrist_fisheye_map: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._configure_engine()
        self._build_workspace()
        self._build_pads()
        self._build_objects()
        self._build_robots()
        if not _query_only:
            for name, robot in self.robots.items():
                robot.kinematic_query = lambda name=name: self.query_world(reuse_synced=True).robots[name]
        self.step_physics(self.config.physics.settling_steps)

    def query_world(self, *, reuse_synced: bool = False) -> DualFrankaWorld:
        """Synchronize a persistent separate client for speculative geometry.

        Bullet save/restore does not promise to restore every contact solver
        cache. Queries must never reset joints or payloads in the live client.
        The returned world may be modified for geometry/IK only, never stepped
        as an action or exposed to the policy.
        """
        if self._query_only:
            return self
        if self._query_world is None:
            self._query_world = DualFrankaWorld(
                objects=self._initial_object_specs,
                pads=self._pad_specs,
                config=self.config,
                visual_domain=self.visual_domain,
                _query_only=True,
            )
        token = (self.physics_step, self.control_step)
        if not reuse_synced or self._query_sync_token != token:
            self._query_world.set_state(self.get_state())
            self._query_world.p.performCollisionDetection(physicsClientId=self._query_world.client)
            self._query_sync_token = token
        return self._query_world

    @classmethod
    def from_scene_spec(
        cls,
        scene: SceneSpec,
        *,
        config: DualFrankaConfig | None = None,
        gui: bool = False,
        visual_domain: str = "id",
    ) -> DualFrankaWorld:
        """Build the owned dual-Franka world from one materialized SceneSpec."""

        robots = {robot.name: robot for robot in scene.robots}
        if set(robots) != {"left", "right"}:
            raise ValueError("dual-Franka SceneSpec must contain exactly left/right robots")
        if any(robot.embodiment != "franka" for robot in robots.values()):
            raise ValueError("dual-Franka SceneSpec robots must use the franka embodiment")

        def yaw_from_pose(pose: list) -> float:
            quat = canonicalize_quat_wxyz(np.asarray(pose[3:], dtype=np.float64))
            w, x, y, z = quat
            roll_sin = 2.0 * (w * x + y * z)
            roll_cos = 1.0 - 2.0 * (x * x + y * y)
            pitch_sin = 2.0 * (w * y - z * x)
            if abs(math.atan2(roll_sin, roll_cos)) > 1e-8 or abs(pitch_sin) > 1e-8:
                raise ValueError("dual-Franka robot base rotations must be yaw-only")
            return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        base_config = config or DualFrankaConfig()
        left = robots["left"]
        right = robots["right"]
        workspace = scene.workspace
        resolved_config = replace(
            base_config,
            table_half_extents=_float3(workspace.table_half_extents),
            table_center=_float3(workspace.table_center),
            table_rgba=_rgba(workspace.table_color, 1.0),
            table_lateral_friction=float(workspace.table_lateral_friction),
            ground_z=float(workspace.ground_z),
            left_base_position=_float3(left.base_pose[:3]),
            left_base_yaw=yaw_from_pose(left.base_pose),
            right_base_position=_float3(right.base_pose[:3]),
            right_base_yaw=yaw_from_pose(right.base_pose),
        )
        objects: list[BoxObjectSpec] = []
        pads: list[PadSpec] = []
        for entity in scene.entities:
            if entity.type == "box" and entity.body == "dynamic":
                half_sizes = entity.box_half_sizes()
                if not np.allclose(half_sizes, half_sizes[0]):
                    raise ValueError(f"owned dual-Franka object {entity.name!r} must be cubic")
                if entity.spawn.pose is None:
                    raise ValueError(f"owned dual-Franka object {entity.name!r} requires fixed pose")
                pose = np.asarray(entity.spawn.pose, dtype=np.float64)
                objects.append(
                    BoxObjectSpec(
                        name=entity.name,
                        half_extent_m=float(half_sizes[0]),
                        position=_float3(pose[:3]),
                        yaw=yaw_from_pose(pose.tolist()),
                        rgba=_rgba(entity.color, entity.opacity),
                        mass_kg=float(entity.mass if entity.mass is not None else 0.08),
                        lateral_friction=float(entity.lateral_friction or 0.0),
                        spinning_friction=float(entity.spinning_friction or 0.0),
                        rolling_friction=float(entity.rolling_friction or 0.0),
                        restitution=float(entity.restitution or 0.0),
                        linear_damping=float(entity.linear_damping or 0.0),
                        angular_damping=float(entity.angular_damping or 0.0),
                    )
                )
            elif entity.type == "site":
                if entity.spawn.pose is None:
                    raise ValueError(f"owned dual-Franka site {entity.name!r} requires fixed pose")
                half_sizes = entity.box_half_sizes()
                pose = entity.spawn.pose
                pads.append(
                    PadSpec(
                        name=entity.name,
                        center_xy=(float(pose[0]), float(pose[1])),
                        half_size_xy=(float(half_sizes[0]), float(half_sizes[1])),
                        rgba=_rgba(entity.color, entity.opacity),
                    )
                )
            else:
                raise ValueError(
                    f"owned dual-Franka world does not support entity {entity.name!r} "
                    f"({entity.type}/{entity.body})"
                )
        return cls(
            objects=objects,
            pads=pads,
            config=resolved_config,
            gui=gui,
            visual_domain=visual_domain,
        )

    def _configure_engine(self) -> None:
        physics = self.config.physics
        self.p.resetSimulation(physicsClientId=self.client)
        self.p.setAdditionalSearchPath(self.pybullet_data.getDataPath(), physicsClientId=self.client)
        self.p.setGravity(*physics.gravity, physicsClientId=self.client)
        self.p.setTimeStep(1.0 / physics.sim_hz, physicsClientId=self.client)
        self.p.setPhysicsEngineParameter(
            fixedTimeStep=1.0 / physics.sim_hz,
            numSubSteps=0,
            numSolverIterations=physics.solver_iterations,
            contactERP=physics.contact_erp,
            frictionERP=physics.friction_erp,
            deterministicOverlappingPairs=physics.deterministic_overlapping_pairs,
            enableConeFriction=1,
            solverResidualThreshold=1e-7,
            physicsClientId=self.client,
        )

    def _register_body(self, name: str, body_id: int) -> int:
        if name in self._object_ids or name in self._body_name.values():
            raise ValueError(f"duplicate body name {name!r}")
        self._body_name[int(body_id)] = name
        return int(body_id)

    def _build_workspace(self) -> None:
        visual_ood = self.visual_domain == "visual_ood"
        ground_rgba = (0.34, 0.25, 0.20, 1.0) if visual_ood else (0.29, 0.32, 0.35, 1.0)
        backdrop_rgba = (0.43, 0.31, 0.24, 1.0) if visual_ood else (0.19, 0.25, 0.30, 1.0)
        table_rgba = (0.48, 0.28, 0.14, 1.0) if visual_ood else self.config.table_rgba
        ground_collision = self.p.createCollisionShape(
            self.p.GEOM_BOX,
            halfExtents=(3.0, 3.0, 0.02),
            physicsClientId=self.client,
        )
        ground_visual = self.p.createVisualShape(
            self.p.GEOM_BOX,
            halfExtents=(3.0, 3.0, 0.02),
            rgbaColor=ground_rgba,
            specularColor=(0.04, 0.04, 0.04),
            physicsClientId=self.client,
        )
        self.ground_id = self._register_body(
            "ground",
            self.p.createMultiBody(
                0.0,
                ground_collision,
                ground_visual,
                basePosition=(0.0, 0.0, self.config.ground_z),
                physicsClientId=self.client,
            ),
        )
        # A visual-only studio cyclorama removes the renderer's hard white
        # horizon without introducing new collision geometry into the task.
        for name, half_extents, position, rgba in (
            (
                "studio_backdrop",
                (8.0, 0.025, 10.0),
                (-1.25, 1.66, 0.0),
                backdrop_rgba,
            ),
        ):
            visual = self.p.createVisualShape(
                self.p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=rgba,
                specularColor=(0.03, 0.03, 0.03),
                physicsClientId=self.client,
            )
            self._register_body(
                name,
                self.p.createMultiBody(
                    baseMass=0.0,
                    baseCollisionShapeIndex=-1,
                    baseVisualShapeIndex=visual,
                    basePosition=position,
                    # Face the fixed overview camera so no grazing-angle edge
                    # exposes TinyRenderer's white default clear colour.
                    baseOrientation=self.p.getQuaternionFromEuler((0.0, 0.0, 0.654)),
                    physicsClientId=self.client,
                ),
            )
        half_extents = self.config.table_half_extents
        table_collision = self.p.createCollisionShape(
            self.p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client,
        )
        table_visual = self.p.createVisualShape(
            self.p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=table_rgba,
            specularColor=(0.08, 0.08, 0.08),
            physicsClientId=self.client,
        )
        self.table_id = self._register_body(
            "table",
            self.p.createMultiBody(
                0.0,
                table_collision,
                table_visual,
                basePosition=self.config.table_center,
                physicsClientId=self.client,
            ),
        )
        self.p.changeDynamics(
            self.table_id,
            -1,
            lateralFriction=self.config.table_lateral_friction,
            spinningFriction=0.01,
            restitution=0.0,
            physicsClientId=self.client,
        )
        # Pedestals are below the tabletop and make the edge mounting explicit.
        for name, position, rgba in (
            ("left_pedestal", self.config.left_base_position, (0.20, 0.36, 0.62, 1.0)),
            ("right_pedestal", self.config.right_base_position, (0.66, 0.28, 0.18, 1.0)),
        ):
            collision = self.p.createCollisionShape(
                self.p.GEOM_CYLINDER,
                radius=0.105,
                height=0.20,
                physicsClientId=self.client,
            )
            visual = self.p.createVisualShape(
                self.p.GEOM_CYLINDER,
                radius=0.105,
                length=0.20,
                rgbaColor=rgba,
                physicsClientId=self.client,
            )
            self._register_body(
                name,
                self.p.createMultiBody(
                    0.0,
                    collision,
                    visual,
                    basePosition=(position[0], position[1], -0.10),
                    physicsClientId=self.client,
                ),
            )

    def _build_pads(self) -> None:
        self.pad_ids: dict[str, int] = {}
        for pad in self._pad_specs:
            visual = self.p.createVisualShape(
                self.p.GEOM_BOX,
                halfExtents=(pad.half_size_xy[0], pad.half_size_xy[1], 0.0015),
                rgbaColor=pad.rgba,
                physicsClientId=self.client,
            )
            body_id = self.p.createMultiBody(
                0.0,
                -1,
                visual,
                basePosition=(pad.center_xy[0], pad.center_xy[1], 0.0016),
                physicsClientId=self.client,
            )
            self.pad_ids[pad.name] = self._register_body(pad.name, body_id)

    def _build_objects(self) -> None:
        self._object_ids.clear()
        for spec in self._initial_object_specs:
            extent = float(spec.half_extent_m)
            collision = self.p.createCollisionShape(
                self.p.GEOM_BOX,
                halfExtents=(extent, extent, extent),
                physicsClientId=self.client,
            )
            visual = self.p.createVisualShape(
                self.p.GEOM_BOX,
                halfExtents=(extent, extent, extent),
                rgbaColor=spec.rgba,
                specularColor=(0.16, 0.16, 0.16),
                physicsClientId=self.client,
            )
            quat = self.p.getQuaternionFromEuler((0.0, 0.0, spec.yaw))
            body_id = self.p.createMultiBody(
                baseMass=float(spec.mass_kg),
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=spec.position,
                baseOrientation=quat,
                physicsClientId=self.client,
            )
            self.p.changeDynamics(
                body_id,
                -1,
                lateralFriction=spec.lateral_friction,
                spinningFriction=spec.spinning_friction,
                rollingFriction=spec.rolling_friction,
                restitution=spec.restitution,
                linearDamping=spec.linear_damping,
                angularDamping=spec.angular_damping,
                contactStiffness=30_000.0,
                contactDamping=1_000.0,
                physicsClientId=self.client,
            )
            self._register_body(spec.name, body_id)
            self._object_ids[spec.name] = int(body_id)

    def _build_robots(self) -> None:
        urdf_path = str(self.pybullet_data.getDataPath() + "/franka_panda/panda.urdf")
        self.robots = {
            "left": FrankaRobotRuntime(
                self.p,
                self.client,
                name="left",
                urdf_path=urdf_path,
                base_position=self.config.left_base_position,
                base_yaw=self.config.left_base_yaw,
                config=self.config,
            ),
            "right": FrankaRobotRuntime(
                self.p,
                self.client,
                name="right",
                urdf_path=urdf_path,
                base_position=self.config.right_base_position,
                base_yaw=self.config.right_base_yaw,
                config=self.config,
            ),
        }
        for name, robot in self.robots.items():
            self._body_name[robot.body_id] = name
            # Subtle base tint provides persistent left/right visual identity.
            tint = (0.70, 0.82, 1.0, 1.0) if name == "left" else (1.0, 0.78, 0.66, 1.0)
            self.p.changeVisualShape(
                robot.body_id,
                -1,
                rgbaColor=tint,
                physicsClientId=self.client,
            )

    @property
    def robot_names(self) -> tuple[str, ...]:
        return tuple(self.robots)

    @property
    def object_names(self) -> tuple[str, ...]:
        return tuple(self._object_ids)

    @property
    def entity_names(self) -> tuple[str, ...]:
        return self.object_names

    def object_body_id(self, name: str) -> int:
        try:
            return self._object_ids[name]
        except KeyError as exc:
            raise KeyError(f"unknown object {name!r}; known={self.object_names}") from exc

    def step_physics(self, count: int = 1) -> None:
        for _ in range(int(count)):
            for robot in getattr(self, "robots", {}).values():
                robot.apply_motor_targets()
            self.p.stepSimulation(physicsClientId=self.client)
            self.physics_step += 1

    def reset(self, *, seed: int = 0) -> dict[str, Any]:  # noqa: ARG002 - deterministic spec owns seed
        self._query_sync_token = None
        for spec in self._initial_object_specs:
            body_id = self._object_ids[spec.name]
            quat = self.p.getQuaternionFromEuler((0.0, 0.0, spec.yaw))
            self.p.resetBasePositionAndOrientation(
                body_id,
                spec.position,
                quat,
                physicsClientId=self.client,
            )
            self.p.resetBaseVelocity(
                body_id,
                linearVelocity=(0.0, 0.0, 0.0),
                angularVelocity=(0.0, 0.0, 0.0),
                physicsClientId=self.client,
            )
        for robot in self.robots.values():
            robot.reset()
        self.physics_step = 0
        self.control_step = 0
        self.step_physics(self.config.physics.settling_steps)
        return self.observe()

    def robot_state(self, name: str):
        return self.robots[name].state()

    def entity_state(self, name: str) -> EntityState:
        body_id = self.object_body_id(name)
        position, quat_xyzw = self.p.getBasePositionAndOrientation(body_id, physicsClientId=self.client)
        linear, angular = self.p.getBaseVelocity(body_id, physicsClientId=self.client)
        pose = np.concatenate(
            (
                np.asarray(position, dtype=np.float64),
                canonicalize_quat_wxyz(quat_xyzw_to_wxyz(quat_xyzw)),
            )
        )
        return EntityState(
            name=name,
            pose_wxyz=pose,
            linear_velocity=np.asarray(linear, dtype=np.float64),
            angular_velocity=np.asarray(angular, dtype=np.float64),
        )

    def observe(self) -> dict[str, Any]:
        return {
            "robots": {name: robot.state() for name, robot in self.robots.items()},
            "objects": {name: self.entity_state(name) for name in self.object_names},
            "physics_step": self.physics_step,
            "control_step": self.control_step,
        }

    def get_state(self) -> dict[str, Any]:
        """Return a portable snapshot of every dynamic body and robot."""

        return {
            "robots": {
                name: {
                    "qpos": robot.arm_qpos().copy(),
                    "qvel": robot.arm_qvel().copy(),
                    "gripper_width_m": robot.gripper_width(),
                    "finger_qpos": [
                        value[0]
                        for value in self.p.getJointStates(
                            robot.body_id, robot.finger_joint_ids, physicsClientId=self.client
                        )
                    ],
                    "finger_qvel": [
                        value[1]
                        for value in self.p.getJointStates(
                            robot.body_id, robot.finger_joint_ids, physicsClientId=self.client
                        )
                    ],
                    "target_qpos": robot.target_qpos.copy(),
                    "target_width_m": float(robot.target_width_m),
                    "control_mode": robot.control_mode,
                    "target_qvel": robot.target_qvel.copy(),
                    "gripper_force_scale": robot.gripper_force_scale,
                }
                for name, robot in self.robots.items()
            },
            "entities": {
                name: {
                    "pose_wxyz": state.pose_wxyz.copy(),
                    "linear_velocity": state.linear_velocity.copy(),
                    "angular_velocity": state.angular_velocity.copy(),
                }
                for name in self.object_names
                for state in (self.entity_state(name),)
            },
            "physics_step": int(self.physics_step),
            "control_step": int(self.control_step),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot returned by :meth:`get_state`."""

        self._query_sync_token = None

        robots = state.get("robots")
        entities = state.get("entities")
        if not isinstance(robots, dict) or set(robots) != set(self.robot_names):
            raise ValueError("state robot set does not match this world")
        if not isinstance(entities, dict) or set(entities) != set(self.object_names):
            raise ValueError("state entity set does not match this world")
        for name, payload in robots.items():
            robot = self.robots[name]
            qpos = np.asarray(payload["qpos"], dtype=np.float64).reshape(7)
            qvel = np.asarray(payload["qvel"], dtype=np.float64).reshape(7)
            width = float(payload["gripper_width_m"])
            for joint_id, value, velocity in zip(robot.arm_joint_ids, qpos, qvel, strict=True):
                self.p.resetJointState(
                    robot.body_id,
                    joint_id,
                    targetValue=float(value),
                    targetVelocity=float(velocity),
                    physicsClientId=self.client,
                )
            for joint_id, value, velocity in zip(
                robot.finger_joint_ids,
                payload.get("finger_qpos", [width / 2] * 2),
                payload.get("finger_qvel", [0.0] * 2),
                strict=True,
            ):
                self.p.resetJointState(
                    robot.body_id,
                    joint_id,
                    targetValue=float(value),
                    targetVelocity=float(velocity),
                    physicsClientId=self.client,
                )
            robot.target_qpos = (
                np.asarray(payload.get("target_qpos", qpos), dtype=np.float64).reshape(7).copy()
            )
            robot.target_width_m = float(payload.get("target_width_m", width))
            robot.control_mode = payload.get("control_mode", "position")
            robot.target_qvel = np.asarray(payload.get("target_qvel", np.zeros(7))).copy()
            robot.gripper_force_scale = float(payload.get("gripper_force_scale", 1.0))
            robot.apply_motor_targets()
        for name, payload in entities.items():
            body_id = self.object_body_id(name)
            pose = np.asarray(payload["pose_wxyz"], dtype=np.float64).reshape(7)
            self.p.resetBasePositionAndOrientation(
                body_id,
                pose[:3].tolist(),
                quat_wxyz_to_xyzw(pose[3:]).tolist(),
                physicsClientId=self.client,
            )
            self.p.resetBaseVelocity(
                body_id,
                linearVelocity=np.asarray(payload["linear_velocity"], dtype=np.float64).reshape(3).tolist(),
                angularVelocity=np.asarray(payload["angular_velocity"], dtype=np.float64).reshape(3).tolist(),
                physicsClientId=self.client,
            )
        self.physics_step = int(state.get("physics_step", 0))
        self.control_step = int(state.get("control_step", 0))

    def contact_points(self, *, body_a: int | None = None, body_b: int | None = None):
        kwargs: dict[str, Any] = {"physicsClientId": self.client}
        if body_a is not None:
            kwargs["bodyA"] = int(body_a)
        if body_b is not None:
            kwargs["bodyB"] = int(body_b)
        return self.p.getContactPoints(**kwargs)

    def contacts(self) -> tuple[Contact, ...]:
        """Return all current contacts using named, engine-independent records."""

        records: list[Contact] = []
        for point in self.contact_points():
            body_a, body_b = int(point[1]), int(point[2])
            link_a, link_b = int(point[3]), int(point[4])
            robot_a = self.robots.get(self.body_name(body_a))
            robot_b = self.robots.get(self.body_name(body_b))
            records.append(
                Contact(
                    body_a=self.body_name(body_a),
                    link_a=(
                        robot_a.link_name_by_index.get(link_a, f"link_{link_a}")
                        if robot_a is not None
                        else "base"
                    ),
                    body_b=self.body_name(body_b),
                    link_b=(
                        robot_b.link_name_by_index.get(link_b, f"link_{link_b}")
                        if robot_b is not None
                        else "base"
                    ),
                    position_world=np.asarray(point[5], dtype=np.float64),
                    normal_on_b_world=np.asarray(point[7], dtype=np.float64),
                    distance_m=float(point[8]),
                    normal_force_n=float(point[9]),
                    lateral_force_n=abs(float(point[10])) + abs(float(point[12])),
                )
            )
        return tuple(records)

    def body_name(self, body_id: int) -> str:
        return self._body_name.get(int(body_id), f"body_{body_id}")

    def _camera_parameters(self, camera: str):
        if camera == "base_0_rgb":
            # Fixed world-aligned overhead view: x remains image left/right and
            # +y (source side) remains image up.  This makes arm assignment,
            # shared-workspace occupancy and handover ordering directly
            # observable without viewpoint-dependent occlusion.
            eye = np.asarray((0.0, -0.02, 2.05), dtype=np.float64)
            target = np.asarray((0.0, -0.02, 0.0), dtype=np.float64)
            up = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
            near, far = 0.05, 8.0
            return eye, target, up, near, far
        if camera not in {"left_wrist_0_rgb", "right_wrist_0_rgb"}:
            raise KeyError(f"unknown camera {camera!r}; known={self.CAMERA_NAMES}")
        robot_name = camera.split("_", 1)[0]
        robot = self.robots[robot_name]
        position, quat = robot.link_pose_xyzw("panda_hand")
        rotation = np.asarray(self.p.getMatrixFromQuaternion(quat), dtype=np.float64).reshape(3, 3)
        forward = rotation[:, 2]
        up = rotation[:, 1]
        # Mount at the finger-root plane rather than inside the palm.  The old
        # 25 mm offset placed the near plane behind both fingers, producing two
        # full-height grey clipping bands in every wrist observation.
        eye = position + forward * self.config.wrist_camera_mount_z_m
        target = eye + forward * 0.35
        return (
            eye,
            target,
            up,
            self.config.wrist_camera_near_m,
            self.config.wrist_camera_far_m,
        )

    def _wrist_remap(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._wrist_fisheye_map is not None:
            return self._wrist_fisheye_map
        output_width = self.config.wrist_camera_width
        output_height = self.config.wrist_camera_height
        source_size = self.config.wrist_camera_render_size
        radius = self.config.wrist_camera_circle_radius_ratio * min(output_width, output_height)
        cx = (output_width - 1.0) / 2.0
        cy = (output_height - 1.0) / 2.0
        output_y, output_x = np.mgrid[:output_height, :output_width]
        dx = (output_x - cx) / radius
        dy = (output_y - cy) / radius
        normalized_radius = np.sqrt(dx * dx + dy * dy)
        valid = normalized_radius <= 1.0
        half_fov = math.radians(self.config.wrist_camera_fov_deg) / 2.0
        source_radius = np.tan(np.minimum(normalized_radius, 1.0) * half_fov) / math.tan(half_fov)
        scale = np.divide(
            source_radius,
            normalized_radius,
            out=np.zeros_like(source_radius),
            where=normalized_radius > 1e-12,
        )
        source_center = (source_size - 1.0) / 2.0
        map_x = source_center + dx * scale * source_center
        map_y = source_center + dy * scale * source_center
        self._wrist_fisheye_map = (map_x, map_y, valid)
        return self._wrist_fisheye_map

    def _render_raw(
        self,
        *,
        width: int,
        height: int,
        eye: np.ndarray,
        target: np.ndarray,
        up: np.ndarray,
        near: float,
        far: float,
        fov_deg: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        view = self.p.computeViewMatrix(eye.tolist(), target.tolist(), up.tolist())
        projection = self.p.computeProjectionMatrixFOV(
            fov=fov_deg,
            aspect=width / height,
            nearVal=near,
            farVal=far,
        )
        visual_ood = self.visual_domain == "visual_ood"
        _, _, rgba, depth_buffer, _ = self.p.getCameraImage(
            width,
            height,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=self.p.ER_TINY_RENDERER,
            flags=self.p.ER_NO_SEGMENTATION_MASK,
            shadow=1,
            lightDirection=(-1.8, 1.1, 2.4) if visual_ood else (1.2, -2.0, 3.0),
            lightColor=(0.91, 0.95, 1.0) if visual_ood else (1.0, 0.96, 0.90),
            lightAmbientCoeff=0.34 if visual_ood else 0.46,
            lightDiffuseCoeff=0.70 if visual_ood else 0.58,
            lightSpecularCoeff=0.18,
            physicsClientId=self.client,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        depth_buffer_array = np.asarray(depth_buffer, dtype=np.float64).reshape(height, width)
        depth_valid = np.isfinite(depth_buffer_array) & (depth_buffer_array >= 0) & (depth_buffer_array <= 1)
        # TinyRenderer can emit NaN z-buffer values for near-clipped Panda
        # triangles at legitimate wrist poses (recorded fixture frame 1315).
        # Preserve every RGB pixel. Unknown depth has an explicit false mask
        # and the far-plane sentinel, never a fabricated valid measurement.
        safe_buffer = np.where(depth_valid, depth_buffer_array, 1.0)
        denominator = far - (far - near) * safe_buffer
        depth_m = (far * near / denominator).astype(np.float32)
        return rgb, depth_m, depth_valid, view

    def render_view(self, pan_x: float, pan_y: float, zoom: float) -> CameraFrame:
        from alpha_gym.simulations.pybullet.viewer import render_overhead

        return render_overhead(
            self._render_raw,
            table_center=self.config.table_center,
            table_half_extents=self.config.table_half_extents,
            pan_x=pan_x,
            pan_y=pan_y,
            zoom=zoom,
            physics_step=self.physics_step,
            control_step=self.control_step,
        )

    def render(self, camera: str = "base_0_rgb") -> CameraFrame:
        eye, target, up, near, far = self._camera_parameters(camera)
        if camera == "base_0_rgb":
            width, height = self.config.camera_width, self.config.camera_height
            fov_deg = self.config.camera_fov_deg
            rgb, depth_m, depth_valid, view = self._render_raw(
                width=width,
                height=height,
                eye=eye,
                target=target,
                up=up,
                near=near,
                far=far,
                fov_deg=fov_deg,
            )
            native_invalid_depth_pixels = int((~depth_valid).sum())
            focal = 0.5 * height / math.tan(math.radians(fov_deg) / 2.0)
        else:
            width = self.config.wrist_camera_width
            height = self.config.wrist_camera_height
            source_size = self.config.wrist_camera_render_size
            fov_deg = self.config.wrist_camera_fov_deg
            source_rgb, source_depth, source_depth_valid, view = self._render_raw(
                width=source_size,
                height=source_size,
                eye=eye,
                target=target,
                up=up,
                near=near,
                far=far,
                fov_deg=fov_deg,
            )
            native_invalid_depth_pixels = int((~source_depth_valid).sum())
            map_x, map_y, valid = self._wrist_remap()
            rgb_float = _bilinear_sample(source_rgb.astype(np.float32), map_x, map_y)
            rgb = np.clip(np.rint(rgb_float), 0, 255).astype(np.uint8)
            depth_m = _bilinear_sample(source_depth, map_x, map_y).astype(np.float32)
            depth_valid = valid & (
                _bilinear_sample(source_depth_valid.astype(np.float32), map_x, map_y) >= 1 - 1e-6
            )
            rgb[~valid] = 0
            depth_m[~depth_valid] = far
            radius = self.config.wrist_camera_circle_radius_ratio * min(width, height)
            focal = radius / (math.radians(fov_deg) / 2.0)
        intrinsics = np.asarray(
            (
                (focal, 0.0, (width - 1.0) / 2.0),
                (0.0, focal, (height - 1.0) / 2.0),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        view_matrix = np.asarray(view, dtype=np.float64).reshape(4, 4, order="F")
        extrinsics = np.linalg.inv(view_matrix)
        self.last_render_diagnostics[camera] = {
            "native_invalid_depth_pixels": native_invalid_depth_pixels,
            "output_valid_depth_pixels": int(depth_valid.sum()),
            "output_pixels": int(depth_valid.size),
            "depth_invalid_sentinel_m": far,
            "rgb_pixels_preserved": True,
        }
        return CameraFrame(
            name=camera,
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            extrinsics_world_from_camera=extrinsics,
            physics_step=self.physics_step,
            control_step=self.control_step,
            depth_valid=depth_valid,
        )

    def save_state(self) -> int:
        return int(self.p.saveState(physicsClientId=self.client))

    def restore_state(self, state_id: int) -> None:
        self.p.restoreState(stateId=int(state_id), physicsClientId=self.client)

    def remove_state(self, state_id: int) -> None:
        self.p.removeState(int(state_id), physicsClientId=self.client)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._query_world is not None:
            self._query_world.close()
        if self.p.isConnected(self.client):
            self.p.disconnect(physicsClientId=self.client)

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["BoxObjectSpec", "DualFrankaWorld", "PadSpec"]
