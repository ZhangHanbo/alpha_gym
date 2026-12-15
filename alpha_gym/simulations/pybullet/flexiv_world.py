"""PyBullet world and native Hive UMI policy bridge for R1 dual Flexiv."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import canonicalize_quat_wxyz, quat_xyzw_to_wxyz
from alpha_gym.simulations.pybullet.flexiv import ARM_ORDER, R1DualFlexivModel
from alpha_gym.simulations.pybullet.flexiv_config import DualFlexivConfig
from alpha_gym.simulations.pybullet.flexiv_umi_action import compose_tcp_relative, decode_umi_action
from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    CameraFrame,
    Contact,
    EntityState,
    RuntimeActionRejectedError,
    RuntimeContractError,
    StepResult,
)


def _import_pybullet():
    try:
        import pybullet as p
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("DualFlexivWorld requires alpha_gym[pybullet]") from exc
    return p


def _bilinear_sample(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = np.clip(np.floor(map_x).astype(np.int32), 0, width - 1)
    y0 = np.clip(np.floor(map_y).astype(np.int32), 0, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    weight_x = map_x - x0
    weight_y = map_y - y0
    if image.ndim == 3:
        weight_x = weight_x[..., None]
        weight_y = weight_y[..., None]
    return (
        image[y0, x0] * (1.0 - weight_x) * (1.0 - weight_y)
        + image[y0, x1] * weight_x * (1.0 - weight_y)
        + image[y1, x0] * (1.0 - weight_x) * weight_y
        + image[y1, x1] * weight_x * weight_y
    )


@dataclass(frozen=True)
class FlexivBoxObjectSpec:
    name: str
    half_extents: tuple[float, float, float]
    position: tuple[float, float, float]
    yaw: float = 0.0
    rgba: tuple[float, float, float, float] = (0.92, 0.24, 0.16, 1.0)
    mass_kg: float = 0.08

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("object name must not be empty")
        if any(value <= 0.0 for value in self.half_extents):
            raise ValueError("object half extents must be positive")
        if self.mass_kg < 0.0:
            raise ValueError("object mass must be non-negative")


class DualFlexivWorld:
    """Combined-body R1 runtime with right/left named arm views.

    ``step`` consumes the exact 20-D action emitted by Hive UMI Policy.  IK is
    solved and FK-validated for both arms before either target is committed, so
    an invalid branch cannot partially move the other branch.
    """

    CAMERA_NAMES: tuple[str, ...] = (
        "right_wrist_0_rgb",
        "left_wrist_0_rgb",
        "base_0_rgb",
    )

    def __init__(
        self,
        *,
        objects: Iterable[FlexivBoxObjectSpec] = (),
        config: DualFlexivConfig | None = None,
        gui: bool = False,
    ) -> None:
        self.config = config or DualFlexivConfig()
        self.p = _import_pybullet()
        background = self.config.background_rgb
        connection_options = (
            f"--background_color_red={background[0]:.6f} "
            f"--background_color_green={background[1]:.6f} "
            f"--background_color_blue={background[2]:.6f}"
        )
        self.client = int(
            self.p.connect(
                self.p.GUI if gui else self.p.DIRECT,
                options=connection_options,
            )
        )
        if self.client < 0:
            raise RuntimeError("could not connect to PyBullet")
        self._closed = False
        self.physics_step = 0
        self.control_step = 0
        self._physics_guard: Callable[[], None] | None = None
        self._physics_listener: Callable[[], None] | None = None
        self._object_specs = tuple(objects)
        self._object_ids: dict[str, int] = {}
        self._body_name: dict[int, str] = {}
        self._scene_body_ids: list[int] = []
        self._wrist_fisheye_map: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._configure_engine()
        self._build_workspace()
        self._build_objects()
        self.model = R1DualFlexivModel(self.p, self.client, config=self.config)
        self.robots = self.model.arms
        self._body_name[self.model.body_id] = "r1_dual_flexiv"
        self._configure_robot_scene_collisions()
        self.step_physics(self.config.physics.settling_steps)

    def _configure_engine(self) -> None:
        physics = self.config.physics
        self.p.resetSimulation(physicsClientId=self.client)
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

    def _register_body(self, name: str, body_id: int, *, scene: bool = True) -> int:
        if name in self._body_name.values():
            raise ValueError(f"duplicate body name {name!r}")
        body_id = int(body_id)
        self._body_name[body_id] = name
        if scene:
            self._scene_body_ids.append(body_id)
        return body_id

    def _create_box(
        self,
        *,
        name: str,
        half_extents: tuple[float, float, float],
        position: tuple[float, float, float],
        rgba: tuple[float, float, float, float],
        mass: float,
        collision: bool = True,
    ) -> int:
        collision_shape = -1
        if collision:
            collision_shape = self.p.createCollisionShape(
                self.p.GEOM_BOX,
                halfExtents=half_extents,
                physicsClientId=self.client,
            )
        visual_shape = self.p.createVisualShape(
            self.p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=rgba,
            physicsClientId=self.client,
        )
        return self._register_body(
            name,
            self.p.createMultiBody(
                baseMass=float(mass),
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=position,
                physicsClientId=self.client,
            ),
        )

    def _build_workspace(self) -> None:
        plane_shape = self.p.createCollisionShape(self.p.GEOM_PLANE, physicsClientId=self.client)
        plane_visual = -1
        if self.config.render_ground:
            plane_visual = self.p.createVisualShape(
                self.p.GEOM_PLANE,
                planeNormal=(0.0, 0.0, 1.0),
                rgbaColor=self.config.ground_rgba,
                physicsClientId=self.client,
            )
        self.ground_id = self._register_body(
            "ground",
            self.p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=plane_shape,
                baseVisualShapeIndex=plane_visual,
                basePosition=(0.0, 0.0, self.config.ground_z_m),
                physicsClientId=self.client,
            ),
        )
        if not self.config.render_ground:
            # PyBullet assigns its checkerboard plane appearance even when a
            # GEOM_PLANE body is created with visualShapeIndex=-1.  Explicit
            # alpha is required to keep a collision-only ground truly hidden.
            self.p.changeVisualShape(
                self.ground_id,
                -1,
                rgbaColor=(1.0, 1.0, 1.0, 0.0),
                physicsClientId=self.client,
            )
        self.table_id = self._create_box(
            name="table",
            half_extents=self.config.table_half_extents,
            position=self.config.table_center,
            rgba=self.config.table_rgba,
            mass=0.0,
        )
        table_bottom = self.config.table_center[2] - self.config.table_half_extents[2]
        leg_half_height = max((table_bottom - self.config.ground_z_m) / 2.0, 0.01)
        leg_z = self.config.ground_z_m + leg_half_height
        x_offset = self.config.table_half_extents[0] - 0.09
        y_offset = self.config.table_half_extents[1] - 0.09
        for x_index, x_offset_signed in enumerate((-x_offset, x_offset)):
            for y_index, y_offset_signed in enumerate((-y_offset, y_offset)):
                self._create_box(
                    name=f"table_leg_{x_index}_{y_index}",
                    half_extents=(0.035, 0.035, leg_half_height),
                    position=(
                        self.config.table_center[0] + x_offset_signed,
                        self.config.table_center[1] + y_offset_signed,
                        leg_z,
                    ),
                    rgba=self.config.table_rgba,
                    mass=0.0,
                )
        self.p.changeDynamics(
            self.table_id,
            -1,
            lateralFriction=0.9,
            spinningFriction=0.01,
            restitution=0.0,
            physicsClientId=self.client,
        )

    def _build_objects(self) -> None:
        table_surface = self.config.table_center[2] + self.config.table_half_extents[2]
        for spec in self._object_specs:
            if spec.name in self._object_ids:
                raise ValueError(f"duplicate object name {spec.name!r}")
            if spec.position[2] < table_surface - 1e-8:
                raise ValueError(
                    f"object {spec.name!r} origin z={spec.position[2]} is below table surface {table_surface}"
                )
            collision = self.p.createCollisionShape(
                self.p.GEOM_BOX,
                halfExtents=spec.half_extents,
                physicsClientId=self.client,
            )
            visual = self.p.createVisualShape(
                self.p.GEOM_BOX,
                halfExtents=spec.half_extents,
                rgbaColor=spec.rgba,
                physicsClientId=self.client,
            )
            body_id = int(
                self.p.createMultiBody(
                    baseMass=spec.mass_kg,
                    baseCollisionShapeIndex=collision,
                    baseVisualShapeIndex=visual,
                    basePosition=spec.position,
                    baseOrientation=self.p.getQuaternionFromEuler((0.0, 0.0, spec.yaw)),
                    physicsClientId=self.client,
                )
            )
            self.p.changeDynamics(
                body_id,
                -1,
                lateralFriction=1.2,
                spinningFriction=0.02,
                rollingFriction=0.001,
                restitution=0.0,
                linearDamping=0.04,
                angularDamping=0.04,
                physicsClientId=self.client,
            )
            self._register_body(spec.name, body_id)
            self._object_ids[spec.name] = body_id

    def _configure_robot_scene_collisions(self) -> None:
        if self.config.enable_robot_scene_collisions:
            return
        for scene_body_id in self._scene_body_ids:
            for robot_link_id in range(
                -1,
                self.p.getNumJoints(self.model.body_id, physicsClientId=self.client),
            ):
                for scene_link_id in range(
                    -1,
                    self.p.getNumJoints(scene_body_id, physicsClientId=self.client),
                ):
                    self.p.setCollisionFilterPair(
                        self.model.body_id,
                        scene_body_id,
                        robot_link_id,
                        scene_link_id,
                        enableCollision=0,
                        physicsClientId=self.client,
                    )

    @property
    def robot_names(self) -> tuple[str, ...]:
        return ARM_ORDER

    @property
    def object_names(self) -> tuple[str, ...]:
        return tuple(self._object_ids)

    @property
    def entity_names(self) -> tuple[str, ...]:
        return self.object_names

    def step_physics(self, count: int = 1) -> None:
        for _ in range(int(count)):
            if self._physics_guard is not None:
                self._physics_guard()
            self.model.apply_motor_targets()
            self.p.stepSimulation(physicsClientId=self.client)
            self.physics_step += 1
            if self._physics_listener is not None:
                self._physics_listener()

    def set_physics_hooks(
        self, *, guard: Callable[[], None] | None = None, listener: Callable[[], None] | None = None
    ) -> None:
        """Install per-tick control admission and telemetry for an episode owner."""
        self._physics_guard = guard
        self._physics_listener = listener

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if options:
            raise ValueError(f"unsupported reset options: {sorted(options)}")
        self._rng = np.random.default_rng(seed)
        for spec in self._object_specs:
            body_id = self._object_ids[spec.name]
            self.p.resetBasePositionAndOrientation(
                body_id,
                spec.position,
                self.p.getQuaternionFromEuler((0.0, 0.0, spec.yaw)),
                physicsClientId=self.client,
            )
            self.p.resetBaseVelocity(
                body_id,
                linearVelocity=(0.0, 0.0, 0.0),
                angularVelocity=(0.0, 0.0, 0.0),
                physicsClientId=self.client,
            )
        self.model.reset()
        self.physics_step = 0
        self.control_step = 0
        self.step_physics(self.config.physics.settling_steps)
        return self.observe()

    def get_state(self) -> dict[str, Any]:
        """Snapshot all registered bodies, joints, counters, and local RNG."""

        bodies: dict[str, Any] = {}
        for body, name in self._body_name.items():
            position, orientation = self.p.getBasePositionAndOrientation(body, physicsClientId=self.client)
            linear, angular = self.p.getBaseVelocity(body, physicsClientId=self.client)
            joint_count = self.p.getNumJoints(body, physicsClientId=self.client)
            joint_states = (
                self.p.getJointStates(body, list(range(joint_count)), physicsClientId=self.client)
                if joint_count
                else ()
            )
            bodies[name] = {
                "position": np.asarray(position, dtype=np.float64),
                "orientation_xyzw": np.asarray(orientation, dtype=np.float64),
                "linear_velocity": np.asarray(linear, dtype=np.float64),
                "angular_velocity": np.asarray(angular, dtype=np.float64),
                "joint_qpos": np.asarray([state[0] for state in joint_states]),
                "joint_qvel": np.asarray([state[1] for state in joint_states]),
            }
        return {
            "schema_version": 1,
            "bodies": bodies,
            "physics_step": int(self.physics_step),
            "control_step": int(self.control_step),
            "rng_state": (deepcopy(self._rng.bit_generator.state) if hasattr(self, "_rng") else None),
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Restore an exact snapshot returned by :meth:`get_state`."""

        bodies = state.get("bodies")
        if not isinstance(bodies, Mapping):
            raise ValueError("Flexiv snapshot is missing the bodies mapping")
        current = {name: body for body, name in self._body_name.items()}
        if set(bodies) != set(current):
            raise ValueError("Flexiv snapshot body names do not match the current scene")
        for name, payload in bodies.items():
            body = current[name]
            self.p.resetBasePositionAndOrientation(
                body,
                np.asarray(payload["position"]).reshape(3).tolist(),
                np.asarray(payload["orientation_xyzw"]).reshape(4).tolist(),
                physicsClientId=self.client,
            )
            self.p.resetBaseVelocity(
                body,
                np.asarray(payload["linear_velocity"]).reshape(3).tolist(),
                np.asarray(payload["angular_velocity"]).reshape(3).tolist(),
                physicsClientId=self.client,
            )
            qpos = np.asarray(payload["joint_qpos"]).reshape(-1)
            qvel = np.asarray(payload["joint_qvel"]).reshape(-1)
            for joint, (position, velocity) in enumerate(zip(qpos, qvel, strict=True)):
                self.p.resetJointState(
                    body,
                    joint,
                    float(position),
                    float(velocity),
                    physicsClientId=self.client,
                )
        self.physics_step = int(state.get("physics_step", 0))
        self.control_step = int(state.get("control_step", 0))
        rng_state = state.get("rng_state")
        if rng_state is not None:
            self._rng = np.random.default_rng()
            self._rng.bit_generator.state = deepcopy(rng_state)
        self.model.target_qpos = {name: self.robot_state(name).qpos.copy() for name in self.robot_names}
        self.model.target_gripper_normalized = {
            name: self.robots[name].gripper_width_normalized() for name in self.robot_names
        }

    def step(self, command: ActionCommand) -> StepResult:
        try:
            action = decode_umi_action(
                command,
                max_translation_delta_m=self.config.max_translation_delta_m,
                max_rotation_delta_rad=self.config.max_rotation_delta_rad,
            )
        except RuntimeContractError as error:
            raise RuntimeActionRejectedError(str(error)) from error
        solutions = {}
        for name in ARM_ORDER:
            arm = self.robots[name]
            target = compose_tcp_relative(arm.tcp_pose_wxyz(), action.arm(name))
            solutions[name] = arm.solve_ik(target[:3], target[3:])
        accepted = all(solution.valid for solution in solutions.values())
        if accepted:
            for name in ARM_ORDER:
                self.robots[name].set_targets(
                    solutions[name].qpos,
                    action.arm(name).gripper_width_normalized,
                )
        self.step_physics(self.config.physics.substeps_per_control)
        self.control_step += 1
        clipping = {
            name: {
                "translation_scale": action.arm(name).translation_scale,
                "rotation_scale": action.arm(name).rotation_scale,
                "gripper_clipped": action.arm(name).gripper_clipped,
            }
            for name in ARM_ORDER
        }
        diagnostics = {
            name: {
                "valid": solution.valid,
                "reason": solution.reason,
                "position_error_m": solution.position_error_m,
                "orientation_error_rad": solution.orientation_error_rad,
                "joint_margin_rad": solution.joint_margin_rad,
            }
            for name, solution in solutions.items()
        }
        return StepResult(
            observation=self.observe(),
            reward=0.0,
            terminated=False,
            truncated=self.control_step >= self.config.max_control_steps,
            info={
                "action_contract": command.contract,
                "accepted": accepted,
                "ik": diagnostics,
                "safety_clipping": clipping,
                "dynamics_validated": False,
                "robot_scene_collisions_enabled": self.config.enable_robot_scene_collisions,
            },
        )

    def set_joint_targets(
        self,
        *,
        right_qpos: np.ndarray,
        left_qpos: np.ndarray,
        right_gripper_normalized: float,
        left_gripper_normalized: float,
    ) -> None:
        self.model.set_joint_targets(
            right_qpos=right_qpos,
            left_qpos=left_qpos,
            right_gripper_normalized=right_gripper_normalized,
            left_gripper_normalized=left_gripper_normalized,
        )

    def robot_state(self, name: str):
        try:
            return self.robots[name].state()
        except KeyError as exc:
            raise KeyError(f"unknown arm {name!r}; known={self.robot_names}") from exc

    def entity_state(self, name: str) -> EntityState:
        try:
            body_id = self._object_ids[name]
        except KeyError as exc:
            raise KeyError(f"unknown object {name!r}; known={self.object_names}") from exc
        position, quaternion_xyzw = self.p.getBasePositionAndOrientation(
            body_id,
            physicsClientId=self.client,
        )
        linear_velocity, angular_velocity = self.p.getBaseVelocity(
            body_id,
            physicsClientId=self.client,
        )
        return EntityState(
            name=name,
            pose_wxyz=np.concatenate(
                (
                    np.asarray(position, dtype=np.float64),
                    canonicalize_quat_wxyz(quat_xyzw_to_wxyz(quaternion_xyzw)),
                )
            ),
            linear_velocity=np.asarray(linear_velocity, dtype=np.float64),
            angular_velocity=np.asarray(angular_velocity, dtype=np.float64),
        )

    def observe(self) -> dict[str, Any]:
        return {
            "robots": {name: self.robot_state(name) for name in self.robot_names},
            "objects": {name: self.entity_state(name) for name in self.object_names},
            "physics_step": self.physics_step,
            "control_step": self.control_step,
        }

    def body_name(self, body_id: int) -> str:
        return self._body_name.get(int(body_id), f"body_{body_id}")

    def contacts(self) -> tuple[Contact, ...]:
        records: list[Contact] = []
        for point in self.p.getContactPoints(physicsClientId=self.client):
            body_a, body_b = int(point[1]), int(point[2])
            link_a, link_b = int(point[3]), int(point[4])
            records.append(
                Contact(
                    body_a=self.body_name(body_a),
                    link_a=(
                        self.model.link_name_by_index.get(link_a, f"link_{link_a}")
                        if body_a == self.model.body_id
                        else "base"
                    ),
                    body_b=self.body_name(body_b),
                    link_b=(
                        self.model.link_name_by_index.get(link_b, f"link_{link_b}")
                        if body_b == self.model.body_id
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

    def _camera_parameters(
        self,
        camera: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        if camera == "base_0_rgb":
            return (
                np.asarray(self.config.head_camera_eye, dtype=np.float64),
                np.asarray(self.config.head_camera_target, dtype=np.float64),
                np.asarray(self.config.head_camera_up, dtype=np.float64),
                0.05,
                8.0,
            )
        if camera not in {"right_wrist_0_rgb", "left_wrist_0_rgb"}:
            raise KeyError(f"unknown camera {camera!r}; known={self.CAMERA_NAMES}")
        name = camera.split("_", 1)[0]
        position, quaternion = self.model.link_pose_xyzw(f"{name}_gripper_base")
        rotation = np.asarray(
            self.p.getMatrixFromQuaternion(quaternion),
            dtype=np.float64,
        ).reshape(3, 3)
        eye_local = np.asarray(
            self.config.right_wrist_camera_eye_local_m
            if name == "right"
            else self.config.left_wrist_camera_eye_local_m,
            dtype=np.float64,
        )
        forward_local = np.asarray(
            self.config.right_wrist_camera_forward_local
            if name == "right"
            else self.config.left_wrist_camera_forward_local,
            dtype=np.float64,
        )
        forward_local /= np.linalg.norm(forward_local)
        # Project gripper +Z into the image plane.  This keeps the portrait
        # view upright while remaining exactly orthogonal to the optical axis.
        up_local = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        up_local -= forward_local * float(np.dot(up_local, forward_local))
        up_local /= np.linalg.norm(up_local)
        eye = position + rotation @ eye_local
        forward = rotation @ forward_local
        up = rotation @ up_local
        return (
            eye,
            eye + 0.35 * forward,
            up,
            self.config.wrist_camera_near_m,
            self.config.wrist_camera_far_m,
        )

    def _wrist_remap(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._wrist_fisheye_map is not None:
            return self._wrist_fisheye_map
        width = self.config.wrist_camera_width
        height = self.config.wrist_camera_height
        source_size = self.config.wrist_camera_render_size
        radius = self.config.wrist_camera_circle_radius_ratio * min(width, height)
        center_x = (width - 1.0) / 2.0
        center_y = (height - 1.0) / 2.0
        output_y, output_x = np.mgrid[:height, :width]
        delta_x = (output_x - center_x) / radius
        delta_y = (output_y - center_y) / radius
        normalized_radius = np.sqrt(delta_x * delta_x + delta_y * delta_y)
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
        map_x = source_center + delta_x * scale * source_center
        map_y = source_center + delta_y * scale * source_center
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
    ) -> tuple[np.ndarray, np.ndarray, list[float]]:
        view = self.p.computeViewMatrix(eye.tolist(), target.tolist(), up.tolist())
        projection = self.p.computeProjectionMatrixFOV(
            fov=fov_deg,
            aspect=width / height,
            nearVal=near,
            farVal=far,
        )
        _, _, rgba, depth_buffer, _ = self.p.getCameraImage(
            width,
            height,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=self.p.ER_TINY_RENDERER,
            flags=self.p.ER_NO_SEGMENTATION_MASK,
            shadow=int(self.config.render_shadows),
            lightDirection=self.config.light_direction,
            lightAmbientCoeff=self.config.light_ambient_coeff,
            lightDiffuseCoeff=self.config.light_diffuse_coeff,
            lightSpecularCoeff=self.config.light_specular_coeff,
            physicsClientId=self.client,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        depth_buffer = np.asarray(depth_buffer, dtype=np.float64).reshape(height, width)
        depth_m = (far * near / (far - (far - near) * depth_buffer)).astype(np.float32)
        return rgb, depth_m, view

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
            field_of_view = self.config.camera_fov_deg
            rgb, depth_m, view = self._render_raw(
                width=width,
                height=height,
                eye=eye,
                target=target,
                up=up,
                near=near,
                far=far,
                fov_deg=field_of_view,
            )
            focal = 0.5 * height / math.tan(math.radians(field_of_view) / 2.0)
        else:
            width = self.config.wrist_camera_width
            height = self.config.wrist_camera_height
            source_size = self.config.wrist_camera_render_size
            field_of_view = self.config.wrist_camera_fov_deg
            source_rgb, source_depth, view = self._render_raw(
                width=source_size,
                height=source_size,
                eye=eye,
                target=target,
                up=up,
                near=near,
                far=far,
                fov_deg=field_of_view,
            )
            map_x, map_y, valid = self._wrist_remap()
            rgb = np.clip(
                np.rint(_bilinear_sample(source_rgb.astype(np.float32), map_x, map_y)),
                0,
                255,
            ).astype(np.uint8)
            depth_m = _bilinear_sample(source_depth, map_x, map_y).astype(np.float32)
            rgb[~valid] = 0
            depth_m[~valid] = far
            radius = self.config.wrist_camera_circle_radius_ratio * min(width, height)
            focal = radius / (math.radians(field_of_view) / 2.0)
        intrinsics = np.asarray(
            (
                (focal, 0.0, (width - 1.0) / 2.0),
                (0.0, focal, (height - 1.0) / 2.0),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        view_matrix = np.asarray(view, dtype=np.float64).reshape(4, 4, order="F")
        return CameraFrame(
            name=camera,
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intrinsics,
            extrinsics_world_from_camera=np.linalg.inv(view_matrix),
            physics_step=self.physics_step,
            control_step=self.control_step,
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
        if self.p.isConnected(self.client):
            self.p.disconnect(physicsClientId=self.client)

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["DualFlexivWorld", "FlexivBoxObjectSpec"]
