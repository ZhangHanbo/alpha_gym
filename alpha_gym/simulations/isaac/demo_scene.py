"""Isaac Sim 5.1 APIs, loaded only after SimulationApp exists.

Based on the official Adding a Manipulator Robot and Camera Sensors workflows.
Validated on native Windows Isaac 5.1; the remote probe is the acceptance gate.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .contract import DUAL_ROBOTS, FINGER_NAMES, HEIGHT, HOME, JOINT_NAMES, PHYSICS_DT, WIDTH, camera_arrays


class FrankaScene:
    def __init__(self, *, isaac_version: str, dual: bool = False) -> None:
        # Importing these before SimulationApp is unsupported by Isaac.
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
        from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.robot.manipulators.examples.franka import Franka
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdLux

        class CaptureCamera(Camera):
            """Count actual NEW_FRAME callbacks, including when simulation time is stationary.

            The pinned 5.1 Camera uses this callback to refresh all attached annotators.
            A local render-call counter would not prove that a sensor frame arrived.
            """

            generation = 0

            def _data_acquisition_callback(self, event: Any) -> None:
                product, *_ = self._sdg_interface.parse_rendered_simulation_event(
                    event.payload["product_path_handle"], event.payload["results"]
                )
                if product != self._render_product_path:
                    return
                super()._data_acquisition_callback(event)
                if self.get_current_frame().get("rgb") is not None:
                    self.generation += 1

        self.isaac_version = isaac_version
        self.robot_names = DUAL_ROBOTS if dual else ("franka",)
        self.width, self.height = (800, 600) if dual else (WIDTH, HEIGHT)
        self.cube_offset = np.array([0, 0, 0.5 if dual else 0])
        self.action_type = ArticulationAction
        self.world = World(
            physics_dt=PHYSICS_DT,
            rendering_dt=1 / 20,
            stage_units_in_meters=1.0,
            backend="numpy",
            device="cpu",
        )
        physics = self.world.get_physics_context()
        physics.enable_gpu_dynamics(False)
        physics.set_broadphase_type("MBP")
        if physics.device != "cpu" or physics.use_gpu_sim:
            raise RuntimeError("diagnostic scene requires CPU PhysX")
        self.world.scene.add_default_ground_plane()
        light = UsdLux.DomeLight.Define(self.world.stage, "/World/Light")
        light.CreateIntensityAttr(1000.0)
        if dual:
            self.world.scene.add(
                FixedCuboid(
                    prim_path="/World/Table",
                    name="table",
                    position=np.array([0.35, 0, 0.25]),
                    scale=np.array([1.65, 2.0, 0.5]),
                    size=1.0,
                    color=np.array([0.24, 0.28, 0.33]),
                )
            )
        self.robots = {}
        for i, name in enumerate(self.robot_names):
            self.robots[name] = self.world.scene.add(
                Franka(
                    prim_path=f"/World/{name}",
                    name=name,
                    end_effector_prim_name="panda_hand",
                    position=np.array([0, (-0.48 if i == 0 else 0.48) if dual else 0, 0.5 if dual else 0]),
                    gripper_open_position=np.array([0.04, 0.04]),
                    gripper_closed_position=np.zeros(2),
                )
            )
        self.robot = self.robots[self.robot_names[0]]
        self.cube = self.world.scene.add(
            DynamicCuboid(
                prim_path="/World/Cube",
                name="cube",
                position=np.array([0.3, 0.3, 0.3]) + self.cube_offset,
                scale=np.full(3, 0.0515),
                size=1.0,
                color=np.array([0.0, 0.0, 1.0]),
                mass=0.1,
            )
        )
        self.camera = CaptureCamera(
            prim_path="/World/Camera",
            name="camera",
            resolution=(self.width, self.height),
            frequency=-1,
            position=np.array([1.2, 1.2, 0.9]),
            orientation=euler_angles_to_quats(np.array([0.0, 30.0, 225.0]), degrees=True),
        )
        if dual:
            eye, target = Gf.Vec3d(2.35, 2.2, 1.9), Gf.Vec3d(0.3, 0, 0.9)
            rotation = (
                Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
            )
            self.camera.set_world_pose(
                position=np.array(eye),
                orientation=np.r_[rotation.GetReal(), np.array(rotation.GetImaginary())],
                camera_axes="usd",
            )
            # Camera setters use stage units (metres here), not millimetres.
            self.camera.set_horizontal_aperture(0.036)
            self.camera.set_focal_length(0.035)
        self.world.reset()
        self.arm_indices = np.array([self.robot.get_dof_index(n) for n in JOINT_NAMES])
        self.finger_indices = np.array([self.robot.get_dof_index(n) for n in FINGER_NAMES])
        limits, velocities = [], []
        for robot in self.robots.values():
            if [robot.get_dof_index(n) for n in JOINT_NAMES] != self.arm_indices.tolist() or [
                robot.get_dof_index(n) for n in FINGER_NAMES
            ] != self.finger_indices.tolist():
                raise RuntimeError("Franka assets have inconsistent joint order")
            properties = robot.dof_properties
            limits.append(
                np.column_stack((properties["lower"], properties["upper"]))[self.arm_indices].copy()
            )
            velocities.append(properties["maxVelocity"][self.arm_indices].copy())
        self.joint_limits = np.stack(limits) if dual else limits[0]
        self.max_velocities = np.stack(velocities) if dual else velocities[0]
        self.camera.initialize()
        self.camera.add_distance_to_image_plane_to_frame()
        self.closed = False

    def clock(self) -> tuple[int, float]:
        # Engine counters, not a synthetic count incremented when an RPC returns.
        return int(self.world.current_time_step_index), float(self.world.current_time)

    def reset(self, position: np.ndarray) -> None:
        before = self.clock()
        self.world.reset(soft=True)
        for robot in self.robots.values():
            robot.set_joint_positions(HOME, joint_indices=self.arm_indices)
            robot.set_joint_positions(np.full(2, 0.04), joint_indices=self.finger_indices)
            robot.set_joint_velocities(np.zeros(robot.num_dof))
        self.cube.set_world_pose(
            position=position + self.cube_offset, orientation=np.array([1.0, 0.0, 0.0, 0.0])
        )
        self.cube.set_linear_velocity(np.zeros(3))
        self.cube.set_angular_velocity(np.zeros(3))
        self.apply(np.tile(HOME, (len(self.robots), 1)), np.full(len(self.robots), 0.08))
        if self.clock() != before:
            raise RuntimeError("soft reset unexpectedly advanced the physics clock")

    def apply(
        self,
        joint_positions: np.ndarray,
        width: float | np.ndarray,
        forces: np.ndarray | None = None,
    ) -> None:
        targets = np.asarray(joint_positions).reshape(len(self.robots), 7)
        widths = np.asarray(width).reshape(len(self.robots))
        for i, robot in enumerate(self.robots.values()):
            if forces is not None:
                robot.get_articulation_controller().set_max_efforts(
                    np.full(2, forces[i]), joint_indices=self.finger_indices
                )
            robot.apply_action(
                self.action_type(
                    joint_positions=np.r_[targets[i], widths[i] / 2, widths[i] / 2],
                    joint_indices=np.r_[self.arm_indices, self.finger_indices],
                )
            )

    def actuator_properties(self) -> dict:
        """Read loaded asset/PhysX actuator settings, rather than assumed defaults."""
        return {
            name: {
                "stiffness": np.asarray(robot.get_articulation_controller().get_gains()[0]).copy(),
                "damping": np.asarray(robot.get_articulation_controller().get_gains()[1]).copy(),
                "max_efforts": np.asarray(robot.get_articulation_controller().get_max_efforts()).copy(),
                "dof_names": tuple(robot.dof_names),
            }
            for name, robot in self.robots.items()
        }

    def command_readback(self) -> dict:
        targets, efforts = [], []
        for robot in self.robots.values():
            action = robot.get_applied_action()
            targets.append(np.asarray(action.joint_positions).copy())
            efforts.append(
                np.asarray(robot.get_articulation_controller().get_max_efforts())[self.finger_indices].copy()
            )
        return {"joint_targets": np.stack(targets), "finger_force_limits_n": np.stack(efforts)}

    def step(self) -> None:
        self.world.step(render=False, update_fabric=True)

    def state(self) -> dict[str, Any]:
        robots = {}
        for name, robot in self.robots.items():
            qpos = np.asarray(robot.get_joint_positions())
            qvel = np.asarray(robot.get_joint_velocities())
            position, orientation = robot.end_effector.get_world_pose()
            robots[name] = {
                "qpos": qpos[self.arm_indices].copy(),
                "qvel": qvel[self.arm_indices].copy(),
                "ee_pose_wxyz": np.r_[position, orientation],
                "gripper_width_m": max(0.0, float(np.sum(qpos[self.finger_indices]))),
            }
        cube_position, cube_orientation = self.cube.get_world_pose()
        return {
            "robots": robots,
            "cube": {
                "pose_wxyz": np.r_[cube_position, cube_orientation],
                "linear_velocity": np.asarray(self.cube.get_linear_velocity()).copy(),
                "angular_velocity": np.asarray(self.cube.get_angular_velocity()).copy(),
            },
        }

    def idle(self) -> None:
        before = self.clock()
        # In 5.1 this method disables /app/player/playSimulations around app.update().
        self.world.render()
        if self.clock() != before:
            raise RuntimeError("Kit render/update advanced physics")

    def capture(self) -> dict[str, Any]:
        before = self.clock()
        first = self.camera.generation
        error: Exception | None = None
        for _ in range(16):
            self.idle()
            # Flush pending render products and require real sensor callbacks after the request.
            if self.camera.generation - first < 3:
                continue
            try:
                captured = self.camera.get_current_frame(clone=True)
                rgb, depth = camera_arrays(captured, before[1], width=self.width, height=self.height)
            except RuntimeError as exc:
                error = exc
                continue
            print(
                json.dumps(
                    {
                        "camera_capture": {
                            "sensor_time": float(captured["rendering_time"]),
                            "engine_time": before[1],
                            "physics_step": before[0],
                            "callbacks_after_request": self.camera.generation - first,
                        }
                    }
                ),
                flush=True,
            )
            return {
                "rgb": rgb,
                "depth_m": depth,
                "intrinsics": np.asarray(self.camera.get_intrinsics_matrix()).copy(),
                "extrinsics_world_from_camera": np.linalg.inv(self.camera.get_view_matrix_ros()),
            }
        raise RuntimeError(f"no fresh synchronized RGB-D frame after 16 renders: {error}")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.world.stop()
            # SimulationApp lifetime is owned by serve.py; no recreation on Reset.
