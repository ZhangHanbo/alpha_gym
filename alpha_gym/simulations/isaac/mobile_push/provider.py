"""Expose the archived MobilePush scene through the existing RemoteSim v1 provider API."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.remote.codec import Record

from ..autolife import (
    ACTION_CONTRACT,
    ACTION_DIM,
    BASE_LINK,
    DOF_NAMES,
    JOINT_COUNT,
    POSITION_UNITS,
    ROBOT_NAME,
    VELOCITY_UNITS,
    WRISTS,
    add_original_robot,
    apply_autolife_motion_drives,
    apply_targets,
    read_limits,
    read_robot_state,
    read_targets,
    restore_robot,
    robot_snapshot,
    validate_action,
)
from ..omnigibson_scene import OmniGibsonScene
from .camera import MobilePushFrameUnavailable
from .contract import BACKEND, DEFAULT_CAMERA, DIAGNOSTIC_HORIZON, TASK_ID
from .reset_audit import audit_reset
from .rooms import rooms_scene_config
from .runtime_tasks import ArchivedTask

_WXYZ = [0, 1, 2, 6, 3, 4, 5]


class MobilePushProvider:
    """One Autolife scene and a synchronous native control tick per remote step."""

    def __init__(
        self,
        scene: OmniGibsonScene,
        task: ArchivedTask,
        *,
        horizon: int = DIAGNOSTIC_HORIZON,
        camera: bool = False,
        topdown: bool = False,
        configure_drives: Callable[[Any, Any, Path, str], dict] = apply_autolife_motion_drives,
    ) -> None:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("MobilePush horizon must be a positive integer")
        if tuple(task.robot_state["dof_names"]) != DOF_NAMES:
            raise ValueError("MobilePush archive does not match the v1 Autolife DOF order")
        self.scene, self.task, self.horizon = scene, task, horizon
        self.instance_id = task.spec.task_group_id
        self.archive_sha256 = task.file_hashes[str(task.archive_root / "manifest.json")]
        self.checksums_sha256 = task.file_hashes[str(task.archive_root / "checksums.json")]
        self.camera_enabled = camera or topdown
        self.camera_name = "topdown_rgb" if topdown else DEFAULT_CAMERA
        self.camera: Any = None
        self.control_step = 0
        self._closed = False
        self._reset_count = 0
        self._ready = False
        self._configure_drives = configure_drives
        archived_objects = task.initial_scene["state"]["registry"]["object_registry"]
        self._entity_names = tuple(archived_objects)
        self._observed_velocity_fields = {
            name: {key for key in ("lin_vel", "ang_vel") if key in item["root_link"]}
            for name, item in archived_objects.items()
        }
        self._checked_objects = tuple(task.metadata["goal_checked_objects"])
        # Start Kit and load the frozen scene before advertising real simulator timing.
        task.assert_files_unchanged()
        try:
            self._load_scene()
            self.physics_dt, self.control_dt, self.substeps_per_control = scene.timing()
            self._origin_physics_step, self._origin_time = scene.clock()
        except Exception:
            scene.close()
            raise

    def _load_scene(self) -> None:
        task = self.task
        config = rooms_scene_config(
            task.spec.scene_model, list(task.spec.room_instances), str(task.spec.initial_state_path)
        )
        self.scene.load_scene(config)
        try:
            saved = task.effective_robot_state
            self.articulation = add_original_robot(
                self.scene.og, task.robot_asset, saved["root_prim_path"], saved["asset_root_pose"]
            )
        except Exception:
            self.scene.close()
            raise

    def describe(self) -> dict[str, Any]:
        cameras = {}
        if self.camera_enabled:
            from .camera import CAMERA_HEIGHT, CAMERA_WIDTH

            cameras[self.camera_name] = {
                "width": CAMERA_WIDTH,
                "height": CAMERA_HEIGHT,
                "rgb_dtype": "uint8",
                "depth_dtype": None,
                "axes": "opencv",
            }
        return {
            "scene": TASK_ID,
            "backend": BACKEND,
            "instance_id": self.instance_id,
            "scene_model": self.task.spec.scene_model,
            "room_instances": self.task.spec.room_instances,
            "archive_sha256": self.archive_sha256,
            "checksums_sha256": self.checksums_sha256,
            "evaluation_ready": self.task.metadata["evaluation_ready"],
            "robot_names": (ROBOT_NAME,),
            "entity_names": self._entity_names,
            "joint_names": {ROBOT_NAME: DOF_NAMES},
            "base_link": BASE_LINK,
            "wrist_links": dict(WRISTS),
            "gripper_width_reference": "right finger link origin separation",
            "action": {
                "contract": ACTION_CONTRACT,
                "frame": "joint",
                "dim": ACTION_DIM,
                "position_slice": (0, JOINT_COUNT),
                "velocity_slice": (JOINT_COUNT, ACTION_DIM),
                "position_units": POSITION_UNITS,
                "velocity_units": VELOCITY_UNITS,
            },
            "state_units": {"position": "m", "quaternion": "wxyz", "joint_positions": POSITION_UNITS},
            "control_dt": self.control_dt,
            "physics_dt": self.physics_dt,
            "substeps_per_control": self.substeps_per_control,
            "horizon": self.horizon,
            "cameras": cameras,
            "capabilities": {
                "contacts": "unsupported",
                "snapshot": False,
                "realtime": False,
                "task_reward": False,
                "actual_command_readback": True,
            },
        }

    def _states(self, state: dict | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if state is None:
            state = self.scene.snapshot()
        objects = state["registry"]["object_registry"]
        if set(objects) != set(self._entity_names):
            raise RuntimeError("Live object registry differs from the frozen MobilePush scene")
        robot_fields, base_pose, wrists = read_robot_state(self.articulation)
        robot = Record("RobotState", robot_fields)
        entities = {}
        for name, obj in objects.items():
            root = obj["root_link"]
            if not self._observed_velocity_fields[name].issubset(root):
                raise RuntimeError(f"Missing native root velocity for {name}")
            entities[name] = Record(
                "EntityState",
                {
                    "name": name,
                    "pose_wxyz": np.asarray([*root["pos"], *root["ori"]], dtype=np.float64)[_WXYZ],
                    # OmniGibson's fixed/kinematic root snapshots do not carry velocities.
                    "linear_velocity": np.asarray(root.get("lin_vel", (0.0, 0.0, 0.0)), dtype=np.float64),
                    "angular_velocity": np.asarray(root.get("ang_vel", (0.0, 0.0, 0.0)), dtype=np.float64),
                },
            )
        # Keep the original XYZW native state for the shared MobilePush evaluator.
        evaluation_states = {
            name: {
                key: objects[name][key]
                for key in ("root_link", "joint_pos", "joint_vel")
                if key in objects[name]
            }
            for name in self._checked_objects
        }
        control, physics, elapsed = self.clock()
        observation = {
            "instance_id": self.instance_id,
            "archive_sha256": self.archive_sha256,
            "observation_mode": "diagnostic_oracle_state",
            "sim_time_s": elapsed,
            "control_step": control,
            "physics_step": physics,
            "robot": robot,
            "qpos": robot.fields["qpos"],
            "qvel": robot.fields["qvel"],
            "entities": entities,
            "base_pose_wxyz": base_pose,
            "wrist_poses_wxyz": wrists,
            "evaluation_state": {"registry": {"object_registry": evaluation_states}},
            "executed_action": read_targets(self.articulation),
        }
        return observation, {"robots": {ROBOT_NAME: robot}, "entities": entities, "contacts": None}

    def reset(self, seed: int) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("MobilePush provider is closed")
        if type(seed) is not int or seed < 0:
            raise ValueError("The transport seed must be a nonnegative integer")
        self._ready = False
        self.task.assert_files_unchanged()
        if self._reset_count:
            self._close_camera()
            self._load_scene()
        if self.scene.timing() != (self.physics_dt, self.control_dt, self.substeps_per_control):
            raise RuntimeError("Native MobilePush timing changed between resets")
        before = self.scene.clock()
        saved = self.task.effective_robot_state
        initial_state = self.task.initial_scene["state"]
        with self.scene.playing():
            self.scene.restore_scene(initial_state)
            restore_robot(self.scene.og, self.articulation, saved)
            self.scene.sim.sync_physx_to_fabric()
            self.scene.restore_sleep_state(initial_state)
        root_prim_path = saved["root_prim_path"]
        robot = robot_snapshot(self.scene.og, self.articulation, self.task.robot_asset, root_prim_path)
        state = self.scene.snapshot()
        report = audit_reset(self.task, state, robot)
        report.update(
            reset_index=self._reset_count + 1, task_group_id=self.instance_id, source_files_unchanged=True
        )
        drive_profile = self._configure_drives(
            self.scene.og, self.articulation, self.task.paths.paths["autolife_sim_root"], root_prim_path
        )
        self._position_limits, self._velocity_limits = read_limits(self.articulation)
        if self.camera_enabled:
            from .camera import MobilePushCamera

            self.camera = MobilePushCamera(
                self.scene,
                robot["asset_root_pose"]["position_world_m"],
                topdown=self.camera_name == "topdown_rgb",
            )
        if self.scene.clock() != before:
            raise RuntimeError("Restoring the frozen MobilePush snapshot advanced physics")
        self.task.assert_files_unchanged()
        self._origin_physics_step, self._origin_time = before
        self.control_step = 0
        self._reset_count += 1
        observation, states = self._states(state)
        observation.update(
            reset_audit=report,
            seed_modifies_layout=False,
            drive_profile=deepcopy(drive_profile),
            action_limits={
                "position": self._position_limits.copy(),
                "velocity_abs": [
                    float(value) if np.isfinite(value) else None for value in self._velocity_limits
                ],
            },
        )
        self._ready = True
        return {"observation": observation, **states}

    def validate_action(self, values: np.ndarray, contract: str, frame: str) -> None:
        if not self._ready:
            raise ValueError("Reset the MobilePush environment before sending a command")
        validate_action(values, contract, frame, self._position_limits, self._velocity_limits)

    def step(self, values: np.ndarray, contract: str, frame: str) -> dict[str, Any]:
        self.validate_action(values, contract, frame)
        if self.control_step >= self.horizon:
            raise ValueError("MobilePush episode finished; reset required")
        values = np.asarray(values, dtype=np.float64)
        self._ready = False
        self.scene.step(lambda: apply_targets(self.articulation, values))

        self.control_step += 1
        observation, states = self._states()
        executed_action = observation["executed_action"]
        if not np.allclose(executed_action, values, rtol=1e-7, atol=1e-7):
            raise RuntimeError("Native Autolife targets differ from the requested command")
        result = Record(
            "StepResult",
            {
                "observation": observation,
                "reward": 0.0,
                "terminated": False,
                "truncated": self.control_step == self.horizon,
                "info": {
                    "instance_id": self.instance_id,
                    "task_success": None,
                    "executed_action": executed_action.copy(),
                    "executed_action_contract": ACTION_CONTRACT,
                },
            },
        )
        self._ready = True
        return {"result": result, **states}

    def clock(self) -> tuple[int, int, float]:
        physics_step, time = self.scene.clock()
        return self.control_step, physics_step - self._origin_physics_step, time - self._origin_time

    def render(self, camera: str) -> Record:
        if camera != self.camera_name or self.camera is None:
            raise ValueError("MobilePush RGB camera is unavailable; launch with --camera or --topdown-camera")
        before = self.clock()
        try:
            try:
                frame = self.camera.capture(self.scene.clock()[1])
            finally:
                if self.clock() != before:
                    raise RuntimeError("MobilePush camera rendering advanced physics")
        except MobilePushFrameUnavailable as error:
            import grpc

            from alpha_gym.remote.server import Rejected

            raise Rejected(grpc.StatusCode.UNAVAILABLE, f"CAMERA_FRAME_UNAVAILABLE: {error}") from error
        return Record(
            "CameraFrame", {"name": camera, **frame, "control_step": before[0], "physics_step": before[1]}
        )

    def _close_camera(self) -> None:
        if self.camera is not None:
            self.camera.close()
            self.camera = None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ready = False
            try:
                self._close_camera()
            finally:
                self.scene.close()
