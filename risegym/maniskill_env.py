"""
ManiSkill robot environment using velocity-based MPC control.

This module provides a clean robot interface over ManiSkill simulation,
exposing only observation, state, command, and trajectory APIs.
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from mani_skill.sensors.camera import Camera
from mani_skill.utils.registration import make as make_maniskill_env
from mani_skill.utils.structs.types import GPUMemoryConfig, SceneConfig, SimConfig

from risegym.base import RobotEnv

log = logging.getLogger(__name__)


def _make_maniskill_env(env_id: str, max_episode_steps: Optional[int], **kwargs):
    if max_episode_steps == -1:
        # ManiSkill's Gym registrations add a separate TimeLimit wrapper.
        return make_maniskill_env(env_id, **kwargs)
    return gym.make(env_id, max_episode_steps=max_episode_steps, **kwargs)


class ManiSkillEnv(RobotEnv):
    """
    Velocity-control ManiSkill Fetch environment using a simple one-step MPC.

    Runs a background control loop that converts waypoint queues into
    velocity commands sent to ManiSkill's ``pd_joint_vel`` control mode.
    Pass ``auto_step=False`` to advance the simulation directly with ``step``.
    """

    def __init__(
        self,
        env_id: str,
        robot_uids: str = "fetch",
        obs_mode: str = "rgb+depth+state+segmentation",
        control_mode: str = "pd_joint_vel",
        render_mode: Optional[str] = "rgb_array",
        camera_width: int = 640,
        camera_height: int = 480,
        *,
        auto_step: bool = True,
        reconfiguration_freq: Optional[int] = None,
        build_config_idxs: Optional[int] = None,
        render_shader_pack: Optional[str] = None,
        max_episode_steps: Optional[int] = None,
    ):
        self.control_mode = control_mode
        scene_options = {}
        if reconfiguration_freq is not None:
            scene_options["reconfiguration_freq"] = reconfiguration_freq
        if build_config_idxs is not None:
            scene_options["build_config_idxs"] = build_config_idxs
        if render_shader_pack is not None:
            scene_options["human_render_camera_configs"] = {"shader_pack": render_shader_pack}
        self.env = _make_maniskill_env(
            env_id,
            max_episode_steps=max_episode_steps,
            robot_uids=robot_uids,
            obs_mode=obs_mode,
            control_mode=control_mode,
            render_mode=render_mode,
            sensor_configs={"width": camera_width, "height": camera_height},
            sim_config=SimConfig(
                gpu_memory_config=GPUMemoryConfig(
                    found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**18
                ),
                scene_config=SceneConfig(contact_offset=0.001),
            ),
            **scene_options,
        )
        self.agent = self.env.unwrapped.agent
        obs, _ = self.env.reset()
        self.obs = obs

        # Build action slices in Fetch controller order: arm, gripper, body, base
        self.action_slices: Dict[str, slice] = {}
        current_index = 0
        for name in ["arm", "gripper", "body", "base"]:
            controller = self.agent.controller.controllers.get(name)
            if controller is None:
                continue
            action_dim = controller.action_space.shape[0]
            self.action_slices[name] = slice(current_index, current_index + action_dim)
            current_index += action_dim

        # Draw an initial frame if using a human viewer
        if getattr(self.env, "render_mode", None) == "human":
            self.env.render()

        # Background stepping thread state
        self._overlay_once: Dict[str, np.ndarray] = {}
        self._overlay_persistent: Dict[str, np.ndarray] = {}
        self._last_step: Tuple[Any, float, bool, bool, Dict[str, Any]] = (
            self.obs, 0.0, False, False, {},
        )
        self._lock = threading.RLock()
        self._env_lock = threading.RLock()
        self._running = auto_step
        self._tick_hz = 30.0

        # Waypoint stream: merged whole-body waypoints [x, y, th, torso, 7 arm]
        self._merged_traj: List[np.ndarray] = []
        self._last_waypoint_idx: int = 0

        # Velocity limits
        self._v_limits = {
            "v_max": 5.0,
            "w_max": 5.0,
            "joint_vel_max": np.array(
                [2.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0], dtype=np.float32
            ),
        }

        # Simple MPC parameters
        self._mpc = {
            "N": 100,
            "dt": 0.5,
            "Q": np.array([20.0, 20.0, 15.0] + [12.0] * 8, dtype=np.float32),
            "R": np.array([0.5, 0.8] + [1.0] * 8, dtype=np.float32),
            "gain": 2.5,
        }

        # Gaze (head pan/tilt) absolute target and PD follower
        self._body_abs_target: np.ndarray = np.array(
            [np.nan, np.nan, np.nan], dtype=np.float32
        )
        self._gaze_pd = {
            "kp_pan": 3.0,
            "kp_tilt": 3.0,
            "kp_torso": 10.0,
            "max_pan_vel": 2.0,
            "max_tilt_vel": 2.0,
            "max_torso_vel": float(self._v_limits["joint_vel_max"][0]),
        }

        # Gripper target: 0.0 = closed, 1.0 = open
        self._gripper_target: float = 0.0

        # Map qpos base to world by initial offset
        self._qpos_base_indices: Optional[Tuple[int, int, int]] = None
        self._qpos_base_offset: np.ndarray = np.zeros(3, dtype=np.float32)
        self._init_qpos_world_offset()

        self._bg_thread: Optional[threading.Thread] = None
        if auto_step:
            self._bg_thread = threading.Thread(target=self._background_loop, daemon=True)
            self._bg_thread.start()

    # ── Lifecycle ────────────────────────────────────────────────────────

    def close(self):
        self._running = False
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=1.0)
        self.env.close()

    def reset(self, seed=None):
        with self._env_lock:
            obs, info = self.env.reset(seed=seed)
        with self._lock:
            self.obs = obs
            self._overlay_once.clear()
            self._overlay_persistent.clear()
            self._last_step = (obs, 0.0, False, False, {})
            self._merged_traj.clear()
            self._last_waypoint_idx = 0
            self._init_qpos_world_offset()
            self._body_abs_target[:] = np.nan
            # Reset gripper target to current position
            fingers = self.get_joint_positions(
                ["r_gripper_finger_joint", "l_gripper_finger_joint"]
            )
            current_opening = sum(fingers) / 2.0
            self._gripper_target = current_opening / 0.05
        return obs, info

    def step(self, action: np.ndarray):
        """Advance the simulator once when constructed with auto_step=False."""
        if self._bg_thread is not None:
            raise RuntimeError("Disable background stepping to call step directly.")
        return self._step_simulation(action)

    def _step_simulation(self, action: np.ndarray):
        with self._env_lock:
            obs, reward, terminated, truncated, info = self.env.step(action)
        result = (obs, float(reward), bool(terminated), bool(truncated), info)
        with self._lock:
            self.obs = obs
            self._last_step = result
        return result

    # ── Background control loop ──────────────────────────────────────────

    def _background_loop(self):
        zero_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        while self._running:
            action = zero_action.copy()

            # Compute whole-body velocity command via MPC if waypoints exist
            u_cmd = None
            with self._lock:
                if len(self._merged_traj) > 0:
                    x_state = self._get_current_whole_body_state()
                    idx = self._find_nearest_waypoint_index(x_state)
                    self._last_waypoint_idx = idx
                    ref_seq = self._construct_reference(idx, x_state)
                    k = min(2, int(self._mpc["N"]))
                    x_ref = ref_seq[:, k]
                    u_cmd = self._solve_one_step_mpc(x_state, x_ref)

            mpc_torso_vel = None

            if u_cmd is None:
                if "base" in self.action_slices:
                    sl = self.action_slices["base"]
                    if "base" in self._overlay_persistent:
                        action[sl] = self._overlay_persistent["base"].astype(np.float32)
                    else:
                        action[sl] = np.zeros((sl.stop - sl.start,), dtype=np.float32)
            else:
                v = float(u_cmd[0])
                w = float(u_cmd[1])
                mpc_torso_vel = float(u_cmd[2])
                arm_vels = np.array(u_cmd[3:], dtype=np.float32)

                if "base" in self.action_slices:
                    sl = self.action_slices["base"]
                    action[sl] = np.array([v, w], dtype=np.float32)

                if "arm" in self.action_slices:
                    sl = self.action_slices["arm"]
                    out = np.zeros((sl.stop - sl.start,), dtype=np.float32)
                    out[: min(len(out), 7)] = arm_vels[: min(len(out), 7)]
                    action[sl] = out

            # Body (head pan/tilt + torso) PD controller
            if "body" in self.action_slices:
                sl = self.action_slices["body"]
                with self._lock:
                    if "body" in self._overlay_once:
                        incoming = np.array(
                            self._overlay_once.pop("body"), dtype=np.float32
                        )
                        mask = ~np.isnan(incoming)
                        self._body_abs_target[mask] = incoming[mask]

                current_pan, current_tilt, current_torso = self.get_joint_positions(
                    self.agent.body_joint_names
                )

                targ_pan, targ_tilt, targ_torso = [
                    float(v) for v in self._body_abs_target.tolist()
                ]

                gp = self._gaze_pd
                targ_pan_safe = float(
                    np.where(np.isnan(targ_pan), float(current_pan), float(targ_pan))
                )
                targ_tilt_safe = float(
                    np.where(np.isnan(targ_tilt), float(current_tilt), float(targ_tilt))
                )
                pan_err = float(targ_pan_safe - float(current_pan))
                tilt_err = float(targ_tilt_safe - float(current_tilt))
                pan_vel = float(
                    np.clip(gp["kp_pan"] * pan_err, -gp["max_pan_vel"], gp["max_pan_vel"])
                )
                tilt_vel = float(
                    np.clip(gp["kp_tilt"] * tilt_err, -gp["max_tilt_vel"], gp["max_tilt_vel"])
                )

                targ_torso_safe = float(
                    np.where(np.isnan(targ_torso), float(current_torso), float(targ_torso))
                )
                torso_err = float(targ_torso_safe - float(current_torso))
                torso_vel = float(
                    np.clip(
                        gp["kp_torso"] * torso_err,
                        -gp["max_torso_vel"],
                        gp["max_torso_vel"],
                    )
                )

                if mpc_torso_vel is not None:
                    torso_vel = mpc_torso_vel

                action[sl] = np.array([pan_vel, tilt_vel, torso_vel], dtype=np.float32)

            # Gripper: position control mapped to [-1, 1]
            if "gripper" in self.action_slices:
                sl = self.action_slices["gripper"]
                gripper_action = 2.0 * self._gripper_target - 1.0
                action[sl] = np.array([gripper_action], dtype=np.float32)

            # Apply remaining one-shot overlays
            with self._lock:
                for name, value in self._overlay_once.items():
                    sl = self.action_slices.get(name)
                    if sl is not None:
                        action[sl] = value
                self._overlay_once.clear()

            action = np.nan_to_num(action, nan=0.0)
            self._step_simulation(action)

            if getattr(self.env, "render_mode", None) == "human" and self._running:
                with self._env_lock:
                    self.env.render()
            time.sleep(1.0 / self._tick_hz)

    # ── Observation / State ──────────────────────────────────────────────

    @staticmethod
    def _joint_observation(obs: Dict[str, Any]) -> np.ndarray:
        qpos = obs["state"] if "state" in obs else obs["agent"]["qpos"]
        if isinstance(qpos, torch.Tensor):
            qpos = qpos.detach().cpu().numpy()
        return qpos[0] if qpos.ndim == 2 else qpos

    def _get_head_camera(self) -> Camera:
        sensors = self.env.unwrapped._sensors
        camera = sensors.get("fetch_head")
        if camera is None or not isinstance(camera, Camera):
            raise RuntimeError(
                "Could not find 'fetch_head' camera sensor on the environment."
            )
        return camera

    def get_joint_states(self) -> Tuple[List[str], List[float]]:
        with self._lock:
            qpos = self._joint_observation(self.obs)
        with self._env_lock:
            joint_names = [j.name for j in self.agent.robot.active_joints]
        return joint_names, qpos.tolist()

    def get_rgb(self) -> np.ndarray:
        with self._lock:
            rgb = self.obs["sensor_data"]["fetch_head"]["rgb"]
            if isinstance(rgb, torch.Tensor):
                rgb = rgb.detach().cpu().numpy()
            return rgb[0]

    def get_depth(self) -> np.ndarray:
        with self._lock:
            depth = self.obs["sensor_data"]["fetch_head"]["depth"]
            if isinstance(depth, torch.Tensor):
                depth = depth.detach().cpu().numpy()
            depth_mm = depth[0, ..., 0]
            return depth_mm.astype(np.float32) / 1000.0

    def get_camera_intrinsics(self) -> np.ndarray:
        with self._env_lock:
            camera = self._get_head_camera()
            K = np.array(camera.get_params()["intrinsic_cv"])
            if K.ndim == 3:
                return K[0]
            return K

    def get_base_pose(
        self, world_frame: str = "map", robot_base_frame: str = "base_link"
    ) -> Tuple[float, float, float]:
        with self._lock:
            qpos = self._joint_observation(self.obs)
            ix, iy, ith = self._qpos_base_indices
            qx = float(qpos[ix])
            qy = float(qpos[iy])
            qth = float(qpos[ith])
            dx, dy, dth = [float(v) for v in self._qpos_base_offset]
            th = float(np.arctan2(np.sin(qth + dth), np.cos(qth + dth)))
            x = qx + dx
            y = qy + dy
            return (x, y, th)

    def get_camera_pose(
        self, camera_frame: str = "head_camera_rgb_optical_frame"
    ) -> np.ndarray:
        with self._env_lock:
            camera = self._get_head_camera()
            pose = camera.pose.to_transformation_matrix()
            return pose

    def get_base_from_joint_dict(
        self, joint_dict: Dict[str, float]
    ) -> Tuple[float, float, float]:
        base_joint_names = self.agent.base_joint_names
        base_x = joint_dict[base_joint_names[0]]
        base_y = joint_dict[base_joint_names[1]]
        base_theta = joint_dict[base_joint_names[2]]

        if hasattr(self, "_qpos_base_offset"):
            offset = self._qpos_base_offset
            base_x += offset[0]
            base_y += offset[1]
            base_theta += offset[2]
        return (base_x, base_y, base_theta)

    def get_sensor_snapshot(self) -> Optional[Dict[str, Any]]:
        """Atomically get sensor data from a single observation."""
        with self._lock:
            obs_snapshot = self.obs

            depth_data = obs_snapshot["sensor_data"]["fetch_head"]["depth"]
            if isinstance(depth_data, torch.Tensor):
                depth_data = depth_data.detach().cpu().numpy()
            depth = depth_data[0, ..., 0].astype(np.float32) / 1000.0

            rgb_data = obs_snapshot["sensor_data"]["fetch_head"]["rgb"]
            if isinstance(rgb_data, torch.Tensor):
                rgb_data = rgb_data.detach().cpu().numpy()
            rgb = rgb_data[0]

            qpos = self._joint_observation(obs_snapshot)

            segmentation_data = obs_snapshot["sensor_data"]["fetch_head"]["segmentation"]
            if isinstance(segmentation_data, torch.Tensor):
                segmentation_data = segmentation_data.detach().cpu().numpy()
            segmentation = segmentation_data[0]

        with self._env_lock:
            joint_names = [j.name for j in self.agent.robot.active_joints]

        intrinsics = self.get_camera_intrinsics()

        return {
            "rgb": rgb,
            "depth": depth,
            "segmentation": segmentation,
            "intrinsics": intrinsics,
            "joint_states": (joint_names, qpos.tolist()),
        }

    @property
    def is_sim(self) -> bool:
        return True

    # ── Visualization ───────────────────────────────────────────────────

    def record_frames(
        self,
        output_path: str = "output/maniskill_output.mp4",
        duration: float = 5.0,
        fps: int = 30,
    ) -> str:
        """Record frames from the head camera for *duration* seconds and save as MP4.

        Can be called at any point while the env is running (e.g. during a
        trajectory execution) to capture what the robot sees.

        Returns the output file path.
        """
        import imageio

        num_frames = int(duration * fps)
        frames: List[np.ndarray] = []

        for _ in range(num_frames):
            frame = self.get_rgb()
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8)
            frames.append(frame)
            time.sleep(1.0 / fps)

        if frames:
            from pathlib import Path
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(output_path, frames, fps=fps)
            log.info("Saved %d frames to %s", len(frames), output_path)
        else:
            log.warning("No frames captured.")
        return output_path

    # ── Whole-body motion ────────────────────────────────────────────────

    def execute_whole_body_motion(self, arm_path: List, base_configs: List) -> bool:
        if len(arm_path) != len(base_configs):
            raise ValueError("Arm path and base configs must have the same length.")

        merged: List[np.ndarray] = []
        for i in range(len(arm_path)):
            waypoint = list(arm_path[i])
            if len(waypoint) != 8:
                raise ValueError(
                    "Expected 8-DoF waypoint [torso + 7 arm joints] in arm_path"
                )
            base_goal = np.array(base_configs[i], dtype=np.float32)
            whole = np.concatenate(
                [
                    base_goal,
                    np.array([waypoint[0]], dtype=np.float32),
                    np.array(waypoint[1:], dtype=np.float32),
                ]
            ).astype(np.float32)
            merged.append(whole)

        with self._lock:
            if len(merged) == 1:
                self._merged_traj = [merged[0]]
                self._last_waypoint_idx = 0
            else:
                self._merged_traj = list(merged)
                self._last_waypoint_idx = 0
        return True

    def start_whole_body_motion(self, arm_path: List, base_configs: List) -> bool:
        return self.execute_whole_body_motion(arm_path, base_configs)

    def stop_whole_body_motion(self):
        with self._lock:
            self._merged_traj.clear()
            self._last_waypoint_idx = 0
            self._body_abs_target[2] = np.nan

    def is_motion_done(self) -> bool:
        with self._lock:
            if len(self._merged_traj) == 0:
                return True
            return self._last_waypoint_idx >= (len(self._merged_traj) - 1)

    def get_motion_result(self) -> bool:
        return True

    # ── Arm control ──────────────────────────────────────────────────────

    def get_arm_action_state(self) -> Any:
        return 3 if self.is_motion_done() else 1

    def cancel_arm_goals(self):
        with self._lock:
            self._merged_traj.clear()
            self._last_waypoint_idx = 0
            self._overlay_once.pop("arm", None)

    def get_arm_action_result(self) -> Any:
        return True

    def send_joint_values(self, target_joints: List[float], duration: float) -> Any:
        if len(target_joints) != 8:
            raise ValueError("Expected 8 joint values [torso + 7 arm joints]")

        with self._lock:
            self._overlay_once["body"] = np.array(
                [np.nan, np.nan, float(target_joints[0])], dtype=np.float32
            )
            current_arm = np.array(self.get_arm_joint_positions(), dtype=np.float32)
            desired_arm = np.array(target_joints[1:], dtype=np.float32)
            gain = 1.0 / max(duration, 1e-3)
            arm_vel = (desired_arm - current_arm) * gain
            limits = self._v_limits["joint_vel_max"][1:]
            arm_vel = np.clip(arm_vel, -limits, limits)
            self._overlay_once["arm"] = arm_vel.astype(np.float32)
            last = self._last_step
        return last

    def execute_joint_trajectory(self, trajectory_points: List, duration: float) -> Any:
        """Execute an arm trajectory by converting to whole-body waypoints (blocking)."""
        if len(trajectory_points) == 0:
            return True

        self.stop_whole_body_motion()
        self.start_joint_trajectory_async(trajectory_points, duration)

        start_time = time.time()
        timeout = duration * 2.0
        while not self.is_motion_done():
            if time.time() - start_time > timeout:
                log.warning(
                    "Joint trajectory execution timed out after %.2fs", timeout
                )
                self.stop_whole_body_motion()
                return False
            time.sleep(0.05)

        return True

    def start_joint_trajectory_async(
        self, trajectory_points: List, duration: float
    ) -> bool:
        """Start an arm trajectory asynchronously (non-blocking)."""
        if len(trajectory_points) == 0:
            return True

        x, y, th = self.get_base_pose()

        merged: List[np.ndarray] = []
        for point in trajectory_points:
            if len(point) != 8:
                raise ValueError("Expected 8-DoF waypoint [torso + 7 arm joints]")
            whole = np.concatenate(
                [
                    np.array([x, y, th], dtype=np.float32),
                    np.array([point[0]], dtype=np.float32),
                    np.array(point[1:], dtype=np.float32),
                ]
            ).astype(np.float32)
            merged.append(whole)

        with self._lock:
            self._merged_traj.extend(merged)
        return True

    def move_arm_to_joint_positions(
        self, target_joints: List[float], duration: float = 2.0
    ) -> Any:
        if len(target_joints) != len(self.agent.arm_joint_names):
            raise ValueError("Incorrect number of target joint positions for the arm.")

        with self._lock:
            current = np.array(self.get_arm_joint_positions(), dtype=np.float32)
            desired = np.array(target_joints, dtype=np.float32)
            gain = 1.0 / max(duration, 1e-3)
            vel = (desired - current) * gain
            limits = self._v_limits["joint_vel_max"][1:]
            vel = np.clip(vel, -limits, limits)
            self._overlay_once["arm"] = vel.astype(np.float32)
            last = self._last_step
        return last

    # ── Base movement ────────────────────────────────────────────────────

    def move_base(self, linear_x: float, angular_z: float):
        with self._lock:
            self._overlay_persistent["base"] = np.array(
                [linear_x, angular_z], dtype=np.float32
            )

    def stop_base(self):
        with self._lock:
            self._overlay_persistent.pop("base", None)

    def navigate_to(self, position: List[float], orientation: List[float]) -> Any:
        pass  # No-op in simulation

    # ── Body parts ───────────────────────────────────────────────────────

    def set_torso_height(self, height: float, duration: float) -> Any:
        with self._lock:
            self._overlay_once["body"] = np.array(
                [np.nan, np.nan, float(height)], dtype=np.float32
            )
            last = self._last_step
        return last

    def move_head(self, pan: float, tilt: float, duration: float):
        with self._lock:
            self._overlay_once["body"] = np.array(
                [float(pan), float(tilt), np.nan], dtype=np.float32
            )

    def cancel_head_goals(self):
        with self._lock:
            if "body" in self._overlay_once:
                body_cmd = self._overlay_once["body"]
                self._overlay_once["body"] = np.array(
                    [np.nan, np.nan, body_cmd[2]], dtype=np.float32
                )
            self._body_abs_target[0] = np.nan
            self._body_abs_target[1] = np.nan

    def cancel_torso_goals(self):
        with self._lock:
            self._overlay_once.pop("body", None)
            self._body_abs_target[:] = np.nan

    # ── Gripper ──────────────────────────────────────────────────────────

    def control_gripper(self, position: float, max_effort: float = 50.0) -> Any:
        """Control gripper: 0.0 = fully closed, 1.0 = fully open."""
        self._gripper_target = float(np.clip(position, 0.0, 1.0))
        return self._last_step

    def get_gripper_status(self) -> Dict[str, Any]:
        gripper_positions = self.get_joint_positions(
            ["r_gripper_finger_joint", "l_gripper_finger_joint"]
        )
        position = sum(gripper_positions) / 2 / 0.05
        return {
            "position": np.clip(position, 0, 1),
            "stalled": False,
            "reached_goal": True,
        }

    # ── Convenience helpers ──────────────────────────────────────────────

    def get_joint_positions(self, joint_names: List[str]) -> List[float]:
        all_joint_names, all_joint_pos = self.get_joint_states()
        name_to_pos = dict(zip(all_joint_names, all_joint_pos))
        return [name_to_pos[name] for name in joint_names]

    def get_arm_joint_positions(self) -> List[float]:
        return self.get_joint_positions(self.agent.arm_joint_names)

    # ── Internal: qpos base offset ───────────────────────────────────────

    def _init_qpos_world_offset(self) -> None:
        joint_names = [j.name for j in self.agent.robot.active_joints]
        base_joint_names = self.agent.base_joint_names
        ix = joint_names.index(base_joint_names[0])
        iy = joint_names.index(base_joint_names[1])
        ith = joint_names.index(base_joint_names[2])
        self._qpos_base_indices = (ix, iy, ith)

        qpos = self._joint_observation(self.obs)
        qx = float(qpos[ix])
        qy = float(qpos[iy])
        qth = float(qpos[ith])

        base_link = None
        for link in self.agent.robot.links:
            if link.name == "base_link":
                base_link = link
                break
        pose = base_link.pose if base_link is not None else self.agent.robot.pose
        T = pose.to_transformation_matrix()
        if isinstance(T, torch.Tensor):
            T = T.detach().cpu().numpy()
        else:
            T = np.array(T)
        if T.ndim == 3:
            T = T[0]
        wx = float(T[0, 3])
        wy = float(T[1, 3])
        wth = float(np.arctan2(T[1, 0], T[0, 0]))
        dth = float(np.arctan2(np.sin(wth - qth), np.cos(wth - qth)))
        self._qpos_base_offset = np.array([wx - qx, wy - qy, dth], dtype=np.float32)

    # ── Internal: MPC helpers ────────────────────────────────────────────

    def _get_current_whole_body_state(self) -> np.ndarray:
        x, y, th = self.get_base_pose()
        torso = self.get_joint_positions(["torso_lift_joint"])[0]
        arm = self.get_arm_joint_positions()
        return np.array([x, y, th, torso] + list(arm), dtype=np.float32)

    def _find_nearest_waypoint_index(self, current_state: np.ndarray) -> int:
        if len(self._merged_traj) == 0:
            return 0
        current_base_pos = current_state[:2]
        current_th = float(current_state[2])
        current_joints = current_state[3:]
        min_cost = float("inf")
        nearest_idx = 0
        for i in range(len(self._merged_traj)):
            wp = self._merged_traj[i]
            pos = wp[:2]
            th = float(wp[2])
            pos_dist = float(np.linalg.norm(pos - current_base_pos))
            dth = abs(current_th - th)
            dth = min(dth, 2 * np.pi - dth)
            joint_err = float(np.linalg.norm(wp[3:] - current_joints))
            cost = pos_dist + 0.2 * dth + 0.3 * joint_err
            if cost < min_cost:
                min_cost = cost
                nearest_idx = i
        return nearest_idx

    def _construct_reference(
        self, start_idx: int, current_state: np.ndarray
    ) -> np.ndarray:
        N = int(self._mpc["N"])
        ref = np.zeros((3 + 8, N + 1), dtype=np.float32)

        if len(self._merged_traj) == 0:
            for i in range(N + 1):
                ref[:, i] = current_state
            return ref

        start = min(start_idx + 1, len(self._merged_traj) - 1)
        for i in range(N + 1):
            idx = min(start + i, len(self._merged_traj) - 1)
            try:
                ref[:, i] = self._merged_traj[idx]
            except IndexError:
                ref[:, i] = current_state
        yaw_seq = np.concatenate([[current_state[2]], ref[2, :]])
        yaw_unwrap = np.unwrap(yaw_seq)
        ref[2, :] = yaw_unwrap[1:]
        return ref

    def _solve_one_step_mpc(self, x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        """
        One-step quadratic control using linearized unicycle + joint kinematics.

        State x: [x, y, th, torso, 7 arm]  (11)
        Control u: [v, w, torso_vel, 7 arm_vel]  (10)
        """
        Q = np.diag(self._mpc["Q"])
        R = np.diag(self._mpc["R"])

        th = float(x[2])
        cth = float(np.cos(th))
        sth = float(np.sin(th))

        nx, nu = 11, 10
        B = np.zeros((nx, nu), dtype=np.float32)
        B[0, 0] = cth
        B[1, 0] = sth
        B[2, 1] = 1.0
        B[3, 2] = 1.0
        for j in range(7):
            B[4 + j, 3 + j] = 1.0

        dx = (x_ref - x).astype(np.float32)

        BtQ = B.T @ Q
        H = (BtQ @ B) + R
        g = BtQ @ dx

        try:
            u = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            u = np.linalg.lstsq(H, g, rcond=None)[0]

        gain = float(self._mpc.get("gain", 1.0))
        u = (gain * u).astype(np.float32)
        u[0] = float(np.clip(u[0], -self._v_limits["v_max"], self._v_limits["v_max"]))
        u[1] = float(np.clip(u[1], -self._v_limits["w_max"], self._v_limits["w_max"]))
        joint_max = self._v_limits["joint_vel_max"]
        u[2:] = np.clip(u[2:], -joint_max, joint_max)
        return u
