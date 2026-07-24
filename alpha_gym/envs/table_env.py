"""
Tabletop Franka environment for pick-and-place tasks.

A thin interactive wrapper over the SceneSpec MIDDLEWARE (default scene:
``pick_cube`` from the owned library) — no direct ManiSkill env coupling.
Provides a Panda arm on the owned table with offscreen rendering by
default. No mobile base, no head/torso — just arm + gripper.
"""

import logging
from typing import Any

import numpy as np
from mani_skill.sensors.camera import Camera

from alpha_gym.simulations.obs_utils import depth_to_meters, to_numpy

log = logging.getLogger(__name__)


class TableEnv:
    """Franka Panda arm on a table for tabletop pick-and-place.

    Runs the owned ``pick_cube`` SceneSpec (or any library scene passed via
    ``scene=``) through `ManiSkillBackend` and exposes simple observation,
    arm control, and gripper APIs. Runs offscreen by default.
    """

    def __init__(
        self,
        scene: str = "pick_cube",
        obs_mode: str = "rgbd",
        control_mode: str = "pd_joint_pos",
        render_mode: str | None = "rgb_array",
        camera_width: int = 640,
        camera_height: int = 480,
        max_episode_steps: int | None = None,
    ):
        from alpha_gym.scenes import SceneSpec
        from alpha_gym.simulations.embodiments import get as get_embodiment
        from alpha_gym.simulations.maniskill_backend import ManiSkillBackend

        spec = SceneSpec.from_library(scene)
        for cam in spec.cameras:
            cam.width = camera_width
            cam.height = camera_height

        self._backend = ManiSkillBackend(
            embodiment=get_embodiment("franka"),
            scene_spec=spec,
            obs_mode=obs_mode,
            control_mode=control_mode,
            render_mode=render_mode or "rgb_array",
            max_episode_steps=max_episode_steps or 200,
        )
        self.env = self._backend.gym_env
        self.agent = self.env.unwrapped.agent
        self.control_mode = control_mode
        self.obs = self._backend.last_obs

        # Action slices: arm + gripper only for Panda
        self.action_slices: dict[str, slice] = {}
        idx = 0
        for name in ["arm", "gripper"]:
            controller = self.agent.controller.controllers.get(name)
            if controller is None:
                continue
            dim = controller.action_space.shape[0]
            self.action_slices[name] = slice(idx, idx + dim)
            idx += dim

        self.action_dim = idx

        # Standing gripper target merged into build_action() when set.
        self._gripper_target: float | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────

    def reset(self, seed: int | None = None):
        self.obs = self._backend.reset(seed=seed)
        return self.obs, {}

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self._backend.step(action)
        self.obs = obs
        return obs, reward, terminated, truncated, info

    def close(self):
        self._backend.close()

    # ── Observation ─────────────────────────────────────────────────────

    def _get_camera(self) -> Camera:
        sensors = self.env.unwrapped._sensors
        camera = sensors.get("base_camera")
        if camera is None or not isinstance(camera, Camera):
            raise RuntimeError("Could not find 'base_camera' sensor.")
        return camera

    def get_joint_states(self) -> tuple[list[str], list[float]]:
        qpos = to_numpy(self.obs["agent"]["qpos"])
        if qpos.ndim == 2:
            qpos = qpos[0]
        joint_names = [j.name for j in self.agent.robot.active_joints]
        return joint_names, qpos.tolist()

    def get_arm_joint_positions(self) -> list[float]:
        names, positions = self.get_joint_states()
        name_to_pos = dict(zip(names, positions))
        return [name_to_pos[n] for n in self.agent.arm_joint_names]

    def get_rgb(self) -> np.ndarray:
        rgb = to_numpy(self.obs["sensor_data"]["base_camera"]["rgb"])
        if rgb.ndim == 4:
            rgb = rgb[0]
        return rgb

    def get_depth(self) -> np.ndarray:
        depth = to_numpy(self.obs["sensor_data"]["base_camera"]["depth"])
        if depth.ndim == 4:
            depth = depth[0]
        return depth_to_meters(depth[..., 0])

    def get_camera_intrinsics(self) -> np.ndarray:
        camera = self._get_camera()
        K = np.array(camera.get_params()["intrinsic_cv"])
        if K.ndim == 3:
            return K[0]
        return K

    def get_camera_pose(self) -> np.ndarray:
        camera = self._get_camera()
        pose = camera.pose.to_transformation_matrix()
        return pose

    def get_sensor_snapshot(self) -> dict[str, Any]:
        return {
            "rgb": self.get_rgb(),
            "depth": self.get_depth(),
            "intrinsics": self.get_camera_intrinsics(),
            "joint_states": self.get_joint_states(),
        }

    # ── Arm control helpers ─────────────────────────────────────────────

    def build_action(
        self,
        arm: np.ndarray | None = None,
        gripper: float | None = None,
    ) -> np.ndarray:
        """Build a full action vector from arm and gripper components.

        When ``gripper`` is None, the target last set via `control_gripper`
        (if any) is used.
        """
        action = np.zeros(self.action_dim, dtype=np.float32)
        if arm is not None and "arm" in self.action_slices:
            action[self.action_slices["arm"]] = np.asarray(arm, dtype=np.float32)
        if gripper is None:
            gripper = self._gripper_target
        if gripper is not None and "gripper" in self.action_slices:
            sl = self.action_slices["gripper"]
            action[sl] = np.full(sl.stop - sl.start, gripper, dtype=np.float32)
        return action

    def control_gripper(self, position: float) -> None:
        """Set the standing gripper target: 1.0 = open, -1.0 = closed.

        Takes effect on every subsequent `build_action` call that does not
        pass an explicit ``gripper`` value (this env is step-driven — the
        target is merged into actions, not applied asynchronously).
        """
        self._gripper_target = float(np.clip(position, -1.0, 1.0))

    # ── Visualization ───────────────────────────────────────────────────

    def record_frames(
        self,
        output_path: str = "output/table_output.mp4",
        n_steps: int = 100,
        fps: int = 30,
        action_fn=None,
    ) -> str:
        """Run *n_steps* simulation steps, record rendered frames, save as MP4.

        Args:
            output_path: Path for the output video file.
            n_steps: Number of env steps to record.
            fps: Frames per second for the output video.
            action_fn: Callable(obs, step) -> action.  If None, uses zero action.

        Returns:
            The output file path.
        """
        import imageio

        frames: list[np.ndarray] = []
        obs = self.obs

        for i in range(n_steps):
            if action_fn is not None:
                action = action_fn(obs, i)
            else:
                action = np.zeros(self.action_dim, dtype=np.float32)

            obs, reward, terminated, truncated, info = self.step(action)

            frame = to_numpy(self.env.render())
            if isinstance(frame, np.ndarray):
                if frame.ndim == 4:
                    frame = frame[0]
                if frame.dtype != np.uint8:
                    if frame.max() <= 1.0:
                        frame = (frame * 255).astype(np.uint8)
                    else:
                        frame = frame.astype(np.uint8)
                frames.append(frame)

            if terminated or truncated:
                break

        if frames:
            from pathlib import Path
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(output_path, frames, fps=fps)
            log.info("Saved %d frames to %s", len(frames), output_path)
        else:
            log.warning("No frames captured.")
        return output_path

    @property
    def is_sim(self) -> bool:
        return True
