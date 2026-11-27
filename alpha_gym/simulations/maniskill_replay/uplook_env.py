"""
UplookEnv — Franka tabletop scene with randomly cluttered YCB objects.

Builds on TableEnv (ManiSkill + Franka Panda) and places a random selection of
YCB objects on the table surface.  Scenes can be saved to and replayed from
JSON records in a user-selected scene directory.

Usage
-----
    from alpha_gym.simulations.maniskill_replay.uplook_env import UplookEnv

    env = UplookEnv(n_objects=10, seed=42)
    record = env.setup_scene()
    rgb, depth = env.get_rgb(), env.get_depth()
    env.save_scene("scene_001")

    env2 = UplookEnv()
    env2.load_scene("scene_001")      # exact same layout
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import sapien
import torch
from mani_skill import ASSET_DIR
from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.io_utils import load_json
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Actor
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

from .maniskill_env import _make_maniskill_env

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

DEFAULT_SCENE_DIR = Path("outputs/uplook_scenes")


def _scene_filename(name: str) -> str:
    """Accept a scene identifier, never an absolute or traversing path."""
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) is None:
        raise ValueError("Scene names must contain only letters, digits, underscores, or hyphens.")
    return f"{name}.json"


def _bundled_scenes():
    return files(__package__).joinpath("uplook_scenes")


# ── YCB catalogue ─────────────────────────────────────────────────────────────

_SKIP_IDS = {"059_chain", "063-a_marbles", "063-b_marbles"}

_YCB_INFO: dict[str, Any] | None = None


def _ycb_info() -> dict[str, Any]:
    global _YCB_INFO
    if _YCB_INFO is None:
        _YCB_INFO = load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json")
    return _YCB_INFO


def _get_ycb_ids() -> list[str]:
    return [k for k in _ycb_info() if k not in _SKIP_IDS]


def _ycb_half_height(obj_id: str) -> float:
    meta = _ycb_info()[obj_id]
    scale = meta.get("scales", [1.0])[0]
    bbox = meta["bbox"]
    return (bbox["max"][2] - bbox["min"][2]) * scale / 2.0


# ── Scene record ──────────────────────────────────────────────────────────────


@dataclass
class SceneRecord:
    """Everything needed to reconstruct a layout exactly."""

    seed: int
    object_ids: list[str]
    # Per-object final pose: [x, y, z, qw, qx, qy, qz]
    final_poses: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SceneRecord:
        return SceneRecord(**d)


# ── ManiSkill task class ───────────────────────────────────────────────────────


@register_env("UplookTable-v1", max_episode_steps=200)
class _UplookTableTask(BaseEnv):
    """ManiSkill tabletop env: Franka Panda + random YCB objects.

    Accepts ``object_ids`` in *options* so the caller can specify exactly which
    objects to load.  On reset, objects are randomly placed on the table.
    """

    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ["none"]
    agent: Panda

    # Workspace region on the table (z=0 is table top in ManiSkill convention)
    # X: away from robot (robot base at x ≈ -0.615)
    # Y: lateral
    WORKSPACE_X = (-0.10, 0.40)
    WORKSPACE_Y = (-0.35, 0.35)

    def __init__(
        self,
        *args,
        object_ids: list[str] | None = None,
        robot_uids: str = "panda",
        robot_init_qpos_noise: float = 0.02,
        reconfiguration_freq: int = 0,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        # object_ids is fixed at construction time; positions randomise on reset
        self._requested_object_ids: list[str] = object_ids or []
        super().__init__(
            *args,
            robot_uids=robot_uids,
            reconfiguration_freq=reconfiguration_freq,
            **kwargs,
        )

    @property
    def _default_sim_config(self):
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(max_rigid_contact_count=2**21, max_rigid_patch_count=2**19)
        )

    @property
    def _default_sensor_configs(self):
        # Nearly top-down on the +x side (opposite the robot at x≈-0.615).
        # eye at [0.5, 0, 1.2] → ~18° from vertical, covering the full workspace.
        pose = sapien_utils.look_at(eye=[0.5, 0.0, 1.2], target=[0.1, 0.0, 0.0], up=[-1, 0, 0])
        return [
            CameraConfig(
                "base_camera",
                pose=pose,
                width=640,
                height=480,
                fov=np.deg2rad(55),
                near=0.01,
                far=10.0,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        # Side-front view: sees robot arm and the workspace simultaneously
        pose = sapien_utils.look_at(eye=[0.7, 0.6, 0.7], target=[0.1, 0.0, 0.05], up=[0, 0, 1])
        return CameraConfig(
            "render_camera", pose=pose, width=640, height=480, fov=np.deg2rad(55), near=0.01, far=10
        )

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.scene_builder = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.scene_builder.build()

        # Build each requested object once (static across resets)
        self._ycb_objects: list[Actor] = []
        for i, obj_id in enumerate(self._requested_object_ids):
            builder = actors.get_actor_builder(self.scene, id=f"ycb:{obj_id}")
            builder.initial_pose = sapien.Pose(p=[0.0, 0.0, 0.5 + i * 0.1])
            obj = builder.build(name=f"ycb_{i}_{obj_id}")
            self._ycb_objects.append(obj)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.scene_builder.initialize(env_idx)
            self._place_objects_randomly(options)

    def _place_objects_randomly(self, options: dict):
        """Place objects at random non-overlapping positions on the table."""
        # Accept explicit poses from options (used by load_scene)
        explicit_poses: list[list[float]] | None = options.get("poses")

        rng = options.get("rng", np.random.default_rng())
        placed: list[tuple[float, float]] = []
        min_sep = 0.12  # minimum XY separation between object centres

        for i, (obj, obj_id) in enumerate(zip(self._ycb_objects, self._requested_object_ids)):
            if explicit_poses is not None and i < len(explicit_poses):
                pose_vec = explicit_poses[i]
                pose = sapien.Pose(p=pose_vec[:3], q=pose_vec[3:])
            else:
                z = _ycb_half_height(obj_id) + 0.005
                for _ in range(50):
                    x = rng.uniform(*self.WORKSPACE_X)
                    y = rng.uniform(*self.WORKSPACE_Y)
                    if all(np.hypot(x - px, y - py) > min_sep for px, py in placed):
                        break
                placed.append((x, y))
                yaw = rng.uniform(0, 2 * np.pi)
                qw, qz = np.cos(yaw / 2), np.sin(yaw / 2)
                pose = sapien.Pose(p=[x, y, z], q=[qw, 0, 0, qz])
            obj.set_pose(pose)

    def evaluate(self):
        return {
            "success": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
            "fail": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        }

    def _get_obs_extra(self, info: dict):
        return {}

    def get_object_poses(self) -> list[list[float]]:
        """Return current [x,y,z,qw,qx,qy,qz] for each YCB object."""
        poses = []
        for obj in self._ycb_objects:
            p = obj.pose  # ManiSkill Actor uses .pose property
            pos = p.p.squeeze().cpu().numpy() if isinstance(p.p, torch.Tensor) else np.array(p.p)
            q = p.q.squeeze().cpu().numpy() if isinstance(p.q, torch.Tensor) else np.array(p.q)
            poses.append(pos.tolist() + q.tolist())
        return poses


# ── UplookEnv wrapper ─────────────────────────────────────────────────────────


class UplookEnv:
    """Franka Panda tabletop env with random YCB object clutter.

    Mirrors the TableEnv interface and adds scene save/load functionality.

    Parameters
    ----------
    n_objects:
        Number of YCB objects to place on the table.
    seed:
        RNG seed for object and pose selection.
    camera_width / camera_height:
        RGB-D resolution.
    max_episode_steps:
        Override the registered episode limit. Use -1 for free exploration.
    scene_dir:
        Writable scene directory, defaulting to outputs/uplook_scenes. Bundled
        examples remain available as read-only fallbacks.
    """

    def __init__(
        self,
        n_objects: int = 8,
        seed: int = 0,
        camera_width: int = 640,
        camera_height: int = 480,
        *,
        max_episode_steps: int | None = None,
        render_backend: str = "gpu",
        scene_dir: str | Path | None = None,
    ):
        self.n_objects = n_objects
        self.seed = seed
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.max_episode_steps = max_episode_steps
        self.render_backend = render_backend
        self.scene_dir = Path(scene_dir) if scene_dir is not None else DEFAULT_SCENE_DIR

        self._rng = np.random.default_rng(seed)
        self._record: SceneRecord | None = None
        self.env: gym.Env | None = None
        self._task: _UplookTableTask | None = None

    # ── scene lifecycle ───────────────────────────────────────────────────────

    def _make_env(self, object_ids: list[str]) -> None:
        """(Re-)create the underlying ManiSkill env with the given object IDs."""
        if self.env is not None:
            self.env.close()

        self.env = _make_maniskill_env(
            "UplookTable-v1",
            max_episode_steps=self.max_episode_steps,
            object_ids=object_ids,
            obs_mode="rgbd",
            reward_mode="none",
            control_mode="pd_joint_pos",
            render_mode="rgb_array",
            render_backend=self.render_backend,
            sensor_configs={"width": self.camera_width, "height": self.camera_height},
        )
        self._task = cast(_UplookTableTask, self.env.unwrapped)
        self._agent = self._task.agent

        # Build action slices (arm + gripper)
        self.action_slices: dict[str, slice] = {}
        idx = 0
        for name in ["arm", "gripper"]:
            ctrl = self._agent.controller.controllers.get(name)
            if ctrl is None:
                continue
            dim = ctrl.action_space.shape[0]
            self.action_slices[name] = slice(idx, idx + dim)
            idx += dim
        self.action_dim = idx

        obs, _ = self.env.reset()
        self.obs = obs

    def _require_env(self) -> Any:
        if self.env is None:
            raise RuntimeError("Call setup_scene() or load_scene() first.")
        return self.env

    def _require_task(self) -> _UplookTableTask:
        if self._task is None:
            raise RuntimeError("Call setup_scene() or load_scene() first.")
        return self._task

    def setup_scene(
        self,
        object_ids: list[str] | None = None,
        seed: int | None = None,
        *,
        hold_arm_pose: bool = False,
    ) -> SceneRecord:
        """Generate a random cluttered layout.

        Parameters
        ----------
        object_ids:
            Explicit list of YCB IDs to use.  If None, samples *n_objects*
            IDs at random from the full YCB catalogue.
        seed:
            Override the RNG seed for this scene.
        hold_arm_pose:
            Hold the Panda's reset pose while the clutter settles.

        Returns
        -------
        SceneRecord describing this layout.
        """
        if seed is not None:
            self.seed = seed
            self._rng = np.random.default_rng(seed)

        all_ids = _get_ycb_ids()
        if object_ids is None:
            chosen = self._rng.choice(all_ids, size=self.n_objects, replace=False).tolist()
        else:
            chosen = list(object_ids)

        self._make_env(chosen)

        # Reset with random placement
        place_rng = np.random.default_rng(self.seed + 1)
        obs, _ = self._require_env().reset(
            seed=self.seed if hold_arm_pose else None,
            options={"rng": place_rng},
        )
        self.obs = obs

        settling_action = np.zeros(self.action_dim, dtype=np.float32)
        if hold_arm_pose:
            settling_action = self.build_action(arm=self.get_arm_joint_positions(), gripper=1.0)
        for _ in range(30):
            obs, _, _, _, _ = self._require_env().step(settling_action)
        self.obs = obs

        final_poses = self._require_task().get_object_poses()
        self._record = SceneRecord(
            seed=self.seed,
            object_ids=chosen,
            final_poses=final_poses,
        )
        return self._record

    def load_scene(self, name: str) -> SceneRecord:
        """Replay a saved scene exactly."""
        filename = _scene_filename(name)
        path = self.scene_dir / filename
        source = path if path.is_file() else _bundled_scenes().joinpath(filename)
        if not source.is_file():
            raise FileNotFoundError(f"Scene not found: {name}")
        with source.open("r", encoding="utf-8") as f:
            record = SceneRecord.from_dict(json.load(f))

        self._make_env(record.object_ids)

        # Reset, then set exact saved poses
        self._require_env().reset()
        self._require_task()._place_objects_randomly({"poses": record.final_poses})

        # One step to let the physics engine register positions
        zero = np.zeros(self.action_dim, dtype=np.float32)
        obs, _, _, _, _ = self._require_env().step(zero)
        self.obs = obs

        self._record = record
        log.info("Scene loaded from %s", source)
        return record

    def save_scene(self, name: str) -> Path:
        """Save the current scene record to the writable scene directory."""
        filename = _scene_filename(name)
        if self._record is None:
            raise RuntimeError("Call setup_scene() or load_scene() first.")
        self.scene_dir.mkdir(parents=True, exist_ok=True)
        path = self.scene_dir / filename
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._record.to_dict(), f, indent=2)
        log.info("Scene saved to %s", path)
        return path

    def list_scenes(self) -> list[str]:
        names = {p.stem for p in self.scene_dir.glob("*.json") if p.is_file()}
        names.update(
            Path(p.name).stem for p in _bundled_scenes().iterdir() if p.is_file() and p.name.endswith(".json")
        )
        return sorted(names)

    # ── gym passthrough ───────────────────────────────────────────────────────

    def reset(self, seed: int | None = None):
        obs, info = self._require_env().reset(seed=seed)
        self.obs = obs
        return obs, info

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self._require_env().step(action)
        self.obs = obs
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self._task = None

    def build_action(
        self,
        arm: np.ndarray | list[float] | None = None,
        gripper: float | None = None,
    ) -> np.ndarray:
        action = np.zeros(self.action_dim, dtype=np.float32)
        if arm is not None and "arm" in self.action_slices:
            action[self.action_slices["arm"]] = np.asarray(arm, dtype=np.float32)
        if gripper is not None and "gripper" in self.action_slices:
            sl = self.action_slices["gripper"]
            action[sl] = np.full(sl.stop - sl.start, gripper, dtype=np.float32)
        return action

    # ── observations ─────────────────────────────────────────────────────────

    def _tensor_to_numpy(self, t) -> np.ndarray:
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def get_rgb(self) -> np.ndarray:
        rgb = self.obs["sensor_data"]["base_camera"]["rgb"]
        rgb = self._tensor_to_numpy(rgb)
        if rgb.ndim == 4:
            rgb = rgb[0]
        return rgb.astype(np.uint8)

    def get_depth(self) -> np.ndarray:
        depth = self.obs["sensor_data"]["base_camera"]["depth"]
        depth = self._tensor_to_numpy(depth)
        if depth.ndim == 4:
            depth = depth[0]
        return (depth[..., 0] / 1000.0).astype(np.float32)

    def get_joint_states(self) -> tuple[list[str], list[float]]:
        qpos = self.obs["agent"]["qpos"]
        qpos = self._tensor_to_numpy(qpos)
        if qpos.ndim == 2:
            qpos = qpos[0]
        names = [j.name for j in self._agent.robot.active_joints]
        return names, qpos.tolist()

    def get_arm_joint_positions(self) -> list[float]:
        names, positions = self.get_joint_states()
        d = dict(zip(names, positions))
        return [d[n] for n in self._agent.arm_joint_names]

    def get_camera_intrinsics(self) -> np.ndarray:
        sensors = self._require_task()._sensors
        cam = sensors.get("base_camera")
        K = np.array(cam.get_params()["intrinsic_cv"])
        return K[0] if K.ndim == 3 else K

    def get_sensor_snapshot(self) -> dict[str, Any]:
        return {
            "rgb": self.get_rgb(),
            "depth": self.get_depth(),
            "intrinsics": self.get_camera_intrinsics(),
            "joint_states": self.get_joint_states(),
        }

    # ── recording ─────────────────────────────────────────────────────────────

    def record_frames(
        self,
        output_path: str = "output/uplook_output.mp4",
        n_steps: int = 60,
        fps: int = 30,
        action_fn=None,
    ) -> str:
        """Step the env for *n_steps*, capture a frame each step, save MP4."""
        from pathlib import Path

        import imageio

        frames: list[Any] = []
        zero = np.zeros(self.action_dim, dtype=np.float32)

        for i in range(n_steps):
            action = action_fn(self.obs, i) if action_fn else zero
            obs, _, _, _, _ = self._require_env().step(action)
            self.obs = obs
            frames.append(self.get_rgb())

        if frames:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(output_path, frames, fps=fps)
            log.info("Saved %d frames to %s", len(frames), output_path)
        return output_path

    def record_dual_view(
        self,
        output_path: str = "output/uplook_dual_view.mp4",
        n_steps: int = 120,
        fps: int = 30,
        action_fn=None,
    ) -> str:
        """Record a side-by-side video: top-down sensor | third-person render.

        Left panel  — base_camera (nearly top-down, workspace view).
        Right panel — render_camera (oblique third-person, shows the robot arm).
        Both panels are scaled to the same height before concatenation.
        """
        import imageio

        frames: list[Any] = []
        zero = np.zeros(self.action_dim, dtype=np.float32)

        for i in range(n_steps):
            action = action_fn(self.obs, i) if action_fn else zero
            obs, _, _, _, _ = self._require_env().step(action)
            self.obs = obs

            top_down = self.get_rgb()  # (H, W, 3) uint8

            third_person = self._require_env().render()  # render_camera frame
            if isinstance(third_person, torch.Tensor):
                third_person = third_person.detach().cpu().numpy()
            if third_person.ndim == 4:
                third_person = third_person[0]
            if third_person.dtype != np.uint8:
                third_person = (third_person * 255).clip(0, 255).astype(np.uint8)

            # Match heights by resizing the shorter panel
            h = top_down.shape[0]
            if third_person.shape[0] != h:
                scale = h / third_person.shape[0]
                new_w = int(third_person.shape[1] * scale)
                import cv2

                third_person = cv2.resize(third_person, (new_w, h))

            combined = np.concatenate([top_down, third_person], axis=1)
            frames.append(combined)

        if frames:
            from pathlib import Path

            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(output_path, frames, fps=fps)
            log.info("Dual-view video saved to %s (%d frames)", output_path, len(frames))
        return output_path

    @property
    def is_sim(self) -> bool:
        return True
