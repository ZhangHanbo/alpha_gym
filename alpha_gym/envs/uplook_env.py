"""UplookEnv — Franka tabletop with random YCB clutter (SceneSpec pilot).

This env is the pilot of the owned-scene architecture: it composes a
`SceneSpec` PROGRAMMATICALLY (base layout from ``scenes/library/
uplook_clutter.yaml`` + sampled YCB mesh entities) and runs it through the
middleware — no simulator-specific env class, no ManiSkill task
registration. Scene records save/replay exactly as before.

Usage
-----
    from alpha_gym import UplookEnv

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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from alpha_gym.scenes.spec import EntitySpec, SceneSpec, SpawnSpec
from alpha_gym.simulations.obs_utils import depth_to_meters, to_numpy

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

_PKG_DIR = Path(__file__).parent
SCENES_DIR = _PKG_DIR / "uplook_scenes"

# ── YCB catalogue (ManiSkill's downloaded asset bundle) ──────────────────────

_SKIP_IDS = {"059_chain", "063-a_marbles", "063-b_marbles"}
_YCB_INFO: dict[str, Any] | None = None

# Spawn strip on the owned table (robot base at the origin, table top z=0).
_WORKSPACE_XY = [[0.25, -0.30], [0.60, 0.30]]


def _ycb_root() -> Path:
    from alpha_gym.assets.registry import _maniskill_data_dir

    return _maniskill_data_dir() / "assets" / "mani_skill2_ycb"


def _ycb_info() -> dict[str, Any]:
    global _YCB_INFO
    if _YCB_INFO is None:
        info_path = _ycb_root() / "info_pick_v0.json"
        if not info_path.exists():
            raise FileNotFoundError(
                f"YCB assets missing at {info_path} — download with "
                "`python -m mani_skill.utils.download_asset -y ycb`."
            )
        _YCB_INFO = json.loads(info_path.read_text())
    return _YCB_INFO


def _get_ycb_ids() -> list[str]:
    return [k for k in _ycb_info() if k not in _SKIP_IDS]


def _ycb_half_height(obj_id: str) -> float:
    meta = _ycb_info()[obj_id]
    scale = meta.get("scales", [1.0])[0]
    bbox = meta["bbox"]
    return (bbox["max"][2] - bbox["min"][2]) * scale / 2.0


def _ycb_entity(obj_id: str) -> EntitySpec:
    meta = _ycb_info()[obj_id]
    scale = float(meta.get("scales", [1.0])[0])
    model_rel = f"assets/mani_skill2_ycb/models/{obj_id}"
    return EntitySpec(
        name=obj_id,
        type="mesh",
        body="dynamic",
        uri=f"maniskill_data://{model_rel}/textured.obj",
        collision_uri=f"maniskill_data://{model_rel}/collision.ply",
        scale=scale,
        spawn=SpawnSpec(
            xy_uniform=_WORKSPACE_XY,
            z=_ycb_half_height(obj_id) + 0.005,
            yaw_uniform=True,
            min_separation=0.09,
        ),
    )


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
    def from_dict(d: dict[str, Any]) -> "SceneRecord":
        return SceneRecord(**d)


# ── UplookEnv ─────────────────────────────────────────────────────────────────


class UplookEnv:
    """Franka tabletop env with random YCB object clutter.

    Mirrors the TableEnv interface and adds scene save/load functionality.
    Built entirely on the SceneSpec middleware — the same scene definition
    is loadable by any backend interpreter.
    """

    def __init__(
        self,
        n_objects: int = 8,
        seed: int = 0,
        camera_width: int = 640,
        camera_height: int = 480,
    ):
        self.n_objects = n_objects
        self.seed = seed
        self.camera_width = camera_width
        self.camera_height = camera_height

        self._rng = np.random.default_rng(seed)
        self._record: SceneRecord | None = None
        self._backend = None
        self.env = None
        self.obs = None

    # ── scene composition ────────────────────────────────────────────────────

    def _build_spec(self, object_ids: list[str]) -> SceneSpec:
        spec = SceneSpec.from_library("uplook_clutter")
        for cam in spec.cameras:
            cam.width = self.camera_width
            cam.height = self.camera_height
        spec.entities = [_ycb_entity(obj_id) for obj_id in object_ids]
        return SceneSpec(  # re-validate with the new entities
            name=spec.name, workspace=spec.workspace, robots=spec.robots,
            entities=spec.entities, cameras=spec.cameras, lights=spec.lights,
            task=spec.task,
        )

    def _make_env(self, object_ids: list[str]) -> None:
        if self._backend is not None:
            self._backend.close()

        from alpha_gym.simulations.embodiments import get as get_embodiment
        from alpha_gym.simulations.maniskill_backend import ManiSkillBackend

        self._spec = self._build_spec(object_ids)
        self._backend = ManiSkillBackend(
            embodiment=get_embodiment("franka"),
            scene_spec=self._spec,
            obs_mode="rgbd",
            control_mode="pd_joint_pos",
            render_mode="rgb_array",
            max_episode_steps=200,
        )
        self.env = self._backend.gym_env
        self._agent = self.env.unwrapped.agent

        # Action slices (arm + gripper)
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

    def setup_scene(
        self,
        object_ids: list[str] | None = None,
        seed: int | None = None,
    ) -> SceneRecord:
        """Generate a random cluttered layout (seeded, reproducible)."""
        if seed is not None:
            self.seed = seed
            self._rng = np.random.default_rng(seed)

        all_ids = _get_ycb_ids()
        if object_ids is None:
            chosen = self._rng.choice(all_ids, size=self.n_objects, replace=False).tolist()
        else:
            chosen = list(object_ids)

        self._make_env(chosen)
        self.obs = self._backend.reset(seed=self.seed)

        # Settle physics briefly with zero action
        zero = np.zeros(self.action_dim, dtype=np.float32)
        for _ in range(30):
            self.obs, *_ = self._backend.step(zero)

        final_poses = [
            self._backend.get_entity_pose(obj_id).tolist() for obj_id in chosen
        ]
        self._record = SceneRecord(seed=self.seed, object_ids=chosen,
                                   final_poses=final_poses)
        return self._record

    def load_scene(self, name: str) -> SceneRecord:
        """Replay a saved scene exactly."""
        path = SCENES_DIR / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Scene not found: {path}")
        record = SceneRecord.from_dict(json.loads(path.read_text()))

        self._make_env(record.object_ids)
        self.obs = self._backend.reset(seed=record.seed)
        # Pin the exact saved poses through the uniform state API.
        for obj_id, pose in zip(record.object_ids, record.final_poses):
            self._backend.set_entity_pose(obj_id, np.asarray(pose))
        # One step to let the physics engine register positions
        zero = np.zeros(self.action_dim, dtype=np.float32)
        self.obs, *_ = self._backend.step(zero)

        self._record = record
        log.info("Scene loaded from %s", path)
        return record

    def save_scene(self, name: str) -> Path:
        """Save the current scene record to uplook_scenes/<name>.json."""
        if self._record is None:
            raise RuntimeError("Call setup_scene() or load_scene() first.")
        SCENES_DIR.mkdir(parents=True, exist_ok=True)
        path = SCENES_DIR / f"{name}.json"
        path.write_text(json.dumps(self._record.to_dict(), indent=2))
        log.info("Scene saved to %s", path)
        return path

    def list_scenes(self) -> list[str]:
        if not SCENES_DIR.exists():
            return []
        return sorted(p.stem for p in SCENES_DIR.glob("*.json"))

    # ── gym passthrough ───────────────────────────────────────────────────────

    def reset(self, seed: int | None = None):
        self.obs = self._backend.reset(seed=seed)
        return self.obs, {}

    def step(self, action: np.ndarray):
        self.obs, reward, terminated, truncated, info = self._backend.step(action)
        return self.obs, reward, terminated, truncated, info

    def close(self):
        if self._backend is not None:
            self._backend.close()
            self._backend = None
            self.env = None

    def build_action(
        self,
        arm: np.ndarray | None = None,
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
        return to_numpy(t)

    def get_rgb(self) -> np.ndarray:
        rgb = to_numpy(self.obs["sensor_data"]["base_camera"]["rgb"])
        if rgb.ndim == 4:
            rgb = rgb[0]
        return rgb.astype(np.uint8)

    def get_depth(self) -> np.ndarray:
        depth = to_numpy(self.obs["sensor_data"]["base_camera"]["depth"])
        if depth.ndim == 4:
            depth = depth[0]
        return depth_to_meters(depth[..., 0])

    def get_joint_states(self) -> tuple[list[str], list[float]]:
        qpos = self._backend.get_robot_qpos()
        names = [j.name for j in self._agent.robot.active_joints]
        return names, qpos.tolist()

    def get_arm_joint_positions(self) -> list[float]:
        names, positions = self.get_joint_states()
        d = dict(zip(names, positions))
        return [d[n] for n in self._agent.arm_joint_names]

    def get_camera_intrinsics(self) -> np.ndarray:
        # _sensors is private ManiSkill API; there is no public accessor for
        # sensor objects — accepted coupling, revisit on ManiSkill upgrades.
        cam = self.env.unwrapped._sensors.get("base_camera")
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
        import imageio

        frames = []
        zero = np.zeros(self.action_dim, dtype=np.float32)

        for i in range(n_steps):
            action = action_fn(self.obs, i) if action_fn else zero
            self.obs, *_ = self._backend.step(action)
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
        """Record a side-by-side video: top-down sensor | third-person render."""
        import imageio

        frames = []
        zero = np.zeros(self.action_dim, dtype=np.float32)

        for i in range(n_steps):
            action = action_fn(self.obs, i) if action_fn else zero
            self.obs, *_ = self._backend.step(action)

            top_down = self.get_rgb()
            third_person = to_numpy(self.env.render())
            if third_person.ndim == 4:
                third_person = third_person[0]
            if third_person.dtype != np.uint8:
                third_person = (third_person * 255).clip(0, 255).astype(np.uint8)

            h = top_down.shape[0]
            if third_person.shape[0] != h:
                import cv2

                scale = h / third_person.shape[0]
                new_w = int(third_person.shape[1] * scale)
                third_person = cv2.resize(third_person, (new_w, h))

            frames.append(np.concatenate([top_down, third_person], axis=1))

        if frames:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(output_path, frames, fps=fps)
            log.info("Dual-view video saved to %s (%d frames)", output_path, len(frames))
        return output_path

    @property
    def is_sim(self) -> bool:
        return True
