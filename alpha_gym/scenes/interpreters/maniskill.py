"""ManiSkill interpreter: ONE generic registered env for every SceneSpec.

`AlphaGymScene-v1` builds any `SceneSpec` (primitives, meshes, URDF
articulations, non-colliding sites, owned table workspace) and exposes the
scene through ManiSkill's native name→struct dicts (`scene.actors`,
`scene.articulations`) — the handles the middleware state API reads.

Key mechanics (probe-verified against mani_skill 3.0.0b22):
- the SceneSpec is passed at make-time (`gym.make(..., scene_spec=spec)`);
  registration-time kwargs must be JSON-able, make-time kwargs pass through
  by identity;
- the spec is stashed BEFORE `super().__init__` because BaseEnv's init ends
  with a reconfiguring reset that calls `_load_scene`;
- `SUPPORTED_ROBOTS = None` skips the uid whitelist so any registered
  ManiSkill agent works (the capability gate validates uids up front);
- per-episode placement comes as concrete, MIDDLEWARE-SAMPLED poses in
  `reset(options={"placements": ...})` so every simulator receives the same
  numbers for the same seed. Without explicit placements (bare gym use)
  the env falls back to sampling with its own episode RNG.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import sapien
import torch
from mani_skill.agents.robots import Panda  # noqa: F401 — ensures agent registry populated
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors as ms_actors
from mani_skill.utils.building.ground import build_ground
from mani_skill.utils.registration import register_env

from alpha_gym.scenes.spec import (
    DEFAULT_TABLE,
    EntitySpec,
    SceneSpec,
    sample_spawns,
)

log = logging.getLogger(__name__)

SCENE_ENV_ID = "AlphaGymScene-v1"


def _resolve_asset(uri: str) -> Path:
    if "://" in str(uri):
        from alpha_gym.assets import registry as asset_registry

        return Path(asset_registry.resolve(str(uri)))
    return Path(uri)


@register_env(SCENE_ENV_ID, max_episode_steps=200)
class AlphaGymSceneEnv(BaseEnv):
    """Generic SceneSpec-driven ManiSkill environment."""

    SUPPORTED_ROBOTS = None                    # capability gate validates uids
    SUPPORTED_REWARD_MODES = ("none",)

    def __init__(
        self,
        *args,
        scene_spec: SceneSpec,
        robot_uids: str = "panda",
        robot_init_qpos: Any = None,           # concrete array or None
        robot_base_pose: Any = None,           # 7D wxyz or None (spec default)
        **kwargs,
    ) -> None:
        if scene_spec is None:
            raise ValueError("AlphaGymSceneEnv requires scene_spec=")
        self._scene_spec = scene_spec
        self._robot_init_qpos = (
            np.asarray(robot_init_qpos, dtype=np.float32)
            if robot_init_qpos is not None else None
        )
        base = robot_base_pose
        if base is None and scene_spec.robots:
            base = scene_spec.robots[0].base_pose
        self._robot_base_pose = np.asarray(
            base if base is not None else [0, 0, 0, 1, 0, 0, 0], dtype=np.float64
        )
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ── loading ────────────────────────────────────────────────────────

    def _load_agent(self, options: dict):
        p = self._robot_base_pose
        super()._load_agent(
            options, sapien.Pose(p=p[:3].tolist(), q=p[3:].tolist())
        )

    def _load_scene(self, options: dict) -> None:
        spec = self._scene_spec

        if spec.workspace.ground:
            build_ground(self.scene, altitude=spec.workspace.ground_z, name="ground")
        if spec.workspace.table:
            ms_actors.build_box(
                self.scene,
                half_sizes=list(DEFAULT_TABLE["half_size"]),
                color=[*DEFAULT_TABLE["color"], 1.0],
                name="table",
                body_type="kinematic",
                initial_pose=sapien.Pose(p=list(DEFAULT_TABLE["center"])),
            )

        for entity in spec.entities:
            self._build_entity(entity)

    def _build_entity(self, e: EntitySpec) -> None:
        color = [*e.color, 1.0]
        pose0 = sapien.Pose()  # real pose set in _initialize_episode
        if e.type == "box":
            ms_actors.build_box(
                self.scene, half_sizes=e.box_half_sizes().tolist(), color=color,
                name=e.name, body_type=e.body, initial_pose=pose0,
            )
        elif e.type == "sphere":
            ms_actors.build_sphere(
                self.scene, radius=float(e.radius or 0.02), color=color,
                name=e.name, body_type=e.body, initial_pose=pose0,
            )
        elif e.type == "cylinder":
            ms_actors.build_cylinder(
                self.scene, radius=float(e.radius or 0.02),
                half_length=float(e.half_length or 0.02), color=color,
                name=e.name, body_type=e.body, initial_pose=pose0,
            )
        elif e.type == "site":
            # Visual-only marker: kinematic, no collision.
            ms_actors.build_sphere(
                self.scene, radius=float(e.radius or 0.02), color=color,
                name=e.name, body_type="kinematic", add_collision=False,
                initial_pose=pose0,
            )
        elif e.type == "mesh":
            path = _resolve_asset(e.uri)
            collision_path = _resolve_asset(e.collision_uri) if e.collision_uri else path
            builder = self.scene.create_actor_builder()
            scale = (e.scale,) * 3
            builder.add_visual_from_file(str(path), scale=scale)
            if e.body != "site":
                builder.add_convex_collision_from_file(str(collision_path), scale=scale)
            builder.set_initial_pose(pose0)
            if e.body == "dynamic":
                builder.build(name=e.name)
            elif e.body == "kinematic":
                builder.build_kinematic(name=e.name)
            else:
                builder.build_static(name=e.name)
        elif e.type == "urdf":
            path = _resolve_asset(e.uri)
            loader = self.scene.create_urdf_loader()
            loader.name = e.name
            loader.fix_root_link = bool(e.fix_root)
            loader.scale = float(e.scale)
            loader.load_multiple_collisions_from_file = True
            articulation = loader.load(str(path), name=e.name)
            articulation.set_pose(sapien.Pose())
        else:  # pragma: no cover — EntitySpec validates types
            raise ValueError(f"unknown entity type {e.type!r}")

    # ── per-episode initialization ─────────────────────────────────────

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        placements = (options or {}).get("placements")
        if placements is None:
            # Bare gym usage: sample with the env's own episode seed. The
            # middleware always passes explicit placements for cross-sim
            # seed parity.
            placements = sample_spawns(
                self._scene_spec, np.random.default_rng(self._fallback_episode_seed())
            )

        with torch.device(self.device):
            for name, placement in placements.items():
                pose = np.asarray(placement["pose"], dtype=np.float64).reshape(7)
                sp = sapien.Pose(p=pose[:3].tolist(), q=pose[3:].tolist())
                if name in self.scene.actors:
                    self.scene.actors[name].set_pose(sp)
                elif name in self.scene.articulations:
                    art = self.scene.articulations[name]
                    art.set_pose(sp)
                    qpos = placement.get("qpos")
                    if qpos is not None:
                        art.set_qpos(self._articulation_qpos(art, qpos))
                else:
                    log.warning("placement for unknown scene entity %r", name)

            if self._robot_init_qpos is not None:
                self.agent.robot.set_qpos(
                    torch.as_tensor(self._robot_init_qpos, dtype=torch.float32)
                )
            p = self._robot_base_pose
            self.agent.robot.set_pose(
                sapien.Pose(p=p[:3].tolist(), q=p[3:].tolist())
            )

    def _fallback_episode_seed(self) -> int:
        seed = getattr(self, "_episode_seed", None)  # BaseEnv per-reset seed array
        if seed is not None:
            return int(np.asarray(seed).reshape(-1)[0])
        return 0

    @staticmethod
    def _articulation_qpos(articulation, qpos) -> torch.Tensor:
        dof = int(np.asarray(articulation.dof).reshape(-1)[0])
        if isinstance(qpos, str):
            if qpos == "zeros":
                return torch.zeros(dof, dtype=torch.float32)
            if qpos == "lower":
                limits = articulation.get_qlimits()
                return torch.as_tensor(limits[..., 0], dtype=torch.float32).reshape(-1)[:dof]
            raise ValueError(f"unknown qpos_init {qpos!r}")
        arr = torch.as_tensor(np.asarray(qpos, dtype=np.float32)).reshape(-1)
        out = torch.zeros(dof, dtype=torch.float32)
        out[: min(dof, arr.numel())] = arr[:dof]
        return out

    # ── sensors / success ─────────────────────────────────────────────

    @property
    def _default_sensor_configs(self):
        configs = []
        for cam in self._scene_spec.cameras:
            configs.append(CameraConfig(
                cam.name,
                pose=sapien_utils.look_at(eye=list(cam.eye), target=list(cam.target)),
                width=cam.width,
                height=cam.height,
                fov=cam.fov,
                near=0.01,
                far=100,
            ))
        return configs

    @property
    def _default_human_render_camera_configs(self):
        return CameraConfig(
            "render_camera",
            pose=sapien_utils.look_at(eye=[1.0, 0.8, 0.8], target=[0.3, 0.0, 0.1]),
            width=640, height=480, fov=1.2, near=0.01, far=100,
        )

    def evaluate(self) -> dict:
        # Success is decided by alpha_gym's predicate layer over projected
        # state, not by the env; report a neutral flag.
        return {
            "success": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        }


__all__ = ["SCENE_ENV_ID", "AlphaGymSceneEnv"]
