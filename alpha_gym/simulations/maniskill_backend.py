"""ManiSkill3 implementation of `SimBackend`.

This is the clean, general adapter. It wraps `gym.make` over a ManiSkill3
task environment using the `EmbodimentSpec` to drive robot and controller
selection. Heavy Fetch-specific waypoint logic from the interactive
`alpha_gym/envs/maniskill_env.py` is intentionally NOT carried over — that
lives on in the envs layer for teleop callers that need it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from alpha_gym.simulations.base import (
    ArrayLike,
    EmbodimentSpec,
    SimBackend,
)
from alpha_gym.simulations.domain_randomization.maniskill import ManiSkillDRMixin

_LAZY_GYM = None
_LAZY_TORCH = None


def _import_runtime():
    """Lazy-import torch + gymnasium so module-level import never breaks
    on a box without the maniskill stack."""
    global _LAZY_GYM, _LAZY_TORCH
    if _LAZY_GYM is None:
        import gymnasium as gym  # noqa: WPS433

        # ManiSkill registers its envs on import:
        import mani_skill  # noqa: F401, WPS433
        import torch  # noqa: WPS433
        _LAZY_GYM = gym
        _LAZY_TORCH = torch
    return _LAZY_GYM, _LAZY_TORCH


class ManiSkillBackend(ManiSkillDRMixin, SimBackend):
    """SimBackend wrapping a single ManiSkill3 task environment.

    Pass an explicit `env_id` (e.g. ``"PickCube-v1"``) and the embodiment
    used to spawn the agent; the ManiSkill registry uid comes from
    ``embodiment.extras["maniskill_robot_uids"]``. Live domain randomization
    is provided by `ManiSkillDRMixin` and re-applied on every reset.
    """

    def __init__(
        self,
        *,
        embodiment: EmbodimentSpec,
        env_id: str = "PickCube-v1",
        scene_spec: Any | None = None,
        num_envs: int = 1,
        device: str = "cpu",
        sim_freq: int = 500,
        control_freq: int = 20,
        obs_mode: str = "rgb+depth+state",
        control_mode: str | None = None,
        render_mode: str = "rgb_array",
        sensor_configs: Mapping[str, Any] | None = None,
        sim_config: Any | None = None,
        max_episode_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        gym, torch = _import_runtime()
        self._embodiment = embodiment
        self._num_envs = num_envs
        self._device = device
        self._sim_freq = sim_freq
        self._control_freq = control_freq
        self._scene_spec = scene_spec
        if scene_spec is not None:
            # Owned-scene path: the generic interpreter env builds the spec.
            from alpha_gym.scenes.interpreters.maniskill import SCENE_ENV_ID

            env_id = SCENE_ENV_ID
            kwargs.setdefault("scene_spec", scene_spec)
            if scene_spec.robots:
                robot = scene_spec.robots[0]
                kwargs.setdefault("robot_base_pose", list(robot.base_pose))
                if robot.initial_qpos == "default":
                    if embodiment.initial_qpos is not None:
                        kwargs.setdefault(
                            "robot_init_qpos", np.asarray(embodiment.initial_qpos)
                        )
                else:
                    kwargs.setdefault("robot_init_qpos", np.asarray(robot.initial_qpos))
        self._env_id = env_id
        self._control_mode = control_mode or self._derive_control_mode(embodiment)
        self._last_reset_reconfigured = True

        # The ManiSkill registry key may differ from the embodiment name
        # ("allegro" vs "allegro_hand_right"). extras carries the mapping; an
        # extras value of None means "not available in ManiSkill" — fail
        # loudly so the eval matrix records the cell as skipped with a clear
        # reason. A caller may also pass robot_uids explicitly in sim_kwargs;
        # robot_uids=None there means "the env owns its robot" (single-robot
        # envs like RotateSingleObjectInHand set robot_uids themselves and
        # reject the kwarg).
        if "robot_uids" in kwargs:
            robot_uids = kwargs.pop("robot_uids")
        else:
            robot_uids = embodiment.extras.get("maniskill_robot_uids", embodiment.name)
            if robot_uids is None:
                raise ValueError(
                    f"embodiment {embodiment.name!r} has no ManiSkill robot uid "
                    "(extras['maniskill_robot_uids'] is None); this task cannot "
                    "run on the maniskill backend"
                )

        if sim_config is None:
            from mani_skill.utils.structs.types import SimConfig
            sim_config = SimConfig(sim_freq=sim_freq, control_freq=control_freq)

        make_kwargs: dict[str, Any] = dict(
            obs_mode=obs_mode,
            control_mode=self._control_mode,
            render_mode=render_mode,
            num_envs=num_envs,
            sim_backend="gpu" if device.startswith("cuda") else "cpu",
            sim_config=sim_config,
        )
        if robot_uids is not None:
            make_kwargs["robot_uids"] = robot_uids
        if sensor_configs is not None:
            make_kwargs["sensor_configs"] = dict(sensor_configs)
        if max_episode_steps is not None:
            make_kwargs["max_episode_steps"] = max_episode_steps
        # Pass-through any caller-provided kwargs without overriding the above:
        for key, value in kwargs.items():
            make_kwargs.setdefault(key, value)

        self._env = gym.make(env_id, **make_kwargs)
        self._last_obs, _ = self._env.reset()

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _derive_control_mode(embodiment: EmbodimentSpec) -> str:
        """Pick a sensible default ManiSkill control_mode from the embodiment."""
        if embodiment.controller_layout is not None:
            return embodiment.controller_layout.name
        # Heuristic: dexterous hands prefer joint-pos; arms accept ee-delta-pose
        if "leap" in embodiment.name or "hand" in embodiment.name:
            return "pd_joint_pos"
        return "pd_ee_delta_pose"

    # ── SimBackend protocol ─────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "maniskill"

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def embodiment(self) -> EmbodimentSpec:
        return self._embodiment

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:  # noqa: BLE001 — close errors are non-fatal
            pass

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, ArrayLike]:
        if self._scene_spec is not None and seed is not None:
            # Middleware-side spawn sampling: the SAME concrete placements
            # for the same seed on EVERY simulator (cross-sim parity).
            from alpha_gym.scenes.spec import sample_spawns

            options = dict(options or {})
            options.setdefault(
                "placements",
                sample_spawns(self._scene_spec, np.random.default_rng(seed)),
            )
        obs, reset_info = self._env.reset(seed=seed, options=options)
        self._last_reset_reconfigured = bool(reset_info.get("reconfigure", False))
        # Re-apply the active DR spec: reconfiguring envs rebuild the whole
        # scene each episode, and even persistent scenes re-place the table.
        # The originals cache makes multiplicative axes idempotent.
        self._dr_on_reset(seed=seed, reconfigured=self._last_reset_reconfigured)
        if self._dr_spec:
            from alpha_gym.simulations import domain_randomization as dr

            self._dr_report = dr.apply(self, self._dr_spec, on_missing="skip")
        obs = self._dr_postprocess_obs(obs)
        self._last_obs = obs
        return obs

    def step(self, action: ArrayLike) -> tuple[
        dict[str, ArrayLike], ArrayLike, ArrayLike, ArrayLike, dict[str, Any]
    ]:
        obs, reward, terminated, truncated, info = self._env.step(action)
        # Enrich info with task-relevant scalars (door_qpos, cube_pose, …)
        # so success predicates evaluate on real state instead of falling
        # back to the env's native success flag. setdefault: never clobber
        # the env's own keys. Scalar projection only makes sense per-env.
        if self._num_envs == 1 and isinstance(info, dict):
            if self._scene_spec is not None:
                # Owned scene: sim-agnostic declarative projection through
                # the named-entity state API.
                from alpha_gym.scenes import projection as scene_projection

                for key, value in scene_projection.evaluate(
                    self._scene_spec.task.projection, self
                ).items():
                    info.setdefault(key, value)
            else:
                # Upstream env: legacy per-env-id projector table.
                from alpha_gym.simulations import state_projection

                for key, value in state_projection.project(
                    self._env_id, self._env.unwrapped
                ).items():
                    info.setdefault(key, value)
        obs = self._dr_postprocess_obs(obs)
        self._last_obs = obs
        return obs, reward, terminated, truncated, info

    def render(self, *, mode: str = "rgb_array", camera: str | None = None) -> ArrayLike:
        # ManiSkill's env.render() uses the configured render_mode.
        # `camera` selection is not directly exposed by gym.make; advanced
        # callers should reach into `self._env.unwrapped.scene.cameras`.
        return self._env.render()

    def get_state(self) -> dict[str, ArrayLike]:
        unwrapped = self._env.unwrapped
        # ManiSkill exposes scene.get_sim_state()/set_sim_state() in v3.
        scene = getattr(unwrapped, "scene", None)
        if scene is None or not hasattr(scene, "get_sim_state"):
            raise NotImplementedError(
                "Underlying ManiSkill env does not expose get_sim_state(); "
                "consider using TaskSpec-driven save/load instead."
            )
        return {"sim_state": scene.get_sim_state()}

    def set_state(self, state: dict[str, ArrayLike]) -> None:
        unwrapped = self._env.unwrapped
        scene = getattr(unwrapped, "scene", None)
        if scene is None or not hasattr(scene, "set_sim_state"):
            raise NotImplementedError(
                "Underlying ManiSkill env does not expose set_sim_state()."
            )
        scene.set_sim_state(state["sim_state"])

    def add_actor(
        self,
        *,
        urdf: str | None = None,
        mesh: str | None = None,
        primitive: Mapping[str, Any] | None = None,
        pose: np.ndarray | None = None,
        name: str | None = None,
        is_static: bool = False,
    ) -> str:
        # Direct scene mutation in ManiSkill happens inside the task's
        # `_load_scene`; for runtime additions wrap your own task. Surfacing
        # this as NotImplementedError until a concrete task asks for it.
        raise NotImplementedError(
            "Runtime add_actor not yet wired; subclass a ManiSkill task and "
            "build the actor in `_load_scene` instead."
        )

    def add_articulation(
        self,
        *,
        urdf: str,
        pose: np.ndarray | None = None,
        name: str | None = None,
        fix_root: bool = False,
    ) -> str:
        raise NotImplementedError(
            "Runtime add_articulation not yet wired; subclass a ManiSkill task and "
            "load the articulation in `_load_scene` instead."
        )

    def apply_dr(self, spec: Mapping[str, Any]):
        from alpha_gym.simulations import domain_randomization as dr

        self._dr_state_init()
        # Spec REPLACEMENT semantics: obs-noise sigmas are post-processing
        # state, so a new spec without noise axes must drop stale sigmas.
        # (Scene mutations from absent axes stay latched until the env's own
        # reset logic or a reconfigure restores them — documented in the
        # mixin.)
        self._dr_obs_noise.clear()
        report = dr.apply(self, spec, on_missing="skip")
        self._dr_spec = dict(spec)
        self._dr_report = report
        return report

    # ── Named-entity state API (owned SceneSpec scenes) ────────────────────

    def _handles(self):
        u = self._env.unwrapped
        return u.scene.actors, u.scene.articulations

    def entity_names(self):
        actors, articulations = self._handles()
        return sorted(set(actors) | set(articulations))

    def _entity(self, name: str):
        actors, articulations = self._handles()
        obj = actors.get(name) or articulations.get(name)
        if obj is None:
            raise KeyError(f"no scene entity {name!r}; known: {self.entity_names()}")
        return obj

    def _articulation(self, name: str):
        _, articulations = self._handles()
        if name not in articulations:
            raise KeyError(
                f"no articulation {name!r}; known: {sorted(articulations)}"
            )
        return articulations[name]

    def get_entity_pose(self, name: str) -> np.ndarray:
        from alpha_gym.scenes.spec import canonicalize_pose_wxyz
        from alpha_gym.simulations.obs_utils import to_numpy

        raw = to_numpy(self._entity(name).pose.raw_pose).reshape(-1)[:7]
        return canonicalize_pose_wxyz(raw)

    def set_entity_pose(self, name: str, pose: np.ndarray) -> None:
        import sapien

        pose = np.asarray(pose, dtype=np.float64).reshape(7)
        self._entity(name).set_pose(
            sapien.Pose(p=pose[:3].tolist(), q=pose[3:].tolist())
        )

    def get_joint_qpos(self, name: str, joint: str | None = None) -> np.ndarray:
        from alpha_gym.simulations.obs_utils import to_numpy

        articulation = self._articulation(name)
        if joint is None:
            return to_numpy(articulation.qpos).reshape(-1)
        jmap = articulation.active_joints_map
        if joint not in jmap:
            raise KeyError(f"{name!r} has no active joint {joint!r}; known: {sorted(jmap)}")
        return float(to_numpy(jmap[joint].qpos).reshape(-1)[0])

    def get_joint_open_frac(self, name: str, joint: str | None = None) -> float:
        from alpha_gym.simulations.obs_utils import to_numpy

        articulation = self._articulation(name)
        jmap = articulation.active_joints_map
        j = jmap[joint] if joint is not None else next(iter(jmap.values()))
        q = float(to_numpy(j.qpos).reshape(-1)[0])
        limits = to_numpy(j.limits).reshape(-1)
        lo, hi = float(limits[0]), float(limits[1])
        return (q - lo) / max(hi - lo, 1e-6)

    def get_robot_qpos(self) -> np.ndarray:
        from alpha_gym.simulations.obs_utils import to_numpy

        return to_numpy(self._env.unwrapped.agent.robot.get_qpos()).reshape(-1)

    # ── Convenience accessors (not on ABC) ─────────────────────────────────

    @property
    def gym_env(self):
        """The underlying gymnasium env, for callers needing direct access."""
        return self._env

    @property
    def last_obs(self) -> dict[str, ArrayLike]:
        return self._last_obs
