"""PyBullet implementation of `SimBackend` (skeleton).

CPU-friendly tertiary backend. Useful for legacy GraspNet baselines and
quick sanity checks where Vulkan/CUDA/Isaac Sim are unavailable. Heavy
features (parallel envs, GPU sim) intentionally not supported.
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


def _import_pybullet():
    """Lazy import; raise a clear error if pybullet isn't installed."""
    try:
        import pybullet as p  # noqa: WPS433
        import pybullet_data  # noqa: WPS433
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyBullet is not installed. Run `pip install -e .[pybullet]` or "
            "`pip install pybullet>=3.2`."
        ) from exc
    return p, pybullet_data


class PyBulletBackend(SimBackend):
    """Single-env PyBullet backend.

    Loads the embodiment URDF and steps physics. Sensors are minimal:
    `render` returns a synthetic camera image via `getCameraImage`. Parallel
    envs are not supported (`num_envs` must be 1).
    """

    def __init__(
        self,
        *,
        embodiment: EmbodimentSpec,
        scene_spec: Any | None = None,
        num_envs: int = 1,
        device: str = "cpu",
        sim_freq: int = 240,
        control_freq: int = 20,
        gui: bool = False,
        plane: bool = True,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        **kwargs: Any,
    ) -> None:
        if num_envs != 1:
            raise ValueError("PyBulletBackend only supports num_envs=1.")
        if device != "cpu":
            raise ValueError("PyBulletBackend only supports device='cpu'.")
        self._p, self._p_data = _import_pybullet()
        self._embodiment = embodiment
        self._num_envs = 1
        self._sim_freq = sim_freq
        self._control_freq = control_freq
        self._scene_spec = scene_spec
        self._scene_handles = None
        self._client = self._p.connect(self._p.GUI if gui else self._p.DIRECT)
        self._p.setAdditionalSearchPath(self._p_data.getDataPath(), physicsClientId=self._client)
        self._p.setGravity(*gravity, physicsClientId=self._client)
        self._p.setTimeStep(1.0 / sim_freq, physicsClientId=self._client)

        if scene_spec is not None:
            # Owned-scene path: workspace + entities from the interpreter,
            # robot URDF from the per-backend variant (glb-vs-obj reality).
            from alpha_gym.scenes.interpreters.pybullet import build_scene
            from alpha_gym.simulations.embodiments import resolve_urdf

            self._scene_handles = build_scene(self._p, self._client, scene_spec)
            robot_urdf = resolve_urdf(embodiment, "pybullet")
            robot_name = scene_spec.robots[0].name if scene_spec.robots else "robot"
            self._robot_base_pose = np.asarray(
                scene_spec.robots[0].base_pose if scene_spec.robots
                else [0, 0, 0, 1, 0, 0, 0], dtype=np.float64,
            )
            self._robot = self._p.loadURDF(
                robot_urdf, useFixedBase=True, physicsClientId=self._client,
            )
            self._scene_handles.register(robot_name, self._robot)
            self._robot_name = robot_name
            self._apply_robot_base_pose()
        else:
            if plane:
                self._plane = self._p.loadURDF("plane.urdf", physicsClientId=self._client)
            self._robot = self._p.loadURDF(
                embodiment.urdf_path,
                useFixedBase=True,
                physicsClientId=self._client,
            )
        self._step_idx = 0
        self._max_episode_steps = kwargs.get("max_episode_steps")

    def _apply_robot_base_pose(self) -> None:
        from alpha_gym.scenes.spec import quat_wxyz_to_xyzw

        p = self._robot_base_pose
        self._p.resetBasePositionAndOrientation(
            self._robot, p[:3].tolist(), quat_wxyz_to_xyzw(p[3:]).tolist(),
            physicsClientId=self._client,
        )

    # ── SimBackend protocol ─────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "pybullet"

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def embodiment(self) -> EmbodimentSpec:
        return self._embodiment

    def close(self) -> None:
        try:
            self._p.disconnect(physicsClientId=self._client)
        except Exception:  # noqa: BLE001
            pass

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, ArrayLike]:
        # Instance-local RNG for any future stochastic resets; never touch
        # the process-global numpy RNG from library code.
        self._rng = np.random.default_rng(seed)

        if self._scene_spec is not None:
            self._apply_robot_base_pose()
        else:
            self._p.resetBasePositionAndOrientation(
                self._robot, [0, 0, 0], [0, 0, 0, 1], physicsClientId=self._client
            )
        if self._embodiment.initial_qpos is not None:
            self._reset_robot_qpos(self._embodiment.initial_qpos)

        if self._scene_spec is not None:
            # Same middleware sampler + seed → same placements as every
            # other backend (cross-sim parity).
            from alpha_gym.scenes.interpreters.pybullet import apply_placements
            from alpha_gym.scenes.spec import sample_spawns

            placements = (options or {}).get("placements")
            if placements is None:
                placements = sample_spawns(
                    self._scene_spec, np.random.default_rng(seed if seed is not None else 0)
                )
            apply_placements(self._p, self._client, self._scene_handles,
                             self._scene_spec, placements)

        self._step_idx = 0
        return self._observe()

    def _reset_robot_qpos(self, qpos) -> None:
        """Set movable robot joints from a flat qpos array (fixed joints skipped)."""
        n = self._p.getNumJoints(self._robot, physicsClientId=self._client)
        arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
        movable = [
            j for j in range(n)
            if self._p.getJointInfo(self._robot, j, physicsClientId=self._client)[2]
            != self._p.JOINT_FIXED
        ]
        for i, j in enumerate(movable):
            if i < arr.size:
                self._p.resetJointState(self._robot, j, float(arr[i]),
                                        physicsClientId=self._client)

    def _movable_joints(self) -> list[int]:
        cached = getattr(self, "_movable_joint_cache", None)
        if cached is None:
            n = self._p.getNumJoints(self._robot, physicsClientId=self._client)
            cached = [
                j for j in range(n)
                if self._p.getJointInfo(self._robot, j, physicsClientId=self._client)[2]
                != self._p.JOINT_FIXED
            ]
            self._movable_joint_cache = cached
        return cached

    def step(self, action: ArrayLike) -> tuple[
        dict[str, ArrayLike], ArrayLike, ArrayLike, ArrayLike, dict[str, Any]
    ]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        steps = max(1, self._sim_freq // self._control_freq)
        # Drive MOVABLE joints in order — raw joint indices include fixed
        # joints and would silently misalign the action vector.
        for i, j in enumerate(self._movable_joints()):
            if i >= len(action):
                break
            self._p.setJointMotorControl2(
                self._robot, j, self._p.POSITION_CONTROL,
                targetPosition=float(action[i]),
                physicsClientId=self._client,
            )
        for _ in range(steps):
            self._p.stepSimulation(physicsClientId=self._client)
        self._step_idx += 1
        obs = self._observe()
        reward = np.float32(0.0)
        terminated = np.bool_(False)
        truncated = np.bool_(
            self._max_episode_steps is not None
            and self._step_idx >= self._max_episode_steps
        )
        info: dict[str, Any] = {"step_idx": self._step_idx}
        if self._scene_spec is not None:
            from alpha_gym.scenes import projection as scene_projection

            for key, value in scene_projection.evaluate(
                self._scene_spec.task.projection, self
            ).items():
                info.setdefault(key, value)
        return obs, reward, terminated, truncated, info

    def render(self, *, mode: str = "rgb_array", camera: str | None = None) -> ArrayLike:
        if not self._embodiment.cameras:
            width, height = 256, 256
        else:
            cam = self._embodiment.cameras[0]
            width, height = cam.width, cam.height
        view = self._p.computeViewMatrix(
            cameraEyePosition=[1.5, 0, 1.0],
            cameraTargetPosition=[0, 0, 0.5],
            cameraUpVector=[0, 0, 1],
        )
        proj = self._p.computeProjectionMatrixFOV(
            fov=60.0, aspect=width / height, nearVal=0.05, farVal=10.0
        )
        _, _, rgba, _, _ = self._p.getCameraImage(
            width, height, view, proj, physicsClientId=self._client
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        sigma = getattr(self, "_dr_rgb_sigma", 0.0)
        if sigma > 0:
            rng = getattr(self, "_rng", None) or np.random.default_rng(0)
            noise = rng.normal(0.0, sigma * 255.0, size=rgb.shape)
            rgb = np.clip(rgb.astype(np.float64) + noise, 0, 255).astype(np.uint8)
        return rgb

    def get_state(self) -> dict[str, ArrayLike]:
        n = self._p.getNumJoints(self._robot, physicsClientId=self._client)
        qpos = np.array(
            [self._p.getJointState(self._robot, j, physicsClientId=self._client)[0] for j in range(n)],
            dtype=np.float32,
        )
        qvel = np.array(
            [self._p.getJointState(self._robot, j, physicsClientId=self._client)[1] for j in range(n)],
            dtype=np.float32,
        )
        return {"qpos": qpos, "qvel": qvel}

    def set_state(self, state: dict[str, ArrayLike]) -> None:
        qpos = np.asarray(state["qpos"]).reshape(-1)
        n = self._p.getNumJoints(self._robot, physicsClientId=self._client)
        for j in range(min(n, len(qpos))):
            self._p.resetJointState(self._robot, j, float(qpos[j]),
                                    physicsClientId=self._client)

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
        if urdf is None:
            raise NotImplementedError("PyBullet add_actor only supports urdf= for now.")
        body = self._p.loadURDF(
            urdf, useFixedBase=is_static, physicsClientId=self._client
        )
        if pose is not None:
            pos = pose[:3, 3].tolist()
            self._p.resetBasePositionAndOrientation(
                body, pos, [0, 0, 0, 1], physicsClientId=self._client
            )
        return name or f"actor_{body}"

    def add_articulation(
        self,
        *,
        urdf: str,
        pose: np.ndarray | None = None,
        name: str | None = None,
        fix_root: bool = False,
    ) -> str:
        return self.add_actor(urdf=urdf, pose=pose, name=name, is_static=fix_root)

    def apply_dr(self, spec: Mapping[str, Any]):
        from alpha_gym.simulations.domain_randomization import apply

        return apply(self, spec, on_missing="skip")

    # ── Named-entity state API (owned SceneSpec scenes) ────────────────────

    def _require_handles(self):
        if self._scene_handles is None:
            raise NotImplementedError(
                "PyBulletBackend state API needs a SceneSpec (scene_spec=)"
            )
        return self._scene_handles

    def entity_names(self):
        return sorted(self._require_handles().bodies)

    def get_entity_pose(self, name: str) -> np.ndarray:
        return self._require_handles().entity_pose(name)

    def set_entity_pose(self, name: str, pose: np.ndarray) -> None:
        self._require_handles().set_entity_pose(name, pose)

    def get_joint_qpos(self, name: str, joint: str | None = None):
        return self._require_handles().joint_qpos(name, joint)

    def get_joint_open_frac(self, name: str, joint: str | None = None) -> float:
        return self._require_handles().joint_open_frac(name, joint)

    def get_robot_qpos(self) -> np.ndarray:
        states = self._p.getJointStates(
            self._robot, self._movable_joints(), physicsClientId=self._client)
        return np.asarray([s[0] for s in states], dtype=np.float64)

    # ── DR handlers (minimal smoke-backend support) ────────────────────────

    def _dr_table_friction(self, k: Any) -> None:
        from alpha_gym.simulations.domain_randomization import DRSkip

        if not hasattr(self, "_plane"):
            raise DRSkip("no ground plane loaded")
        k = float(k)
        if not hasattr(self, "_dr_plane_friction_orig"):
            info = self._p.getDynamicsInfo(self._plane, -1, physicsClientId=self._client)
            self._dr_plane_friction_orig = float(info[1])  # lateral friction
        self._p.changeDynamics(
            self._plane, -1,
            lateralFriction=self._dr_plane_friction_orig * k,
            physicsClientId=self._client,
        )

    def _dr_rgb_noise(self, sigma: Any) -> None:
        self._dr_rgb_sigma = float(sigma)

    # ── Helpers ────────────────────────────────────────────────────────────

    def _observe(self) -> dict[str, ArrayLike]:
        return self.get_state()
