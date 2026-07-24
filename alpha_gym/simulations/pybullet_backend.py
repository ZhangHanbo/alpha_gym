"""PyBullet implementation of `SimBackend` (skeleton).

CPU-friendly tertiary backend. Useful for legacy GraspNet baselines and
quick sanity checks where Vulkan/CUDA/Isaac Sim are unavailable. Heavy
features (parallel envs, GPU sim) intentionally not supported.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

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
        num_envs: int = 1,
        device: str = "cpu",
        sim_freq: int = 240,
        control_freq: int = 20,
        gui: bool = False,
        plane: bool = True,
        gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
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
        self._client = self._p.connect(self._p.GUI if gui else self._p.DIRECT)
        self._p.setAdditionalSearchPath(self._p_data.getDataPath(), physicsClientId=self._client)
        self._p.setGravity(*gravity, physicsClientId=self._client)
        self._p.setTimeStep(1.0 / sim_freq, physicsClientId=self._client)
        if plane:
            self._plane = self._p.loadURDF("plane.urdf", physicsClientId=self._client)
        self._robot = self._p.loadURDF(
            embodiment.urdf_path,
            useFixedBase=True,
            physicsClientId=self._client,
        )
        self._step_idx = 0
        self._max_episode_steps = kwargs.get("max_episode_steps")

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
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, ArrayLike]:
        # Instance-local RNG for any future stochastic resets; never touch
        # the process-global numpy RNG from library code.
        self._rng = np.random.default_rng(seed)
        self._p.resetBasePositionAndOrientation(
            self._robot, [0, 0, 0], [0, 0, 0, 1], physicsClientId=self._client
        )
        if self._embodiment.initial_qpos is not None:
            n = self._p.getNumJoints(self._robot, physicsClientId=self._client)
            qpos = self._embodiment.initial_qpos
            for j in range(min(n, len(qpos))):
                self._p.resetJointState(self._robot, j, float(qpos[j]),
                                        physicsClientId=self._client)
        self._step_idx = 0
        return self._observe()

    def step(self, action: ArrayLike) -> Tuple[
        Dict[str, ArrayLike], ArrayLike, ArrayLike, ArrayLike, Dict[str, Any]
    ]:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        n_joints = self._p.getNumJoints(self._robot, physicsClientId=self._client)
        steps = max(1, self._sim_freq // self._control_freq)
        for j in range(min(n_joints, len(action))):
            self._p.setJointMotorControl2(
                self._robot, j, self._p.POSITION_CONTROL,
                targetPosition=float(action[j]),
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
        info: Dict[str, Any] = {"step_idx": self._step_idx}
        return obs, reward, terminated, truncated, info

    def render(self, *, mode: str = "rgb_array", camera: Optional[str] = None) -> ArrayLike:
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

    def get_state(self) -> Dict[str, ArrayLike]:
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

    def set_state(self, state: Dict[str, ArrayLike]) -> None:
        qpos = np.asarray(state["qpos"]).reshape(-1)
        n = self._p.getNumJoints(self._robot, physicsClientId=self._client)
        for j in range(min(n, len(qpos))):
            self._p.resetJointState(self._robot, j, float(qpos[j]),
                                    physicsClientId=self._client)

    def add_actor(
        self,
        *,
        urdf: Optional[str] = None,
        mesh: Optional[str] = None,
        primitive: Optional[Mapping[str, Any]] = None,
        pose: Optional[np.ndarray] = None,
        name: Optional[str] = None,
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
        pose: Optional[np.ndarray] = None,
        name: Optional[str] = None,
        fix_root: bool = False,
    ) -> str:
        return self.add_actor(urdf=urdf, pose=pose, name=name, is_static=fix_root)

    def apply_dr(self, spec: Mapping[str, Any]):
        from alpha_gym.simulations.domain_randomization import apply

        return apply(self, spec, on_missing="skip")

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

    def _observe(self) -> Dict[str, ArrayLike]:
        return self.get_state()
