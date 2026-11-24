"""Single or dual Franka provider; both arms advance within one synchronous Step."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from alpha_gym.remote.codec import Record

from .contract import (
    CAMERA,
    CONTRACT,
    DUAL_CONTRACT,
    DUAL_ROBOTS,
    DUAL_SCENE,
    HEIGHT,
    HOME,
    ISAAC_VERSION,
    JOINT_NAMES,
    PHYSICS_DT,
    SCENE,
    SUBSTEPS,
    WIDTH,
    cube_position,
    validate_action,
)


class Engine(Protocol):
    joint_limits: np.ndarray
    isaac_version: str

    def reset(self, position: np.ndarray) -> None: ...
    def apply(self, joint_positions: np.ndarray, width: float | np.ndarray) -> None: ...
    def step(self) -> None: ...
    def clock(self) -> tuple[int, float]: ...
    def state(self) -> dict[str, Any]: ...
    def capture(self) -> dict[str, Any]: ...
    def idle(self) -> None: ...
    def close(self) -> None: ...


class IsaacFrankaProvider:
    def __init__(self, engine: Engine, *, horizon: int = 200, dual: bool = False) -> None:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        self.engine = engine
        self.horizon = horizon
        self.control_step = 0
        self.dual = dual
        self.robot_names = DUAL_ROBOTS if dual else ("franka",)
        self.contract = DUAL_CONTRACT if dual else CONTRACT

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "isaacsim",
            "scene": DUAL_SCENE if self.dual else SCENE,
            "diagnostic": True,
            "num_envs": 1,
            "versions": {"isaacsim_target": ISAAC_VERSION, "isaacsim": self.engine.isaac_version},
            "action": {
                "contract": self.contract,
                "frame": "joint",
                "dim": 8 * len(self.robot_names),
                "arm_order": self.robot_names,
                "joint_unit": "rad",
                "gripper_unit": "m",
                "joint_limits": self.engine.joint_limits.copy(),
                "home": np.tile(np.r_[HOME, 0.08], len(self.robot_names)),
            },
            "robot_names": self.robot_names,
            "entity_names": ("cube",),
            "joint_names": {name: JOINT_NAMES for name in self.robot_names},
            "state_units": {"position": "m", "joint_position": "rad", "quaternion": "wxyz"},
            "physics_dt": PHYSICS_DT,
            "control_dt": PHYSICS_DT * SUBSTEPS,
            "substeps_per_control": SUBSTEPS,
            "horizon": self.horizon,
            "cameras": {
                CAMERA: {
                    "width": getattr(self.engine, "width", WIDTH),
                    "height": getattr(self.engine, "height", HEIGHT),
                    "rgb_dtype": "uint8",
                    "depth_dtype": "float32",
                    "depth_unit": "m",
                    "invalid_depth": 0,
                    "depth_kind": "distance_to_image_plane",
                    "axes": "opencv",
                }
            },
            "capabilities": {
                "contacts": "unsupported",
                "snapshot": False,
                "realtime": False,
                "task_reward": False,
            },
        }

    def _states(self) -> dict[str, Any]:
        state = self.engine.state()
        robots = state["robots"] if "robots" in state else {"franka": state["robot"]}
        return {
            "robots": {
                name: Record("RobotState", {"name": name, **robots[name]}) for name in self.robot_names
            },
            "entities": {"cube": Record("EntityState", {"name": "cube", **state["cube"]})},
            # null + capability is intentionally distinct from an observed empty contact tuple.
            "contacts": None,
        }

    @staticmethod
    def _observation(states: dict[str, Any]) -> dict[str, Any]:
        robots = states["robots"]
        key = "robot" if len(robots) == 1 else "robots"
        return {
            key: next(iter(robots.values())) if len(robots) == 1 else robots,
            "cube": states["entities"]["cube"],
        }

    def reset(self, seed: int) -> dict[str, Any]:
        self.engine.reset(cube_position(seed))
        self.control_step = 0
        states = self._states()
        return {"observation": self._observation(states), **states}

    def validate_action(self, values: np.ndarray, contract: str, frame: str) -> None:
        if contract != self.contract or values.shape != (8 * len(self.robot_names),):
            raise ValueError("action must match the declared Franka arm order and dimensions")
        if self.dual:
            for i, arm_action in enumerate(values.reshape(2, 8)):
                validate_action(arm_action, CONTRACT, frame, self.engine.joint_limits[i])
        else:
            validate_action(values, contract, frame, self.engine.joint_limits)

    def step(self, values: np.ndarray, contract: str, frame: str) -> dict[str, Any]:
        self.validate_action(values, contract, frame)
        if self.control_step >= self.horizon:
            raise ValueError("episode finished; reset required")
        before_step, before_time = self.engine.clock()
        if self.dual:
            arm_actions = values.reshape(2, 8)
            self.engine.apply(arm_actions[:, :7], arm_actions[:, 7])
        else:
            self.engine.apply(values[:7], float(values[7]))
        for _ in range(SUBSTEPS):
            self.engine.step()
        after_step, after_time = self.engine.clock()
        if after_step - before_step != SUBSTEPS or not np.isclose(
            after_time - before_time, SUBSTEPS * PHYSICS_DT, rtol=0, atol=1e-8
        ):
            raise RuntimeError("Isaac did not execute the declared physical substeps")
        self.control_step += 1
        states = self._states()
        result = Record(
            "StepResult",
            {
                "observation": self._observation(states),
                "reward": 0.0,
                "terminated": False,
                "truncated": self.control_step >= self.horizon,
                "info": {"diagnostic": True, "task_success": None, "contacts_available": False},
            },
        )
        return {"result": result, **states}

    def clock(self) -> tuple[int, int, float]:
        physics, time = self.engine.clock()
        return self.control_step, physics, time

    def render(self, camera: str) -> Record:
        if camera != CAMERA:
            raise ValueError("unknown camera")
        before = self.clock()
        frame = self.engine.capture()
        if self.clock() != before:
            raise RuntimeError("camera capture advanced physics")
        return Record(
            "CameraFrame",
            {
                "name": camera,
                **frame,
                "control_step": before[0],
                "physics_step": before[1],
            },
        )

    def idle(self) -> None:
        before = self.clock()
        self.engine.idle()
        if self.clock() != before:
            raise RuntimeError("idle advanced physics")

    def close(self) -> None:
        self.engine.close()
