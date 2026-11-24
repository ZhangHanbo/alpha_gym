"""Explicit dual-arm position commands on native Isaac, independent of PyBullet.

This diagnostic adapter shares action semantics, not PyBullet contact policy or
task rewards. Asset gains/limits remain observable backend configuration.
"""

from __future__ import annotations

import numpy as np

from alpha_gym.remote.codec import Record

from .adapter import IsaacFrankaProvider
from .contract import DUAL_ROBOTS, HOME, PHYSICS_DT, SUBSTEPS

POSITION_CONTRACT = "dual_franka_joint_position_width_force_v1"
ROBOT_ORDER = ("left", "right")
MAX_FORCE_N = 40.0
SPEED_FRACTION = 0.82
WIDTH_SPEED_M_S = 0.08


def validate_position(values: np.ndarray, contract: str, frame: str) -> np.ndarray:
    if contract != POSITION_CONTRACT or frame != "joint":
        raise ValueError("expected dual Franka position/width/force contract in joint frame")
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (18,) or not np.isfinite(values).all():
        raise ValueError("position action must contain 18 finite numbers")
    rows = values.reshape(2, 9)
    if np.any(rows[:, 7] < 0) or np.any(rows[:, 7] > 0.08):
        raise ValueError("gripper width outside [0, 0.08] m")
    if np.any(rows[:, 8] < 0) or np.any(rows[:, 8] > MAX_FORCE_N):
        raise ValueError("per-finger force limit outside [0, 40] N")
    return rows.copy()


def position_reference(rows, q, widths, limits, velocities):
    """Same rate and width limiting semantics as the public PyBullet controller."""
    dt = PHYSICS_DT * SUBSTEPS
    lower, upper = limits[..., 0], limits[..., 1]
    desired = np.clip(rows[:, :7], lower, upper)
    maximum = SPEED_FRACTION * velocities * dt
    limited = rows.copy()
    limited[:, :7] = np.clip(q + np.clip(desired - q, -maximum, maximum), lower, upper)
    limited[:, 7] = np.clip(
        rows[:, 7],
        np.maximum(0, widths - WIDTH_SPEED_M_S * dt),
        np.minimum(0.08, widths + WIDTH_SPEED_M_S * dt),
    )
    return limited


class IsaacPositionProvider(IsaacFrankaProvider):
    """One position-control tick, both arms, followed by twelve actual PhysX steps."""

    def __init__(self, engine, *, horizon=320):
        super().__init__(engine, horizon=horizon, dual=True)
        self.contract = POSITION_CONTRACT
        self.robot_names = ROBOT_ORDER

    def _states(self):
        state = self.engine.state()
        return {
            "robots": {
                name: Record("RobotState", {"name": name, **state["robots"][native]})
                for name, native in zip(ROBOT_ORDER, DUAL_ROBOTS, strict=True)
            },
            "entities": {"cube": Record("EntityState", {"name": "cube", **state["cube"]})},
            "contacts": None,
        }

    def describe(self):
        result = super().describe()
        result["action"].update(
            contract=POSITION_CONTRACT,
            dim=18,
            arm_order=ROBOT_ORDER,
            force_unit="N per finger",
            home=np.tile(np.r_[HOME, 0.08, 20.0], 2),
            max_velocities=self.engine.max_velocities.copy(),
            max_force_n=MAX_FORCE_N,
            speed_fraction=SPEED_FRACTION,
            gripper_width_speed_m_s=WIDTH_SPEED_M_S,
        )
        result["actuators"] = self.engine.actuator_properties()
        result["capabilities"].update(
            actual_command_readback=True,
            collision_supervisor=False,
            position_control=True,
            velocity_control=False,
        )
        return result

    def validate_action(self, values, contract, frame):
        validate_position(values, contract, frame)

    def step(self, values, contract, frame):
        rows = validate_position(values, contract, frame)
        if self.control_step >= self.horizon:
            raise ValueError("episode finished; reset required")
        states = self._states()
        q = np.stack([states["robots"][n].fields["qpos"] for n in ROBOT_ORDER])
        widths = np.array([states["robots"][n].fields["gripper_width_m"] for n in ROBOT_ORDER])
        limited = position_reference(rows, q, widths, self.engine.joint_limits, self.engine.max_velocities)
        before_step, before_time = self.engine.clock()
        for i in range(1, SUBSTEPS + 1):
            fraction = i / SUBSTEPS
            self.engine.apply(
                q + fraction * (limited[:, :7] - q),
                widths + fraction * (limited[:, 7] - widths),
                limited[:, 8],
            )
            self.engine.step()
        after_step, after_time = self.engine.clock()
        if after_step - before_step != SUBSTEPS or not np.isclose(
            after_time - before_time, PHYSICS_DT * SUBSTEPS, atol=1e-8, rtol=0
        ):
            raise RuntimeError("Isaac violated the synchronous physical-step contract")
        readback = self.engine.command_readback()
        expected = np.column_stack((limited[:, :7], limited[:, 7] / 2, limited[:, 7] / 2))
        if not np.allclose(readback["joint_targets"], expected, atol=1e-6, rtol=0) or not np.allclose(
            readback["finger_force_limits_n"], np.repeat(limited[:, 8:9], 2, axis=1), atol=1e-5, rtol=0
        ):
            raise RuntimeError("PhysX actuator readback differs from the recorded command")
        self.control_step += 1
        states = self._states()
        result = Record(
            "StepResult",
            {
                "observation": self._observation(states),
                "reward": 0.0,
                "terminated": False,
                "truncated": self.control_step >= self.horizon,
                "info": {
                    "diagnostic": True,
                    "task_success": None,
                    "contacts_available": False,
                    "requested_action": rows.ravel().copy(),
                    "motor_command": limited.ravel().copy(),
                    "motor_contract": POSITION_CONTRACT,
                    "actuator_readback": readback,
                    "joint_limit_clipped": bool(
                        np.any(
                            rows[:, :7]
                            != np.clip(
                                rows[:, :7],
                                self.engine.joint_limits[..., 0],
                                self.engine.joint_limits[..., 1],
                            )
                        )
                    ),
                },
            },
        )
        return {"result": result, **states}
