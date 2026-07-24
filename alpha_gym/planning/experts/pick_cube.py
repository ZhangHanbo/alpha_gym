"""Planned pick-cube expert: plan → descend → grasp → lift to the goal.

A STATEFUL, BINDABLE policy: the generator/runner call
``expert.bind(backend, spec)`` at every episode start, giving the expert
the middleware state API (exact cube/goal poses via `get_entity_pose`) and
a fresh phase machine; per-step calls then just pop pre-planned actions.

This is the end-to-end validation of the whole scene architecture:
SceneSpec → interpreter → state API → mplib planning → per-sim execution →
declarative projection → success predicate. It also finally provides real
(non-zero-policy) demonstrations for BC.

Assumptions (validated by the capability/planning gates): Franka-class arm
in ``pd_joint_pos`` (7 arm targets + 1 gripper), robot base at the origin,
scene entities named ``cube`` and ``goal``. The 4 cm cube fits the Panda's
8 cm opening at ANY yaw (diagonal 5.7 cm), so a constant top-down grasp
orientation suffices.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np

from alpha_gym.planning.executors import GRIPPER_CLOSED, GRIPPER_OPEN, make_action
from alpha_gym.planning.planner import MotionPlanner, PlanningError

log = logging.getLogger(__name__)

_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])   # TCP z pointing down (wxyz)
_PRE_GRASP_DZ = 0.12
_GRASP_TCP_Z = 0.02        # TCP at cube-center height
_CLOSE_STEPS = 12
_SETTLE_STEPS = 4


class PickCubeExpert:
    """Bindable planned policy for the owned ``pick_cube`` scene."""

    name = "pick_cube_expert"

    def __init__(self) -> None:
        self._backend: Any = None
        self._planner: MotionPlanner | None = None
        self._action_dim = 8
        self._queue: deque[np.ndarray] = deque()
        self._phase = "unbound"
        self._hold_arm: np.ndarray | None = None
        self._hold_gripper = GRIPPER_OPEN

    # ── lifecycle ─────────────────────────────────────────────────────

    def bind(self, backend: Any, spec: Any) -> None:
        """Called at every episode start (fresh plans, fresh phase)."""
        self._backend = backend
        embodiment = backend.embodiment
        layout = embodiment.controller_layout
        self._action_dim = int(layout.action_dim) if layout else 8
        if self._planner is None or self._planner.embodiment is not embodiment:
            self._planner = MotionPlanner(
                embodiment, control_dt=1.0 / backend._control_freq
                if hasattr(backend, "_control_freq") else 1.0 / 20.0,
            )
        self._queue.clear()
        self._phase = "to_pre_grasp"
        self._hold_arm = None
        self._hold_gripper = GRIPPER_OPEN

    # ── phase machine ─────────────────────────────────────────────────

    def _enqueue(self, trajectory: np.ndarray, gripper: float) -> None:
        for row in np.asarray(trajectory, dtype=np.float64):
            self._queue.append(make_action(row, gripper, self._action_dim))
            self._hold_arm = np.asarray(row, dtype=np.float64)
        self._hold_gripper = gripper

    def _enqueue_hold(self, steps: int, gripper: float) -> None:
        arm = self._hold_arm
        if arm is None:
            arm = np.asarray(self._backend.get_robot_qpos(), dtype=np.float64)[:7]
            self._hold_arm = arm
        for _ in range(steps):
            self._queue.append(make_action(arm, gripper, self._action_dim))
        self._hold_gripper = gripper

    def _pose_over(self, xyz: np.ndarray, z: float) -> np.ndarray:
        return np.concatenate([[float(xyz[0]), float(xyz[1]), float(z)], _DOWN_QUAT])

    def _advance_phase(self) -> None:
        backend = self._backend
        qpos = np.asarray(backend.get_robot_qpos(), dtype=np.float64)
        try:
            if self._phase == "to_pre_grasp":
                cube = backend.get_entity_pose("cube")
                traj = self._planner.plan_to_pose(
                    self._pose_over(cube, cube[2] + _PRE_GRASP_DZ), qpos)
                self._enqueue(traj, GRIPPER_OPEN)
                self._phase = "descend"
            elif self._phase == "descend":
                cube = backend.get_entity_pose("cube")   # re-read: may have settled
                traj = self._planner.screw_to_pose(
                    self._pose_over(cube, max(float(cube[2]), _GRASP_TCP_Z)), qpos)
                self._enqueue(traj, GRIPPER_OPEN)
                self._phase = "close"
            elif self._phase == "close":
                self._enqueue_hold(_CLOSE_STEPS, GRIPPER_CLOSED)
                self._phase = "to_goal"
            elif self._phase == "to_goal":
                goal = backend.get_entity_pose("goal")
                try:
                    traj = self._planner.screw_to_pose(
                        self._pose_over(goal, float(goal[2])), qpos)
                except PlanningError:
                    traj = self._planner.plan_to_pose(
                        self._pose_over(goal, float(goal[2])), qpos)
                self._enqueue(traj, GRIPPER_CLOSED)
                self._phase = "hold"
            else:  # hold at the goal until the episode ends
                self._enqueue_hold(_SETTLE_STEPS, GRIPPER_CLOSED)
        except PlanningError as exc:
            # Recorded-failure fallback: hold in place so the episode
            # completes and is honestly rejected by the Recorder.
            log.warning("pick_cube_expert planning failed in %s: %s", self._phase, exc)
            self._enqueue_hold(_SETTLE_STEPS, self._hold_gripper)

    # ── policy interface ──────────────────────────────────────────────

    def __call__(self, obs: Any) -> np.ndarray:
        if self._backend is None:
            raise RuntimeError("PickCubeExpert must be bound (expert.bind(backend, spec))")
        while not self._queue:
            self._advance_phase()
        return self._queue.popleft().astype(np.float32)


__all__ = ["PickCubeExpert"]
