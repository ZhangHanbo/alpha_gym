"""Sim-agnostic motion planning on mplib (0.1.1).

mplib plans directly from the robot URDF — no simulator involved — which is
what makes ONE planner serve every backend; only trajectory EXECUTION is
per-sim (see `executors`).

Hard-learned mplib 0.1.1 gotchas baked in (probe-verified):
- ALWAYS pass ``srdf=`` explicitly: the version's autodiscovery is broken
  and silently falls into a minutes-long collision-pair generation that
  also WRITES a .srdf next to the URDF. We refuse to plan without a
  shipped SRDF instead (`PlanningUnsupportedError` with the fix).
- trajectories are MOVE-GROUP dof only (7 for the Panda arm) — the
  executor appends the gripper channel;
- ``current_qpos`` may be mutated in place under ``fix_joint_limits`` —
  we always pass a copy;
- ``time_step`` must equal the backend's control dt so trajectory rows map
  1:1 onto control steps;
- keep the robot base at the world origin (owned scenes guarantee this);
  mplib's base-pose support is fragile.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class PlanningError(RuntimeError):
    """A plan/IK call failed (status carried in the message)."""


class PlanningUnsupportedError(RuntimeError):
    """This robot cannot be planned for (no arm move group / no SRDF)."""


class MotionPlanner:
    """URDF-based arm planner for one embodiment.

    v1 scope: single arm move-groups (Franka-class). Dexterous hands have
    no arm chain → `PlanningUnsupportedError` suggesting direct joint
    control; mobile bases are out of scope.
    """

    def __init__(
        self,
        embodiment,
        *,
        move_group: str | None = None,
        control_dt: float = 1.0 / 20.0,
        joint_vel_scale: float = 0.9,
    ) -> None:
        import mplib

        urdf = str(embodiment.urdf_path)
        if not Path(urdf).exists():
            raise PlanningUnsupportedError(
                f"planning URDF not found for {embodiment.name!r}: {urdf}"
            )
        srdf = str(embodiment.extras.get("srdf_path", urdf.replace(".urdf", ".srdf")))
        if not Path(srdf).exists():
            raise PlanningUnsupportedError(
                f"no SRDF next to {urdf} — mplib 0.1.1 would fall into a "
                "minutes-long collision-pair autogeneration that writes files "
                "beside the URDF. Ship an SRDF (extras['srdf_path']) or "
                "generate one offline once."
            )
        self.move_group = move_group or embodiment.ee_link
        self.control_dt = float(control_dt)
        self.embodiment = embodiment
        try:
            self.planner = mplib.Planner(
                urdf=urdf, srdf=srdf, move_group=self.move_group,
            )
        except AssertionError as exc:
            raise PlanningUnsupportedError(
                f"move group {self.move_group!r} is not a link of {urdf} — "
                "this robot has no plannable arm chain; use direct joint "
                "control instead"
            ) from exc
        # ManiSkill-style conservative velocity/acceleration scaling.
        self.planner.joint_vel_limits = (
            np.ones_like(np.asarray(self.planner.joint_vel_limits)) * joint_vel_scale
        )
        self._use_point_cloud = False

    # ── obstacles ─────────────────────────────────────────────────────

    def clear_obstacles(self) -> None:
        self._use_point_cloud = False

    def set_obstacle_points(self, points: np.ndarray, *, radius: float = 0.02) -> None:
        """World-frame obstacle point cloud (robot base at origin)."""
        self.planner.update_point_cloud(np.asarray(points, dtype=np.float64), radius)
        self._use_point_cloud = True

    def add_box_obstacles(self, boxes, *, points_per_box: int = 256,
                          radius: float = 0.02) -> None:
        """boxes: iterable of (half_sizes(3,), pose7_wxyz). Sampled surfaces
        become one merged obstacle cloud (ManiSkill's own recipe)."""
        import trimesh

        clouds = []
        for half_sizes, pose in boxes:
            hs = np.asarray(half_sizes, dtype=np.float64).reshape(3)
            pose = np.asarray(pose, dtype=np.float64).reshape(7)
            box = trimesh.creation.box(extents=2 * hs)
            pts, _ = trimesh.sample.sample_surface(box, points_per_box)
            # rotate + translate the sampled surface into the world frame
            w, x, y, z = pose[3:]
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
            clouds.append(pts @ R.T + pose[:3])
        if clouds:
            self.set_obstacle_points(np.concatenate(clouds, axis=0), radius=radius)

    # ── planning / IK ─────────────────────────────────────────────────

    def _result_to_traj(self, result: dict) -> np.ndarray:
        if result.get("status") != "Success":
            raise PlanningError(f"plan failed: {result.get('status')!r}")
        return np.asarray(result["position"], dtype=np.float64)

    def plan_to_qpos(self, goal_qpos, current_qpos) -> np.ndarray:
        """RRTConnect to a joint goal → (T, move_group_dof) positions."""
        result = self.planner.plan_qpos_to_qpos(
            [np.asarray(goal_qpos, dtype=np.float64)],
            np.array(current_qpos, dtype=np.float64, copy=True),
            time_step=self.control_dt,
            use_point_cloud=self._use_point_cloud,
        )
        return self._result_to_traj(result)

    def plan_to_pose(self, pose7_wxyz, current_qpos) -> np.ndarray:
        """IK + RRTConnect to an EE pose ([x y z qw qx qy qz])."""
        result = self.planner.plan_qpos_to_pose(
            np.asarray(pose7_wxyz, dtype=np.float64).reshape(7),
            np.array(current_qpos, dtype=np.float64, copy=True),
            time_step=self.control_dt,
            use_point_cloud=self._use_point_cloud,
        )
        return self._result_to_traj(result)

    def screw_to_pose(self, pose7_wxyz, current_qpos) -> np.ndarray:
        """Straight screw motion to an EE pose (no collision search) —
        the right tool for short approach/lift segments near contact."""
        result = self.planner.plan_screw(
            np.asarray(pose7_wxyz, dtype=np.float64).reshape(7),
            np.array(current_qpos, dtype=np.float64, copy=True),
            time_step=self.control_dt,
            use_point_cloud=self._use_point_cloud,
        )
        return self._result_to_traj(result)

    def ik(self, pose7_wxyz, current_qpos, *, n_init_qpos: int = 20) -> np.ndarray:
        status, solutions = self.planner.IK(
            np.asarray(pose7_wxyz, dtype=np.float64).reshape(7),
            np.array(current_qpos, dtype=np.float64, copy=True),
            n_init_qpos=n_init_qpos,
        )
        if status != "Success" or not len(solutions):
            raise PlanningError(f"IK failed: {status!r}")
        return np.asarray(solutions[0], dtype=np.float64)


__all__ = ["MotionPlanner", "PlanningError", "PlanningUnsupportedError"]
