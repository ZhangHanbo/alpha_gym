"""Motion planning + control layer.

- `planner.MotionPlanner` — SIM-AGNOSTIC planning on mplib (URDF in,
  joint trajectories out). One planner per robot; obstacles pushed as
  point clouds sampled from SceneSpec entities.
- `executors.follow_trajectory` — thin PER-SIM execution: trajectory rows
  become joint-position targets through any `SimBackend` (`pd_joint_pos`
  on ManiSkill, POSITION_CONTROL on PyBullet, joint targets on Isaac).
- `experts/` — planned scripted policies (demo generation + eval
  baselines); they bind to a backend via `.bind(backend, spec)` inside the
  standard generator/rollout machinery.

Capability contract: planning assumes the robot has an arm move-group and
a shipped SRDF; anything else raises `PlanningUnsupportedError` with
concrete suggestions (never a silent minutes-long SRDF autogeneration).
"""

from alpha_gym.planning.planner import (
    MotionPlanner,
    PlanningError,
    PlanningUnsupportedError,
)

__all__ = [
    "MotionPlanner",
    "PlanningError",
    "PlanningUnsupportedError",
]
