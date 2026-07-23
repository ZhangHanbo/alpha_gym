"""Mobile manipulation: RoboCasa kitchen pick-and-place with Stretch.

RoboCasa is robosuite/MuJoCo-native. The ManiSkill port is a stretch
deliverable (see plan risk #2). For M4 this TaskSpec wraps RoboCasa's own
env entrypoint via the `robocasa` python module shipped in the submodule;
the actual SimBackend integration is deferred — `make_backend(spec)` will
raise NotImplementedError until the wrap is built. The spec is checked in
so downstream consumers (eval matrix, dataset I/O) can plan for it.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="mobile.robocasa_pickplace",
    direction="mobile",
    embodiment_name="stretch",
    sim_backend="maniskill",   # nominal; real backend = robosuite/MuJoCo via RoboCasa
    sim_kwargs={
        # ManiSkill ships RoboCasaKitchen-v1 (general kitchen env). Pick-place
        # specialization will be added once RoboCasa-on-ManiSkill stabilizes.
        "env_id": "RoboCasaKitchen-v1",
        "obs_mode": "rgb+state",
        # Stretch isn't a ManiSkill robot_uids — the env will spawn its
        # default robot for now; sim2real port to Stretch is a follow-up.
        "control_mode": "pd_joint_pos",
    },
    asset_uris=("robocasa_kitchens", "stretch_mjcf"),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(
        name="object_in_target_zone",
        extras={"distance_threshold_m": 0.05},
    ),
    horizon=400,
    metadata={
        "implementation_status": "spec_only",
        "blocker": "RoboCasa-on-ManiSkill port; see docs/REPO_INTEGRATION.md",
        "fallback": "Use third_party/RoboCasa robosuite env directly via wrapper.",
    },
)

register(SPEC)
