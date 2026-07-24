"""Force-critical peg-in-hole insertion (ManiSkill PegInsertionSide-v1)."""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="object_centric.peg_in_hole",
    direction="object_centric",
    embodiment_name="franka",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "PegInsertionSide-v1",
        "control_mode": "pd_ee_delta_pose",
        "obs_mode": "rgb+depth+state",
    },
    asset_uris=("panda_v2_urdf",),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="peg_inserted", extras={"z_threshold_m": 0.02, "max_force_N": 50.0}),
    horizon=300,
    tier="primitive",
    contact_richness="force_critical",
    prehensile="prehensile",
    generalization_axes=("instance", "object"),
)
register(SPEC)
