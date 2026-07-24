"""Composed pick-place: stack three cubes (ManiSkill StackCube-v1)."""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="object_centric.stack_blocks",
    direction="object_centric",
    embodiment_name="franka",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "StackCube-v1",
        "control_mode": "pd_ee_delta_pose",
        "obs_mode": "rgb+depth+state",
    },
    asset_uris=("panda_v2_urdf",),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="object_in_target_zone", extras={"distance_threshold_m": 0.04}),
    horizon=200,
    tier="composed",
    contact_richness="sparse",
    prehensile="prehensile",
    generalization_axes=("scene", "object"),
    subtask_labels=("pick_a", "stack_a_on_b", "pick_c", "stack_c_on_a"),
)
register(SPEC)
