"""Mobile pick-place: Stretch navigates to a table then picks an object."""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="mobile.stretch_navigate_pick",
    direction="mobile",
    embodiment_name="stretch",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "RoboCasaKitchen-v1",
        "obs_mode": "rgb+state",
        "control_mode": "pd_joint_pos",
    },
    asset_uris=("stretch_mjcf", "robocasa_kitchens"),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="object_in_target_zone_after_navigation",
                        extras={"distance_threshold_m": 0.05, "base_distance_threshold_m": 0.20}),
    horizon=600,
    tier="composed",
    contact_richness="sparse",
    prehensile="prehensile",
    language_conditioned="template",
    mobile_base="wheeled",
    generalization_axes=("scene", "object"),
    subtask_labels=("navigate", "approach", "grasp", "transport", "place"),
    metadata={
        "implementation_status": "spec_only",
        "blocker": "RoboCasa-on-ManiSkill port",
    },
)
register(SPEC)
