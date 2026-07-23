"""Allegro hand in-hand cube reorientation (DeXtreme-style).

Wraps ManiSkill's RotateCube-v1 with the Allegro hand. Primary metric:
rotation error to target ≤ 5° at terminal step, no drop.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="dexterous.allegro_inhand_cube",
    direction="dexterous",
    embodiment_name="allegro",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "RotateCube-v1",   # smoke; M7 wires the actual Allegro task
        "control_mode": "pd_joint_pos",
        "obs_mode": "rgb+state",
    },
    asset_uris=(),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(
        name="cube_rotated_to_target_within_tol",
        extras={"angle_tol_rad": 0.087, "drop_threshold_m": 0.05},
    ),
    horizon=200,
    tier="primitive",
    contact_richness="dense",
    prehensile="prehensile",
    generalization_axes=("object", "instance"),
    metadata={"reference": "DeXtreme (Handa et al. 2023)"},
)
register(SPEC)
