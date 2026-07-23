"""LEAP hand in-hand cube reorientation.

Wraps LEAP_Hand_Sim's IsaacGym ``LeapHandRot`` task. Until ManiSkill
registers LEAP, ``make_backend(spec)`` will require the LEAP_Hand_Sim
IsaacGym path (gated by user environment).
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="dexterous.leap_inhand_cube",
    direction="dexterous",
    embodiment_name="leap",
    sim_backend="maniskill",  # nominal; real backend = IsaacGym via LEAP_Hand_Sim
    sim_kwargs={
        "env_id": "RotateCube-v1",
        "control_mode": "pd_joint_pos",
        "obs_mode": "state",
    },
    asset_uris=("leap_hand_urdf",),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(
        name="cube_rotated_to_target_within_tol",
        extras={"angle_tol_rad": 0.087},
    ),
    horizon=400,
    tier="primitive",
    contact_richness="dense",
    prehensile="prehensile",
    generalization_axes=("object", "instance"),
    metadata={
        "reference": "LEAP Hand (Shaw et al. 2023)",
        "implementation_status": "spec_only",
        "blocker": "LEAP-on-ManiSkill or IsaacGym wrap",
    },
)
register(SPEC)
