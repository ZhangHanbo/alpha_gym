"""TriFinger cube reorientation (Real Robot Challenge).

Wraps ManiSkill's ``TriFingerRotateCubeLevel1-v1`` with the TriFingerPro
platform. Level 1 samples a random on-table goal position AND a random
z-axis goal orientation — the lowest level where rotation is actually
required (level 0's goal orientation equals the spawn orientation, which
would make a rotation predicate trivially true).

Success is the env's own criterion (position AND orientation within
tolerance), declared via ``native_success``; the state-projection layer
additionally surfaces ``rot_error_rad`` / ``object_to_target_dist`` in
info for analysis.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="dexterous.trifinger_rotate_cube",
    direction="dexterous",
    embodiment_name="trifinger",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "TriFingerRotateCubeLevel1-v1",
        "control_mode": "pd_joint_pos",
        "obs_mode": "state",
        # This env owns its robot (sets robot_uids itself and rejects the
        # kwarg) — None tells the backend to omit it.
        "robot_uids": None,
    },
    asset_uris=(),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="native_success"),
    horizon=250,
    tier="primitive",
    contact_richness="dense",
    prehensile="non_prehensile",
    generalization_axes=("instance",),
    metadata={"reference": "TriFinger / Real Robot Challenge (Wuthrich et al. 2020)"},
)
register(SPEC)
