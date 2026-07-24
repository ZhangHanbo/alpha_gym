"""Allegro hand in-hand cube rotation (DeXtreme-style).

Wraps ManiSkill's ``RotateSingleObjectInHandLevel0-v1`` with the Allegro
hand (registry uid ``allegro_hand_right`` via the embodiment's extras).
The env's own success criterion — cumulative rotation about the target
axis — IS the task metric, declared explicitly via ``native_success``
(a tolerance-based rot-error predicate would misdescribe this env, whose
goal is continuous rotation rather than a fixed target orientation).
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="dexterous.allegro_inhand_cube",
    direction="dexterous",
    embodiment_name="allegro",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "RotateSingleObjectInHandLevel0-v1",
        "control_mode": "pd_joint_pos",
        "obs_mode": "state",
        # This env owns its robot (sets robot_uids itself and rejects the
        # kwarg) — None tells the backend to omit it.
        "robot_uids": None,
    },
    asset_uris=(),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="native_success"),
    horizon=300,
    tier="primitive",
    contact_richness="dense",
    prehensile="prehensile",
    generalization_axes=("object", "instance"),
    metadata={"reference": "DeXtreme (Handa et al. 2023)"},
)
register(SPEC)
