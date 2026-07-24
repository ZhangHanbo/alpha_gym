"""Faucet-turn task (ManiSkill TurnFaucet-v1)."""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="articulated.faucet_turn",
    direction="articulated",
    embodiment_name="franka",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "TurnFaucet-v1",
        "control_mode": "pd_ee_delta_pose",
        "obs_mode": "rgb+depth+state",
    },
    asset_uris=("partnet_mobility_index", "panda_v2_urdf"),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="faucet_turned", extras={"faucet_qpos_threshold": 0.5}),
    horizon=200,
    tier="primitive",
    contact_richness="force_critical",
    prehensile="prehensile",
    generalization_axes=("instance",),
    metadata={"asset_license": "CC-BY-NC-4.0"},
)
register(SPEC)
