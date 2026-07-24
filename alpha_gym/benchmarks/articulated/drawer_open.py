"""Drawer-open task (ManiSkill OpenCabinetDrawer-v1)."""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="articulated.drawer_open",
    direction="articulated",
    embodiment_name="franka",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "OpenCabinetDrawer-v1",
        "control_mode": "pd_ee_delta_pose",
        "obs_mode": "rgb+depth+state+segmentation",
    },
    asset_uris=("partnet_mobility_index", "panda_v2_urdf"),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="drawer_qpos_above_threshold", extras={"drawer_qpos_threshold": 0.30}),
    horizon=200,
    tier="primitive",
    contact_richness="dense",
    prehensile="prehensile",
    generalization_axes=("instance",),
    metadata={"asset_license": "CC-BY-NC-4.0"},
)
register(SPEC)
