"""Articulated-object door-open task using PartNet-Mobility cabinets.

Wraps ManiSkill's `OpenCabinetDoor-v1` as the smoke target. Specific
articulated object id is selected via `sim_kwargs['model_id']` if needed.

Asset license note: PartNet-Mobility is CC-BY-NC — research use only.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="articulated.door_open",
    direction="articulated",
    embodiment_name="franka",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "OpenCabinetDoor-v1",
        "control_mode": "pd_ee_delta_pose",
        "obs_mode": "rgb+depth+state+segmentation",
    },
    asset_uris=("partnet_mobility_index", "panda_v2_urdf"),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(
        name="door_open_threshold",
        extras={"door_qpos_threshold": 0.5},
    ),
    horizon=200,
    metadata={
        "asset_license": "CC-BY-NC-4.0",
        "license_warning": "PartNet-Mobility is research-only; flag for commercial use.",
    },
)

register(SPEC)
