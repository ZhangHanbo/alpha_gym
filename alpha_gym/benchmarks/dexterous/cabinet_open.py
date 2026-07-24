"""Dexterous cabinet-open task (DexArt-style).

DexArt benchmark uses a hand to manipulate articulated objects (Faucet,
Bucket, Laptop, Toilet). This task wraps a single object_id from
PartNet-Mobility cabinets, opened with the LEAP hand.

implementation_status="smoke_placeholder": what actually runs today is
a REAL OpenCabinetDoor-v1 env driven by a Franka ARM — pipeline smoke for
the future LEAP-hand version, NOT a dexterous-hand result. The direction
stays "dexterous" to mark intent; the status field keeps results honest.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="dexterous.cabinet_open",
    direction="dexterous",
    # Smoke spec uses Franka/panda since ManiSkill's open-cabinet env doesn't
    # accept LEAP as robot_uids today. The LEAP-on-cabinet variant ships in
    # a follow-up task once a ManiSkill task wraps the LEAP URDF.
    embodiment_name="franka",
    implementation_status="smoke_placeholder",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "OpenCabinetDoor-v1",
        "control_mode": "pd_joint_pos",
        "obs_mode": "rgb+depth+state",
    },
    asset_uris=("partnet_mobility_index", "leap_hand_urdf"),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(
        name="cabinet_door_open_threshold",
        extras={"door_qpos_threshold": 0.6},
    ),
    horizon=200,
    metadata={
        "reference": "DexArt (Bao et al. 2023, CVPR)",
        "notes": "Wrapping ManiSkill cabinet env until LEAP-on-cabinet is integrated.",
    },
)

register(SPEC)
