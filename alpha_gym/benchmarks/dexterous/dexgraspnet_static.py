"""DexGraspNet static grasp synthesis evaluation.

Not RL — given an object 6D pose, produce a single hand_qpos that
satisfies force closure. Evaluated by checking contact wrench rank ≥ 4.
DexGraspNet ships ~1.32M precomputed grasps; we sample.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="dexterous.dexgraspnet_static",
    direction="dexterous",
    embodiment_name="leap",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "PickCube-v1",   # smoke wrapper until DexGraspNet sim wraps
        "obs_mode": "state",
        "control_mode": "pd_joint_pos",
    },
    asset_uris=("dexgraspnet_dataset",),
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="force_closure_satisfied"),
    horizon=1,   # single-step synthesis
    tier="primitive",
    contact_richness="sparse",
    prehensile="prehensile",
    generalization_axes=("object", "embodiment"),
    metadata={
        "reference": "DexGraspNet (Wang et al. 2023)",
        "implementation_status": "spec_only",
        "blocker": "DexGraspNet submodule not yet vendored; ingest path defined.",
    },
)
register(SPEC)
