"""Franka tabletop pick-and-place — port of legacy uplook_env clutter setup.

The original `alpha_gym/envs/uplook_env.py` builds a Franka + random YCB clutter
scene with scene save/load. Here we expose it as a TaskSpec so the new
multi-sim runner + LeRobot dataset I/O can drive it. The legacy env stays
in place; this spec re-uses the same object pool.

Wraps ManiSkill's PickCube/PickClutter envs as a smoke target.
"""

from __future__ import annotations

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec

SPEC = TaskSpec(
    task_id="object_centric.franka_tabletop",
    direction="object_centric",
    embodiment_name="franka",
    implementation_status="implemented",
    sim_backend="maniskill",
    sim_kwargs={
        "env_id": "PickCube-v1",
        "control_mode": "pd_ee_delta_pose",
        "obs_mode": "rgb+depth+state",
    },
    asset_uris=("ycb_meshes", "panda_v2_urdf"),
    reset=ResetSpec(seed=0, randomization_keys=("texture", "lighting")),
    success=SuccessSpec(name="cube_lifted_to_target"),
    horizon=120,
    metadata={
        "legacy_module": "alpha_gym.envs.uplook_env.UplookEnv",
        "notes": "Smoke variant uses PickCube; YCB clutter port deferred to follow-up.",
    },
)

register(SPEC)
