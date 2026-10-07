"""Global TaskSpec and RuntimeV2 factory for the dual-Franka benchmark."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec
from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task
from alpha_gym.benchmarks.causal_dual_franka.scene import make_scene_spec
from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT
from alpha_gym.simulations.pybullet.config import DualFrankaConfig
from alpha_gym.simulations.runtime_registry import RuntimeFactorySpec, register_runtime
from alpha_gym.simulations.runtime_v2 import ActionCommand

TASK_ID = "object_centric.causal_dual_franka_v1"
RUNTIME_ID = "causal_dual_franka.pybullet.v2"


def _build_runtime(
    *,
    backend: str,
    seed: int = 0,
    gui: bool = False,
    max_episode_steps: int = 1_600,
) -> CausalDualFrankaEnv:
    if backend != "pybullet":
        raise ValueError(f"{RUNTIME_ID} supports only pybullet, got {backend!r}")
    env = CausalDualFrankaEnv(
        scene=make_scene_spec(seed),
        gui=gui,
        config=replace(DualFrankaConfig(), max_control_steps=max_episode_steps),
    )
    env.set_task(make_cross_table_task(env.scene, direction="left_to_right"))
    return env


def _adapt_action(values: np.ndarray) -> ActionCommand:
    return ActionCommand(values, ACTION_CONTRACT, "world")


register_runtime(
    RuntimeFactorySpec(
        runtime_id=RUNTIME_ID,
        api_version=2,
        supported_backends=("pybullet",),
        build_runtime=_build_runtime,
        action_adapter=_adapt_action,
        default_camera="base_0_rgb",
    )
)

SPEC = TaskSpec(
    task_id=TASK_ID,
    direction="object_centric",
    embodiment_name="dual_franka",
    implementation_status="implemented",
    sim_backend="pybullet",
    runtime_id=RUNTIME_ID,
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="native_success", extras={"runtime_api": "v2"}),
    horizon=1_600,
    tier="composed",
    contact_richness="force_critical",
    prehensile="prehensile",
    language_conditioned="template",
    bimanual="bimanual",
    generalization_axes=("scene", "instruction", "embodiment"),
    metadata={
        "runtime_api": "v2",
        "benchmark": "causal_pybullet_dual_franka_v1",
        "action_contract": "dual_franka_world_delta_rotvec_width_m_v1",
    },
)


def make_runtime(*, seed: int = 0, gui: bool = False) -> CausalDualFrankaEnv:
    """Backward-compatible task-local factory; prefer benchmarks.make_runtime."""

    return _build_runtime(backend="pybullet", seed=seed, gui=gui)


register(SPEC)

__all__ = ["RUNTIME_ID", "SPEC", "TASK_ID", "make_runtime"]
