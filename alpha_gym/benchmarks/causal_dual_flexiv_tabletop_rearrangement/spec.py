"""TaskSpec and RuntimeV2 factory for the canonical Flexiv T08 scene."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from alpha_gym.benchmarks import register
from alpha_gym.benchmarks._spec import ResetSpec, SuccessSpec, TaskSpec
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.world import (
    TabletopRearrangementWorld,
)
from alpha_gym.simulations.pybullet.flexiv_umi_action import (
    ACTION_CONTRACT,
    ACTION_FRAME,
    hold_umi_action,
)
from alpha_gym.simulations.runtime_registry import RuntimeFactorySpec, register_runtime
from alpha_gym.simulations.runtime_v2 import ActionCommand

TASK_ID = "long_horizon.causal_dual_flexiv_t08_v1"
RUNTIME_ID = "causal_dual_flexiv_t08.pybullet.v2"


def _build_runtime(
    *, backend: str, seed: int = 0, gui: bool = False, max_episode_steps: int = 4_000
) -> TabletopRearrangementWorld:
    if backend != "pybullet":
        raise ValueError(f"{RUNTIME_ID} supports only pybullet, got {backend!r}")
    world = TabletopRearrangementWorld(gui=gui)
    world.config = replace(world.config, max_control_steps=max_episode_steps)
    if seed:
        world.reset(seed=seed)
    return world


def _adapt_action(values: np.ndarray) -> ActionCommand:
    values = np.asarray(values, dtype=np.float64)
    if values.shape == (20,) and not np.any(values):
        # Preserve SimBackend's conventional zero-action smoke policy while
        # translating it into the identity 6D rotations required by UMI.
        values = hold_umi_action().values
    return ActionCommand(values, ACTION_CONTRACT, ACTION_FRAME)


register_runtime(
    RuntimeFactorySpec(
        runtime_id=RUNTIME_ID,
        api_version=2,
        supported_backends=("pybullet",),
        build_runtime=_build_runtime,
        action_adapter=_adapt_action,
        default_camera="base_0_rgb",
        primary_robot="right",
    )
)

SPEC = TaskSpec(
    task_id=TASK_ID,
    direction="long_horizon",
    embodiment_name="dual_flexiv_umi3",
    implementation_status="implemented",
    sim_backend="pybullet",
    runtime_id=RUNTIME_ID,
    reset=ResetSpec(seed=0),
    success=SuccessSpec(name="native_success"),
    horizon=4_000,
    tier="long_horizon",
    contact_richness="force_critical",
    prehensile="mixed",
    language_conditioned="free_form",
    bimanual="bimanual",
    generalization_axes=("scene", "instruction", "object"),
    subtask_labels=(
        "plate_in_tray",
        "bowl_in_bin",
        "mug_in_drawer",
        "drawer_closed",
        "objects_above_table",
    ),
    metadata={
        "benchmark": "causal_dual_flexiv_tabletop_rearrangement_t08_v1",
        "planner": "PDDLStream Adaptive + Fast Downward LM-cut",
        "action_contract": ACTION_CONTRACT,
    },
)

register(SPEC)

__all__ = ["RUNTIME_ID", "SPEC", "TASK_ID"]
