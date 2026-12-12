"""Tabletop pick-and-place benchmark with two physically simulated Franka arms."""

from alpha_gym.benchmarks.franka_dual_pnp.acceptance import (
    AcceptanceCase,
    AcceptanceReport,
    run_closed_loop_acceptance,
)
from alpha_gym.benchmarks.franka_dual_pnp.env import FrankaDualPnPEnv
from alpha_gym.benchmarks.franka_dual_pnp.expert import (
    ClosedLoopDualFrankaExpert,
    ExpertResult,
)
from alpha_gym.benchmarks.franka_dual_pnp.programs import (
    MoveBlockTask,
    make_cross_table_task,
    parse_instruction,
)
from alpha_gym.benchmarks.franka_dual_pnp.scene import FrankaSceneSpec, make_scene_spec
from alpha_gym.benchmarks.franka_dual_pnp.spec import SPEC, TASK_ID, make_runtime
from alpha_gym.benchmarks.franka_dual_pnp.validation import (
    ValidationCase,
    ValidationReport,
    run_system_validation,
)

__all__ = [
    "FrankaDualPnPEnv",
    "FrankaSceneSpec",
    "ClosedLoopDualFrankaExpert",
    "AcceptanceCase",
    "AcceptanceReport",
    "ExpertResult",
    "MoveBlockTask",
    "make_cross_table_task",
    "make_scene_spec",
    "parse_instruction",
    "run_closed_loop_acceptance",
    "SPEC",
    "TASK_ID",
    "make_runtime",
    "ValidationCase",
    "ValidationReport",
    "run_system_validation",
]
