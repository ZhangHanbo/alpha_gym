"""Causal tabletop benchmark with two physically simulated Franka arms."""

from alpha_gym.benchmarks.causal_dual_franka.acceptance import (
    AcceptanceCase,
    AcceptanceReport,
    run_closed_loop_acceptance,
)
from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.expert import (
    ClosedLoopDualFrankaExpert,
    ExpertResult,
)
from alpha_gym.benchmarks.causal_dual_franka.programs import (
    MoveBlockTask,
    make_cross_table_task,
    parse_instruction,
)
from alpha_gym.benchmarks.causal_dual_franka.scene import CausalSceneSpec, make_scene_spec
from alpha_gym.benchmarks.causal_dual_franka.spec import SPEC, TASK_ID, make_runtime
from alpha_gym.benchmarks.causal_dual_franka.validation import (
    ValidationCase,
    ValidationReport,
    run_system_validation,
)

__all__ = [
    "CausalDualFrankaEnv",
    "CausalSceneSpec",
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
