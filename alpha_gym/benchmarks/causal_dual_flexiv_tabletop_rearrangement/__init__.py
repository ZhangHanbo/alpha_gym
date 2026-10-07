"""Compact dual-Flexiv tabletop rearrangement benchmark scene."""

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.layout import (
    layout_manifest,
    validate_layout,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.scene import (
    DEFAULT_SCENE,
    ContainerKind,
    ObjectKind,
    ObjectPlacement,
    RearrangementScene,
    SkillKind,
    validate_scene,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.spec import (
    RUNTIME_ID,
    SPEC,
    TASK_ID,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.world import (
    DrawerState,
    TabletopRearrangementWorld,
    default_rearrangement_config,
)

__all__ = [
    "DEFAULT_SCENE",
    "ContainerKind",
    "DrawerState",
    "ObjectKind",
    "ObjectPlacement",
    "RearrangementScene",
    "RUNTIME_ID",
    "SPEC",
    "SkillKind",
    "TabletopRearrangementWorld",
    "T08RunConfig",
    "T08RunResult",
    "TASK_ID",
    "default_rearrangement_config",
    "layout_manifest",
    "run_t08",
    "validate_layout",
    "validate_scene",
]


def __getattr__(name: str):
    if name in {"T08RunConfig", "T08RunResult", "run_t08"}:
        from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement import runner

        return getattr(runner, name)
    raise AttributeError(name)
