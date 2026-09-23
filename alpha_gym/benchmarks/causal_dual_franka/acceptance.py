"""Repeatable DIRECT-mode acceptance harness for the dual-Franka benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from alpha_gym.benchmarks.causal_dual_franka.env import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert
from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task
from alpha_gym.benchmarks.causal_dual_franka.scene import make_scene_spec


@dataclass(frozen=True)
class AcceptanceCase:
    seed: int
    direction: str
    success: bool
    failure_code: str | None
    control_steps: int
    constraint_count: int
    object_attachment_constraints: int
    max_collateral_motion_m: float
    handover_strategy: str
    dual_contact_observed: bool
    receiver_load_transfer_observed: bool
    table_relay_complete: bool
    minimum_forbidden_distance_m: float


@dataclass(frozen=True)
class AcceptanceReport:
    benchmark: str
    cases: tuple[AcceptanceCase, ...]
    success_rate: float
    passed: bool
    thresholds: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_closed_loop_acceptance(
    seeds: range | tuple[int, ...] = range(10),
    *,
    directions: tuple[str, ...] = ("left_to_right", "right_to_left"),
    minimum_success_rate: float = 0.95,
    handover_strategy: str = "table",
) -> AcceptanceReport:
    """Execute contact-only cross-table transfers and audit every instance."""

    cases: list[AcceptanceCase] = []
    for seed in seeds:
        scene = make_scene_spec(int(seed))
        for direction in directions:
            with CausalDualFrankaEnv(scene=scene) as env:
                env.reset()
                task = make_cross_table_task(scene, direction=direction)
                result = ClosedLoopDualFrankaExpert(
                    env,
                    handover_strategy=handover_strategy,
                ).run(task.instruction)
                phases = {event.phase for event in result.reasoning}
                constraint_count = int(env.world.p.getNumConstraints(physicsClientId=env.world.client))
                collateral = env.collateral_motion()
                cases.append(
                    AcceptanceCase(
                        seed=int(seed),
                        direction=direction,
                        success=result.success,
                        failure_code=result.failure_code,
                        control_steps=result.control_steps,
                        constraint_count=constraint_count,
                        object_attachment_constraints=max(0, constraint_count - len(env.robot_names)),
                        max_collateral_motion_m=max(collateral.values(), default=0.0),
                        handover_strategy=handover_strategy,
                        dual_contact_observed="handover_dual_contact" in phases,
                        receiver_load_transfer_observed="handover_load_transfer" in phases,
                        table_relay_complete="handover_table_relay_complete" in phases,
                        minimum_forbidden_distance_m=env.minimum_forbidden_distance_m,
                    )
                )
    success_rate = sum(case.success for case in cases) / max(1, len(cases))
    passed = bool(
        success_rate >= minimum_success_rate
        and all(case.object_attachment_constraints == 0 for case in cases)
        and all(case.max_collateral_motion_m <= 0.015 for case in cases)
        and all(case.minimum_forbidden_distance_m >= -1e-5 for case in cases)
        and all(
            (
                case.table_relay_complete
                if handover_strategy == "table"
                else case.dual_contact_observed and case.receiver_load_transfer_observed
            )
            for case in cases
            if case.success
        )
    )
    return AcceptanceReport(
        benchmark="causal_pybullet_dual_franka_v1",
        cases=tuple(cases),
        success_rate=success_rate,
        passed=passed,
        thresholds={
            "minimum_success_rate": float(minimum_success_rate),
            "maximum_collateral_motion_m": 0.015,
            "maximum_object_attachment_constraints": 0,
            "minimum_forbidden_distance_m": -1e-5,
            "handover_strategy": handover_strategy,
        },
    )


__all__ = ["AcceptanceCase", "AcceptanceReport", "run_closed_loop_acceptance"]
