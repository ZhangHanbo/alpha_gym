"""End-to-end physical air handover with state-feedback reasoning."""

import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import (
    CausalDualFrankaEnv,
    ClosedLoopDualFrankaExpert,
    make_cross_table_task,
    make_scene_spec,
)


@pytest.mark.e2e
@pytest.mark.requires_pybullet
def test_cross_table_closed_loop_uses_contacts_not_attachment():
    scene = make_scene_spec(0)
    task = make_cross_table_task(scene, direction="left_to_right")
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        result = ClosedLoopDualFrankaExpert(env).run(task.instruction)
        assert result.success, result
        assert result.route == "left_to_right_air_handover"
        phases = {event.phase for event in result.reasoning}
        assert {
            "left_close",
            "handover_dual_contact",
            "handover_load_transfer",
            "verify_success",
        } <= phases
        assert env.world.p.getNumConstraints(physicsClientId=env.world.client) == 2
        assert max(env._collateral_motion().values(), default=0.0) <= 0.015
