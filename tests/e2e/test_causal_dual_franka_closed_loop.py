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
@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
def test_cross_table_closed_loop_uses_contacts_not_attachment(direction):
    scene = make_scene_spec(0)
    task = make_cross_table_task(scene, direction=direction)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        result = ClosedLoopDualFrankaExpert(env).run(task.instruction)
        assert result.success, result
        assert result.control_steps <= env.config.max_control_steps
        assert result.route == f"{direction}_air_handover"
        phases = {event.phase for event in result.reasoning}
        assert {
            "left_close" if direction == "left_to_right" else "right_close",
            "handover_dual_contact",
            "handover_load_transfer",
            "verify_success",
        } <= phases
        assert env.world.p.getNumConstraints(physicsClientId=env.world.client) == 2
        assert max(env._collateral_motion().values(), default=0.0) <= 0.015


@pytest.mark.e2e
@pytest.mark.requires_pybullet
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_center_route_clears_peer_before_choosing_arm(rank):
    from alpha_gym.benchmarks.causal_dual_franka.acceptance_video import _direct_instruction

    scene = make_scene_spec(4)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        result = ClosedLoopDualFrankaExpert(env).run(_direct_instruction(scene, 1, rank))
        assert result.success, result
        assert result.control_steps <= env.config.max_control_steps
        assert result.route == "left_direct"
        assert env.world.p.getNumConstraints(physicsClientId=env.world.client) == 2
        assert max(env.collateral_motion().values(), default=0.0) <= 0.015
