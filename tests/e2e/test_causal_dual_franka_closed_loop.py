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


@pytest.mark.e2e
@pytest.mark.requires_pybullet
def test_composition_table_lift_preserves_grasp_on_fixed_failure_seed():
    from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import validate_rollout
    from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
        build_episode_plans,
        corrective_seed_for_attempt,
    )
    from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import generate_program_rollout
    from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene

    plan = next(
        plan
        for plan in build_episode_plans(train_replicas=1, eval_replicas=1)
        if plan.task_id == "test_id_02"
    )
    scene = make_composition_scene(plan.scene_seed, domain=plan.scene_domain)
    rollout = generate_program_rollout(
        scene,
        plan.program,
        expert_seed=plan.expert_seed,
        corrective_seed=corrective_seed_for_attempt(plan, 0),
    )
    assert rollout.success
    # Apply the production collision, collateral-motion, endpoint and trace
    # gates; do not accept merely reaching the end of the controller loop.
    validate_rollout(scene, plan, rollout)
