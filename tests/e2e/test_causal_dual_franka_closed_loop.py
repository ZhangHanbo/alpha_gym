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
@pytest.mark.parametrize("task_id", ["test_id_02", "train_pair_04", "test_semantic_00"])
def test_composition_fixed_failure_seeds_keep_contact_and_safety_gates(task_id):
    from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import validate_rollout
    from alpha_gym.benchmarks.causal_dual_franka_composition.plans import (
        build_episode_plans,
        corrective_seed_for_attempt,
    )
    from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import generate_program_rollout
    from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene

    plan = next(
        plan for plan in build_episode_plans(train_replicas=1, eval_replicas=1) if plan.task_id == task_id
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
    if task_id == "test_id_02":
        from dataclasses import replace

        # Updating the generation recipe must not silently remove corrective
        # coverage checks from older, already generated v6 trajectories.
        incomplete_legacy = replace(rollout, rollout_recipe="franka_corrective_v6", corrective_records=())
        with pytest.raises(AssertionError, match="corrective coverage is incomplete"):
            validate_rollout(scene, plan, incomplete_legacy)
