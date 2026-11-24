import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv


def test_payload_moves_only_inside_collision_forecast_and_state_is_restored(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        supervisor = env.supervisor
        payload, untouched = env.world.object_names[:2]
        before = {name: env.entity_state(name).pose_wxyz.copy() for name in (payload, untouched)}
        q_before = env.robot_state("left").qpos.copy()
        supervisor.collisions.payload_carriers[payload] = "left"
        observed = []

        def inspect_candidate():
            observed.append({name: supervisor.world.entity_state(name).pose_wxyz.copy() for name in before})
            for name in before:
                np.testing.assert_array_equal(env.entity_state(name).pose_wxyz, before[name])
            return ()

        monkeypatch.setattr(supervisor, "_candidate_collisions", inspect_candidate)
        start = {name: env.robot_state(name).qpos.copy() for name in env.robot_names}
        target = {name: q.copy() for name, q in start.items()}
        target["left"][0] += 0.02
        assert supervisor.trajectory_is_safe(start, target)[0]
        assert observed
        assert not np.allclose(observed[-1][payload], before[payload], atol=1e-6)
        np.testing.assert_allclose(observed[-1][untouched], before[untouched], atol=1e-15, rtol=0)
        for name in before:
            np.testing.assert_array_equal(env.entity_state(name).pose_wxyz, before[name])
        np.testing.assert_array_equal(env.robot_state("left").qpos, q_before)
        assert env.world.control_step == 0
        assert env.world.p.getNumConstraints(physicsClientId=env.world.client) == 2
