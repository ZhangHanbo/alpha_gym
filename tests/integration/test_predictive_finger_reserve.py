import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv


def test_predicted_pad_contact_has_reserve_while_actual_gate_and_opening_are_unchanged(monkeypatch):
    with CausalDualFrankaEnv() as env:
        env.reset()
        robot = env.world.robots["left"]
        target = env.world.object_body_id("block_0")
        env.supervisor.set_allowed_contact("left", "block_0")
        point = [0, robot.body_id, target, robot.fingertip_link_ids[0], -1, (), (), (1, 0, 0), -0.0015, 1.0]

        def closest(a, b, **kwargs):
            return [point] if a == robot.body_id and b == target else []

        monkeypatch.setattr(env.world.p, "getClosestPoints", closest)
        monkeypatch.setattr(
            env.world.p, "getContactPoints", lambda **kwargs: [] if kwargs.get("bodyA") else [point]
        )
        monitor = env.supervisor.collisions
        assert any(f.code == "OBJECT_CLEARANCE" for f in monitor.findings())
        assert not monitor.findings(predictive=False)
        assert monitor.measure()["violating_contact_count"] == 0
        assert env.supervisor._current_state_can_open()
        point[8] = -0.0021
        assert monitor.measure()["violating_contact_count"] == 1
        assert not env.supervisor._current_state_can_open()
        assert env.config.allowed_finger_penetration_m == 0.002
