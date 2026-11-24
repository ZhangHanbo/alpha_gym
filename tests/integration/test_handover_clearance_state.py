from types import SimpleNamespace

import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import (
    CausalDualFrankaEnv,
    make_cross_table_task,
    make_scene_spec,
)


def test_task_permission_keeps_normal_margin_and_observed_transfer_exits(monkeypatch):
    """1 mm synthetic gap is rejected except inside observed transfer state."""
    scene = make_scene_spec(0)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        original = env.world.p.getClosestPoints
        left = env.world.robots["left"]
        right = env.world.robots["right"]
        target = make_cross_table_task(scene).object_name
        target_id = env.world.object_body_id(target)
        thresholds = []
        peer_near = False
        arm_gap = 0.001

        def closest(a, b, *, distance, physicsClientId):
            if (a, b) == (left.body_id, right.body_id):
                thresholds.append(distance)
                return [(0, a, b, 9, 9, None, None, None, arm_gap, 0.0)] if distance >= arm_gap else []
            if peer_near and (a, b) == (right.body_id, target_id):
                return [(0, a, b, right.fingertip_link_ids[0], -1, None, None, None, 0.01, 0.0)]
            return original(a, b, distance=distance, physicsClientId=physicsClientId)

        monkeypatch.setattr(env.world.p, "getClosestPoints", closest)
        env.set_task(make_cross_table_task(scene))
        assert any(f.code == "ARM_ARM_CLEARANCE" for f in env.supervisor.collision_findings())
        assert thresholds[-1] == 0.006
        env._last_evidence["left"] = SimpleNamespace(
            state="STABLE", opposing_contact_normals=True, normal_force_n=10.0, robot="left"
        )
        env._update_handover_contact_state()
        assert env.supervisor.collisions.handover_contact_object is None
        peer_near = True
        env._update_handover_contact_state()
        assert env.supervisor.collisions.handover_contact_object == target
        assert not any(f.code == "ARM_ARM_CLEARANCE" for f in env.supervisor.collision_findings())
        assert thresholds[-1] == 0.00025
        peer_near = False
        env._update_handover_contact_state()
        assert env.supervisor.collisions.handover_contact_object == target
        env._last_evidence["left"].state = "CANDIDATE"
        env._update_handover_contact_state()
        assert env.supervisor.collisions.handover_contact_object == target
        assert env.supervisor.collisions.payload_carriers[target] == "left"
        arm_gap = 0.010
        env._update_handover_contact_state()
        assert env.supervisor.collisions.handover_contact_object is None
        assert not any(f.code == "ARM_ARM_CLEARANCE" for f in env.supervisor.collision_findings())
        assert thresholds[-1] == 0.006
        env.reset()
        assert env.supervisor.collisions.handover_contact_object is None
