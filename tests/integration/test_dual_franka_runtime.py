"""CPU/DIRECT integration checks for named robots, contacts and cameras."""

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv, make_scene_spec
from alpha_gym.simulations.pybullet.action import ACTION_CONTRACT, hold_action
from alpha_gym.simulations.runtime_v2 import ActionCommand


@pytest.mark.requires_pybullet
def test_runtime_loads_two_named_pandas_without_object_constraints():
    with CausalDualFrankaEnv(scene=make_scene_spec(3)) as env:
        first = env.reset()
        assert env.robot_names == ("left", "right")
        assert set(first["debug"]["robots"]) == {"left", "right"}
        assert env.world.p.getNumConstraints(physicsClientId=env.world.client) == 2
        gear_ids = {env.world.robots[name].gear_constraint_id for name in env.robot_names}
        assert len(gear_ids) == 2
        assert min(gear_ids) >= 0
        assert env.manifest["constraints"]["object_attachment_constraints"] == 0
        expected_shapes = {
            "base_0_rgb": (288, 384),
            "left_wrist_0_rgb": (384, 288),
            "right_wrist_0_rgb": (384, 288),
        }
        for camera in env.world.CAMERA_NAMES:
            frame = env.render(camera)
            height, width = expected_shapes[camera]
            assert frame.rgb.shape == (height, width, 3)
            assert frame.depth_m.shape == (height, width)
            assert np.isfinite(frame.extrinsics_world_from_camera).all()
            assert np.isfinite(frame.intrinsics).all()
            if camera != "base_0_rgb":
                # UMI-style circular fisheye contract: black portrait corners,
                # valid rendered content at the optical centre.
                assert np.count_nonzero(frame.rgb[[0, 0, -1, -1], [0, -1, 0, -1]]) == 0
                assert np.count_nonzero(frame.rgb[height // 2, width // 2]) > 0
        overhead = env.render("base_0_rgb")
        np.testing.assert_allclose(
            overhead.extrinsics_world_from_camera[:3, 3],
            (0.0, -0.02, 2.05),
            atol=1e-10,
        )
        assert env.manifest["camera_models"]["left_wrist_0_rgb"]["projection"] == ("equidistant_fisheye")
        assert env.manifest["camera_models"]["base_0_rgb"]["calibration"] == ("fixed_world_overhead_v1")


@pytest.mark.requires_pybullet
def test_reset_and_hold_are_deterministic_and_logged():
    with CausalDualFrankaEnv(scene=make_scene_spec(4)) as env:
        first = env.reset()
        first_poses = {name: state.pose_wxyz.copy() for name, state in first["debug"]["objects"].items()}
        env.step(hold_action())
        second = env.reset()
        for name, state in second["debug"]["objects"].items():
            np.testing.assert_allclose(state.pose_wxyz, first_poses[name], atol=1e-10)
        result = env.step(hold_action())
        assert result.info["supervisor"]["accepted"]
        event = env.event_log[-1]
        assert len(event["requested_action"]) == 14
        assert len(event["executed_action"]) == 14


@pytest.mark.requires_pybullet
def test_arm_arm_collision_is_rejected_atomically():
    with CausalDualFrankaEnv(scene=make_scene_spec(7)) as env:
        env.reset()
        inward = np.zeros(14)
        inward[[0, 7]] = (0.035, -0.035)
        inward[[6, 13]] = 0.08
        for _ in range(12):
            result = env.step(ActionCommand(inward, ACTION_CONTRACT, "world"))
            if not result.info["supervisor"]["accepted"]:
                break
        else:
            pytest.fail("adversarial inward commands were never rejected")
        widths_before = {name: env.world.robots[name].gripper_width() for name in env.robot_names}
        rejected_close = inward.copy()
        rejected_close[[6, 13]] = 0.0
        result = env.step(ActionCommand(rejected_close, ACTION_CONTRACT, "world"))
        supervisor = result.info["supervisor"]
        assert not supervisor["accepted"]
        assert "ARM_ARM_CLEARANCE" in {event["code"] for event in supervisor["safety_events"]}
        for name in env.robot_names:
            assert env.world.robots[name].gripper_width() == pytest.approx(widths_before[name], abs=2e-4)
        assert not [
            contact
            for contact in env.world.contacts()
            if {contact.body_a, contact.body_b} == {"left", "right"} and contact.distance_m < -1e-5
        ]
