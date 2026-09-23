from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pybullet")

from alpha_gym.simulations.pybullet.config import PhysicsConfig
from alpha_gym.simulations.pybullet.flexiv import EXPECTED_URDF_SHA256
from alpha_gym.simulations.pybullet.flexiv_config import UMI3_MAX_WIDTH_M, DualFlexivConfig
from alpha_gym.simulations.pybullet.flexiv_umi_action import (
    ACTION_CONTRACT,
    ACTION_FRAME,
    compose_tcp_relative,
    decode_umi_action,
    hold_umi_action,
)
from alpha_gym.simulations.pybullet.flexiv_world import DualFlexivWorld, FlexivBoxObjectSpec
from alpha_gym.simulations.runtime_v2 import ActionCommand


@pytest.mark.requires_pybullet
def test_combined_flexiv_model_ik_control_gripper_and_three_cameras():
    physics = replace(PhysicsConfig(), settling_steps=2)
    config = DualFlexivConfig(
        physics=physics,
        camera_width=96,
        camera_height=96,
        wrist_camera_width=72,
        wrist_camera_height=96,
        wrist_camera_render_size=96,
    )
    cube = FlexivBoxObjectSpec(
        name="cube",
        half_extents=(0.025, 0.025, 0.025),
        position=(-0.24, -1.12, 0.725),
    )
    with DualFlexivWorld(config=config, objects=(cube,)) as world:
        assert world.robot_names == ("right", "left")
        assert world.model.model_sha256 == EXPECTED_URDF_SHA256
        assert world.p.getNumJoints(world.model.body_id, physicsClientId=world.client) == 22
        assert len(world.model.movable_joint_ids) == 16
        assert world.model.arm_surface_texture_id is not None
        assert world.model.arm_surface_texture_path is not None
        assert world.model.movable_joint_names == (
            "left_joint1",
            "left_joint2",
            "left_joint3",
            "left_joint4",
            "left_joint5",
            "left_joint6",
            "left_joint7",
            "left_gripper_joint",
            "right_joint1",
            "right_joint2",
            "right_joint3",
            "right_joint4",
            "right_joint5",
            "right_joint6",
            "right_joint7",
            "right_gripper_joint",
        )
        initial = {name: world.robot_state(name) for name in world.robot_names}
        for state in initial.values():
            assert state.qpos.shape == (7,)
            assert state.qvel.shape == (7,)
            assert state.ee_pose_wxyz.shape == (7,)
            assert np.isfinite(state.ee_pose_wxyz).all()

        hold = world.step(hold_umi_action())
        assert hold.info["accepted"]
        assert all(hold.info["ik"][name]["valid"] for name in world.robot_names)

        values = hold_umi_action(
            right_gripper_normalized=1.0, left_gripper_normalized=0.5
        ).values.copy()
        values[2] = 0.003
        command = ActionCommand(values, ACTION_CONTRACT, ACTION_FRAME)
        decoded = decode_umi_action(command)
        right_target = compose_tcp_relative(world.robot_state("right").ee_pose_wxyz, decoded.right)
        solution = world.robots["right"].solve_ik(right_target[:3], right_target[3:])
        assert solution.valid
        assert solution.position_error_m < 1e-3
        result = world.step(command)
        assert result.info["accepted"]
        assert result.info["robot_scene_collisions_enabled"] is False
        assert result.info["dynamics_validated"] is False
        world.step_physics(120)
        assert world.robot_state("right").gripper_width_m == pytest.approx(UMI3_MAX_WIDTH_M, abs=2e-5)
        assert world.robot_state("left").gripper_width_m == pytest.approx(UMI3_MAX_WIDTH_M / 2.0, abs=2e-5)

        right_qpos = world.robot_state("right").qpos
        left_qpos = world.robot_state("left").qpos
        staged_before = {name: world.model.target_qpos[name].copy() for name in world.robot_names}
        with pytest.raises(ValueError, match="left arm target"):
            world.set_joint_targets(
                right_qpos=right_qpos + np.asarray((0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
                left_qpos=np.full(7, 99.0),
                right_gripper_normalized=0.2,
                left_gripper_normalized=0.2,
            )
        for name in world.robot_names:
            np.testing.assert_array_equal(world.model.target_qpos[name], staged_before[name])
        world.set_joint_targets(
            right_qpos=right_qpos + np.asarray((0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            left_qpos=left_qpos,
            right_gripper_normalized=0.2,
            left_gripper_normalized=0.2,
        )
        world.step_physics(60)
        assert world.robot_state("right").qpos[0] > right_qpos[0]

        for camera in world.CAMERA_NAMES:
            frame = world.render(camera)
            expected_shape = (96, 96, 3) if camera == "base_0_rgb" else (96, 72, 3)
            assert frame.rgb.shape == expected_shape
            assert frame.rgb.dtype == np.uint8
            assert frame.depth_m.shape == expected_shape[:2]
            assert np.isfinite(frame.depth_m).all()
            assert np.isfinite(frame.intrinsics).all()
            assert np.isfinite(frame.extrinsics_world_from_camera).all()
            assert float(frame.rgb.std()) > 5.0
            if camera != "base_0_rgb":
                assert np.count_nonzero(frame.rgb[[0, 0, -1, -1], [0, -1, 0, -1]]) == 0
                workcell_pixels = (
                    (frame.rgb[..., 0] > 90)
                    & (frame.rgb[..., 1] > 35)
                    & (frame.rgb[..., 1] < 170)
                    & (frame.rgb[..., 2] < 130)
                )
                assert int(np.count_nonzero(workcell_pixels)) > 100

        assert world.entity_state("cube").pose_wxyz.shape == (7,)
        assert not [
            contact for contact in world.contacts() if "r1_dual_flexiv" in (contact.body_a, contact.body_b)
        ]

        reset = world.reset()
        for name in world.robot_names:
            np.testing.assert_allclose(reset["robots"][name].qpos, initial[name].qpos, atol=2e-4)
