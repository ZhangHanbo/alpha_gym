import numpy as np
import pytest

pytest.importorskip("pybullet")
from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.format import CAMERA_NAMES, EXACT_STATE_FIELDS
from alpha_gym.benchmarks.causal_dual_franka_composition.render import restore_frame
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import TraceRecorder


def test_native_float64_asymmetric_fingers_reconstruct_exact_three_camera_rgb():
    with CausalDualFrankaEnv() as actual, CausalDualFrankaEnv() as restored:
        actual.reset()
        robot = actual.world.robots["left"]
        for joint, q, dq in zip(robot.finger_joint_ids, [0.015, 0.035], [0.0123, -0.0045], strict=True):
            actual.world.p.resetJointState(robot.body_id, joint, q, dq, physicsClientId=actual.world.client)
        recorder = TraceRecorder(actual)
        state = recorder._snapshot()
        recorder.close()
        assert state["finger_qpos"][0, 0] != state["finger_qpos"][0, 1]
        for key in EXACT_STATE_FIELDS:
            assert state[key].dtype == np.float64
        arrays = {key: np.asarray([value]) for key, value in state.items()}
        restore_frame(restored, arrays, 0)
        for name in actual.robot_names:
            first = actual.world.p.getJointStates(
                actual.world.robots[name].body_id,
                actual.world.robots[name].finger_joint_ids,
                physicsClientId=actual.world.client,
            )
            second = restored.world.p.getJointStates(
                restored.world.robots[name].body_id,
                restored.world.robots[name].finger_joint_ids,
                physicsClientId=restored.world.client,
            )
            np.testing.assert_array_equal(
                np.asarray([item[:2] for item in first]), np.asarray([item[:2] for item in second])
            )
        for camera in CAMERA_NAMES:
            np.testing.assert_array_equal(actual.world.render(camera).rgb, restored.world.render(camera).rgb)
        arrays.pop("finger_qpos")
        with pytest.raises(ValueError, match="individual finger"):
            restore_frame(restored, arrays, 0)
