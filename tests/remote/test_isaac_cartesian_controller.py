from pathlib import Path

import numpy as np
import pybullet_data
from scipy.spatial.transform import Rotation

from alpha_gym.simulations.isaac.cartesian_controller import PandaKinematics
from alpha_gym.simulations.isaac.replay_data import forward_kinematics


def test_world_jacobian_matches_finite_differences_at_both_bases():
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf"
    q = np.array([0.2, 0.4, -0.2, -1.9, 0.1, 2.4, 0.7])
    for base in ([-0.67, 0, 0, 1, 0, 0, 0], [0.67, 0, 0, 0, 0, 0, 1]):
        model = PandaKinematics(urdf, base)
        pose, jacobian = model.forward(q)
        reference = forward_kinematics(urdf, q[None], np.array([0.08]), np.asarray(base))
        np.testing.assert_allclose(pose, reference["panda_grasptarget"][0], atol=1e-12)
        for joint in range(7):
            perturbed, _ = model.forward(q + np.eye(7)[joint] * 1e-6)
            numeric = np.r_[
                (perturbed[:3, 3] - pose[:3, 3]) / 1e-6,
                Rotation.from_matrix(perturbed[:3, :3] @ pose[:3, :3].T).as_rotvec() / 1e-6,
            ]
            np.testing.assert_allclose(jacobian[:, joint], numeric, atol=1e-6)


def test_delta_action_is_relative_to_measured_state_in_world_frame():
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf"
    model = PandaKinematics(urdf, [0.67, 0, 0, 0, 0, 0, 1])
    q = np.array([0.2, 0.4, -0.2, -1.9, 0.1, 2.4, 0.7])
    action = np.array([0.002, -0.004, 0.003, 0.002, -0.001, 0.003, 0.04])
    before, _ = model.forward(q)
    target, report = model.delta_target(q, action)
    after, _ = model.forward(target)
    assert report["valid"]
    np.testing.assert_allclose(after[:3, 3] - before[:3, 3], action[:3], atol=2e-5)
    np.testing.assert_allclose(
        after[:3, :3], Rotation.from_rotvec(action[3:6]).as_matrix() @ before[:3, :3], atol=2e-4
    )
    hold, _ = model.delta_target(q, np.array([0, 0, 0, 0, 0, 0, 0.08]))
    np.testing.assert_array_equal(hold, q)


def test_unreachable_delta_is_rejected_without_joint_motion():
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf"
    model = PandaKinematics(urdf, [-0.67, 0, 0, 1, 0, 0, 0])
    q = np.array([0.2, 0.4, -0.2, -1.9, 0.1, 2.4, 0.7])
    target, report = model.delta_target(q, np.array([4, 0, 0, 0, 0, 0, 0.08]))
    assert not report["valid"]
    np.testing.assert_array_equal(target, q)
