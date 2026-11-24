"""Check replay kinematics against the independent PyBullet link-frame implementation."""

from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data
from scipy.spatial.transform import Rotation

from alpha_gym.simulations.isaac.replay_data import forward_kinematics, pose_matrices


def test_replay_all_link_frames_match_pybullet():
    urdf = Path(pybullet_data.getDataPath()) / "franka_panda/panda.urdf"
    qpos = np.array([[0.1, -0.8, 0.2, -2.4, 0.1, 1.7, 0.8], [-0.2, -0.5, -0.1, -2.1, 0.4, 1.4, 0.5]])
    widths = np.array([0.03, 0.08])
    client = p.connect(p.DIRECT)
    try:
        for base in (np.array([-0.67, 0, 0, 1, 0, 0, 0]), np.array([0.67, 0, 0, 0, 0, 0, 1])):
            body = p.loadURDF(
                str(urdf), base[:3], base[[4, 5, 6, 3]], useFixedBase=True, physicsClientId=client
            )
            fk = forward_kinematics(urdf, qpos, widths, base)
            for frame in range(2):
                for joint in range(p.getNumJoints(body, physicsClientId=client)):
                    info = p.getJointInfo(body, joint, physicsClientId=client)
                    name = info[1].decode()
                    if name.startswith("panda_joint") and name[-1].isdigit() and int(name[-1]) <= 7:
                        value = qpos[frame, int(name[-1]) - 1]
                    elif name.startswith("panda_finger_joint"):
                        value = widths[frame] / 2
                    else:
                        continue
                    p.resetJointState(body, joint, float(value), physicsClientId=client)
                for joint in range(p.getNumJoints(body, physicsClientId=client)):
                    name = p.getJointInfo(body, joint, physicsClientId=client)[12].decode()
                    pose = p.getLinkState(body, joint, computeForwardKinematics=True, physicsClientId=client)
                    expected = pose_matrices(np.r_[pose[4], pose[5][3], pose[5][:3]])
                    np.testing.assert_allclose(fk[name][frame, :3, 3], expected[:3, 3], atol=2e-7)
                    rotation_error = Rotation.from_matrix(
                        fk[name][frame, :3, :3].T @ expected[:3, :3]
                    ).magnitude()
                    assert rotation_error < 1e-6
            p.removeBody(body, physicsClientId=client)
    finally:
        p.disconnect(physicsClientId=client)
