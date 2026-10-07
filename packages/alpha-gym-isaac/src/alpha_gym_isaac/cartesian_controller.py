"""Engine-independent Panda IK for the dataset's world Cartesian delta actions.

Only current measured joints and the current action enter this controller. No
future recorded state is used as a motor target or to correct the simulation.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class PandaKinematics:
    def __init__(self, urdf: Path, base_pose):
        tree = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in tree.findall("joint")}
        chain, link = [], "panda_grasptarget"
        while link in by_child:
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.chain = []
        self.lower, self.upper, self.velocity, self.effort = [], [], [], []
        for joint in reversed(chain):
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            active = joint.get("type") == "revolute"
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ") if active else None
            self.chain.append((transform, axis))
            if active:
                limit = joint.find("limit")
                for key in ("lower", "upper", "velocity", "effort"):
                    getattr(self, key).append(float(limit.get(key)))
        for key in ("lower", "upper", "velocity", "effort"):
            setattr(self, key, np.asarray(getattr(self, key)))
        self.lower += 0.01
        self.upper -= 0.01
        self.base = np.eye(4)
        self.base[:3, 3] = base_pose[:3]
        self.base[:3, :3] = Rotation.from_quat(np.asarray(base_pose)[[4, 5, 6, 3]]).as_matrix()

    def forward(self, q):
        transform = self.base.copy()
        origins, axes = [], []
        index = 0
        for origin, axis in self.chain:
            transform = transform @ origin
            if axis is not None:
                origins.append(transform[:3, 3].copy())
                axes.append(transform[:3, :3] @ axis)
                transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(axis * q[index]).as_matrix()
                index += 1
        axes = np.asarray(axes)
        jacobian = np.concatenate((np.cross(axes, transform[:3, 3] - origins).T, axes.T))
        return transform, jacobian

    def delta_target(self, current, action):
        current = np.asarray(current, dtype=float)
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("expected finite 7D per-arm delta/rotation/width action")
        pose, _ = self.forward(current)
        target_position = pose[:3, 3] + action[:3]
        target_rotation = Rotation.from_rotvec(action[3:6]).as_matrix() @ pose[:3, :3]
        q = current.copy()
        for iteration in range(80):
            pose, jacobian = self.forward(q)
            error = np.r_[
                target_position - pose[:3, 3],
                Rotation.from_matrix(target_rotation @ pose[:3, :3].T).as_rotvec(),
            ]
            if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                break
            # Damped local least squares preserves the current redundancy branch.
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(6) * 1e-5, error)
            q = np.clip(q + np.clip(delta, -0.12, 0.12), self.lower, self.upper)
        pose, _ = self.forward(q)
        position_error = float(np.linalg.norm(target_position - pose[:3, 3]))
        rotation_error = float(Rotation.from_matrix(target_rotation @ pose[:3, :3].T).magnitude())
        valid = position_error <= 0.012 and rotation_error <= 0.15
        # Match the original 20 Hz joint-rate cap. PhysX drives perform motion.
        target = current + np.clip(q - current, -0.82 * self.velocity / 20, 0.82 * self.velocity / 20)
        return target if valid else current.copy(), {
            "valid": valid,
            "position_error_m": position_error,
            "rotation_error_rad": rotation_error,
            "iterations": iteration + 1,
        }
