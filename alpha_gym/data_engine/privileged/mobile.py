"""Private geometric witnesses for the two RoboCasa drawer pilots.

The stock BEHAVIOR service exposes no named target or articulation data. Never
substitute a guessed radio pose, a policy camera detection or a successful
public rollout for a privileged certificate.
"""

from __future__ import annotations

import math
from importlib import import_module

import numpy as np


def _utensil(model, data, object_name):
    """Oriented dimensions of the task object's collision meshes, in world metres."""
    body = model.body(object_name).id
    geoms = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
    clouds = []
    for i in geoms:
        mesh = model.geom_dataid[i]
        if mesh < 0 or model.geom_type[i] != 7:  # mjGEOM_MESH
            return None
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        clouds.append(np.dot(points, data.geom_xmat[i].reshape(3, 3).T) + data.geom_xpos[i])
    if not clouds:
        return None
    xyz = np.vstack(clouds)
    axis = np.linalg.eigh(np.cov(xyz[:, :2].T))[1][:, 1]
    frame = np.array([[*axis, 0.0], [-axis[1], axis[0], 0.0], [0.0, 0.0, 1.0]])
    projected = np.dot(xyz, frame.T)
    size = np.ptp(projected, axis=0)
    center = (projected.min(axis=0) + size / 2) @ frame
    return center, frame[0], size, clouds


def _span(parts, grasp, axis):
    """Conservative grasp span of collision pieces intersecting the finger band.

    Sparse meshes may have long straight edges through the band with no vertex in it.
    """
    across = np.cross([0.0, 0.0, 1.0], axis)
    edges = []
    for points in parts:
        along = np.dot(points - grasp, axis)
        if along.min() <= 0.013 and along.max() >= -0.013:
            edges.extend(np.dot(points - grasp, across))
    return float(np.ptp(edges)) if edges else 0.0


class _Arm:
    """Position/orientation IK on scratch MjData. Source simulation is read-only."""

    def __init__(self, backend, world):
        self.mj = mj = import_module("mujoco")
        self.model = m = backend._sim.model._model
        self.data = d = mj.MjData(m)
        d.qpos[:] = world["qpos"]
        self.site = backend._robot.eef_site_id["right"]
        self.body = m.site_bodyid[self.site]
        ids = [m.joint(n).id for n in backend._robot.robot_model.joints]
        self.q = m.jnt_qposadr[ids]
        self.cols = m.jnt_dofadr[ids]
        self.lo, self.hi = m.jnt_range[ids].T
        self.home = d.qpos.copy()
        self.local_rotation = np.empty(9)
        mj.mju_quat2Mat(self.local_rotation, m.site_quat[self.site])
        mj.mj_fwdPosition(m, d)
        self.robot = np.array([m.body(i).name.startswith(("robot0_", "gripper0_")) for i in m.geom_bodyid])

    def reach(self, target, orientation):
        """Damped pose IK with limits. Check the actual grip site after convergence."""
        m, d, mj = self.model, self.data, self.mj
        jac = np.empty((6, m.nv))
        for _ in range(85):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            body = d.xmat[self.body].reshape(3, 3)
            p = d.xpos[self.body] + body @ m.site_pos[self.site]
            current = body @ self.local_rotation.reshape(3, 3)
            error = target - p
            # Three orthonormal axes in the common world basis.
            rotation = np.cross(current.T, orientation.T).sum(axis=0) * 0.5
            if np.linalg.norm(error) < 0.004 and np.trace(current.T @ orientation) > 2.96:
                mj.mj_fwdPosition(m, d)
                if np.linalg.norm(d.site_xpos[self.site] - target) < 0.004:
                    return d.qpos[self.q].copy()
                return None
            mj.mj_jac(m, d, jac[:3], jac[3:], p, self.body)
            j = jac[:, self.cols]
            j[3:] *= 0.20
            step = j.T @ np.linalg.solve(j @ j.T + 0.0006 * np.eye(6), np.r_[error, 0.20 * rotation])
            d.qpos[self.q] = np.clip(
                d.qpos[self.q] + np.clip(step, -0.16, 0.16), self.lo + 0.001, self.hi - 0.001
            )
        return None

    def collision(self, allowed):
        """Check robot penetrations, excluding intended gripper contact with the target."""
        m, d = self.model, self.data
        for contact in d.contact[: d.ncon]:
            a, b = contact.geom
            if contact.dist >= -0.002 or not (self.robot[a] or self.robot[b]):
                continue
            if not self.robot[a]:
                a, b = b, a
            link = m.body(m.geom_bodyid[a]).name
            other = m.body(m.geom_bodyid[b]).name
            if link.startswith("gripper0_") and other.startswith(allowed):
                continue
            return True
        return False

    def witness(self, stages, allowed, slide):
        self.data.qpos[:] = self.home
        path = []
        for point, orientation, drawer_q in stages:
            self.data.qpos[slide] = drawer_q
            q = self.reach(point, orientation)
            if q is None or self.collision(allowed):
                return None
            path.append(q.tolist())
        return path


def _frame(axis, down):
    x = axis / np.linalg.norm(axis)
    z = down / np.linalg.norm(down)
    return np.stack((x, np.cross(z, x), z), axis=1)


def _plans(arm, native, goal):
    model, data = arm.model, arm.data
    drawer = native.drawer
    prefix = drawer.name + "_"
    joint = model.joint(prefix + "slidejoint").id
    slide = model.jnt_qposadr[joint]
    q = arm.home[slide]
    axis = data.xaxis[joint].copy()
    up = np.array([0.0, 0.0, 1.0])
    lateral = np.cross(axis, up)
    front = model.geom(prefix + "door_g1").id
    half = model.geom_size[front]
    center = data.geom_xpos[front].copy()
    rim = center[2] + half[2]
    travel = model.jnt_range[joint, 1] - q
    if not 0.02 < travel <= drawer.depth or abs(axis[2]) > 0.01:
        return
    if goal == "closed":
        # Push clear of the handle and stop within the native 5% closed threshold.
        final = -0.005
        for side in (0.55, -0.55, 0.34, -0.34, 0.72, -0.72, 0.45, -0.45):
            for sign in (1, -1):
                point = center + side * half[0] * lateral - (half[1] + 0.008) * axis + 0.022 * up
                target = point + (final - q) * axis
                down = _frame(sign * lateral, -up)
                stages = [(point - 0.055 * axis + 0.18 * up, down, q)]
                for t in np.linspace(0, 1, 6):
                    angle = t * 0.75
                    orientation = _frame(sign * lateral, math.sin(angle) * axis - math.cos(angle) * up)
                    stages.append((point + t * (target - point), orientation, q + t * (final - q)))
                yield (
                    "push",
                    drawer.name,
                    point,
                    target,
                    stages,
                    slide,
                    prefix + "door_",
                    dict(start_m=float(q), end_m=final, axis=axis.tolist()),
                )
        return

    item = native.objects["obj"].root_body
    obj = _utensil(model, data, item)
    if obj is None:
        return
    source, long_axis, size, parts = obj
    inner = model.geom(prefix + "inner_bottom").id
    if size[0] + 0.075 > 2 * model.geom_size[inner, 0] or size[1] + 0.05 > travel:
        return
    center[2] = rim + 0.06
    center += travel * 0.5 * axis
    for sign in (1, -1):
        x = long_axis * sign
        for bias in (0.0, 0.15, -0.15, 0.25, -0.25):
            offset = size[0] * bias
            grasp = source + offset * x
            width = _span(parts, grasp, x)
            if not 0.003 < width < 0.077:
                continue
            axis_out = lateral if x @ lateral >= 0 else -lateral
            target = center + offset * axis_out
            start = _frame(x, -up)
            end = _frame(axis_out, -up)
            stages = [
                (grasp + 0.09 * up, start, q),
                (grasp, start, q),
                (grasp + 0.115 * up, start, q),
                (target + 0.13 * up, end, q),
                (target, end, q),
                (target + 0.22 * up, end, q),
            ]
            yield (
                "carry",
                item,
                grasp,
                target,
                stages,
                slide,
                item,
                dict(
                    drawer=drawer.name,
                    dimensions_m=size.tolist(),
                    width_m=width,
                    axis=x.tolist(),
                    release_axis=axis_out.tolist(),
                ),
            )


def candidates(env, world, goal):
    """Return up to three private alternatives. Never step or mutate the reset simulator."""
    if env.case.env_id != "robocasa365" or goal not in ("closed", "placed"):
        return []
    if env.case.task_id != {"closed": "CloseDrawer", "placed": "PickPlaceCounterToDrawer"}[goal]:
        return []
    backend = env._backend
    if not np.array_equal(backend._sim.data.qpos, world["qpos"]):
        raise ValueError("Stale kitchen snapshot")
    arm = _Arm(backend, world)
    native = backend._native.unwrapped.env
    plans = []
    for operator, name, p, t, stages, slide, allowed, geometry in _plans(arm, native, goal):
        path = arm.witness(stages, allowed, slide)
        if not path:
            continue
        move = dict(
            operator=operator,
            object=name,
            arm="right",
            source=p.tolist(),
            target=t.tolist(),
            joint_waypoints=path,
            orientation_matrices=[s[1].tolist() for s in stages],
            slide_positions_m=[float(s[2]) for s in stages],
            waypoints=[s[0].tolist() for s in stages],
            geometry=geometry,
        )
        plans.append(
            dict(
                moves=[move],
                frame="world",
                scope="joint_limited_pose_ik_and_keyframe_contacts",
                pending=["continuous_swept_volume", "contact_dynamics", "payload_collisions", goal],
            )
        )
        if len(plans) == 3:
            break
    return plans
