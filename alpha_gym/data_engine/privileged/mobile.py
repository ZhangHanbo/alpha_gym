"""Private geometric witnesses for the two RoboCasa drawer pilots.

The stock BEHAVIOR service exposes no named target or articulation data. Never
substitute a guessed radio pose, a policy camera detection or a successful
public rollout for a privileged certificate.
"""

from __future__ import annotations

import math
from importlib import import_module
from itertools import product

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


def _plans(arm, native, goal, *, above_board=False):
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
        # The wrist must clear the *top edge*, including on tall drawer fronts.
        # Search offsets on either side of the handle. The actual cabinet and
        # self-collision checks still run on every proposed pose.
        sides: tuple[float, ...] = (0.55, -0.55, 0.34, -0.34, 0.72, -0.72, 0.45, -0.45, 0.85, -0.85)
        # Prefer contacts with reach margin over a long, near-singular push.
        shoulder = data.xpos[model.body("robot0_link1").id].copy()

        board = arm.mj.mj_name2id(model, arm.mj.mjtObj.mjOBJ_BODY, "service_board")

        # The joint's lateral axis points to base right for a drawer the
        # robot faces. On the other side a folded elbow can graze the board
        # even when the palm clears it. Bias the witness towards the outside
        # and try a slightly higher contact on the same drawer front.
        left = board >= 0 and np.dot(center - data.xpos[board], lateral) < 0
        pitch_options: tuple[tuple[float, float], ...] = ((0.75, -0.005), (0.96, -0.012), (1.08, -0.015))
        if board >= 0:
            # A loaded stand restricts the elbow during descent. Include
            # intermediate offsets on both sides, still subject to arm IK
            # and the same handle and geometry collision checks.
            sides = (0.18, -0.18, 0.24, -0.24, 0.29, -0.29, 0.40, -0.40, 0.62, -0.62) + sides

            if left:
                sides = (0.09, -0.09, 0.12, -0.12, 0.15, -0.15) + sides
                pitch_options = ((0.84, -0.008), *pitch_options)

        def reach_cost(side):
            contact = center + side * half[0] * lateral
            if board >= 0:
                # After loading, the outermost jar is 170 mm from the centre.
                # Allow room for the gripper, forearm and servo tracking error
                # throughout descent, including proposals made before loading.
                clearance = abs(np.dot(contact - data.xpos[board], lateral))
                if clearance < 0.375:
                    return float("inf")
                return abs(clearance - (0.49 if left else 0.415))
            distance = np.linalg.norm((contact - shoulder)[:2])
            return abs(distance - 0.40)

        # Two symmetric pinches can be equivalent at the contact but not during
        # approach. A half-turn can drive joint 7 to its limit under OSC.
        wrist = data.site_xmat[arm.site].reshape(3, 3).copy()
        signs = sorted((1, -1), key=lambda sign: -np.trace(wrist.T @ _frame(sign * lateral, -up)))
        # A deeper counter overhang can intersect the wrist near closure. Try
        # tilting farther under the lip before declaring the scene infeasible.
        # A neighbouring cabinet can also obstruct link 7 at first contact.
        # Tilt before contact only after trying the vertical approaches.
        for bias, entry, (pitch, final), side, sign in product(
            (0.012, 0.0) if left else (0.0,),
            (0.0, 0.35, 0.60),
            pitch_options,
            sorted((s for s in sides if math.isfinite(reach_cost(s))), key=reach_cost),
            signs,
        ):
            height = (0.022 if half[2] < 0.11 else half[2] - 0.080) + bias
            point = center + side * half[0] * lateral - (half[1] + 0.008) * axis + height * up
            target = point + (final - q) * axis
            down = _frame(sign * lateral, -up)
            # Finish descent in free space. Cutting diagonally across the lip
            # can wedge the fingertips between the top edge and the counter.
            staging = point - 0.065 * axis
            lift = 0.29 if board >= 0 else 0.18
            stages = [(staging + lift * up, down, q), (staging, down, q)]
            if above_board and board >= 0:
                # A high point directly above the near lip can fold the elbow
                # into the loaded board. Cross higher and farther out, return
                # above the front edge, then descend vertically in free space.
                reach = np.clip(travel - 0.060, 0.100, 0.218)
                stages[:1] = [
                    (staging + reach * axis + lift * up, down, q),
                    (staging + 0.142 * up, down, q),
                ]
            descent = len(stages) - 1
            for t in np.linspace(0, 1, 6):
                angle = (1 - t) * entry + t * pitch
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
                dict(
                    start_m=float(q),
                    end_m=final,
                    axis=axis.tolist(),
                    descent_waypoint=descent,
                    entry_pitch_rad=entry,
                ),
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
            # PandaOmron's physical grip *site* closes along local X. Its legacy
            # dataset wrist quaternion differs by a quarter turn around local Z.
            start = _frame(np.cross(up, x), -up)
            end = _frame(np.cross(up, axis_out), -up)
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


def candidates(env, world, goal, *, above_board=False):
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
    proposals = _plans(arm, native, goal, above_board=above_board)
    for operator, name, p, t, stages, slide, allowed, geometry in proposals:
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
