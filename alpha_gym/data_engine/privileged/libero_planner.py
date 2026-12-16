"""Private LIBERO task and motion groundings for the two Goal pilots.

Use the exact Panda, grasp sites, collision meshes and third-party joint limits.
Kinematic attachment is a search hypothesis. Contacts, slippage and native goals
are validated only by running the separate public program in the simulator.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np

from .libero import _BODIES, _sim


class _Panda:
    """Damped Jacobian IK and sampled collision checking on an isolated MjData."""

    def __init__(self, sim):
        self.mj = import_module("mujoco")
        self.model = m = sim.model._model
        self.data = d = self.mj.MjData(m)
        d.qpos[:] = sim.data.qpos
        self.mj.mj_fwdPosition(m, d)
        joints = [m.joint(f"robot0_joint{i}").id for i in range(1, 8)]
        self.q = m.jnt_qposadr[joints]
        self.v = m.jnt_dofadr[joints]
        self.limits = m.jnt_range[joints].T
        self.site = m.site("gripper0_grip_site").id
        self.gripper = [m.joint(f"gripper0_finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.names = [m.body(j).name for j in range(m.nbody)]
        self.arm = {j for j, n in enumerate(self.names) if n.startswith(("robot0_", "gripper0_"))}
        self.fingers = {j for j, n in enumerate(self.names) if n.startswith("gripper0_") and "finger" in n}
        self.waypoints: list[list[float]] = []
        self.widths: list[float] = []
        self.checked = 0

    def motion(self, operator, start):
        """Finish one grounded operation and preserve a path for the next stage."""
        length = float(np.linalg.norm(np.diff([start, *self.waypoints], axis=0), axis=1).sum())
        move = dict(
            operator,
            arm="primary",
            joint_waypoints=self.waypoints,
            gripper_width_m=self.widths,
            joint_length_rad=length,
            grasp="bilateral_contacts",
        )
        self.waypoints = []
        self.widths = []
        return move

    @property
    def point(self):
        return self.data.site_xpos[self.site].copy()

    def _solve(self, target, orientation):
        from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

        m, d = self.model, self.data
        jac = np.empty((6, m.nv))
        lo, hi = self.limits
        for _ in range(60):
            self.mj.mj_fwdPosition(m, d)
            current = d.site_xmat[self.site].reshape(3, 3)
            rv = Rotation.from_matrix(orientation @ current.T).as_rotvec()
            delta = target - self.point
            if np.linalg.norm(delta) < 0.001 and np.linalg.norm(rv) < 0.008:
                return d.qpos[self.q]
            self.mj.mj_jacSite(m, d, jac[:3], jac[3:], self.site)
            j = jac[:, self.v]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.0004 * np.eye(6), np.r_[delta, rv])
            d.qpos[self.q] = np.clip(d.qpos[self.q] + np.clip(dq, -0.12, 0.12), lo + 0.001, hi - 0.001)
        return None

    def _collision(self, grasped, attached):
        """Reject contact outside the grasp, including contact with an attached payload."""
        for c in self.data.contact[: self.data.ncon]:
            a, b = self.model.geom_bodyid[[c.geom1, c.geom2]]
            if a in self.arm or b in self.arm:
                if (a in self.fingers and b == grasped) or (b in self.fingers and a == grasped):
                    continue
                return True
            if attached and grasped in (a, b) and c.dist < -0.0005:
                return True
        return False

    def pinch(self, target, orientation, body, half_width):
        """A grasp hypothesis needs bilateral contact before rigid attachment."""
        if not self.travel(target, orientation, body, half_width=half_width):
            return False
        touching = set()
        for contact in self.data.contact[: self.data.ncon]:
            a, b = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if body in (a, b):
                touching.add(self.names[b if body == a else a])
        return bool(
            touching & {"gripper0_finger_joint1_tip", "gripper0_leftfinger"}
            and touching & {"gripper0_finger_joint2_tip", "gripper0_rightfinger"}
        )

    def travel(self, target, orientation, grasped, *, half_width=0.038, attachment=None):
        """Check an interpolated path. Store only feasible joint targets."""
        d = self.data
        start = self.point
        count = max(1, int(np.ceil(np.linalg.norm(target - start) / 0.016)))
        for point in np.linspace(start, target, count + 1)[1:]:
            q0 = d.qpos[self.q]
            fingers = d.qpos[self.gripper]
            q1 = self._solve(point, orientation)
            if q1 is None:
                return False
            n = max(
                1,
                int(np.ceil(np.max(np.abs(q1 - q0)) / 0.035)),
                int(np.ceil(abs(half_width - fingers[0]) / 0.005)),
            )
            for t in np.linspace(0, 1, n + 1)[1:]:
                d.qpos[self.q] = q0 + t * (q1 - q0)
                d.qpos[self.gripper] = (1 - t) * fingers + t * np.array([half_width, -half_width])
                self.mj.mj_fwdPosition(self.model, d)
                if attachment is not None:
                    attachment(d.qpos, self.point)
                    self.mj.mj_fwdPosition(self.model, d)
                self.checked += 1
                if self._collision(grasped, attachment is not None):
                    return False
            self.waypoints.append(q1.tolist())
            self.widths.append(float(2 * half_width))
        return True


def _obstruction(arm):
    """Query an isolated configuration space for a free body blocking the swept drawer."""
    m, d = arm.model, arm.data
    joint = m.joint("wooden_cabinet_1_middle_level")
    index = joint.qposadr[0]
    body = m.body(_BODIES["middle drawer"]).id
    initial = d.qpos[index]
    try:
        for slide in np.linspace(initial, joint.range[0] + 0.006, 35):
            d.qpos[index] = slide
            arm.mj.mj_fwdPosition(m, d)
            for c in d.contact[: d.ncon]:
                pair = m.geom_bodyid[[c.geom1, c.geom2]]
                if body in pair:
                    other = pair[1] if pair[0] == body else pair[0]
                    if m.body_jntnum[other] and m.jnt_type[m.body_jntadr[other]] == 0:
                        return other
    finally:
        d.qpos[index] = initial
        arm.mj.mj_fwdPosition(m, d)
    return None


def _clear(arm, body, side):
    """Transfer an obstructing bottle to an adjacent free tabletop region."""
    d, m = arm.data, arm.model
    if not arm.names[body].startswith("wine_bottle_"):
        return None
    home = arm.point
    home_r = d.site_xmat[arm.site].reshape(3, 3).copy()
    start = d.xpos[body].copy()
    geoms = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    # Project each box onto the vertical axis to estimate the neck pinch band.
    heights = d.geom_xpos[geoms, 2] + np.sum(abs(d.geom_xmat[geoms, 6:9]) * m.geom_size[geoms], axis=1)
    grip = start.copy()
    grip[2] = np.max(heights) - 0.021
    offset = grip - start
    joint = m.jnt_qposadr[m.body_jntadr[body]]
    axis = -d.xaxis[m.joint("wooden_cabinet_1_middle_level").id].copy()
    target = start + np.cross(axis, [0.0, 0.0, 1.0]) * side + axis * 0.31
    table = m.geom("table_collision")
    if np.any(np.abs(target[:2] - d.geom_xpos[table.id, :2]) > table.size[:2] - 0.035):
        return None
    landing = target + offset + [0.0, 0.0, 0.003]
    orientation = np.diag([1.0, -1.0, -1.0])

    def attach(qpos, point):
        qpos[joint : joint + 3] = point - offset

    up = np.array([0.0, 0.0, 0.085])
    for point in (grip + up, grip):
        if not arm.travel(point, orientation, body):
            return None
    if not arm.pinch(grip, orientation, body, half_width=0.005):
        return None
    for point in (grip + up, landing + up, landing):
        if not arm.travel(point, orientation, body, half_width=0.005, attachment=attach):
            return None
    if not arm.travel(landing, orientation, body) or not arm.travel(landing + up, orientation, body):
        return None
    if not arm.travel(home, home_r, body):
        return None
    return dict(
        operator="clear",
        object=arm.names[body],
        source=start.tolist(),
        target=target.tolist(),
        grasp_offset_m=offset.tolist(),
        release=landing.tolist(),
    )


def _drawer(arm, variant):
    """Sample a grasp along the handle and solve its constrained prismatic pull."""
    m, d = arm.model, arm.data
    body = m.body(_BODIES["middle drawer"]).id
    joint = m.joint("wooden_cabinet_1_middle_level")
    origin = float(d.qpos[joint.qposadr[0]])
    direction = -d.xaxis[joint.id].copy()
    distance = origin - joint.range[0] - 0.006
    if distance <= 0:
        return None
    boxes = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    handle = boxes[np.argmax(d.geom_xpos[boxes] @ direction)]
    tangent = np.cross(direction, [0.0, 0.0, 1.0])
    lateral, tilt, yaw = variant
    offset = lateral * (np.max(m.geom_size[handle]) - 0.015)
    grip = d.geom_xpos[handle] + offset * tangent + 0.0025 * direction
    backward = np.cos(yaw) * direction + np.sin(yaw) * tangent
    approach = np.cos(tilt) * backward + np.array([0, 0, np.sin(tilt)])
    side = np.cross(backward, [0.0, 0.0, 1.0])
    orientation = np.column_stack((np.cross(approach, side), side, -approach))
    target = grip + direction * distance

    def attach(qpos, point):
        qpos[joint.qposadr[0]] = np.clip(origin - (point - grip) @ direction, *joint.range)

    for point in (grip + approach * 0.135 + [0.0, 0.0, 0.06], grip + approach * 0.06, grip):
        if not arm.travel(point, orientation, body, half_width=0.020):
            return None
    if not arm.pinch(grip, orientation, body, half_width=0.008):
        return None
    if not arm.travel(target, orientation, body, half_width=0.008, attachment=attach):
        return None
    return dict(
        object=_BODIES["middle drawer"],
        operator="open",
        source=grip.tolist(),
        target=target.tolist(),
        slide_m=distance,
        axis=direction.tolist(),
        grasp_offset_m=offset,
        pitch_rad=tilt,
        yaw_rad=yaw,
    )


def _dish(arm, yaw):
    """Estimate a pinch on the exact bowl rim and lift the rigidly attached payload."""
    m, d = arm.model, arm.data
    body = m.body(_BODIES["bowl"]).id
    bowl = d.xpos[body].copy()
    plate = d.xpos[m.body(_BODIES["plate"]).id].copy()
    geoms = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    rim = d.geom_xpos[geoms]
    rim = rim[rim[:, 2] > rim[:, 2].max() - 0.004]
    radius = np.median(np.linalg.norm(rim[:, :2] - bowl[:2], axis=1))
    radial = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    offset = radius * radial + [0.0, 0.0, np.mean(rim[:, 2]) - bowl[2] - 0.005]
    down = np.array([0.0, 0.0, -1.0])
    orientation = np.column_stack((radial, np.cross(down, radial), down))
    grip = bowl + offset
    target = plate + offset + [0.0, 0.0, 0.023]
    joint = m.jnt_qposadr[m.body_jntadr[body]]

    def attach(qpos, point):
        qpos[joint : joint + 3] = point - offset

    if not arm.travel(grip - down * 0.14, orientation, body) or not arm.travel(grip, orientation, body):
        return None
    if not arm.pinch(grip, orientation, body, half_width=0.0025):
        return None
    for point in (grip - down * 0.14, target - down * 0.14, target):
        if not arm.travel(point, orientation, body, half_width=0.0025, attachment=attach):
            return None
    if not arm.travel(target, orientation, body):
        return None
    return dict(
        object=_BODIES["bowl"],
        operator="carry",
        source=bowl.tolist(),
        target=plate.tolist(),
        grasp_offset_m=offset.tolist(),
        yaw_rad=yaw,
        release=target.tolist(),
    )


def candidates(env) -> list[dict]:
    """Find up to three collision-checked geometric candidates, shortest first."""
    variants: list
    sim = _sim(env)
    if env.case.task_id in ("libero_goal/0", "libero_goal_swap/0"):
        solve, variants = (
            _drawer,
            [
                (s, t, y)
                for t in (0.12, 0.22, 0.0, 0.36)
                for s, y in (
                    (0.0, 0.0),
                    (-0.55, -0.3),
                    (0.55, 0.3),
                    (-0.5, 0.0),
                    (0.5, 0.0),
                    (-0.65, -0.55),
                    (0.65, 0.55),
                )
            ],
        )
    elif env.case.task_id in ("libero_goal/8", "libero_goal_swap/8"):
        solve, variants = _dish, [0.0, -0.4, 0.4, 1.0, -1.0, np.pi]
    else:
        return []
    initial = _Panda(sim)
    home = initial.data.qpos[initial.q]
    obstacle = _obstruction(initial) if solve is _drawer else None
    prefix = []
    if obstacle is not None:
        cleared = _clear(initial, obstacle, 0.16)
        if not cleared:
            return []
        prefix.append(initial.motion(cleared, home))

    plans = []
    for variant in variants:
        arm = _Panda(sim)
        # All alternatives start after the same verified geometric prefix.
        arm.data.qpos[:] = initial.data.qpos
        arm.mj.mj_fwdPosition(arm.model, arm.data)
        start = arm.data.qpos[arm.q]
        result = solve(arm, variant)
        if not result:
            continue
        moves = [*prefix, arm.motion(result, start)]
        plans.append(
            dict(
                moves=moves,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": home.tolist()},
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                samples=initial.checked + arm.checked,
                dynamics_verified=False,
                pending=["grasp_retention", "native_goal"],
            )
        )
        if len(plans) == 3:
            break
    return sorted(plans, key=lambda p: p["cost"])
