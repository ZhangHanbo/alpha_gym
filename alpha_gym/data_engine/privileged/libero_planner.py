"""Private LIBERO task and motion groundings for the Goal pilots and drawer extensions.

Use the exact Panda, grasp sites, collision meshes and third-party joint limits.
Kinematic attachment is a search hypothesis. Contacts, slippage and native goals
require an independent dynamics trial in the simulator.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np

from ..planning.bddl_bindings import bind_dish
from .libero import _sim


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
        payload = grasped if isinstance(grasped, tuple) else (grasped,)
        for c in self.data.contact[: self.data.ncon]:
            a, b = self.model.geom_bodyid[[c.geom1, c.geom2]]
            if a in self.arm or b in self.arm:
                if (a in self.fingers and b in payload) or (b in self.fingers and a in payload):
                    continue
                return True
            if attached and (a in payload or b in payload) and c.dist < -0.0005:
                return True
        return False

    def pinch(self, target, orientation, body, half_width):
        """A grasp hypothesis needs bilateral contact before rigid attachment."""
        if not self.travel(target, orientation, body, half_width=half_width):
            return False
        payload = body if isinstance(body, tuple) else (body,)
        if len(payload) not in (1, 2) or len(set(payload)) != len(payload):
            raise ValueError("Invalid payload")
        left, right = set(), set()
        coupled = len(payload) == 1
        for contact in self.data.contact[: self.data.ncon]:
            a, b = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if a in payload and b in payload and a != b:
                coupled = True
            for link, finger in ((a, b), (b, a)):
                if link not in payload:
                    continue
                if self.names[finger] in ("gripper0_finger_joint1_tip", "gripper0_leftfinger"):
                    left.add(link)
                if self.names[finger] in ("gripper0_finger_joint2_tip", "gripper0_rightfinger"):
                    right.add(link)
        # A nested pair must contact one another and bridge opposite fingers.
        return coupled and any({a, b} == set(payload) for a in left for b in right)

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


class _ServoArm(_Panda):
    """Retain dense collision samples and the requested OSC segment endpoints."""

    def __init__(self, sim):
        super().__init__(sim)
        self.endpoints: list[int] = []

    def travel(self, *args, **kwargs):
        if not super().travel(*args, **kwargs):
            return False
        self.endpoints.append(len(self.waypoints) - 1)
        return True


def _obstructions(arm, level, cabinet, *, first_only=False):
    """Return distinct movable bodies in order of contact along the swept slide."""
    m, d = arm.model, arm.data
    joint = m.joint(f"{cabinet}_{level}_level")
    index = joint.qposadr[0]
    body = m.body(f"{cabinet}_cabinet_{level}").id
    initial = d.qpos[index]
    blockers: list[int] = []
    try:
        for slide in np.linspace(initial, joint.range[0] + 0.006, 35):
            d.qpos[index] = slide
            arm.mj.mj_fwdPosition(m, d)
            for c in d.contact[: d.ncon]:
                pair = m.geom_bodyid[[c.geom1, c.geom2]]
                if body in pair:
                    other = pair[1] if pair[0] == body else pair[0]
                    if (
                        m.body_jntnum[other]
                        and m.jnt_type[m.body_jntadr[other]] == 0
                        and other not in blockers
                    ):
                        blockers.append(int(other))
                        if first_only:
                            return tuple(blockers)
    finally:
        d.qpos[index] = initial
        arm.mj.mj_fwdPosition(m, d)
    return tuple(blockers)


def _obstruction(arm, level, cabinet):
    return next(iter(_obstructions(arm, level, cabinet, first_only=True)), None)


def _clear(arm, body, side, cabinet):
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
    axis = -d.xaxis[m.joint(f"{cabinet}_middle_level").id].copy()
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


def _drawer(
    arm, variant, level, cabinet, *, retreat=False, fully_open=False, roll=0.0, stand_off=0.0025, height=0.0
):
    """Sample a grasp along the handle and solve its constrained prismatic pull."""
    m, d = arm.model, arm.data
    body = m.body(f"{cabinet}_cabinet_{level}").id
    joint = m.joint(f"{cabinet}_{level}_level")
    origin = float(d.qpos[joint.qposadr[0]])
    direction = -d.xaxis[joint.id].copy()
    margin = 0.002 if level == "bottom" and fully_open else 0.006
    distance = origin - joint.range[0] - (0.035 if level == "top" and not fully_open else margin)
    if distance <= 0:
        return None
    boxes = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    handle = boxes[np.argmax(d.geom_xpos[boxes] @ direction)]
    tangent = np.cross(direction, [0.0, 0.0, 1.0])
    lateral, tilt, yaw = variant
    offset = lateral * (np.max(m.geom_size[handle]) - 0.015)
    grip = d.geom_xpos[handle] + offset * tangent + stand_off * direction + [0, 0, height]
    backward = np.cos(yaw) * direction + np.sin(yaw) * tangent
    approach = np.cos(tilt) * backward + np.array([0, 0, np.sin(tilt)])
    side = np.cross(backward, [0.0, 0.0, 1.0])
    orientation = np.column_stack((np.cross(approach, side), side, -approach))
    if roll:
        from scipy.spatial.transform import Rotation

        orientation = orientation @ Rotation.from_euler("z", roll).as_matrix()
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
    if retreat:
        for point in (target, target + approach * 0.10, target + approach * 0.10 + [0, 0, 0.13]):
            if not arm.travel(point, orientation, body):
                return None
    return dict(
        object=f"{cabinet}_cabinet_{level}",
        operator="open",
        source=grip.tolist(),
        target=target.tolist(),
        slide_m=distance,
        axis=direction.tolist(),
        grasp_offset_m=offset,
        pitch_rad=tilt,
        yaw_rad=yaw,
        **(dict(roll_rad=roll, stand_off_m=stand_off, height_offset_m=height) if roll else {}),
    )


def _rim_geometry(arm, body):
    """Approximate a ring from the uppermost collision elements in world coordinates."""
    m, d = arm.model, arm.data
    geoms = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    rim = d.geom_xpos[geoms]
    rim = rim[rim[:, 2] > rim[:, 2].max() - 0.004]
    radius = np.median(np.linalg.norm(rim[:, :2] - d.xpos[body, :2], axis=1))
    return radius, np.mean(rim[:, 2]) - d.xpos[body, 2]


def _insertion_angles(*, reversed_slide, large, paired):
    """Yield yaw, wrist inclination in radians. Test the whole approach before accepting a grasp."""
    if reversed_slide:
        for pitch in (-0.19, -0.29, -0.13, -0.37):
            for yaw in (np.pi, np.pi - 0.30, np.pi + 0.30):
                yield yaw, pitch
    elif large:
        for pitch in (0.49, 0.55, 0.43, 0.36, 0.21, 0.28):
            for yaw in (0.0, -0.27, 0.27, -1.57, -1.75, -1.29, 1.57):
                yield yaw, pitch
    elif paired:
        for pitch in (0.30, 0.36, 0.25, 0.4, 0.2):
            for yaw in (-1.57, -1.17, -1.36, -1.0, 1.17):
                yield yaw, pitch
    else:
        # Prefer a vertical lift where there is room. Otherwise angle the
        # wrist to pass the extended drawer front before raising the bowl.
        for yaw in (0.0, -0.3, -0.55, -0.8, -1.0, -1.25, -1.57, -1.85, -2.1, -2.4, 0.3, np.pi):
            yield yaw, 0.0
        for pitch in (0.34, 0.42, 0.24, 0.2, 0.49):
            for yaw in (-1.57, -1.22, -1.82, -0.9, 1.57, 0.0):
                yield yaw, pitch


_WIDE_RIM_M = 0.06


def _dish(arm, yaw, binding, *, inside=False, pitch=0.0, destination=None):
    """Estimate a pinch on the exact bowl rim and lift the rigidly attached payload."""
    m, d = arm.model, arm.data
    body = m.body(binding.bowl).id
    bowl = d.xpos[body].copy()
    reversed_slide = False
    if inside:
        destination = d.site_xpos[m.site(f"{binding.cabinet}_top_region").id].copy()
        axis = d.xaxis[m.joint(f"{binding.cabinet}_top_level").id]
        reversed_slide = axis[1] > 0.0
        destination -= 0.019 * axis
    elif destination is None:
        destination = d.xpos[m.body(binding.plate).id].copy()
    radius, rim_height = _rim_geometry(arm, body)
    # A wider bowl needs a shallower pinch to clear the palm at high pitch.
    height_adjustment = 0.005 if inside and radius > _WIDE_RIM_M else -0.005
    radial = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    offset = radius * radial + [0.0, 0.0, rim_height + height_adjustment]
    down = np.array([0.0, 0.0, -1.0])
    orientation = np.column_stack((radial, np.cross(down, radial), down))
    if reversed_slide:
        # Swap the two fingers to reach the outer rim without a half-turn
        # of the wrist at the joint limit.
        orientation[:, :2] *= -1
    if pitch:
        from scipy.spatial.transform import Rotation

        orientation = Rotation.from_euler("x", -pitch).as_matrix() @ orientation
    grip = bowl + offset
    target = destination + offset + [0.0, 0.0, 0.03 if inside else 0.023]
    joint = m.jnt_qposadr[m.body_jntadr[body]]

    def attach(qpos, point):
        qpos[joint : joint + 3] = point - offset

    high = 0.29 if inside else 0.14
    lift: tuple
    if pitch:
        # Draw the wrist away from the open drawer while keeping the
        # fingers around the rim. Verify the reverse route with the bowl.
        clearance = grip - orientation[:, 2] * 0.12
        lift = (clearance, clearance - down * 0.13)
        approach = (*reversed(lift), grip)
    else:
        lift = (grip + [0, 0.028, 0.064], grip + [0, 0.028, high]) if inside else (grip - down * high,)
        approach = (grip - down * high, grip)
    if not all(arm.travel(point, orientation, body) for point in approach):
        return None
    if not arm.pinch(grip, orientation, body, half_width=0.0025):
        return None
    for point in (*lift, target - down * (0.08 if inside else 0.14), target):
        if not arm.travel(point, orientation, body, half_width=0.0025, attachment=attach):
            return None
    if not arm.travel(target, orientation, body):
        return None
    return dict(
        object=binding.bowl,
        operator="carry",
        relation="inside" if inside else "on",
        source=bowl.tolist(),
        target=destination.tolist(),
        grasp_offset_m=offset.tolist(),
        yaw_rad=yaw,
        **({"pitch_rad": pitch} if pitch else {}),
        release=target.tolist(),
    )


def _drawer_samples():
    return [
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
    ]


def search_plans(env):
    """Ground a clear/open/insert chain on isolated MuJoCo states."""
    from dataclasses import asdict

    from ..planning.symbolic import Operator, Problem, SearchStats, search
    from . import rim

    binding = bind_dish(f"{env.case.env_id}/{env.case.task_id}")
    if binding is None:
        return [], {"reason": "unsupported_task"}
    opened = binding.goal == "opened"
    inside = binding.goal == "inside"
    cabinet = binding.cabinet
    sim = _sim(env)
    initial = _Panda(sim)
    home = initial.data.qpos[initial.q]
    recipe = getattr(env, "task", None)
    composed = isinstance(recipe, dict) and recipe.get("verifier") == "drawer_then_placement/v1"
    level = binding.level
    if isinstance(recipe, dict) and composed:
        level = recipe["bindings"]["drawer"]
    if opened and level == "bottom" and not composed:
        from .passage import bottom_drawer

        return bottom_drawer(sim, initial, cabinet)
    needs_open = opened or inside or composed
    on_plate = binding.goal == "placed" and not composed
    paired = inside and getattr(env, "paired_drawer", False)
    large = inside and _rim_geometry(initial, initial.model.body(binding.bowl).id)[0] > _WIDE_RIM_M
    already_open = False
    reversed_slide = False
    if needs_open:
        joint = initial.model.joint(f"{cabinet}_{level}_level")
        reversed_slide = inside and initial.data.xaxis[joint.id, 1] > 0.0
        already_open = initial.data.qpos[joint.qposadr[0]] < -0.14
    obstacle = _obstruction(initial, level, cabinet) if needs_open and not already_open else None
    objects = {"panda": "actuator"}
    goal: tuple[str, ...]
    facts: set[tuple[str, ...]] = {("free", "panda")}
    ops = []
    if needs_open:
        objects[level] = "drawer"
        facts.add(("opened" if already_open else "closed", level))
        if obstacle is not None:
            objects["obstruction"] = "item"
            blocked = ("blocked", level, "obstruction")
            facts.add(blocked)
            ops.append(
                Operator(
                    "clear",
                    frozenset({blocked, ("free", "panda")}),
                    frozenset({("clear", level)}),
                    frozenset({blocked}),
                )
            )
        else:
            facts.add(("clear", level))
        ops.append(
            Operator(
                "open",
                frozenset({("free", "panda"), ("clear", level), ("closed", level)}),
                frozenset({("opened", level)}),
                frozenset({("closed", level)}),
            )
        )
        goal = ("opened", level)
    if not opened:
        objects["bowl"] = "item"
        facts.add(("available", "bowl"))
        pre = {("free", "panda"), ("available", "bowl")}
        if needs_open:
            pre.add(("opened", level))
        if inside:
            goal = ("inside", "bowl", level)
        else:
            objects["plate"] = "surface"
            goal = ("on", "bowl", "plate")
        ops.append(Operator("carry", frozenset(pre), frozenset({goal}), frozenset({("available", "bowl")})))
    goals = {goal, ("opened", level)} if composed or paired else {goal}
    problem = Problem(objects, frozenset(facts), frozenset(goals), tuple(ops))
    stats = SearchStats()

    def ground(op, prefix):
        variants: list
        if op.name == "clear":
            variants = [0.16, -0.16]
        elif op.name == "open":
            variants = _drawer_samples()
        elif on_plate:
            variants = list(rim.samples())
        elif inside:
            variants = list(_insertion_angles(reversed_slide=reversed_slide, large=large, paired=paired))
        else:
            variants = [0.0, -0.4, 0.4, 1.0, -1.0, np.pi]
        direct_found = False
        for variant in variants:
            # Straight carries come first. Avoid extra IK and keep the same
            # witness ordering whenever a straight transfer is collision-free.
            if on_plate and op.name == "carry" and variant.detour and direct_found:
                break
            arm = _ServoArm(sim) if on_plate else _Panda(sim)
            if prefix:
                arm.data.qpos[:] = prefix[-1][1]
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            start = arm.data.qpos[arm.q]
            if op.name == "clear":
                move = _clear(arm, obstacle, variant, cabinet)
            elif op.name == "open":
                # A standalone open requires more than 14 cm of travel on a
                # 16 cm rail. The shorter grasp used to make room for a bowl
                # can leave the handle visibly extended but below this threshold.
                move = _drawer(
                    arm,
                    variant,
                    level,
                    cabinet,
                    retreat=inside or composed,
                    fully_open=opened or paired or composed,
                )
            elif on_plate:
                move = rim.place(arm, binding, variant)
            elif inside:
                move = _dish(arm, variant[0], binding, inside=True, pitch=variant[1])
            else:
                move = _dish(arm, variant, binding)
            if move:
                if on_plate and op.name == "carry" and not variant.detour:
                    direct_found = True
                yield arm.motion(move, start), arm.data.qpos.copy(), arm.checked

    plans = []

    # IK uses only the fixed reset model and the current kinematic configuration.
    def cache_key(op, prefix):
        return (op.name, prefix[-1][1].tobytes() if prefix else None)

    for sequence, bindings in search(problem, ground, stats=stats, cache_key=cache_key):
        moves = [m for m, _, _ in bindings]
        plans.append(
            dict(
                moves=moves,
                operators=sequence,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": home.tolist()},
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                samples=sum(n for _, _, n in bindings),
                dynamics_verified=False,
                pending=["grasp_retention", "native_goal"],
            )
        )
    return sorted(plans, key=lambda p: p["cost"]), dict(
        **problem.pddl(), already_open=bool(already_open), search=asdict(stats)
    )


def candidates(env) -> list[dict]:
    return search_plans(env)[0]
