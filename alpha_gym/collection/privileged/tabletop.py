"""Detached Panda top grasps with rigid attachment in the gripper frame.

These are geometric hypotheses. Only an independent native rollout can
establish the effect after finger slip or payload contact.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..planning.symbolic import Operator, Problem, SearchStats, search
from .libero import _sim
from .libero_planner import _Panda


def down(yaw):
    a, b = np.cos(yaw), np.sin(yaw)
    return np.array([[-b, a, 0.0], [a, b, 0.0], [0.0, 0.0, -1.0]])


def predict_settling(arm):
    """Advance only the detached Panda scene, holding the robot in place.

    A reset object can still be falling. A released object may roll or tip
    before the next operation. This prediction is never an execution label.
    """
    m, d = arm.model, arm.data
    fixed = np.r_[arm.q, arm.gripper]
    stationary = d.qpos[fixed].copy()
    for _ in range(int(0.42 / m.opt.timestep)):
        d.qpos[fixed] = stationary
        d.qvel[arm.v] = 0.0
        arm.mj.mj_step(m, d)
    d.qpos[fixed] = stationary
    arm.mj.mj_fwdPosition(m, d)
    return d.qpos.copy()


def rigid_payload(arm, body):
    """Bind the current relative transform, including actual grasp offset."""
    from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

    if isinstance(body, tuple):
        transforms = [rigid_payload(arm, obj) for obj in body]

        def together(qpos, position):
            for update in transforms:
                update(qpos, position)

        return together

    m, d = arm.model, arm.data
    if m.body_jntnum[body] != 1 or m.jnt_type[m.body_jntadr[body]] != 0:
        raise ValueError("The payload must be a free body")
    address = m.jnt_qposadr[m.body_jntadr[body]]
    hand = d.site_xmat[arm.site].reshape(3, 3).T
    offset = hand @ (d.xpos[body] - arm.point)
    mount = hand @ d.xmat[body].reshape(3, 3)

    def attached(qpos, position):
        frame = d.site_xmat[arm.site].reshape(3, 3)
        qpos[address : address + 3] = position + frame @ offset
        qpos[address + 3 : address + 7] = np.roll(Rotation.from_matrix(frame @ mount).as_quat(), 1)

    return attached


def transfer(
    arm,
    body,
    grip,
    source_rotation,
    target,
    target_rotation,
    cruise_z,
    half_width,
    *,
    via=None,
    entry=None,
    clearance=None,
):
    """Lift before rotating. A shelf entry constrains insertion and withdrawal."""
    anchor = grip + [0.0, 0.0, 0.110]
    for point in (anchor, grip):
        if not arm.travel(point, source_rotation, body):
            return None
    begin = len(arm.waypoints)
    if not arm.pinch(grip, source_rotation, body, half_width):
        return None
    attached = rigid_payload(arm, body)
    above = np.r_[grip[:2], cruise_z]
    descend = np.r_[(target if entry is None else entry)[:2], cruise_z]
    entrance = () if entry is None else ((entry, target_rotation),)
    for point, rotation in (
        (above, source_rotation),
        (above if via is None else via, target_rotation),
        (descend, target_rotation),
        *entrance,
        (target, target_rotation),
    ):
        if not arm.travel(point, rotation, body, half_width=half_width, attachment=attached):
            return None
    opened = len(arm.waypoints)
    withdrawal: tuple = (target, descend) if entry is None else (target, entry, descend)
    if clearance is not None:
        if entry is None:
            raise ValueError("A release clearance needs an insertion path")
        withdrawal = (target, target + clearance, entry + clearance, descend)
    for point in withdrawal:
        if not arm.travel(point, target_rotation, body):
            return None
    return dict(
        operator="carry",
        object=arm.names[body[0] if isinstance(body, tuple) else body],
        **({"companion": arm.names[body[1]]} if isinstance(body, tuple) else {}),
        target=target.tolist(),
        grip=grip.tolist(),
        hold_interval=[begin, opened],
        pinch_width_m=2 * half_width,
        track_rotation=True,
        **({"entrance": entry.tolist()} if entry is not None else {}),
    )


def single_transfer(env, sampler):
    """Search for an admissible binding of one object, one site, one free gripper."""
    sim = _sim(env)
    initial = _Panda(sim)
    start = initial.data.qpos[initial.q].copy()
    facts = frozenset({("free", "panda"), ("available", "payload"), ("vacant", "goal")})
    goals = frozenset({("placed", "payload", "goal")})
    problem = Problem(
        {"panda": "actuator", "payload": "item", "goal": "slot"},
        facts,
        goals,
        (Operator("place", facts, goals, facts - frozenset({("free", "panda")})),),
    )
    stats = SearchStats()

    def refine(operator, prefix):
        for arm, move in sampler(sim):
            yield arm.motion(move, start), arm.checked

    plans = []
    for ops, choices in search(problem, refine, stats=stats):
        move, checked = choices[0]
        plans.append(
            dict(
                moves=[move],
                operators=ops,
                cost=move["joint_length_rad"],
                initial_joints={"primary": start.tolist()},
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                samples=checked,
                dynamics_verified=False,
                pending=["grasp_retention", "placement", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
