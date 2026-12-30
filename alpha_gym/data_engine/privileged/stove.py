"""BDDL burner operators with detached articulated collision checks."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

import numpy as np

from ..planning.goals import ground
from ..planning.symbolic import Operator, Problem, SearchStats, search
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _Panda


def binding(ref):
    goal = ground(definition(ref)["problem"])
    if len(goal) != 2 or goal[0] != "and" or len(goal[1]) != 2:
        return None
    predicate, item = goal[1]
    effect = {"turnon": "stove_on", "turnoff": "stove_off"}.get(predicate)
    if not effect or item not in ("flat_stove_1", "yellow_stove_1"):
        return None
    return effect, item + "_button"


def _pose(center, yaw, pitch, height, offset):
    x, y = np.cos(yaw), np.sin(yaw)
    facing = np.array([-y, x, 0.0])
    down = np.array([x * np.sin(pitch), y * np.sin(pitch), -np.cos(pitch)])
    return center + [x * offset, y * offset, height], np.column_stack((facing, np.cross(down, facing), down))


def _turn(arm, body, goal, pitch, height, width, offset):
    m, d = arm.model, arm.data
    center = d.xpos[body].copy()
    hinge = m.body_jntadr[body]
    address = m.jnt_qposadr[hinge]
    initial = d.qpos[address]
    target = 1.02 if goal == "stove_on" else -0.58
    start = initial - (np.pi if initial > 1.9 else 0.0)
    end = target + start - initial
    for z in (0.155, height):
        if not arm.travel(*_pose(center, start, pitch, z, offset), body):
            return None
    begin = len(arm.waypoints)
    if not arm.pinch(*_pose(center, start, pitch, height, offset), body, width):
        return None

    # The detached knob follows a no-slip angular hypothesis up to its
    # joint stops. The servo receives the complete requested wrist rotation.
    for angle in np.linspace(start, end, 1 + int(np.ceil(abs(end - start) / 0.085)))[1:]:
        value = (
            float(np.clip(initial + angle - start, *m.jnt_range[hinge]))
            if m.jnt_limited[hinge]
            else initial + angle - start
        )
        d.qpos[address] = value
        arm.mj.mj_fwdPosition(m, d)
        if not arm.travel(*_pose(center, angle, pitch, height, offset), body, half_width=width):
            return None
    opened = len(arm.waypoints)
    for z in (height, 0.136):
        if not arm.travel(*_pose(center, end, pitch, z, offset), body):
            return None
    return dict(
        operator=goal,
        handle=m.body(body).name,
        hinge_initial_rad=float(initial),
        commanded_turn_rad=float(target - initial),
        hold_interval=[begin, opened],
        wrist_pitch_rad=pitch,
        pinch_width_m=2 * width,
        center=center.tolist(),
    )


def solve(env):
    match = binding(f"{env.case.env_id}/{env.case.task_id}")
    if not match:
        return [], {"reason": "not_a_burner_goal"}
    goal, name = match
    sim = _sim(env)
    arm = _Panda(sim)
    body = arm.model.body(name).id
    on = goal == "stove_on"
    # A detached knob can start exactly at the neutral detent. The absence
    # of one goal does not establish its opposite.
    initial = frozenset({("pending", "adjustment")})
    required = frozenset({("activated" if on else "inactive", "burner")})
    op = Operator(goal, initial, required, initial)
    problem = Problem({"burner": "switch", "adjustment": "stage"}, initial, required, (op,))
    stats = SearchStats()
    start = arm.data.qpos[arm.q].copy()

    def refine(operator, prefix):
        pitch = (-0.25, -0.18, 0.0) if arm.data.xpos[body, 0] < -0.30 else (0.0, -0.16)
        for height, offset, angle, width in product(
            (0.036, 0.033, 0.039), (-0.004, 0.0), pitch, (0.009, 0.005, 0.002)
        ):
            trial = _Panda(sim)
            move = _turn(trial, body, goal, angle, height, width, offset)
            if move is not None:
                yield trial.motion(move, start), trial.checked

    plans = []
    for operators, choices in search(problem, refine, stats=stats):
        move, checked = choices[0]
        plans.append(
            dict(
                moves=[move],
                operators=operators,
                cost=move["joint_length_rad"],
                initial_joints={"primary": start.tolist()},
                collision_scope="sampled_mujoco_scene_and_hinge",
                samples=checked,
                dynamics_verified=False,
                pending=["knob_friction", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))
