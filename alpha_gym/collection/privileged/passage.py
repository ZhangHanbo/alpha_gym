"""Clear the actual swept volume before a low drawer pull in a detached scene."""

from __future__ import annotations

from dataclasses import asdict
from itertools import islice

import numpy as np

from ..planning.symbolic import Operator, Problem, SearchStats, search
from .counter import _grasps
from .libero_planner import _drawer, _obstructions, _ServoArm
from .tabletop import predict_settling, transfer

# Stop on measured convergence so two transfers leave time for the pull.
# The duplicate lift/rotation endpoint is stationary for a straight transfer.
_CLEAR = [22, 13, 10, 12, 1, 16, 14, 10, 9, 10]
_PULL = [25, 10, 12, 10, 25]
_NEUTRAL = np.array([-0.14, 0.062, 1.141])


def _problem(count):
    objects = {"panda": "actuator", "bottom": "drawer"}
    free, closed, opened = ("free", "panda"), ("closed", "bottom"), ("opened", "bottom")
    initial: set[tuple[str, ...]] = {free, closed}
    placed: set[tuple[str, ...]] = set()
    ops = []
    for number in range(count):
        item, slot = f"dish{number}", f"bay{number}"
        objects.update({item: "item", slot: "slot"})
        blocking, vacant = ("blocked", "bottom", item), ("vacant", slot)
        initial.update({blocking, vacant})
        effect = ("placed", item, slot)
        ops.append(
            Operator(
                f"clear_{number}",
                frozenset({free, blocking, vacant, *placed}),
                frozenset({effect}),
                frozenset({blocking, vacant}),
            )
        )
        placed.add(effect)
    ops.append(Operator("open", frozenset({free, closed, *placed}), frozenset({opened}), frozenset({closed})))
    return Problem(objects, frozenset(initial), frozenset({opened}), tuple(ops))


def _parking(label, multiple):
    if label.startswith("plate_"):
        return "counter plate", ((0.084, 0.096, 1.048), (0.092, 0.121, 1.065))
    if label.startswith("akita_black_bowl_"):
        near = ((0.084, 0.096, 1.048), (-0.20, 0.185, 1.084))
        far = ((-0.025, 0.246, 1.090), (0.013, 0.257, 1.110))
        return "counter bowl", far if multiple else near
    return "", ()


def _restore(sim, qpos):
    arm = _ServoArm(sim)
    arm.data.qpos[:] = qpos
    arm.mj.mj_fwdPosition(arm.model, arm.data)
    return arm


def _clear(sim, qpos, body, cabinet, remaining, multiple):
    state = _restore(sim, qpos)
    label = state.names[body]
    item, sites = _parking(label, multiple)
    source = state.data.xpos[body].copy()
    for x, y, height in sites:
        # The bay is just a proposal. Test each loaded approach, descent,
        # withdrawal and the free drawer sweep after settling.
        destination = np.array([x, y, source[2] + 0.026])
        for offset, hand, width in islice(_grasps(state, body, item), 8):
            arm = _restore(sim, qpos)
            move = transfer(arm, body, source + offset, hand, destination + offset, hand, height, width)
            if not move:
                continue
            predict_settling(arm)
            if not arm.travel(_NEUTRAL, hand, body):
                continue
            if set(_passage(arm, cabinet)) != set(remaining):
                continue
            move.update(
                operator="clear",
                source=source.tolist(),
                target=destination.tolist(),
                servo_waypoints=arm.endpoints,
                servo_steps=_CLEAR.copy(),
            )
            yield arm, move
            break


def _pulls():
    # Roll the fingers around the rail to clear the table and the next
    # drawer front. Pitch and yaw also change clearance at the elbow.
    yield 0.62, 0.49, 0.0, 1.10, 0.007, 0.006
    yield -0.45, 0.44, -0.39, 1.02, 0.008, 0.001
    yield -0.45, 0.38, -0.39, 1.02, 0.008, 0.001
    yield -0.62, 0.49, 0.0, 1.10, 0.007, 0.006
    yield -0.28, 0.49, -0.15, 1.10, 0.007, 0.006
    yield 0.6, 0.44, 0.24, 1.02, 0.007, 0.006
    for pitch in (0.39, 0.34, 0.44):
        for side in (-1, 1):
            yield 0.6 * side, pitch, 0.24 * side, -1.02, 0.007, 0.006
            yield 0.45 * side, pitch, 0.39 * side, 1.02, 0.004, 0.001
    for roll in (1.22, -1.22):
        for pitch in (0.44, 0.38, 0.32):
            yield 0.0, pitch, 0.0, roll, 0.008, 0.001


def _open(sim, qpos, cabinet):
    for lateral, pitch, yaw, roll, stand_off, height in _pulls():
        arm = _restore(sim, qpos)
        move = _drawer(
            arm,
            (lateral, pitch, yaw),
            "bottom",
            cabinet,
            fully_open=True,
            roll=roll,
            stand_off=stand_off,
            height=height,
        )
        if move:
            move.update(servo_waypoints=arm.endpoints, servo_steps=_PULL.copy())
            yield arm, move


def _passage(arm, cabinet):
    """Include the space occupied by the hand in front of the moving rail."""
    blockers = list(_obstructions(arm, "bottom", cabinet))
    m, d = arm.model, arm.data
    joint = m.joint(f"{cabinet}_bottom_level")
    normal = -d.xaxis[joint.id]
    lateral = np.cross(normal, [0.0, 0.0, 1.0])
    body = int(m.jnt_bodyid[joint.id])
    ids = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    rail = d.geom_xpos[ids[np.argmax(d.geom_xpos[ids] @ normal)]]
    extension = float(d.qpos[joint.qposadr[0]] - joint.range[0])
    for i, name in enumerate(arm.names):
        if i in blockers or not name.startswith("akita_black_bowl_") or not name.endswith("_main"):
            continue
        offset = d.xpos[i] - rail
        # The bowl rim can clear the drawer itself but catch the palm.
        if abs(offset @ lateral) < 0.095 and 0 < offset @ normal < extension + 0.087:
            blockers.append(i)
    return tuple(blockers)


def bottom_drawer(sim, initial, cabinet):
    blockers = _passage(initial, cabinet)
    problem = _problem(len(blockers))
    stats = SearchStats()

    def ground(op, prefix):
        qpos = prefix[-1][1] if prefix else initial.data.qpos
        i = len(prefix)
        bindings = (
            _open(sim, qpos, cabinet)
            if op.name == "open"
            else _clear(sim, qpos, blockers[i], cabinet, blockers[i + 1 :], len(blockers) > 1)
        )
        for arm, move in bindings:
            yield arm.motion(move, qpos[arm.q]), arm.data.qpos.copy(), arm.checked

    plans = []
    for sequence, bindings in search(problem, ground, stats=stats):
        moves = [m for m, _, _ in bindings]
        plans.append(
            dict(
                moves=moves,
                operators=sequence,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": initial.data.qpos[initial.q].tolist()},
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                samples=sum(n for _, _, n in bindings),
                dynamics_verified=False,
                pending=["grasp_retention", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), already_open=False, search=asdict(stats))
