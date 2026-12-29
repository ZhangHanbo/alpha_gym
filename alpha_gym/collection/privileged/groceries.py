"""Private sampler for basket and tray goals. IK runs on a detached MuJoCo state.

The sampled path checks a closed payload against the environment. Settling in
the basket and grasp retention remain hypotheses until the real execution.
"""

from __future__ import annotations

from dataclasses import asdict
from itertools import chain, product

import numpy as np

from ..planning.goals import ground
from ..planning.symbolic import Operator, Problem, SearchStats, search
from ..tasks.upstream import definition
from .libero import _sim
from .libero_planner import _Panda
from .tabletop import predict_settling


def binding(ref):
    goal = ground(definition(ref)["problem"])
    if goal[0] != "and" or len(goal) not in (2, 3):
        return None
    atoms = goal[1:]
    if (
        len(atoms) == 1
        and len(atoms[0]) == 3
        and atoms[0][0] == "in"
        and atoms[0][2] == "wooden_tray_1_contain_region"
    ):
        from ..harness.adapters.groceries import GOODS, name_of

        item = atoms[0][1]
        if item.endswith("_1") and name_of(item[:-2]) in GOODS:
            return (item + "_main",), "wooden_tray_1_main"
        return None
    if any(
        len(a) != 3 or a[0] != "in" or a[2] not in {"basket_1_contain_region", "red_basket_1_contain_region"}
        for a in atoms
    ):
        return None
    if len({atom[-1] for atom in atoms}) != 1 or len({atom[1] for atom in atoms}) != len(atoms):
        return None
    return tuple(a[1] + "_main" for a in atoms), atoms[0][-1].removesuffix("_contain_region") + "_main"


def _boxes(arm, body):
    m, d = arm.model, arm.data
    ids = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    if not len(ids):
        raise ValueError("No collision mesh")
    frames = d.geom_xmat[ids].reshape(-1, 3, 3)
    half = m.geom_aabb[ids, 3:]
    shift = m.geom_aabb[ids, :3]
    centers = d.geom_xpos[ids] + np.einsum("nij,nj->ni", frames, shift)
    radii = np.einsum("nij,nj->ni", np.abs(frames), half)
    return centers - radii, centers + radii


def _payload(model, name):
    """Return the free root and its rigid collision link, which may be a welded child."""
    root = model.body(name).id
    collidable = model.geom_bodyid[model.geom_contype != 0]
    links = np.unique(collidable[model.body_weldid[collidable] == root])
    if len(links) != 1 or model.body_jntnum[root] != 1 or model.jnt_type[model.body_jntadr[root]] != 0:
        raise ValueError("Expected a free package with one collision link")
    return root, int(links[0])


def _can(span):
    return (
        0.086 < min(span[:2]) and max(span[:2]) < 0.103 and abs(span[0] - span[1]) < 0.008 and span[2] > 0.095
    )


def _lift(
    arm, name, container, slot, axis, depth, compression, slide, pitch=0.0, overflight=None, *, roll=0.0
):
    m, d = arm.model, arm.data
    root, body = _payload(m, name)
    low, high = _boxes(arm, body)
    lower = low.min(0)
    upper = high.max(0)
    z = upper[2] - min(depth, (upper[2] - lower[2]) * 0.46)
    z = max(z, lower[2] + 0.015)
    touch = (low[:, 2] < z + 0.006) & (high[:, 2] > z - 0.008)
    if not touch.any():
        return None
    near, far = low[touch].min(0), high[touch].max(0)
    width = (far[axis] - near[axis]) * 0.5
    if _can(upper - lower) and abs(slide) > 0.025:
        # A full diameter can exceed the open jaws. Sample a chord
        # traversed by the leading edge of the finger pad. Still require
        # bilateral contacts and the swept payload checks below.
        inset = abs(slide) - 0.006
        if inset >= width:
            return None
        width = np.sqrt(width**2 - inset**2)
    if width > 0.038:
        return None
    grip = (near + far) / 2
    grip[2] = z
    grip[1 - axis] += slide
    facing = np.eye(3)[axis]
    down = np.array([0.0, 0.0, -1.0])
    down[2] = -np.cos(pitch)
    down[1 - axis] = np.sin(pitch)
    orientation = np.column_stack((facing, np.cross(down, facing), down))
    setback = 0.0
    if roll:
        from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

        orientation = Rotation.from_euler("x", roll).as_matrix() @ orientation
        setback = 0.0 if container == "wooden_tray_1_main" else 0.003
        grip[1] -= setback
    start = d.xpos[root].copy()
    offset = grip - start
    address = m.jnt_qposadr[m.body_jntadr[root]]
    base, lid = _boxes(arm, m.body(container).id)
    target = (base.min(0) + lid.max(0)) * 0.5
    target[1 - axis] += slide
    target[1] += slot * 0.034 - setback
    if _can(upper - lower) and slot:
        target[:2] += [0.006, 0.009] if grip[0] > 0 else [-0.013, -0.011]
    elif name.startswith("yellow_tomato_sauce_") and slot:
        target[0] += 0.029
    target[2] = lid[:, 2].max() + (z - lower[2]) - 0.003
    height = target[2] + 0.055
    if container == "wooden_tray_1_main":
        height = max(height, z + 0.192)
    approach = np.r_[grip[:2], max(z + 0.125, lower[2] + 0.195)]
    if overflight is not None:
        # Some Pro layouts stack cartons above the table. Clear their reset
        # envelope even when the dynamics trial may later settle them lower.
        via = np.r_[arm.point[:2], overflight + 0.046]
        if not arm.travel(via, orientation, body):
            return None
        height = max(height, overflight + z - lower[2] + 0.034)
        approach[2] = height
    if not all(arm.travel(point, orientation, body) for point in (approach, grip)):
        return None
    aperture = max(0.002, width - compression)
    first_closed = len(arm.waypoints)
    if not arm.pinch(grip, orientation, body, aperture):
        return None

    def attach(qpos, p):
        qpos[address : address + 3] = p - offset

    for point in (np.r_[grip[:2], height], np.r_[target[:2], height], target):
        if not arm.travel(point, orientation, body, half_width=aperture, attachment=attach):
            return None
    opened = len(arm.waypoints)
    if not arm.travel(target, orientation, body):
        return None
    # Park the released object on the basket floor for the next geometric
    # search. Only a successful native execution is counted as a placement.
    floor = base[:, 2].min()
    arm.data.qpos[address : address + 3] = target - offset
    arm.data.qpos[address + 2] = floor + (start[2] - lower[2]) + 0.015
    arm.mj.mj_fwdPosition(m, d)
    if not arm.travel(target + [0.0, 0.0, 0.07], orientation, body):
        return None
    return dict(
        operator="carry",
        relation="inside",
        object=name,
        container=container,
        source=start.tolist(),
        grasp_offset_m=offset.tolist(),
        wrist_pitch_rad=pitch,
        wrist_roll_rad=roll,
        target=target.tolist(),
        hold_interval=[first_closed, opened],
        pinch_width_m=2 * aperture,
    )


def solve(env):
    match = binding(f"{env.case.env_id}/{env.case.task_id}")
    if not match:
        return [], {"reason": "not_a_basket_goal"}
    names, container = match
    sim = _sim(env)
    fresh = _Panda(sim)
    root = fresh.data.qpos.copy()
    obstacles = [
        _boxes(fresh, i)[1][:, 2].max()
        for i in range(fresh.model.nbody)
        if i not in fresh.arm
        and fresh.names[i].endswith("_main")
        and fresh.model.body_jntnum[i]
        and fresh.model.jnt_type[fresh.model.body_jntadr[i]] == 0
        and np.any((fresh.model.geom_bodyid == i) & (fresh.model.geom_contype != 0))
    ]
    highest = max(obstacles, default=0.0)
    floor = _boxes(fresh, fresh.model.body(container).id)[0][:, 2].min()
    free_fall = highest - floor > 0.210
    predict = free_fall or np.max(np.abs(sim.data.qvel)) > 0.25
    predicted = predict_settling(fresh) if predict else root
    if len(names) == 2:
        # Prefer loading the smaller package before an oversize cylinder.
        low, high = _boxes(fresh, _payload(fresh.model, names[0])[1])
        if _can(high.max(0) - low.min(0)):
            names = names[::-1]
    objects = {"panda": "actuator"}
    facts = {("free", "panda")}
    goals = set()
    ops = []
    for i in range(len(names)):
        token, bin_name = f"grocery{i}", f"space{i}"
        objects.update({token: "item", bin_name: "slot"})
        pre = {("available", token), ("vacant", bin_name)}
        effect = ("placed", token, bin_name)
        facts.update(pre)
        goals.add(effect)
        ops.append(
            Operator(f"load{i}", frozenset(pre | {("free", "panda")}), frozenset({effect}), frozenset(pre))
        )
    problem = Problem(objects, frozenset(facts), frozenset(goals), tuple(ops))
    stats = SearchStats()

    def refine(op, prefix):
        index = int(op.name[4:])
        slot = 1 - 2 * index if len(names) == 2 else 0
        _, link = _payload(fresh.model, names[index])
        low, high = _boxes(fresh, link)
        span = high.max(0) - low.min(0)
        thin = span[2] < 0.022 and span[0] > 0.060
        slides: tuple[float, ...] = (-0.012, 0.0, 0.012, 0.021) if thin else (0.0,)
        if _can(span):
            slides = (0.039, 0.037, 0.041, -0.039)
        # Avoid catching the fingers on the shoulder of a peaked carton
        # while opening. Sample geometrically distinct approaches before
        # trying more compression of the same grasp.
        depths: tuple[float, ...] = (
            (0.032, 0.017, 0.039) if 0.125 < span[2] < 0.137 else (0.026, 0.015, 0.033, 0.009)
        )
        center = (low.min(0) + high.max(0)) / 2
        overflight = highest if free_fall and not prefix else None
        pitches: tuple[float, ...] = (
            (-0.25, -0.36, -0.16, 0.0) if center[0] < -0.215 and center[2] > 0.40 else (0.0,)
        )
        if thin and center[2] > 0.40 and center[0] > 0.01 and center[1] < -0.1:
            pitches = (-0.34, -0.25, 0.0)
        # For a flat carton every depth reaches the same 15 mm table
        # clearance. Vary wrist roll instead when the bin blocks the palm.
        if thin:
            depths = depths[:1]
        rolls = (0.0, 0.105, 0.13) if thin and center[1] > 0.0 else (0.0,)
        samples = product(rolls, (0.002, 0.005, 0.009), depths, (1, 0), pitches, slides)
        # If a tall neighbour blocks the wrist even after rolling, use
        # the ends of the long carton. Pitch in the long-axis plane, so
        # the fingertips still close across its narrow dimension.
        ends = product((0.0,), (0.002, 0.005, 0.009), depths, (1,), (-0.59, 0.59), (0.021, -0.021))
        for roll, compression, depth, axis, pitch, slide in chain(samples, ends if thin else ()):
            if roll and (axis != 1 or pitch):
                continue
            arm = _Panda(sim)
            if prefix or predict:
                arm.data.qpos[:] = prefix[-1][1] if prefix else predicted
                arm.mj.mj_fwdPosition(arm.model, arm.data)
            start = arm.data.qpos[arm.q].copy()
            result = _lift(
                arm,
                names[index],
                container,
                slot,
                axis,
                depth,
                compression,
                slide,
                pitch,
                overflight,
                roll=roll,
            )
            if result is not None:
                yield arm.motion(result, start), arm.data.qpos.copy(), arm.checked

    answers = []
    for order, choices in search(problem, refine, stats=stats):
        moves = [v[0] for v in choices]
        answers.append(
            dict(
                moves=moves,
                operators=order,
                cost=sum(m["joint_length_rad"] for m in moves),
                initial_joints={"primary": root[fresh.q].tolist()},
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                samples=sum(n for _, _, n in choices),
                dynamics_verified=False,
                predicted_settle_s=0.42 if predict else 0.0,
                pending=["grasp_retention", "drop_and_settle", "native_goal"],
            )
        )
    return answers, dict(**problem.pddl(), search=asdict(stats))
