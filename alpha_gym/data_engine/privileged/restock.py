"""Private IK at the measured jar and station poses, refined again after each release."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..harness.adapters.restock_order import BINS, CLEAR_POSITION, ITEMS, JAR_SITE_RAISE_M, STATIONS, route
from ..planning.handoffs import program
from ..planning.symbolic import SearchStats, search
from .mobile import _Arm, candidates


def _carry(env, arm, item, target, prior=None):
    """Check the six grasp-site waypoints against a detached model of the active kitchen."""
    backend = env._backend
    native = backend._native.unwrapped.env
    name = arm.model.body(env.bodies[item]).name
    source = env.data.xpos[env.bodies[item]].copy()
    if prior is not None:
        source = env.centres[prior] + [0, 0, 0.03]
    release = env.centres[target] + [0, 0, 0.036]
    source[2] += JAR_SITE_RAISE_M
    release[2] += JAR_SITE_RAISE_M
    # The PandaOmron grasp site has a quarter-turn offset from its public wrist.
    orientation = backend._base_rotation().as_matrix() @ np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )
    slide = arm.model.jnt_qposadr[arm.model.joint(native.drawer.name + "_slidejoint").id]
    q = arm.home[slide]
    for height in (0.073, 0.064, 0.087):
        up = np.array([0.0, 0.0, height])
        above = release + up - [0, 0, 0.006]
        path = [source + up, source, source + up, above, release, above]
        stages = [(point, orientation, q) for point in path]
        waypoints = arm.witness(stages, name, slide)
        if waypoints is not None:
            return dict(
                operator="carry",
                item=item,
                station=target,
                object=name,
                arm="right",
                source=source.tolist(),
                target=release.tolist(),
                joint_waypoints=waypoints,
                orientation_matrices=[orientation.tolist() for _ in path],
                waypoints=[point.tolist() for point in path],
            )
    return None


def _closing(env, world):
    """Prefer checked approaches that preserve the central wrist orientation."""
    plans = candidates(env, world, "closed", above_board=True)
    if not plans:
        # Some wall cabinets leave no room for the higher intermediate pose.
        # The conventional descent still has to pass all IK and contact checks.
        return candidates(env, world, "closed")
    backend = env._backend
    inverse = backend._base_rotation().inv()

    def cost(plan):
        move = plan["moves"][0]
        # The first grasp-site axis points along base +Y at clearance.
        axis = inverse.apply(np.asarray(move["orientation_matrices"][0])[:, 0])
        # Keep the IK search order within a wrist direction. A second sort
        # towards the base can pull the elbow into the loaded board.
        return axis[1] < 0

    return sorted(plans, key=cost)


def solve(env, world):
    task = program(ITEMS, STATIONS, BINS, route(), close=True)
    stats = SearchStats()
    arm = _Arm(env._backend, world)
    sequence = tuple(route())

    def ground(op, prefix):
        if op.name == "close_drawer":
            for entry in _closing(env, world):
                yield entry["moves"][0]
            return
        item, source, target = sequence[len(prefix)]
        if move := _carry(env, arm, item, target, None if item == source else source):
            yield move

    plans = []
    for operators, moves in search(task, ground, stats=stats, limit=1):
        plans.append(
            dict(
                moves=moves,
                operators=operators,
                frame="world",
                scope="joint_limited_pose_ik_and_keyframe_contacts",
                cost=sum(len(m["waypoints"]) for m in moves),
                pending=["continuous_swept_volume", "contact_dynamics", "ordered_releases", "native_goal"],
            )
        )
    return plans, dict(**task.pddl(), search=asdict(stats))


def _damp_contact(action, opening_m, speed_m_s):
    """Private slide-velocity feedback for the final few centimetres of travel."""
    if opening_m < 0.061:
        # The simulation terminates as soon as the native predicate is met.
        # Ease both forward acceleration and wrist tilt before that crossing.
        limit = max(-0.06, 0.115 - 1.65 * (speed_m_s - 0.038))
        action[0] = min(action[0], limit)
        action[3:6] = np.clip(action[3:6], -0.095, 0.095)


def execute(witness, env):
    from .evaluate import _kitchen
    from .state import state

    for n, move in enumerate(witness["moves"]):
        if move["operator"] == "push":
            # Approach the drawer from a checked central pose instead of cutting
            # across the full width of the loaded packing jig.
            backend = env._backend
            arm = _Arm(backend, state(env))
            rotation = backend._base_rotation()
            orientation = rotation.as_matrix() @ np.array(
                [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
            )
            center = backend._state("base_position") + rotation.apply(CLEAR_POSITION)
            if arm.reach(center, orientation) is None or arm.collision("no_allowed_contact"):
                return
            clear = dict(
                operator="clear", waypoints=[center.tolist()], orientation_matrices=[orientation.tolist()]
            )
            yield from _kitchen({"moves": [clear]}, env)
            # Rebind to the measured settled drawer and final arm pose.
            available = _closing(env, state(env))
            if available:
                slide = env.model.joint(move["object"] + "_slidejoint")
                for phase, action in _kitchen(available[0], env, final_push_steps=112):
                    if phase == "push":
                        opening = -env.data.qpos[slide.qposadr[0]]
                        _damp_contact(action, opening, env.data.qvel[slide.dofadr[0]])
                    yield phase, action
            return
        item, target = move["item"], move["station"]
        arm = _Arm(env._backend, state(env))
        current = _carry(env, arm, item, target)
        if current is None:
            return
        for _, action in _kitchen({"moves": [current]}, env):
            yield f"carry_{item}_{target}", action
        if env.verifier.index != n + 1:
            return
