"""Ground the service request in the live, private MuJoCo scene."""

from __future__ import annotations

from dataclasses import asdict

from ..harness.adapters.service_order import BOWLS, CHECKPOINTS, FINISH, route
from ..planning.bddl_bindings import DishTask
from ..planning.handoffs import program
from ..planning.symbolic import SearchStats, search
from .libero import _sim
from .libero_planner import _dish, _Panda


def _ground(env, sim, bowl, target, prefix, yaws):
    idx = env.bodies[bowl]
    for yaw in yaws:
        arm = _Panda(sim)
        m, d = arm.model, arm.data
        if prefix:
            d.qpos[:] = prefix[-1][1]
            arm.mj.mj_fwdPosition(m, d)
        start = d.qpos[arm.q]
        if target == "plate":
            dest = d.xpos[env.plate].copy()
            dest[2] += 0.032
        else:
            dest = env.centres[target].copy()
            dest[2] = env.floor[bowl]
        binding = DishTask("placed", bowl=m.body(idx).name)
        move = _dish(arm, yaw, binding, destination=dest)
        if not move:
            continue
        move.update(bowl=bowl, station=target)
        if target != "plate":
            # Predict support after release for the *next* feasibility check.
            # This changes only the isolated planning state, never the world.
            j = m.jnt_qposadr[m.body_jntadr[idx]]
            d.qpos[j : j + 3] = dest
            arm.mj.mj_fwdPosition(m, d)
            up = d.site_xmat[arm.site].reshape(3, 3).copy()
            if not arm.travel(arm.point + [0, 0, 0.13], up, idx):
                continue
        yield arm.motion(move, start), d.qpos.copy(), arm.checked


def solve(env):
    problem = program(BOWLS, CHECKPOINTS, FINISH, route())
    stats = SearchStats()
    sim = _sim(env)

    def ground(op, prefix):
        _, bowl, target = op.name.split("_")
        yield from _ground(env, sim, bowl, target, prefix, (0.0, -0.28, 0.28, -0.55, 0.55))

    plans = []
    for operators, binding in search(problem, ground, stats=stats, limit=1):
        moves = [m for m, _, _ in binding]
        plans.append(
            dict(
                moves=moves,
                operators=operators,
                cost=sum(m["joint_length_rad"] for m in moves),
                samples=sum(n for _, _, n in binding),
                collision_scope="sampled_mujoco_scene_and_attached_payload",
                initial_joints={"primary": sim.data.qpos[_Panda(sim).q].tolist()},
                dynamics_verified=False,
                pending=["grasp_retention", "ordered_release", "native_goal"],
            )
        )
    return plans, dict(**problem.pddl(), search=asdict(stats))


def execute(witness, env):
    """Update geometric bindings online after every drop. Never replay a kinematic attachment."""
    from .evaluate import _libero

    sim = _sim(env)
    for step, move in enumerate(witness["moves"]):
        bowl, target = move["bowl"], move["station"]
        for attempt in range(2):
            if step or attempt:
                preferred = move["yaw_rad"] if attempt == 0 else -0.28
                grounded = next(
                    _ground(env, sim, bowl, target, (), (preferred, 0.0, 0.28, -0.55, 0.55)), None
                )
                if grounded is None:
                    return
                move = grounded[0]
            for _, cmd in _libero({"moves": [move]}, env):
                yield f"carry_{bowl}_{target}", cmd
            if env.verifier.index == step + 1:
                break
        else:
            return
