"""Independent native replay of the two long-horizon curricula in a pinned simulator.

Run via tools.rua.check_replay. After the true terminal sample the episode is
never stepped. A separate MuJoCo data copy tests whether released objects settle
with the surroundings held at their terminal positions. This counterfactual
cannot add success, frames or actions to an episode.
"""

from __future__ import annotations

import argparse
import copy
from importlib import import_module
from pathlib import Path

import numpy as np

from alpha_gym import make_env
from alpha_gym.data_engine.privileged.state import state
from alpha_gym.data_engine.rua.evidence import verified_report
from alpha_gym.data_engine.rua.horizon import structure
from alpha_gym.data_engine.rua.teacher import _states
from alpha_gym.data_engine.tasks.bindings import bind_task, camera_case
from alpha_gym.data_engine.tasks.production import validate_production
from alpha_gym.data_engine.tasks.restock import REFERENCE as RESTOCK
from alpha_gym.data_engine.tasks.service import REFERENCE as SERVICE
from alpha_gym.data_engine.util import digest, file_hash, read, rows, write


def _contact(env, data, stage, origin):
    body = env.bodies[stage["object"]]
    target = stage["destination"]
    plate = target == "plate"
    support = env.plate if plate else env.table
    center = data.xpos[support] if plate else env.centres[target]
    location = data.xpos[body]
    touched = set()
    for contact in data.contact[: data.ncon]:
        a, b = env.model.geom_bodyid[contact.geom1], env.model.geom_bodyid[contact.geom2]
        if a == body:
            touched.add(b)
        if b == body:
            touched.add(a)
    offset = float(np.linalg.norm(location[:2] - center[:2]))
    drift = float(np.linalg.norm(location - origin))
    upright = float(data.xmat[body, 8])
    return dict(
        contact=support in touched,
        held=bool(touched & env.fingers),
        upright=upright,
        offset_m=offset,
        drift_m=drift,
        placed=bool(
            support in touched
            and not touched & env.fingers
            and upright > 0.93
            and offset < 0.039
            and drift < 0.035
        ),
    )


def _continue_physics(env, last, dt, ticks):
    """No mutation of the task, its simulator state, native clock or training receipts."""
    mj = import_module("mujoco")
    model = env.model
    live = env.data
    scratch = copy.copy(live)
    if np.shares_memory(scratch.qpos, live.qpos) or np.shares_memory(scratch.qvel, live.qvel):
        raise RuntimeError("Expected detached MuJoCo data")
    free = set(env.bodies.values())
    slide = None
    drawer = None
    if env.plate is not None:
        free.add(env.plate)
    else:
        kitchen = env._backend._native.unwrapped.env
        fixture = kitchen.drawer
        slide = model.joint(fixture.name + "_slidejoint")
        # Check the installed upstream convention at the *recorded* boundary.
        # Magnitude of further travel and loss of closure are different tests.
        span = 0.55 * float(fixture.size[1])
        opening = -float(live.qpos[int(slide.qposadr[0])])
        measured = fixture.get_door_state(env=kitchen)["door"]
        if span <= 0 or abs(opening / span - measured) > 1e-10 or not measured <= 0.05:
            raise ValueError("Unexpected drawer calibration or terminal predicate")
        drawer = dict(span_m=span, terminal_opening_m=opening, terminal_fraction=float(measured))
        free.add(int(model.jnt_bodyid[slide.id]))
    fixed_q = np.ones(model.nq, dtype=bool)
    fixed_v = np.ones(model.nv, dtype=bool)
    for i, body in enumerate(model.jnt_bodyid):
        if body in free:
            q0, v0 = model.jnt_qposadr[i], model.jnt_dofadr[i]
            q1 = model.jnt_qposadr[i + 1] if i + 1 < model.njnt else model.nq
            v1 = model.jnt_dofadr[i + 1] if i + 1 < model.njnt else model.nv
            fixed_q[q0:q1] = False
            fixed_v[v0:v1] = False
    if np.count_nonzero(~fixed_v) != (24 if slide is None else 19):
        raise ValueError("Unexpected degrees of freedom in support test")
    substeps = round(dt / model.opt.timestep)
    if not 0 < substeps <= 1000 or abs(substeps * model.opt.timestep - dt) > 1e-8:
        raise ValueError("Invalid simulator timing")
    checks = []
    for i in range(ticks):
        for _ in range(substeps):
            scratch.qpos[fixed_q] = live.qpos[fixed_q]
            scratch.qvel[fixed_v] = 0
            mj.mj_step(model, scratch)
        if not np.isfinite(scratch.qpos).all() or not np.isfinite(scratch.qvel).all():
            raise ValueError("Numerical instability during support test")
        effects = {obj: _contact(env, scratch, stage, origin) for obj, (stage, origin) in last.items()}
        drawer_delta_m = None
        opening_m = None
        if slide is not None:
            idx = int(slide.qposadr[0])
            drawer_delta_m = float(abs(scratch.qpos[idx] - live.qpos[idx]))
            opening_m = -float(scratch.qpos[idx])
        ok = all(x["placed"] for x in effects.values()) and (
            drawer_delta_m is None or drawer_delta_m <= 0.005
        )
        checks.append(
            dict(tick=i + 1, items=effects, drawer_delta_m=drawer_delta_m, opening_m=opening_m, retained=ok)
        )
    return dict(
        kind="detached_fixed_surroundings",
        drawer=drawer,
        ticks=ticks,
        seconds=dt * ticks,
        retained_last_three=all(c["retained"] for c in checks[-3:]),
        retained_ticks=sum(c["retained"] for c in checks),
        checks=checks,
    )


def _path(folder, item, expert):
    if not expert:
        base = folder / item["rollout"]
        return rows(base / "public/actions.jsonl"), rows(base / "private/world.jsonl"), item["steps"]
    teacher = folder / item["expert"] / "private/teacher"
    trials = read(teacher / "evaluation.json")["trials"]
    folder = teacher / str(len(trials) - 1)
    return rows(folder / "dispatch.jsonl"), _states(folder), item["teacher_training_steps"]


def _teacher(env, folder, item, task, diagnostic):
    """Recompute each command online. The fixed-plan comparison never drives the simulator."""
    from alpha_gym.data_engine.privileged import evaluate, restock, service

    root = folder / item["expert"] / "private/teacher"
    trial = read(root / "evaluation.json")["trials"][-1]
    plan = read(root / "plan.json")
    witness = plan["alternatives"][trial["witness"]]
    executor, servo = (
        (service.execute, evaluate._libero) if task == SERVICE else (restock.execute, evaluate._kitchen)
    )
    planned = {
        f"carry_{move.get('bowl', move.get('item'))}_{move['station']}": move
        for move in witness["moves"]
        if move["operator"] == "carry"
    }
    diagnostic.update(search=plan["symbolic"]["search"], phases={})
    previous = None
    comparison = None
    for step, (phase, command) in enumerate(executor(witness, env)):
        prepared = env.action_spec.prepare(command)
        if phase != previous:
            previous, comparison = phase, None
            if phase in planned:
                # Keep the initial binding but use exactly the same feedback controller.
                comparison = servo({"moves": [planned[phase]]}, env)
                diagnostic["phases"][phase] = dict(start=step, first_difference=None)
        if comparison is not None:
            alternate = next(comparison, None)
            if alternate is None or not np.array_equal(env.action_spec.prepare(alternate[1]), prepared):
                diagnostic["phases"][phase]["first_difference"] = step
                comparison = None
        yield phase, prepared


def _trace(row, folder, item, *, expert, ticks):
    case = validate_production(row)
    actions, worlds, steps = _path(folder, item, expert)
    stages = structure(row["task_ref"])["stages"]
    # RoboCasa can replay native dynamics with camera output disabled. Exact
    # world equality at every tick is still required for both sensor profiles.
    with make_env(camera_case(case, "state_only")) as raw:
        env = bind_task(raw, row, sensor_profile="state_only")
        _, info = env.reset()
        dt = float(info["control_dt"])
        initial = next(worlds)
        if (
            initial["step"] != 0
            or digest(initial["world"]) != item["reset"]
            or digest(state(env)) != item["reset"]
        ):
            raise ValueError("Replay reset differs from the paired production sample")
        events: list[dict] = []
        last: dict = {}
        recent: list[tuple] = []
        teacher: dict = {}
        commands = _teacher(env, folder, item, row["task_ref"], teacher) if expert else None
        tick = 0
        for tick, (action, expected) in enumerate(zip(actions, worlds, strict=True), 1):
            if action["step"] != tick - 1 or expected["step"] != tick:
                raise ValueError("Replay clock mismatch")
            if commands is not None:
                entry = next(commands, None)
                if (
                    entry is None
                    or entry[0] != action["phase"]
                    or not np.array_equal(entry[1], action["action"])
                ):
                    raise ValueError(f"Teacher policy differs from dispatch at step {tick - 1}")
                teacher["matched_actions"] = tick
            _, _, term, trunc, current = env.step(action["action"])
            if digest(state(env)) != digest(expected["world"]):
                raise ValueError(f"Simulator state differs at step {tick}")
            if bool(term or trunc) != (tick == steps) or (tick == steps and (not term or trunc)):
                raise ValueError("Replay terminated at a different time")
            if bool(current["success"]) != (tick == steps):
                raise ValueError("Replay success differs from the recorded episode")
            metrics = current["native_metrics"]
            for stage, origin, event in recent:
                point = _contact(env, env.data, stage, origin)
                event["follow_up"].append(point)
            recent = [entry for entry in recent if len(entry[2]["follow_up"]) < 10]
            if metrics["verified_operations"] != len(events):
                if metrics["verified_operations"] != len(events) + 1:
                    raise ValueError("Non-sequential operation")
                stage = stages[len(events)]
                event = dict(step=tick, effect=stage["effect"], follow_up=[])
                if stage["skill"] == "pick_place":
                    obj = stage["object"]
                    origin = env.data.xpos[env.bodies[obj]].copy()
                    point = _contact(env, env.data, stage, origin)
                    if not point["placed"]:
                        raise ValueError("Physical contact does not support the declared placement")
                    event["onset"] = point
                    last[obj] = (stage, origin)
                    recent.append((stage, origin, event))
                events.append(event)
        if tick != steps or len(events) != len(stages) or len(last) != 3:
            raise ValueError("Missing replay samples or operations")
        if not all(_contact(env, env.data, stage, xyz)["placed"] for stage, xyz in last.values()):
            raise ValueError("A required placement was lost before the terminal observation")
        before = digest(state(env))
        probe = _continue_physics(env, last, dt, ticks)
        if before != digest(state(env)):
            raise ValueError("Detached support check changed the replay")
        return dict(
            exact_states=tick + 1, steps=tick, events=events, terminal=before, probe=probe, teacher=teacher
        )


def replay(report, slot, output, ticks):
    if not 3 <= ticks <= 100 or output.exists():
        raise ValueError("Use a fresh output path and 3–100 probe ticks")
    for run, folder, row, item in verified_report(report):
        if row["ordinal"] != slot:
            continue
        if row["task_ref"] not in (SERVICE, RESTOCK) or not item["accepted"] or not item["teacher_success"]:
            raise ValueError("Replay requires a successful long pair")
        result = dict(
            schema="alpha_gym.rua.horizon_replay/v2",
            checker=file_hash(Path(__file__)),
            report=file_hash(report),
            slot=slot,
            task=row["task_ref"],
            profile=run["profile"],
            reset=item["reset"],
            public=_trace(row, folder, item, expert=False, ticks=ticks),
            expert=_trace(row, folder, item, expert=True, ticks=ticks),
        )
        write(output, dict(**result, sha256=digest(result)))
        return
    raise ValueError("Missing slot")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("slot", type=int)
    cli.add_argument("output", type=Path)
    cli.add_argument("--ticks", type=int, default=10)
    replay(**vars(cli.parse_args()))
