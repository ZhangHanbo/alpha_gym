"""Independent, simulator-only execution of private geometric witnesses.

This diagnostic has no connection to the public agent or the dataset exporter.
Success always comes from the live native / training verifier. An unexecuted
hypothesis, controller convergence or simulator error cannot be a solve.
"""

from __future__ import annotations

import errno
from importlib import import_module
from pathlib import Path
from time import monotonic

import numpy as np

from alpha_gym import StepUncertainError, make_env
from alpha_gym.recording.receipts import applied_action
from alpha_gym.simulations.runtime import EpisodeRuntime, PhysicsClockError

from ..harness.adapters.franka import _commands
from ..planning.tamp import plan
from ..util import append, digest, write
from .state import state


def _franka(witness, env):
    """Replay the actual certified positions using the stock width/force schedule."""
    arms = ("left", "right")
    home = np.array([witness["initial_joints"][name] for name in arms])
    action = np.column_stack((home, [0.08, 0.08], [20.0, 20.0]))
    for move in witness["moves"]:
        index = arms.index(move["arm"])
        npick, nplace = move["pick_samples"], move["place_samples"]
        path = np.asarray(move["joint_waypoints"])
        nvia = move["approach_samples"]
        start = home[index]
        for via in path[:nvia]:
            count = max(1, int(np.ceil(np.max(abs(via - start)) / 0.055)))
            for q in np.linspace(start, via, count + 1)[1:]:
                action[index, :7] = q
                yield "approach", action.flatten()
            start = via
        path = path[nvia:]
        pick = path[:npick][::-1]
        place = path[2 * npick - 1 : 2 * npick - 1 + nplace][::-1]
        for q, width, force, phase in _commands(start, pick, place):
            if phase == "park" and nvia:
                break
            action[index] = np.r_[q, width, force]
            yield phase, action.flatten()
        if nvia:
            # Return through the independently checked place-to-home edge.
            count = max(1, int(np.ceil(np.max(abs(place[-1] - home[index])) / 0.055)))
            for q in np.linspace(place[-1], home[index], count + 1)[1:]:
                action[index, :7] = q
                yield "park", action.flatten()


def _servo_path(move):
    """Check the sampled path and retain both sides of every grasp or release."""
    points = np.asarray(move["joint_waypoints"], dtype=float)
    widths = np.asarray(move["gripper_width_m"], dtype=float)
    if (
        points.ndim != 2
        or not len(points)
        or points.shape[1] != 7
        or widths.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(widths).all()
        or (widths < 0).any()
    ):
        raise ValueError("Invalid sampled Panda path")
    closed = widths < 0.02
    if "hold_interval" in move:
        # A wide bottle can be firmly held above the empty-finger threshold.
        interval = move["hold_interval"]
        if (
            not isinstance(interval, (list, tuple))
            or len(interval) != 2
            or any(type(i) is not int for i in interval)
            or not 0 < interval[0] < interval[1] < len(points)
        ):
            raise ValueError("Invalid grasp interval")
        closed = np.zeros(len(points), dtype=bool)
        closed[slice(*interval)] = True
    endpoints = move.get("servo_waypoints")
    if endpoints is not None:
        transitions = np.flatnonzero(closed[1:] != closed[:-1])
        # Dense IK samples remain in the witness for collision verification.
        # Explicit contact boundaries and the terminal pose must be executed.
        required = {len(points) - 1, *transitions, *(transitions + 1)}
        required.update(move.get("contact_waypoints", ()))
        if (
            not isinstance(endpoints, list)
            or any(type(i) is not int or not 0 <= i < len(points) for i in endpoints)
            or endpoints != sorted(set(endpoints))
            or not required.issubset(endpoints)
        ):
            raise ValueError("Invalid servo path or missing contact boundary")
        endpoints = frozenset(endpoints)
    if "servo_steps" in move:
        budgets = move["servo_steps"]
        if (
            endpoints is None
            or not isinstance(budgets, list)
            or len(budgets) != len(endpoints)
            or any(type(n) is not int or not 1 <= n <= 80 for n in budgets)
        ):
            raise ValueError("Invalid servo step budgets")
    return points, closed, endpoints


def _libero(witness, env):
    """Close the OSC loop on solved tool-frame keyframes, using live pose feedback."""
    from .libero import _sim
    from .libero_planner import _Panda

    Rotation = import_module("scipy.spatial.transform").Rotation

    panda = _Panda(_sim(env))
    # RoboSuite reports the wrist frame, while FK returns the gripper site.
    # Measure this constant mounting rotation before executing the first waypoint.
    site = Rotation.from_matrix(panda.data.site_xmat[panda.site].reshape(3, 3).copy())
    wrist = Rotation.from_quat(env.observe()["proprioception"]["robot0_eef_quat"])
    mount = site.inv() * wrist
    previous_grip = -1
    for move in witness["moves"]:
        points, closed, endpoints = _servo_path(move)
        budgets = (
            dict(zip(move["servo_waypoints"], move["servo_steps"], strict=True))
            if "servo_steps" in move
            else {}
        )
        previous = None
        previous_rotation = None
        for i, q in enumerate(points):
            if endpoints is not None and i not in endpoints:
                continue
            panda.data.qpos[panda.q] = q
            panda.mj.mj_fwdPosition(panda.model, panda.data)
            goal = Rotation.from_matrix(panda.data.site_xmat[panda.site].reshape(3, 3).copy()) * mount
            grip = 1 if closed[i] else -1
            switch = grip != previous_grip
            # Keep the last pose **before** every transition as a servo waypoint.
            boundary = (
                endpoints is not None
                or i + 1 == len(points)
                or closed[i + 1] != closed[i]
                or i in move.get("contact_waypoints", ())
            )
            if (
                not boundary
                and not switch
                and previous is not None
                and np.linalg.norm(previous - panda.point) < 0.044
                and (
                    (move["operator"] not in ("stove_on", "stove_off") and not move.get("track_rotation"))
                    or previous_rotation is not None
                    and (goal * previous_rotation.inv()).magnitude() < 0.21
                )
            ):
                continue
            previous = panda.point
            previous_rotation = goal
            tolerance = 0.005 if boundary else 0.018
            if budgets and grip > 0 and not switch:
                # A bowl can deflect the arm during transfer. Preserve the
                # strict pre-grasp tolerance and reserve time for release.
                tolerance = 0.008
            for tick in range(budgets.get(i, 40)):
                obs = env.observe()["proprioception"]
                rot = (goal * Rotation.from_quat(obs["robot0_eef_quat"]).inv()).as_rotvec()
                delta = panda.point - obs["robot0_eef_pos"]
                distance = np.linalg.norm(delta)
                if (not switch or tick >= 10) and distance < tolerance and np.linalg.norm(rot) < 0.04:
                    break
                yield (
                    move["operator"],
                    np.r_[np.clip(1.8 * delta / 0.05, -1, 1), np.clip(1.55 * rot / 0.5, -0.58, 0.58), grip],
                )
            previous_grip = grip


def _kitchen(witness, env, *, final_push_steps=20):
    """Execute private PandaOmron grasp-site witnesses in the controller base frame."""
    Rotation = import_module("scipy.spatial.transform").Rotation

    backend = env._backend
    data = backend._sim.data
    site = backend._robot.eef_site_id["right"]

    def servo(phase, index, closed, steps, hold=False):
        target = np.asarray(move["waypoints"][index])
        rotation = Rotation.from_matrix(move["orientation_matrices"][index])
        for _ in range(steps):
            delta = target - data.site_xpos[site]
            current = Rotation.from_matrix(data.site_xmat[site].reshape(3, 3).copy())
            error = (rotation * current.inv()).as_rotvec()
            if not hold and np.linalg.norm(delta) < 0.004 and np.linalg.norm(error) < 0.05:
                break
            to_base = backend._base_rotation().inv()
            action = np.zeros(12, dtype=np.float32)
            action[:3] = np.clip(to_base.apply(delta) * 38, -0.85, 0.85)
            action[3:6] = np.clip(to_base.apply(error) * 2, -0.6, 0.6)
            action[6] = float(closed)
            yield phase, action

    for move in witness["moves"]:
        mobile_handle = move["operator"] == "pull_handle" and move.get("fixture") == "toaster_oven"
        if (mobile_handle or move["operator"] == "turn_knob") and any(move["base_delta_m"]):
            from ..harness.adapters.kitchen_burner import actions

            dx, dy = move["base_delta_m"]
            initial = backend._state("base_position").copy()
            direction = backend._base_rotation().inv()
            for action in actions(dx, dy):
                yield "base_clearance", action
            if not np.allclose(
                direction.apply(backend._state("base_position") - initial), [dx, dy, 0], atol=0.012
            ):
                return
        if "base_retreat_m" in move:
            from ..harness.adapters.kitchen_appliance import RETREATS
            from ..harness.adapters.kitchen_slide import RETREAT, base_actions

            pulses = 1 if move["operator"] == "slide_drawer" else 0
            if move["operator"] == "press_control" and move.get("fixture") == "blender":
                pulses = RETREATS
            if not pulses or move["base_retreat_m"] != pulses * RETREAT:
                raise ValueError("Unknown base trajectory")
            initial = backend._state("base_position").copy()
            direction = backend._base_rotation().inv()
            for pulse in range(1, pulses + 1):
                for action in base_actions():
                    yield "base_clearance", action
                actual = direction.apply(backend._state("base_position") - initial)
                if not np.allclose(actual, [-pulse * RETREAT, 0, 0], atol=0.012):
                    return
        if move["operator"] in (
            "pull_handle",
            "slide_drawer",
            "turn_knob",
            "press_control",
            "close_cover",
            "push_lever",
        ):
            for i, (steps, command) in enumerate(zip(move["steps"], move["controls"], strict=True)):
                yield from servo(command["name"], i, command["closed"], steps, hold=command["hold"])
        elif move["operator"] == "sweep_hinge":
            for i, steps in enumerate(move["steps"]):
                yield from servo("approach" if i < 2 else "sweep", i, True, steps)
        elif move["operator"] == "press_stop":
            yield from servo("approach", 0, True, 72)
            yield from servo("press", 1, True, 17, hold=True)
            yield from servo("retreat", 2, True, 48)
        elif move["operator"] == "clear":
            yield from servo("clearance", 0, True, 65)
        elif move["operator"] == "push":
            yield from servo("approach", 0, True, 60)
            descent = move.get("geometry", {}).get("descent_waypoint", 0)
            for i in range(1, len(move["waypoints"])):
                if i < descent:
                    yield from servo("align", i, True, 40)
                elif i == descent:
                    yield from servo("descend", i, True, 36)
                else:
                    budget = final_push_steps if i == len(move["waypoints"]) - 1 else 20
                    yield from servo("push", i, True, budget)
        elif move["operator"] == "carry":
            yield from servo("approach", 0, False, 80)
            yield from servo("align", 1, False, 40)
            yield from servo("grasp", 1, True, 20, hold=True)
            yield from servo("lift", 2, True, 40)
            yield from servo("transport", 3, True, 80)
            yield from servo("lower", 4, True, 40)
            yield from servo("release", 4, False, 15, hold=True)
            yield from servo("retreat", 5, False, 40)
        else:
            raise ValueError("Unknown drawer operation")


def _execute(episode, witness, root, *, record_state=None, initial=None, passive=None):
    start = monotonic()
    env = episode.env
    term = trunc = success = False
    schedule = {"dual_franka": _franka, "robocasa365": _kitchen}.get(env.case.env_id, _libero)
    if getattr(env, "task", {}).get("verifier") == "three_place_service/v1":
        from .service import execute

        schedule = execute
    elif getattr(env, "task", {}).get("verifier") == "spice_restock/v1":
        from .restock import execute as restock

        schedule = restock
    current = initial
    temperature = env.case.env_id == "robocasa365" and env.case.task_id == "AdjustWaterTemperature"
    flow = not temperature or (current is not None and current["water_on"] is True)
    if env.case.env_id == "behavior_1k":
        from .radio import execute as toggle

        commands = toggle(witness, env, lambda: current)
    else:
        commands = schedule(witness, env)
    if passive:
        from itertools import chain

        from .passive import HOLD_STEPS, confirmed

        hold = (("settle", np.r_[np.zeros(6), -1.0]) for _ in range(HOLD_STEPS))
        commands = chain(hold, commands)
    for phase, command in commands:
        action = env.action_spec.prepare(command)
        if root:
            append(
                root / "dispatch.jsonl", dict(step=episode.tick, phase=phase, request=command, action=action)
            )
        try:
            observation, reward, term, trunc, info = episode.step(action)
        except StepUncertainError:
            if root:
                write(root / "uncertain.json", dict(confirmed=episode.tick, phase=phase))
            raise
        success = bool(info["success"])
        if root or env.case.env_id == "behavior_1k" or passive or temperature:
            current = state(env, info)
        if temperature:
            flow = flow and current["water_on"] is True
            success = success and flow
        if root:
            if record_state is not None:
                record_state(root, episode.tick, observation, current)
            metrics = info.get("native_metrics") or {}
            extra = {}
            if temperature:
                extra["native_success"] = bool(info["success"])
                extra["flow_preserved"] = flow
            if "verified_operations" in metrics:
                from ..tasks.handoffs import confirmation

                extra["progress"] = confirmation(metrics)
            append(
                root / "confirmed.jsonl",
                dict(
                    step=episode.tick,
                    physics_step=episode.physics_step,
                    reward=reward,
                    success=success,
                    terminated=term,
                    truncated=trunc,
                    applied=applied_action(info, env.action_spec.contract, env.action_spec.frame),
                    state_digest=digest(current),
                    **extra,
                ),
            )
        if passive and episode.tick <= HOLD_STEPS:
            if term or trunc or (episode.tick >= HOLD_STEPS - 1 and not confirmed(passive, current)):
                raise ValueError("Grocery reset did not settle before expert motion")
        if term or trunc:
            break
    return dict(
        success=success, steps=episode.tick, terminated=term, truncated=trunc, elapsed_s=monotonic() - start
    )


def evaluate_teacher(case, *, k=3, directory=None, open_env=make_env, row=None):
    """First success in up to k independent training trials. Fail closed on any reset drift."""
    from ..cases import validate

    if type(k) is not int or not 1 <= k <= 3:
        raise ValueError("Expected 1–3 teacher trials")
    if (
        case.protocol_id is not None
        or not row
        or validate(row) != case
        or row["role"] not in ("pilot", "search", "validation")
    ):
        raise ValueError("Teacher evaluation requires an eligible training case")
    if case.env_id == "dual_franka" and case.split != "train":
        raise ValueError("Only historical training tasks are eligible")
    if case.env_id.startswith("libero") and (
        case.instance is not None or case.options.get("init_mode") != "seeded"
    ):
        raise ValueError("Only seeded training tasks are eligible")
    return _evaluate(case, row, k, directory, open_env)


def _evaluate(case, row, k, directory, open_env, *, expected_reset=None, record_state=None):
    """Shared dynamics loop. Callers authorize the role and any post-freeze access."""
    from ..tasks import audit_reset, bind_task

    start = monotonic()
    root = Path(directory) / "private" / "teacher" if directory else None
    if root:
        root.mkdir(parents=True, exist_ok=False)
    trials: list[dict] = []

    def result(status, **details):
        summary = dict(
            status=status,
            success=status == "solved",
            attempted=len(trials),
            k=k,
            elapsed_s=monotonic() - start,
            trials=trials,
            **details,
        )
        if root:
            write(root / "evaluation.json", summary)
        return summary

    radio = case.env_id == "behavior_1k" and case.split == "train" and case.task_id == "turning_on_radio"
    if not radio and case.env_id not in ("dual_franka", "libero_classic", "libero_pro", "robocasa365"):
        return result("unsupported", reason="private_controller_unavailable")
    reference = None
    try:
        from ..tasks.bindings import camera_case

        state_only = case.env_id == "robocasa365" and row.get("track") == "train"
        render_case = camera_case(case, "state_only") if state_only else case
        binding_options = {"sensor_profile": "state_only"} if state_only else {}
        for i in range(k):
            with (
                open_env(render_case) as opened,
                EpisodeRuntime(bind_task(opened, row, **binding_options)) as episode,
            ):
                env = episode.env
                raw, info = episode.reset()
                world = state(env, info)
                check = audit_reset(env, raw, world)
                if check.get("unstable_reset"):
                    return result("rejected", reason="unstable_reset")
                if not check["safe"] or info["success"] or info.get("control_step", 0):
                    return result("rejected", reason="unqualified_reset")
                if expected_reset and (
                    check["physical_digest"] != expected_reset or not check.get("cross_edition_checked", True)
                ):
                    return result("rejected", reason="unregistered_reset")
                if i == 0:
                    reference = check["physical_digest"]
                    t = monotonic()
                    proposals = plan(env, raw, world)
                    planning_s = monotonic() - t
                    sequence = [route["witness"] for route in proposals["refinement"]]
                    if root:
                        write(root / "plan.json", dict(case=case.record(), row=row, reset=check, **proposals))
                    if not sequence:
                        return result("no_witness", planning_s=planning_s)
                if check["physical_digest"] != reference:
                    return result("rejected", reason="reset_drift")
                trial = root / str(i) if root else None
                if trial:
                    trial.mkdir()
                    if record_state is not None:
                        record_state(trial, 0, raw, world)
                record = _execute(
                    episode,
                    proposals["alternatives"][sequence[i]],
                    trial,
                    record_state=record_state,
                    initial=world,
                    passive=check.get("passive_drop"),
                )
                trials.append(dict(witness=sequence[i], reset=reference, **record))
                if record["success"] or len(trials) == len(sequence):
                    break
    except PhysicsClockError as error:
        return result("error", error_type=type(error).__name__, reason=str(error))
    except StepUncertainError as error:
        return result("uncertain_step", reason=str(error))
    except Exception as error:
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            raise
        return result("error", error_type=type(error).__name__, reason=str(error))
    return result("solved" if trials[-1]["success"] else "failed", planning_s=planning_s)
