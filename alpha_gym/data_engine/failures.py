"""Private failure index, causal recovery evidence and matched alternative selection."""

from __future__ import annotations

from pathlib import Path

from .datasets.turns import aligned
from .datasets.verify import partial, verify
from .util import digest, read, rows


def _category(result):
    reason = result.get("reason", "")
    if reason in ("episode_boundary", "tool_error") or result["status"] not in (
        "failed",
        "uncertain",
        "refused",
    ):
        return None
    for label, words in (
        ("recognition", ("mask", "visible", "detect", "ambiguous", "recogn")),
        ("localization", ("position", "depth", "geometry", "locat", "estimate")),
        ("grasp", ("slip", "grasp", "drop")),
        ("unreachable", ("plan", "reach", "collision", "ik_")),
        ("contact", ("contact", "press", "handle")),
        ("interrupted", ("budget", "timeout", "stalled")),
    ):
        if any(word in reason for word in words):
            return label
    return "unresolved"


def failure_index(paths):
    index = []
    for folder in map(Path, paths):
        meta = read(folder / "metadata.json")
        role = meta["row"]["role"]
        if role.startswith("test_") or role == "research_test":
            continue
        item = dict(case=meta["row"]["id"], phase=meta["phase"], source=str(folder))
        if not (folder / "result.json").exists():
            detail = partial(folder)
            err = read(folder / "failure.json") if (folder / "failure.json").is_file() else {}
            category = (
                "uncertain_dispatch"
                if detail["uncertain_step"] is not None
                else ("restore_failed" if meta["phase"] == "branch" else "infrastructure")
            )
            index.append(
                dict(
                    **item,
                    category=category,
                    reason=err.get("reason", "unsealed"),
                    prefix=detail,
                    replayable=False,
                )
            )
            continue
        result = verify(folder)
        item.update(
            receipt=result["digest"],
            replayable=bool(
                role in ("pilot", "search", "validation")
                and meta.get("schema") == "alpha_gym.trace/v2"
                and meta["phase"] not in ("branch", "stress", "transfer")
                and meta["row"]["case"]["env_id"] != "behavior_1k"
            ),
        )
        public = folder / "public"
        calls = {c["call_id"]: c for c in rows(public / "calls.jsonl")}
        count = 0
        for receipt in rows(public / "receipts.jsonl"):
            call = calls[receipt["call_id"]]
            category = _category(receipt["result"])
            if not category:
                continue
            count += 1
            index.append(
                dict(
                    **item,
                    category=category,
                    call=call["call_id"],
                    decision=call.get("decision_id"),
                    step=call["start_step"],
                    observed_at=receipt["end_step"],
                    reason=receipt["result"].get("reason", ""),
                )
            )
        if not count and not result["success"]:
            index.append(dict(**item, category="unmet_goal", step=result["steps"]))
    return dict(schema="alpha_gym.failures/v2", records=index)


def _positions(proprio):
    """Use measured positions. Velocity, quaternion sign and sensor noise do not prove motion."""
    import numpy as np

    if isinstance(proprio, dict):
        keys = (
            "robot0_joint_pos",
            "robot0_gripper_qpos",
            "robot0_eef_pos",
            "base_position",
            "end_effector_position_relative",
            "gripper_qpos",
        )
        return np.concatenate([proprio[key] for key in keys if key in proprio])
    state = np.asarray(proprio, dtype=float)
    if state.shape == (61,):
        # Stock R1Pro. Its first three channels are base velocities.
        return np.r_[state[3:10], state[24:26], state[28:35], state[49:51], state[53:57]]
    return state


def recovery_evidence(folder, result):
    """At most one opportunity and one goal-confirmed repair per continuous episode.

    A failed root receipt must precede a separate decision that actually moves
    the robot. The first goal transition must occur within that response and
    the final native result must remain successful. Ignore failures internal
    to a skill and exclude infrastructure incidents from the denominator.
    """
    import numpy as np

    folder = Path(folder)
    public = folder / "public"
    empty = dict(opportunity=False, moved=False, recovered=set())
    if (
        not (public / "decisions.jsonl").is_file()
        or read(folder / "metadata.json").get("producer") != "agent"
        or (folder / "private/uncertain.json").exists()
        or (folder / "failure.json").exists()
    ):
        return empty
    if read(folder / "metadata.json")["row"].get("pair_id"):
        from .evaluation.recovery import tracking_evidence

        return tracking_evidence(folder, result)
    pending = opportunity = moved = False
    recovered = set()
    events = list(aligned(public))
    if not any(seq[-1]["receipt"]["status"] == "failed" for _, seq in events):
        return empty
    goals = [e["success"] for e in rows(folder / "private/effects.jsonl")] if result["steps"] else []
    world = [w["success"] for w in rows(folder / "private/world.jsonl")]
    if not world or world[0] is not False or world[1:] != goals or any(type(g) is not bool for g in goals):
        return empty
    first_goal = goals.index(True) + 1 if any(goals) else len(goals) + 1
    positions = [_positions(obs["proprioception"]) for obs in rows(public / "observations.jsonl")]
    for turn, actions in events:
        start, end = turn["observation_step"], turn["end_step"]
        last = actions[-1]["receipt"]
        if start >= first_goal:
            break
        if pending and end > start:
            changed = any(
                np.any(abs(positions[i] - positions[start]) > 1e-4)
                for i in range(start + 1, min(end, first_goal) + 1)
            )
            moved |= changed
            if (
                changed
                and first_goal <= end
                and goals[end - 1]
                and result["success"]
                and (last["status"] == "success" or last.get("reason") == "episode_boundary")
            ):
                recovered.add(turn["decision_id"])
            pending = False
        if end < first_goal and _category(last) and last["status"] == "failed":
            pending = opportunity = True
    return dict(opportunity=opportunity, moved=moved, recovered=recovered)


def recoveries(folder, result):
    """Decision IDs eligible for the agent_recovery view, using the reporting gate."""
    return recovery_evidence(folder, result)["recovered"]


def comparison(folder, result):
    """Evidence at each decision, including every earlier frame and confirmed command.

    Compare at the first *different* public action. Different results from an identical
    action do not on their own establish preference. Initial state equality alone is
    insufficient once programs diverge.
    """
    folder = Path(folder)
    public, private = folder / "public", folder / "private"
    runtime = private / "runtime.json"
    if (
        not runtime.exists()
        or not (public / "decisions.jsonl").exists()
        or read(folder / "metadata.json").get("producer") != "agent"
    ):
        return []
    run = read(runtime)
    history = []
    if (private / "branch.json").exists():
        b = read(private / "branch.json")
        if not b.get("verified"):
            return []
        history = [
            b[k]
            for k in (
                "prefix_digest",
                "history_digest",
                "state_digest",
                "remaining_steps",
                "max_steps",
                "max_decisions",
            )
        ]
    if not run.get("initial") or not run.get("horizon"):
        return []
    prefix = digest(
        [
            result["reset"],
            result["profile"],
            run["initial"],
            run["horizon"],
            run.get("variation"),
            history,
            read(public / "tools.json"),
        ]
    )
    observations = iter(rows(public / "observations.jsonl"))
    world = iter(rows(private / "world.jsonl"))
    commands = iter(rows(public / "actions.jsonl"))
    depth = (
        {e["step"]: e["artifact"] for e in rows(public / "calibration.jsonl")}
        if (public / "calibration.jsonl").exists()
        else {}
    )
    output = []
    step = -1
    for turn, calls in aligned(public):
        while step < turn["observation_step"]:
            step += 1
            frame = next(observations)
            frame.pop("time_ns", None)
            prefix = digest([prefix, frame, depth.get(step), next(world), next(commands) if step else None])
        output.append((digest([prefix, run["horizon"] - step]), digest([c["action"] for c in calls])))
        prefix = digest([prefix, calls])
    return output


def comparable(a, b):
    for (key, left), (other, right) in zip(a, b):
        if key != other:
            return False
        if left != right:
            return True
    return False


def derive(source):
    from alpha_gym import make_env
    from alpha_gym.simulations.runtime import derive_trajectory

    from .cases import validate
    from .tasks import bind_task

    path = Path(source)
    result = verify(path)
    row = read(path / "metadata.json")["row"]
    run = read(path / "private/runtime.json")
    if result["phase"] in ("branch", "transfer", "test") or run.get("variation"):
        raise ValueError("Only unmodified local training traces can be derived")
    derived = derive_trajectory(
        validate(row),
        [a["action"] for a in rows(path / "public/actions.jsonl")],
        factory=lambda case: bind_task(make_env(case), row),
        expected_reset=run["initial"],
    )
    return dict(**derived, episode_digest=result["digest"])


def sensor_trial(source, output, *, models=None):
    """Re-run a sealed training decision program with one bounded sensor dropout."""
    from .execution.host import attempt

    source = Path(source)
    result = verify(source)
    meta = read(source / "metadata.json")
    if (
        meta["phase"] not in ("pilot", "diagnostic", "search", "validation", "collection")
        or meta["row"]["role"] != "pilot"
        or meta["producer"] != "agent"
        or result.get("freeze_digest")
        or not result["qualified"]
        or meta["row"]["case"]["env_id"] == "behavior_1k"
    ):
        raise ValueError("Expected a qualified local training pilot without a release lock")
    return attempt(
        meta["row"],
        output,
        models=models,
        profile=meta["profile"],
        toolset=meta["toolset"],
        expected_reset=result["reset"],
        phase="diagnostic",
        stress="sensor-outage",
        frozen=read(source / "public/program.json"),
        stress_source=result["digest"],
    )
