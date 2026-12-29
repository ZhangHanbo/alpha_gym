"""Compare paired training runs. Exclude idle ticks, unsuccessful retries and unverified effects."""

from __future__ import annotations

from collections import Counter
from math import isfinite, sqrt
from statistics import median

import numpy as np

from ..harness.adapters import restock_order, service_order
from ..tasks.restock import REFERENCE as RESTOCK
from ..tasks.service import REFERENCE
from ..util import read, rows
from .evidence import verified_report
from .horizon import Transitions, structure
from .teacher import _states


def _motion(a, b):
    """1/10 mm displacement or 1 mrad joint rotation, measured in the robot's own sensors."""
    channels = (
        ("robot0_eef_pos", 1e-4),
        ("robot0_joint_pos", 1e-3),
        ("robot0_gripper_qpos", 1e-4),
    )
    if "end_effector_position_relative" in a:
        channels = (
            ("end_effector_position_relative", 1e-4),
            ("end_effector_rotation_relative", 5e-4),
            ("gripper_qpos", 1e-4),
        )
    moved = False
    for name, threshold in channels:
        before = np.asarray(a[name], dtype=float)
        after = np.asarray(b[name], dtype=float)
        if (
            before.ndim != 1
            or not before.size
            or before.shape != after.shape
            or not np.isfinite([before, after]).all()
        ):
            raise ValueError("Invalid robot telemetry")
        # Opposite signs represent the same orientation. Sensor noise and
        # quaternion sign changes do not count towards the horizon.
        distance = np.linalg.norm(after - before)
        if name == "end_effector_rotation_relative":
            distance = min(distance, np.linalg.norm(after + before))
        moved |= bool(distance >= threshold)
    return moved


def _seconds(stream, dt, steps, excluded):
    if not isfinite(dt) or dt <= 0:
        raise ValueError("Invalid simulation clock")
    previous = next(stream, None)
    if not previous or previous["step"] != 0:
        raise ValueError("Missing reset")
    active = 0
    count = 0
    for count, current in enumerate(stream, 1):
        if current["step"] != count:
            raise ValueError("Non-contiguous robot feedback")
        if count - 1 not in excluded and _motion(previous["proprioception"], current["proprioception"]):
            active += 1
        previous = current
    if steps != count or not active:
        raise ValueError("Incomplete or idle trajectory")
    return dict(
        steps=count,
        seconds=round(count * dt, 6),
        active_s=round(active * dt, 6),
        excluded_steps=len(excluded),
    )


def interval(successes, total):
    """Wilson interval for a binary pilot outcome. Do not infer full benchmark coverage."""
    if not 0 <= successes <= total or not total:
        raise ValueError("Empty or invalid cohort")
    z = 1.959964
    p = successes / total
    q = 1 + z * z / total
    center = (p + z * z / (2 * total)) / q
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / q
    return [round(max(0, center - radius), 5), round(min(1, center + radius), 5)]


def _confirmed_progress(confirmations, operations, steps, *, audit=None):
    """Audit private transitions explicitly. Pre-journal records used phase and native verdict only."""
    completed = 0
    last = None
    count = 0
    for count, confirmation in enumerate(confirmations, 1):
        current = confirmation.get("progress")
        if current is None:
            if last is not None:
                raise ValueError("Missing private progress")
            continue
        if (
            (count > 1 and last is None)
            or confirmation["step"] != count
            or type(current["completed"]) is not int
            or current["completed"] not in (completed, completed + 1)
            or not current["verdict"]["constraint"]
            or not current["verdict"]["initialization"]
            or (current["completed"] == operations and count != steps)
        ):
            raise ValueError("Invalid private operation transition")
        completed = current["completed"]
        if audit is not None:
            audit.update(count, completed, current["native"], current.get("supported"))
        last = current
    if count != steps:
        raise ValueError("Missing private confirmation")
    if last is None:
        return "legacy_route_and_verdict"
    if completed != operations or not last["native"] or not all(last["verdict"].values()):
        raise ValueError("Incomplete private operation history")
    return "confirmed_transitions"


def _pair(folder, item, *, extended):
    if not item["accepted"] or not item["teacher_success"]:
        raise ValueError("Missing paired success")
    rollout = folder / item["rollout"]
    teacher = folder / item["expert"] / "private/teacher"
    reset = read(rollout / "private/reset.json")
    dt = float(reset["control_dt"])
    failed: set[int] = set()
    outcomes = {r["call_id"]: r for r in rows(rollout / "public/receipts.jsonl")}
    for call in rows(rollout / "public/calls.jsonl"):
        if call["parent_call_id"] is not None:
            continue
        end = outcomes[call["call_id"]]
        response = end["result"]
        if response["status"] != "success" and response.get("reason") != "episode_boundary":
            failed.update(range(call["start_step"], end["end_step"]))
    public = _seconds(rows(rollout / "public/observations.jsonl"), dt, item["steps"], failed)
    trials = read(teacher / "evaluation.json")["trials"]
    sub = teacher / str(len(trials) - 1)
    private = _seconds(_states(sub), dt, trials[-1]["steps"], set())
    operations = 1
    evidence = "native_goal"
    if extended:
        visual = Transitions(extended)
        expert = Transitions(extended)
        times: list[int] = []
        for step, effect in enumerate(rows(rollout / "private/effects.jsonl"), 1):
            metrics = effect["native_metrics"]
            progress = metrics["transition_steps"]
            if (
                effect["step"] != step - 1
                or metrics["verified_operations"] != len(progress)
                or progress not in (times, [*times, step])
            ):
                raise ValueError("Invalid operation counter")
            verdict = metrics["training_task"]
            if not verdict["constraint"] or not verdict["initialization"]:
                raise ValueError("Invalid public manipulation constraints")
            visual.update(
                step,
                metrics["verified_operations"],
                metrics["native_success"],
                [name for name, value in metrics["facts"].items() if value and name.startswith("on(")],
            )
            times = progress
        public["events"] = visual.finish(public["steps"])
        kitchen = extended == RESTOCK
        order = tuple(restock_order.route() if kitchen else service_order.route())
        operations = len(order) + int(kitchen)
        if (
            len(times) != operations
            or len(set(times)) != operations
            or times != sorted(times)
            or times[-1] != public["steps"]
        ):
            raise ValueError("Missing or repeated service transition")
        expected = [f"carry_{bowl}_{target}" for bowl, _, target in order]
        evidence = _confirmed_progress(
            rows(sub / "confirmed.jsonl"), operations, trials[-1]["steps"], audit=expert
        )
        if evidence == "confirmed_transitions":
            private["events"] = expert.finish(private["steps"])
            phase_by_step = {
                e["step"]: ("push" if e["effect"] == "native" else expected[e["stage"] - 1])
                for e in private["events"]
            }
        else:
            phase_by_step = {}
        sequence: list[str] = []
        for r in rows(sub / "dispatch.jsonl"):
            if r["step"] + 1 in phase_by_step and phase_by_step[r["step"] + 1] != r["phase"]:
                raise ValueError("Expert effect completed during a different manipulation")
            if not sequence or r["phase"] != sequence[-1]:
                sequence.append(r["phase"])
        allowed = [expected]
        if kitchen:
            start = [*expected, "clearance", "approach"]
            if evidence == "confirmed_transitions":
                # Only the optional checked alignment above the drawer lip
                # may intervene. It is not a transfer or a verified effect.
                allowed = [[*start, "descend", "push"], [*start, "align", "descend", "push"]]
            else:
                allowed = [[*start, "push"]]
        if sequence not in allowed or not trials[-1]["success"]:
            raise ValueError("Incomplete expert service route")
    return dict(
        slot=item["slot"], public=public, expert=private, operations=operations, expert_evidence=evidence
    )


def _cohort(report_path, task):
    total = 0
    paired = []
    counts: Counter[str] = Counter()
    for run, folder, _, item in verified_report(report_path, task):
        total += 1
        counts["public"] += item["accepted"]
        counts["expert"] += item["teacher_success"]
        if item["accepted"] and item["teacher_success"]:
            paired.append(_pair(folder, item, extended=task if "@" in task else None))
    if not paired:
        raise ValueError("Insufficient paired data")
    counts["paired"] = len(paired)
    rates = {k: dict(successes=v, total=total, wilson95=interval(v, total)) for k, v in counts.items()}
    return dict(task=task, profile=run["profile"], outcomes=rates, paired=paired)


def compare(baseline, extended):
    task = read(extended)["task"]
    if task not in (REFERENCE, RESTOCK):
        raise ValueError("Unrecognized extended curriculum")
    short = _cohort(baseline, task.partition("@")[0])
    long = _cohort(extended, task)
    if short["profile"] != long["profile"]:
        raise ValueError("Compare the same observation profile")
    reference = {key: median(x[key]["active_s"] for x in short["paired"]) for key in ("public", "expert")}
    reference["operations"] = median(x["operations"] for x in short["paired"])
    for row in long["paired"]:
        ratios = {key: row[key]["active_s"] / reference[key] for key in ("public", "expert")}
        ratios["operations"] = row["operations"] / reference["operations"]
        row["tenfold"] = min(ratios.values()) >= 10
        row["ratios"] = {k: round(v, 4) for k, v in ratios.items()}
    return dict(
        schema="alpha_gym.rua.scale/v1",
        plan=structure(task),
        baseline=short,
        extended=long,
        baseline_medians=reference,
        matched=sum(x["tenfold"] for x in long["paired"]),
        attempts=long["outcomes"]["paired"]["total"],
    )
