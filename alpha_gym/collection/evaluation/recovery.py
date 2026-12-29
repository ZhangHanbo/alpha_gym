"""Measured tracking failures and repairs across decision boundaries.

The program receives neither the recovery labels nor verifier outcomes.
"""

from __future__ import annotations

import numpy as np

from ..datasets.turns import aligned
from ..util import read, rows


def _tracking(public, segment):
    """Recompute the native success tolerance from measured proprioception, independent of receipts."""
    tick = segment["end_step"]
    observation = next(o for o in rows(public / "observations.jsonl") if o["step"] == tick)["proprioception"]
    channel = segment["channels"][0]
    if channel["controller"] == "joint_path":
        command = next(a for a in rows(public / "actions.jsonl") if a["step"] == tick - 1)
        arm = {"left": 0, "right": 1}[channel["effector"]]
        goal = np.asarray(command["action"]).reshape(2, 9)[arm, :7]
        actual = np.asarray(observation).reshape(2, 8)[arm, :7]
        return bool(np.max(np.abs(goal - actual)) <= 0.11)
    if channel["controller"] == "pose_path":
        target = channel["target"]
        distance = np.linalg.norm(np.subtract(observation["robot0_eef_pos"], target["position_m"]))
        q = np.roll(observation["robot0_eef_quat"], 1)
        theta = 2 * np.arccos(np.clip(abs(q @ target["quaternion_wxyz"]), 0, 1))
        return bool(distance <= 0.015 and theta <= 0.06)
    return None


def failure(public):
    """One opportunity per original incident. Zero-motion perception errors stay separate."""
    segments = list(rows(public / "controller_segments.jsonl"))
    for turn, seq in aligned(public):
        last = seq[-1]["receipt"]
        if last["status"] != "failed" or last.get("reason") != "tracking_error":
            continue
        for segment in segments:
            if (
                turn["decision_id"] == segment["decision_id"]
                and segment["stop"] == "tracking_error"
                and turn["end_step"] == segment["end_step"]
                and segment["phase"] == last.get("stage")
                and _tracking(public, segment) is False
            ):
                return segment
    return None


def _repaired(folder, failed, result, *, continuation):
    from ..failures import _positions

    public = folder / "public"
    start = 0 if continuation else failed["end_step"]
    pos = [_positions(o["proprioception"]) for o in rows(public / "observations.jsonl")]
    corrections = {
        t["decision_id"]
        for t, _ in aligned(public)
        if t["observation_step"] >= start
        and any(
            np.max(np.abs(pos[i] - pos[t["observation_step"]])) > 1e-4
            for i in range(t["observation_step"] + 1, t["end_step"] + 1)
        )
    }
    recovered = set()
    completed = any(
        seg["phase"] == failed["phase"]
        and seg["decision_id"] in corrections
        and seg["channels"][0]["effector"] == failed["channels"][0]["effector"]
        and seg["stop"] in ("success", "phase_complete", "episode_boundary")
        and _tracking(public, seg) is True
        for seg in rows(public / "controller_segments.jsonl")
    )
    if completed and result["success"]:
        effects = list(rows(folder / "private/effects.jsonl"))
        metrics = effects[-1]["native_metrics"]
        task = metrics["training_task"]
        if (
            effects[-1]["success"]
            and metrics["native_success"]
            and not any(t["success"] for t in effects[:start])
            and all(task[k] for k in ("constraint", "initialization", "process", "goal"))
        ):
            recovered = corrections
    return dict(opportunity=True, moved=bool(corrections), resolved=completed, recovered=recovered)


def tracking_evidence(folder, result, *, parent=None):
    failed = failure((parent or folder) / "public")
    if failed is None:
        return dict(opportunity=False, moved=False, resolved=False, recovered=set())
    if parent:
        lineage = read(folder / "private/branch.json")
        if (
            not lineage["verified"]
            or lineage["parent_digest"] != read(parent / "result.json")["digest"]
            or lineage["decision"] != failed["decision_id"] + 1
            or lineage["fork_step"] != failed["end_step"]
        ):
            raise ValueError("Branch does not start at this failure")
    return _repaired(folder, failed, result, continuation=parent is not None)
