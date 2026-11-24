"""Sampled terminal stability for all targets and auxiliaries, using simulation time."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .config import GoalCheckConfig
from .goal_check import _object_states, _pose, _vector, evaluate_final_goal


def quaternion_distance(first, second):
    sign = 1 if sum(a * b for a, b in zip(first, second)) >= 0 else -1
    return 4 * math.atan2(
        math.dist(first, [sign * v for v in second]),
        math.hypot(*(a + sign * b for a, b in zip(first, second))),
    )


class TerminalStabilityMonitor:
    """No completion latch: a later disturbance invalidates an earlier pass."""

    def __init__(self, task, goal_scene, evaluation_config):
        if not isinstance(evaluation_config, GoalCheckConfig) or evaluation_config.scope != "stable_terminal":
            raise ValueError("Terminal stability requires a stable_terminal evaluation config")
        evaluation_config.assert_file_unchanged()
        self.task, self.goal = copy.deepcopy(task), copy.deepcopy(goal_scene)
        self.config = evaluation_config
        self.reset()

    def reset(self):
        self.previous_time = None
        self.previous_poses = {}
        self.candidate_since = None
        self.sample_count = 0
        self.consecutive_sample_count = 0
        self.last_report = None

    def update(self, scene_state, sim_time_s):
        if (
            isinstance(sim_time_s, bool)
            or not isinstance(sim_time_s, (int, float))
            or not math.isfinite(sim_time_s)
            or sim_time_s < 0
        ):
            raise ValueError("Stability sample requires a finite nonnegative simulation timestamp")
        if self.previous_time is not None and sim_time_s <= self.previous_time:
            raise ValueError(
                "Stability timestamps must strictly advance; paused snapshots cannot establish stability"
            )
        cfg = self.config.stability
        dt = None if self.previous_time is None else sim_time_s - self.previous_time
        # Native clock increments use float32 dt; allow one microsecond of rounding.
        clock_epsilon = 1e-6
        gap = dt is not None and dt > cfg.sample_interval_s + clock_epsilon
        report = evaluate_final_goal(self.task, self.goal, scene_state, evaluation_config=self.config)
        states, goals = _object_states(scene_state), _object_states(self.goal)
        objects, poses = {}, {}
        for name in self.task["goal_checked_objects"]:
            item = {"role": report["objects"][name]["role"], "stable": False}
            try:
                state = states.get(name, {})
                pos, ori = _pose(state)
                root = state["root_link"]
                linear = math.hypot(*_vector(root.get("lin_vel"), 3, "Linear velocity"))
                angular = math.hypot(*_vector(root.get("ang_vel"), 3, "Angular velocity"))
                joint = 0.0
                if "joint_pos" in goals[name] or "joint_pos" in state:
                    positions = state.get("joint_pos")
                    if not isinstance(positions, (list, tuple)):
                        raise ValueError("Missing current furniture joint positions")
                    expected = goals[name].get("joint_pos", positions)
                    if len(positions) != len(expected):
                        raise ValueError("Current furniture joint dimensions differ from the goal")
                    _vector(positions, len(expected), "Joint positions")
                    velocities = _vector(state.get("joint_vel"), len(positions), "Joint velocities")
                    joint = max(map(abs, velocities), default=0.0)
                poses[name] = (pos, ori)
                observed_linear, observed_angular = None, None
                if dt is not None and not gap and name in self.previous_poses:
                    old_pos, old_ori = self.previous_poses[name]
                    observed_linear = math.dist(pos, old_pos) / dt
                    observed_angular = quaternion_distance(ori, old_ori) / dt
                reasons = []
                if linear > cfg.max_linear_speed_m_s:
                    reasons.append("linear_speed_exceeded")
                if angular > cfg.max_angular_speed_rad_s:
                    reasons.append("angular_speed_exceeded")
                if joint > cfg.max_joint_speed_rad_or_m_s:
                    reasons.append("joint_speed_exceeded")
                if observed_linear is not None and observed_linear > cfg.max_linear_speed_m_s:
                    reasons.append("observed_translation_speed_exceeded")
                if observed_angular is not None and observed_angular > cfg.max_angular_speed_rad_s:
                    reasons.append("observed_rotation_speed_exceeded")
                item.update(
                    stable=not reasons,
                    linear_speed_m_s=linear,
                    angular_speed_rad_s=angular,
                    max_joint_speed_rad_or_m_s=joint,
                    observed_linear_speed_m_s=observed_linear,
                    observed_angular_speed_rad_s=observed_angular,
                    reasons=reasons,
                )
            except (ValueError, KeyError, AttributeError, TypeError) as exc:
                item.update(reason="missing_or_invalid_motion_state", detail=str(exc))
            objects[name] = item
        all_slow = all(item["stable"] for item in objects.values())
        qualifies = report["all_objects_at_goal"] is True and all_slow
        if gap or not qualifies:
            self.candidate_since = None
            self.consecutive_sample_count = 0
        if qualifies:
            if self.candidate_since is None:
                self.candidate_since = sim_time_s
            self.consecutive_sample_count += 1
        duration = 0.0 if self.candidate_since is None else sim_time_s - self.candidate_since
        self.sample_count += 1
        success = (
            qualifies and duration + clock_epsilon >= cfg.window_s and self.consecutive_sample_count >= 2
        )
        report.update(
            scope="terminal_window",
            task_success=success,
            task_success_evaluated=True,
            stability_over_time_checked=self.sample_count >= 2,
            room_membership_checked=False,
            execution_rules_checked=False,
            required_success_checks=["all_targets_and_auxiliaries_at_goal", "terminal_stability"],
            excluded_success_checks=["room_membership", "execution_rules"],
            stability={
                **cfg.summary(),
                "sample_count": self.sample_count,
                "consecutive_sample_count": self.consecutive_sample_count,
                "observed_duration_s": duration,
                "window_complete": success,
                "sim_time_s": sim_time_s,
                "previous_sample_gap_s": dt,
                "sample_gap_exceeded": gap,
                "all_objects_slow": all_slow,
                "objects": objects,
            },
        )
        self.previous_time, self.previous_poses = sim_time_s, poses
        self.last_report = copy.deepcopy(report)
        return report


def check_success_history(task_file: Path, history_file: Path, evaluation_config: GoalCheckConfig):
    """Evaluate recorded simulation samples; one snapshot cannot establish success."""
    task = json.loads(task_file.read_text())
    goal = json.loads((task_file.parent / task["goal_scene"]).resolve().read_text())
    history = json.loads(history_file.read_text())
    if (
        not isinstance(history, dict)
        or set(history) != {"samples"}
        or not isinstance(history["samples"], list)
        or not history["samples"]
    ):
        raise ValueError("Terminal history requires a nonempty samples list")
    monitor = TerminalStabilityMonitor(task, goal, evaluation_config)
    for sample in history["samples"]:
        if not isinstance(sample, dict) or set(sample) != {"sim_time_s", "state"}:
            raise ValueError("Each stability sample requires sim_time_s and state")
        report = monitor.update(sample["state"], sample["sim_time_s"])
    return report
