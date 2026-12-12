"""Run the original MobilePush terminal evaluator over standard RemoteSim steps."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from alpha_gym.remote.mapping import from_wire
from alpha_gym.remote.runtime import RemoteRuntimeV2
from alpha_gym.simulations.isaac.mobile_push.archive import read_json
from alpha_gym.simulations.isaac.mobile_push.contract import ACTION_CONTRACT, ACTION_DIM, JOINT_COUNT
from alpha_gym.simulations.isaac.mobile_push.evaluation.config import GoalCheckConfig, load_stable_goal_config
from alpha_gym.simulations.isaac.mobile_push.evaluation.stability import TerminalStabilityMonitor
from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import ArchivedTask
from alpha_gym.simulations.runtime_v2 import ActionCommand, RuntimeContractError


class TerminalCheckPreconditionError(RuntimeContractError):
    """The terminal check was refused before it advanced the episode."""


def check_terminal_success(
    runtime: RemoteRuntimeV2,
    task: ArchivedTask,
    *,
    evaluation_config: GoalCheckConfig | None = None,
    require_evaluation_ready: bool = True,
    record_history: bool = False,
) -> dict[str, Any]:
    """Sample the original stability window after the policy has sent its final hold."""
    manifest = task.archive_root / "manifest.json"
    try:
        task.assert_files_unchanged()
    except ValueError as error:
        raise TerminalCheckPreconditionError(str(error)) from error
    if require_evaluation_ready and not (
        task.metadata["evaluation_ready"] and read_json(manifest)["evaluation_ready"]
    ):
        raise TerminalCheckPreconditionError("MobilePush task is not ready for formal evaluation")

    client = runtime.client
    descriptor = client.descriptor
    if (
        descriptor.get("instance_id") != task.spec.task_group_id
        or descriptor.get("archive_sha256") != task.file_hashes[str(manifest)]
        or descriptor.get("checksums_sha256") != task.file_hashes[str(task.archive_root / "checksums.json")]
    ):
        raise TerminalCheckPreconditionError(
            "MobilePush terminal evaluation task differs from the server task"
        )
    payload = client.payload
    if not payload or "result" not in payload:
        raise TerminalCheckPreconditionError("Send a final hold action before MobilePush terminal evaluation")
    last = from_wire(payload["result"])
    observation = last.observation
    hold = np.asarray(observation["executed_action"], dtype=np.float64)
    if hold.shape != (ACTION_DIM,) or np.any(hold[JOINT_COUNT:] != 0):
        raise TerminalCheckPreconditionError("MobilePush terminal hold requires zero velocity feedforward")
    if last.terminated or last.truncated:
        raise TerminalCheckPreconditionError("MobilePush episode ended before the terminal evaluation window")

    criteria = evaluation_config if evaluation_config is not None else load_stable_goal_config()
    config = criteria.stability
    if config is None:
        raise TerminalCheckPreconditionError("MobilePush terminal evaluation needs stability criteria")
    dt = float(descriptor["control_dt"])
    if not math.isfinite(dt) or not 0 < dt <= config.sample_interval_s + 1e-9:
        raise TerminalCheckPreconditionError("MobilePush control tick exceeds the terminal sample interval")
    if descriptor["horizon"] - client.control_step < math.ceil((config.window_s - 1e-9) / dt):
        raise TerminalCheckPreconditionError(
            "MobilePush server horizon does not reserve a full terminal window"
        )

    monitor = TerminalStabilityMonitor(task.metadata, task.goal_scene, criteria)
    command = ActionCommand(hold, ACTION_CONTRACT, "joint")
    history: list[dict[str, Any]] = []
    start = float(observation["sim_time_s"])
    time_s = start
    ticks_taken = 0

    def sample() -> dict[str, Any]:
        state = observation["evaluation_state"]
        if record_history:
            history.append({"sim_time_s": time_s, "state": state})
        return monitor.update(state, time_s)

    report = sample()
    while time_s - start < config.window_s - 1e-9:
        remaining = config.window_s - (time_s - start)
        sample_ticks = max(1, math.floor(min(config.sample_interval_s, remaining) / dt + 1e-9))
        for _ in range(sample_ticks):
            result = runtime.step(command)
            observation = result.observation
            current_time = float(observation["sim_time_s"])
            if not math.isclose(current_time - time_s, dt, rel_tol=0, abs_tol=1e-6):
                raise RuntimeContractError("MobilePush terminal sample did not advance one control tick")
            time_s = current_time
            ticks_taken += 1
            if result.terminated or (result.truncated and time_s - start < config.window_s - 1e-9):
                raise RuntimeContractError("MobilePush episode ended in the terminal evaluation window")
        report = sample()

    report["terminal_check"] = {
        "phase": "after_policy_termination",
        "policy_calls": 0,
        "elapsed_sim_time_s": time_s - start,
        "simulation_steps": ticks_taken,
    }
    if record_history:
        report["terminal_history"] = {"samples": history}
    task.assert_files_unchanged()
    return report
