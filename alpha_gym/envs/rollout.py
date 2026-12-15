"""Run a policy through the shared Alpha Gym episode interface."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, TextIO

from alpha_gym.core.cases import Case as PortableCase
from alpha_gym.core.contracts import (
    ActionSpec,
    Info,
    Observation,
    StepRejectedError,
    StepUncertainError,
    reset_identity,
)

from .cases import Case as Case

Policy = Callable[[Observation, Info, ActionSpec], Any]
ObservationMode = Literal["strict", "diagnostic"]
StopReason = Literal["native_end", "step_limit", "step_rejected", "step_uncertain"]


@dataclass(frozen=True)
class RolloutResult:
    case: Case | PortableCase
    action_contract: str
    action_frame: str
    steps: int
    reward: float | None
    success: bool | None
    terminated: bool
    truncated: bool
    stop_reason: StopReason
    verified_reset: Info
    reset_info: Info
    final_info: Info
    mode: ObservationMode = "diagnostic"
    error: str | None = None
    reset_required: bool = False
    retryable: bool = False

    def record(self) -> dict[str, Any]:
        """Serialize the request separately from the resolved case and measured results."""
        return {"schema": "alpha_gym_rollout/v1", **asdict(self), "case": self.case.record()}


def transient_failure(error: BaseException) -> bool:
    """Allow fresh-episode retries only for explicit connection and timeout failures."""
    return isinstance(error, (ConnectionError, TimeoutError)) or getattr(error, "code", "") in (
        "UNAVAILABLE",
        "DEADLINE_EXCEEDED",
    )


def run_rollout(
    case: Case | PortableCase, policy: Policy, *, max_steps: int, mode: ObservationMode = "diagnostic"
) -> RolloutResult:
    """Run one reset, keeping authoritative scoring data separate from policy input.

    Strict mode supplies only the public observation envelope and an empty info
    dictionary. Diagnostic mode retains the full adapter interface for trusted
    simulation policies. Both modes run trusted Python, without sandboxing.
    """

    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if mode not in ("strict", "diagnostic"):
        raise ValueError("mode must be strict or diagnostic")
    steps = 0
    reward = 0.0
    terminated = truncated = False
    stop_reason: StopReason = "step_limit"
    error = None
    reset_required = retryable = False
    with case.open() as env:
        observation, info = env.reset(seed=case.seed)
        reset_info = deepcopy(info)
        for _ in range(max_steps):
            # Sensors can be large. Share frame buffers, but detach mutable score
            # metadata and the spec's array bounds from the adapter.
            if mode == "strict":
                public = ("instruction", "proprioception", "cameras")
                inputs = {key: observation[key] for key in public if key in observation}
                policy_info: Info = {}
            else:
                inputs, policy_info = dict(observation), deepcopy(info)
            action = policy(inputs, policy_info, replace(env.action_spec))
            try:
                observation, tick_reward, terminated, truncated, info = env.step(action)
            except StepRejectedError as rejection:
                stop_reason, error, reset_required = "step_rejected", str(rejection), rejection.reset_required
                break
            except StepUncertainError as failure:
                stop_reason, error, reset_required = "step_uncertain", str(failure), True
                retryable = transient_failure(failure.__cause__ or failure)
                break
            steps += 1
            reward += tick_reward
            if terminated or truncated:
                stop_reason = "native_end"
                break
        return RolloutResult(
            case=case,
            action_contract=env.action_spec.contract,
            action_frame=env.action_spec.frame,
            steps=steps,
            reward=reward if info.get("reward_available", True) else None,
            success=info.get("success"),
            terminated=terminated,
            truncated=truncated,
            stop_reason=stop_reason,
            verified_reset=reset_identity(reset_info),
            reset_info=reset_info,
            final_info=deepcopy(info),
            mode=mode,
            error=error,
            reset_required=reset_required,
            retryable=retryable,
        )


def main(argv: Sequence[str] | None = None, *, output: TextIO | None = None) -> int:
    """Programmatic CLI entry point without changing process file descriptors."""
    from ._rollout_cli import run

    return run(argv, sys.stdout if output is None else output)


def cli() -> int:
    """Keep stdout machine-readable even when a native simulator logs directly to fd 1."""
    from alpha_gym._cli import result_stream

    with result_stream() as output:
        return main(output=output)


if __name__ == "__main__":
    raise SystemExit(cli())
