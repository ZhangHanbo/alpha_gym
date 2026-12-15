"""Resumable, one-environment-at-a-time policy evaluation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from alpha_gym.core.cases import Case as PortableCase

from .cases import Case
from .rollout import ObservationMode, Policy, run_rollout, transient_failure

_SCHEMA = "alpha_gym_batch/v1"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def encode_result(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(value, default=_json_default, allow_nan=False, sort_keys=True, indent=indent)


def _resume(stream: BinaryIO, fingerprint: str) -> dict[int, dict]:
    latest: dict[int, dict] = {}
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line:
            return latest
        if not line.endswith(b"\n"):
            if not latest:
                raise ValueError("No complete attempt found to verify the existing results file")
            # A crashed writer can leave an incomplete row after a confirmed attempt.
            stream.truncate(position)
            stream.seek(position)
            return latest
        row = json.loads(line)
        if row.get("schema") != _SCHEMA or row.get("plan_sha256") != fingerprint:
            raise ValueError("Batch cases, policy, observation mode or step budget changed since this run")
        latest[row["index"]] = row


def _attempt(case: Case | PortableCase, policy: Policy, mode: ObservationMode, max_steps: int) -> dict:
    # Never retry a policy exception, a known controller rejection or a native
    # outcome. A transport retry always opens a new episode.
    policy_failed = True

    def act(observation, info, spec):
        nonlocal policy_failed
        try:
            return policy(observation, info, spec)
        except Exception:
            policy_failed = True
            raise

    try:
        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset()
        policy_failed = False
        result = run_rollout(case, act, max_steps=max_steps, mode=mode)
    except Exception as error:
        return {
            "result": None,
            "error": f"{type(error).__name__}: {error}",
            "retryable": not policy_failed and transient_failure(error),
        }
    return {
        "result": result.record(),
        "error": result.error,
        "retryable": result.retryable,
    }


def run_batch(
    cases: Sequence[Case | PortableCase],
    policy: Policy,
    *,
    policy_id: str,
    policy_version: str,
    max_steps: int,
    output: Path,
    mode: ObservationMode = "strict",
    resume: bool = False,
    retries: int = 0,
) -> dict[str, int]:
    """Persist attempts and call an optional policy.reset() before each fresh episode.

    Resume only the same ordered cases and evaluation settings. A policy reset
    receives no task metadata, including in strict mode.
    """
    if not cases or not policy_id.strip() or not policy_version.strip():
        raise ValueError("Batch evaluation requires cases, a policy ID and a policy version")
    if type(max_steps) is not int or max_steps < 1 or type(retries) is not int or retries < 0:
        raise ValueError("max_steps must be positive and retries must be nonnegative integers")
    if mode not in ("strict", "diagnostic"):
        raise ValueError("mode must be strict or diagnostic")
    settings = {"policy": policy_id, "policy_version": policy_version, "mode": mode, "max_steps": max_steps}
    plan = {**settings, "cases": [case.record() for case in cases]}
    fingerprint = hashlib.sha256(encode_result(plan).encode()).hexdigest()
    counts = {"cases": len(cases), "attempts": 0, "skipped": 0, "errors": 0}
    with output.open("r+b" if resume else "x+b") as stream:
        latest = _resume(stream, fingerprint)
        for index, case in enumerate(cases):
            prior = latest.get(index)
            if prior and (not prior["retryable"] or prior["attempt"] > retries):
                counts["skipped"] += 1
                counts["errors"] += prior["error"] is not None
                continue
            first = prior["attempt"] + 1 if prior else 1
            for attempt in range(first, retries + 2):
                row = {
                    "schema": _SCHEMA,
                    "plan_sha256": fingerprint,
                    **settings,
                    "index": index,
                    "case": case.record(),
                    "attempt": attempt,
                    **_attempt(case, policy, mode, max_steps),
                }
                stream.write((encode_result(row) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
                counts["attempts"] += 1
                if not row["retryable"]:
                    break
            counts["errors"] += row["error"] is not None
    return counts
