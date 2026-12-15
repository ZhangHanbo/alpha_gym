"""Replay confirmed steps from an interactive take using its original action contract."""

import argparse
import json
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np

from alpha_gym.envs import ActionSpec, reset_identity
from alpha_gym.envs.cases import Case
from alpha_gym.simulations.controllers import CARTESIAN_DELTA_FORCE, JOINT_POSITION
from alpha_gym.simulations.runtime_v2 import ActionCommand

from .bundle import confirmed_steps, read_manifest
from .receipts import applied_action, json_value, task_state


def _physical_state(env, observation, info, reference):
    state = {**info, **observation}
    if "robotStates" in reference:
        state["robotStates"] = {arm: env.robot_state(arm) for arm in reference["robotStates"]}
    return json_value({key: state[key] for key in reference if key in state})


def _compare(expected, actual, *, atol, path=""):
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return path, None
        for key, value in expected.items():
            if key not in actual:
                return f"{path}/{key}", None
            issue = _compare(value, actual.get(key), atol=atol, path=f"{path}/{key}")
            if issue:
                return issue
        return None
    if isinstance(expected, (list, np.ndarray)):
        try:
            left, right = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
        except (TypeError, ValueError):
            return None if expected == json_value(actual) else (path, None)
        if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
            return path, None
        error = float(np.max(np.abs(left - right), initial=0.0))
        return (path, error) if error > atol else None
    if type(expected) is float and actual is not None:
        error = abs(expected - float(actual))
        return (path, error) if not np.isfinite(error) or error > atol else None
    return None if expected == actual else (path, None)


def _transfer_spec(action):
    # A v1 expert could use two additional contracts on a Cartesian transfer.
    if action.get("contract") == CARTESIAN_DELTA_FORCE:
        return ActionSpec(CARTESIAN_DELTA_FORCE, (16,), "float64", "world")
    if action.get("contract") == JOINT_POSITION:
        return ActionSpec(JOINT_POSITION, (18,), "float64", "joint")
    return None


def verify_take(bundle, *, runtime_options=None, atol=1e-4, detailed=False):
    """Replay the confirmed prefix with an optional per-category coverage report."""
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("The absolute tolerance must be finite and nonnegative.")
    checks = dict.fromkeys(("identity", "contract", "state", "outcome", "applied", "task"), "unavailable")
    confirmed = 0
    applied_count = task_count = 0

    def report(step=None, category=None, issue=None):
        result = {
            "matched": issue is None,
            "verifiedSteps": confirmed,
            "partial": manifest["state"] == "partial",
        }
        if issue is not None:
            result.update(step=step, field=issue[0], error=issue[1])
            checks[category] = "mismatch"
        if detailed:
            result["checks"] = checks
        return result

    with ZipFile(bundle) as archive:
        manifest = read_manifest(archive)
        identity = manifest["identity"]
        reset = identity["verifiedReset"]
        case = Case.from_recording(identity, runtime_options=runtime_options)
        recorded = manifest["actionSpec"]
        current = "case" in identity
        if current and identity["case"] != case.record():
            return report(0, "identity", ("/identity/case", None))
        legacy_transfer = (
            not current
            and (case.env_id, case.task_id) == ("playground.franka", "block_transfer")
            and case.options.get("control_mode", "cartesian") == "cartesian"
        )
        with case.open() as env:
            # Autolife publishes per-episode actuator limits at reset.
            observation, info = env.reset(seed=case.seed)
            spec = env.action_spec
            for field in ("contract", "frame", "dtype", "shape", "components", "units", "low", "high"):
                if (current and field not in recorded) or (
                    field in recorded and json_value(getattr(spec, field)) != recorded[field]
                ):
                    return report(0, "contract", (f"/actionSpec/{field}", None))
            checks["contract"] = "matched"
            # v1 bundles can contain a volatile audit reset_index or lack newer case fields.
            issue = _compare(json_value(reset_identity(reset)), json_value(reset_identity(info)), atol=0)
            if issue:
                return report(0, "identity", issue)
            checks["identity"] = "matched"
            expected = manifest["initial"]
            issue = _compare(expected, _physical_state(env, observation, info, expected), atol=atol)
            if issue:
                return report(0, "state", issue)
            checks["state"] = "matched"
            for intent, receipt in confirmed_steps(archive, manifest):
                step = intent["step"]
                action = intent["action"]
                expert = (
                    _transfer_spec(action) if legacy_transfer and intent.get("source") == "agent" else None
                )
                tick_spec = expert or spec
                for field in ("contract", "frame", "dtype", "shape"):
                    if field not in action or action[field] != json_value(getattr(tick_spec, field)):
                        return report(step, "contract", (f"/action/{field}", None))
                parameters = action.get("parameters", {})
                joint = expert is not None and expert.contract == JOINT_POSITION
                if not isinstance(parameters, dict) or set(parameters) != (
                    {"rate_scale"} if joint else set()
                ):
                    return report(step, "contract", ("/action/parameters", None))
                rate = parameters.get("rate_scale", 1.0)
                if type(rate) not in (int, float) or not 0 < rate <= 1:
                    return report(step, "contract", ("/action/parameters/rate_scale", None))
                try:
                    values = tick_spec.prepare(action["values"])
                except (KeyError, ValueError, TypeError):
                    return report(step, "contract", ("/action/values", None))
                before = intent.get("before")
                if before:
                    issue = _compare(
                        before, _physical_state(env, observation, info, before), atol=atol, path="/before"
                    )
                    if issue:
                        return report(step, "state", issue)
                if expert is not None:
                    command = ActionCommand(values, expert.contract, expert.frame)
                    transition = env.replay_transfer_tick(command, rate_scale=rate)
                else:
                    transition = env.step(values)
                observation, reward, terminated, truncated, info = transition
                measured = receipt["after"]
                if not measured or "proprioception" not in measured:
                    raise ValueError(f"No measured state at step {step}.")
                actual = _physical_state(env, observation, info, measured)
                issue = _compare(measured, actual, atol=atol, path="/after")
                if issue:
                    return report(
                        step, "task" if issue[0].split("/")[2] in task_state(measured) else "state", issue
                    )
                if current and task_state(measured).keys() != task_state(info).keys():
                    return report(step, "task", ("/after", None))
                task_count += bool(task_state(measured))
                outcome = receipt["outcome"]
                actual_outcome = {
                    "terminated": terminated,
                    "truncated": truncated,
                    "success": info.get("success"),
                    "reward": reward if info.get("reward_available", True) else None,
                    "accepted": info.get("accepted", info.get("supervisor", {}).get("accepted")),
                    "safetyViolation": info.get("safety_violation"),
                    "nativeMetrics": info.get("native_metrics"),
                    "controlStep": info.get("control_step"),
                }
                if current:
                    missing = {
                        "success",
                        "terminated",
                        "truncated",
                        "reward",
                        "accepted",
                        "safetyViolation",
                    } - outcome.keys()
                    if missing:
                        return report(step, "outcome", (f"/outcome/{min(missing)}", None))
                checked = {key: outcome[key] for key in actual_outcome if key in outcome}
                if not {"success", "terminated", "truncated"} <= checked.keys():
                    raise ValueError(f"Missing native outcome at step {step}.")
                issue = _compare(checked, json_value(actual_outcome), atol=atol, path="/outcome")
                if issue:
                    return report(step, "outcome", issue)
                checks["outcome"] = "matched"
                applied = receipt.get("applied")
                actual_applied = applied_action(info, tick_spec.contract, tick_spec.frame)
                if current and actual_applied is not None and applied is None:
                    return report(step, "applied", ("/applied", None))
                if applied is not None:
                    issue = _compare(applied, actual_applied, atol=atol, path="/applied")
                    complete = actual_applied is not None and applied.keys() == actual_applied.keys()
                    if not issue and current and not complete:
                        issue = ("/applied", None)
                    if issue:
                        return report(step, "applied", issue)
                    if complete:
                        applied_count += 1
                    else:
                        checks["applied"] = "partial"
                confirmed += 1
                for name, count in (("applied", applied_count), ("task", task_count)):
                    if count:
                        checks[name] = "matched" if count == confirmed else "partial"
    return report()


def main(*, output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="Saved take ZIP bundle")
    parser.add_argument("--runtime-options", type=json.loads, default={}, metavar="JSON")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--output", help="Write a JSON report to this file")
    arguments = parser.parse_args()
    try:
        result = verify_take(
            arguments.bundle, runtime_options=arguments.runtime_options, atol=arguments.atol, detailed=True
        )
    except (BadZipFile, KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 2
    if arguments.output:
        with open(arguments.output, "w", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False)
    else:
        print(json.dumps(result, allow_nan=False), file=output)
    return 0 if result["matched"] else 1


def cli():
    from alpha_gym._cli import result_stream

    with result_stream() as output:
        return main(output=output)


if __name__ == "__main__":
    raise SystemExit(cli())
