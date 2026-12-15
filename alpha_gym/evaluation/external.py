"""Freeze and score complete, named cohorts of external Alpha Gym protocols."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any, TextIO

from alpha_gym import catalog
from alpha_gym.core import Case, Env, resolve_case
from alpha_gym.core.contracts import reset_identity
from alpha_gym.envs.batch import encode_result
from alpha_gym.envs.rollout import Policy

EndpointProvider = Callable[[Case], str]
Record = dict[str, Any]
CLASSIC, PRO = "libero_classic/v1", "libero_pro/v1"
CASA, BEHAVIOR = "robocasa365/v1", "behavior_1k/2026"
FILTERS = {
    CLASSIC: {"suite"},
    PRO: {"suite", "perturbation"},
    CASA: {"task_set", "split"},
    BEHAVIOR: {"split"},
}


def _digest(value: Any) -> str:
    return sha256(encode_result(value).encode("utf-8")).hexdigest()


def _population(protocol: str, filters: dict[str, str]) -> tuple[Record, list[Case]]:
    if protocol not in FILTERS or filters.keys() - FILTERS[protocol]:
        raise ValueError("Select a supported external protocol and valid cohort filters")
    if any(not isinstance(v, str) or not v.strip() for v in filters.values()):
        raise ValueError("Cohort selections must be nonempty strings")
    selection = dict(filters)
    if protocol == CASA:
        selection.setdefault("split", "target")
        selection.setdefault("task_set", "all_tasks")
    if protocol == BEHAVIOR:
        selection.setdefault("split", "public_test")
        if selection["split"] != "public_test":
            raise ValueError("Only the BEHAVIOR public_test reporting split is scored")
    tasks = catalog.list_tasks(protocol, **selection)
    if not tasks:
        raise ValueError("Empty cohort")
    split = selection.get("split")
    cases = [
        resolve_case(protocol, task=task, instance=instance, split=split)
        for task in tasks
        for instance in catalog.list_instances(protocol, task=task, split=split)
    ]
    if (
        len(cases) != len(tasks) * (10 if protocol == BEHAVIOR else 50)
        or len({(c.task_id, c.instance) for c in cases}) != len(cases)
        or any(c.protocol_id != protocol for c in cases)
    ):
        raise ValueError("Incomplete or duplicated reporting cohort")
    body = {
        "schema": "alpha_gym_external/v1",
        "protocol_id": protocol,
        "cohort": selection,
        "tasks": len(tasks),
        "episodes": len(cases),
        "attempts_per_case": 1,
        "observation": ["instruction", "proprioception", "cameras.rgb"],
        "evaluator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": [c.record() for c in cases],
    }
    return {**body, "population_sha256": _digest(body)}, cases


def freeze(path: Path, protocol: str, **filters: str) -> Record:
    """Write a complete ordered population without loading any optional simulator."""
    manifest, _ = _population(protocol, filters)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encode_result(manifest) + "\n")
    return {k: v for k, v in manifest.items() if k != "cases"}


def _verify(path: Path) -> tuple[Record, list[Case]]:
    submitted = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(submitted, dict)
        or not isinstance(submitted.get("cohort"), dict)
        or not isinstance(submitted.get("protocol_id"), str)
    ):
        raise ValueError("Expected an external evaluation manifest")
    expected, cases = _population(submitted["protocol_id"], submitted["cohort"])
    # Reconstruct every case and the exact order. Rehashing a shortened cohort cannot validate it.
    if encode_result(submitted) != encode_result(expected):
        raise ValueError("Manifest disagrees with the complete pinned protocol population")
    return {k: v for k, v in expected.items() if k != "cases"}, cases


def _reset_horizon(case: Case, entry: Record, info: Record) -> int:
    expected = {
        "env_id": case.env_id,
        "task_id": case.task_id,
        "instance": case.instance,
        "protocol_id": case.protocol_id,
        "manifest_sha256": case.manifest_sha256,
        "control_step": 0,
    }
    if case.split is not None:
        expected["split"] = case.split
    if case.protocol_id == BEHAVIOR:
        expected["task"] = case.task_id
    else:
        expected["seed"] = case.seed
    if case.protocol_id in (CLASSIC, PRO):
        expected.update(init_mode="saved", libero_revision=entry["revision"])
        identity = info["identity"]["libero" if case.protocol_id == CLASSIC else "libero_pro"]
        if (
            identity["initial_state_index"] != case.instance
            or identity["bddl_sha256"] != entry["bddl_sha256"]
        ):
            raise ValueError("Saved state or BDDL mismatch")
    if any(info.get(k) != v for k, v in expected.items()) or info.get("exploration_only"):
        raise ValueError("Native reset disagrees with the selected protocol case")
    horizon = info.get("horizon")
    if type(horizon) is not int or horizon <= 0 or horizon != entry.get("horizon", horizon):
        raise ValueError("Missing or mismatched native horizon")
    if case.protocol_id == BEHAVIOR and horizon != info["configured_timeout_steps"] + 1:
        raise ValueError("Inconsistent BEHAVIOR evaluator timeout")
    return horizon


def _sensors(env: Env, obs: Record) -> Record:
    # LIBERO-Pro renders its default images lazily. Rendering consumes no action.
    frames = obs["cameras"]
    return {
        "instruction": obs["instruction"],
        "proprioception": deepcopy(obs["proprioception"]),
        "cameras": {
            name: {"rgb": (frames[name] if name in frames else env.render(name))["rgb"].copy()}
            for name in env.camera_names
        },
    }


def _attempt(case: Case, entry: Record, policy: Policy, endpoint_provider: EndpointProvider | None) -> Record:
    result: Record = {"success": False, "control_steps": 0, "terminated": False, "truncated": False}
    phase = "open"
    endpoint = None
    try:
        if endpoint_provider is not None:
            phase = "endpoint"
            endpoint = endpoint_provider(case)
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise ValueError("Expected a worker endpoint string")
            case = case.bind(endpoint=endpoint)
        phase = "open"
        with case.open() as env:
            phase = "reset"
            observation, info = env.reset()
            result["reset"] = json.loads(encode_result(reset_identity(info)))
            horizon = _reset_horizon(case, entry, info)
            result.update(horizon=horizon, action_contract=env.action_spec.contract)
            phase = "policy_reset"
            reset = getattr(policy, "reset", None)
            if reset is not None:
                reset()
            for step in range(1, horizon + 1):
                phase = "observation"
                sensors = _sensors(env, observation)
                phase = "policy"
                action = policy(sensors, {}, deepcopy(env.action_spec))
                phase = "step"
                observation, _, terminal, timeout, info = env.step(action)
                if info["control_step"] != step:
                    raise ValueError("Nonsequential native control steps")
                result.update(control_steps=step, terminated=bool(terminal), truncated=bool(timeout))
                if terminal or timeout:
                    if type(info["success"]) is not bool:
                        raise ValueError("Missing native success outcome")
                    result["success"] = info["success"]
                    if "native_metrics" in info:
                        result["native_metrics"] = json.loads(encode_result(info["native_metrics"]))
                    break
            else:
                raise ValueError("Simulator did not end at its native horizon")
            phase = "close"
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if isinstance(endpoint, str) and endpoint:
            message = message.replace(endpoint, "<worker>")
        result.update(success=False, error_phase=phase, error=message)
    return result


def _metrics(rows: list[Record]) -> Record:
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    return {
        "episodes": n,
        "successes": successes,
        "success_rate": successes / n,
        "errors": sum("error" in r for r in rows),
        "terminated": sum(r["terminated"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "mean_control_steps": sum(r["control_steps"] for r in rows) / n,
    }


def _write(stream: TextIO, record: Record) -> None:
    stream.write(encode_result(record) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def evaluate(
    manifest: Path,
    *,
    policy: Policy,
    policy_name: str,
    policy_version: str,
    output: Path,
    endpoint_provider: EndpointProvider | None = None,
) -> Record:
    """Run the exact manifest, retaining every attempted episode and any failed prefix."""
    if not callable(policy) or not policy_name.strip() or not policy_version.strip():
        raise ValueError("Provide a callable policy, name and version")
    if output.exists():
        raise FileExistsError(output)
    header, cases = _verify(manifest)
    protocol = header["protocol_id"]
    if (protocol == BEHAVIOR and not callable(endpoint_provider)) or (
        protocol != BEHAVIOR and endpoint_provider is not None
    ):
        raise ValueError("An endpoint provider is required exclusively for BEHAVIOR-1K")
    entries = {item["id"]: item for item in catalog.rows(protocol)}
    groups: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    rows = []
    with output.open("x", encoding="utf-8") as stream:
        _write(stream, {"type": "run", **header, "policy": policy_name, "policy_version": policy_version})
        for index, case in enumerate(cases):
            entry = entries[case.task_id]
            _write(stream, {"type": "start", "index": index, "case": case.record()})
            result = _attempt(case, entry, policy, endpoint_provider)
            _write(stream, {"type": "result", "index": index, **result})
            # Retain only scalar outcomes for aggregation across long runs.
            result = {
                k: result[k]
                for k in ("control_steps", "terminated", "truncated", "success", "error")
                if k in result
            }
            rows.append(result)
            groups["task"][case.task_id].append(result)
            if entry.get("suite") and entry.get("perturbation"):
                groups["suite_perturbation"][f"{entry['suite']}/{entry['perturbation']}"].append(result)
            for key in ("suite", "perturbation", "category", "scene"):
                if entry.get(key):
                    groups[key][entry[key]].append(result)
            for name in entry.get("task_sets", ()):
                groups["task_set"][name].append(result)
        summary = {
            "type": "summary",
            "protocol_id": protocol,
            "population_sha256": header["population_sha256"],
            "cohort": header["cohort"],
            "overall": _metrics(rows),
            "groups": {
                axis: {key: _metrics(subset) for key, subset in values.items()}
                for axis, values in groups.items()
            },
        }
        _write(stream, summary)
    return summary


def _provider(path: str) -> EndpointProvider:
    module, _, name = path.partition(":")
    if not module or not name:
        raise ValueError("Expected endpoint provider module:callable")
    return getattr(import_module(module), name)


def main(argv: Sequence[str] | None = None) -> int:
    from alpha_gym.envs._rollout_cli import _policy

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", choices=tuple(FILTERS), help="Freeze a new cohort, with no simulation")
    for field in ("suite", "perturbation", "task-set", "split"):
        parser.add_argument("--" + field)
    parser.add_argument("--policy")
    parser.add_argument("--policy-version")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--endpoint-provider")
    args = parser.parse_args(argv)
    axes = set().union(*FILTERS.values())
    filters = {k: v for k, v in vars(args).items() if k in axes and v is not None}
    try:
        if args.protocol:
            if any((args.policy, args.policy_version, args.output, args.endpoint_provider)):
                parser.error("Freeze the manifest before providing execution arguments")
            print(encode_result(freeze(args.manifest, args.protocol, **filters), indent=2))
            return 0
        if filters or not all((args.policy, args.policy_version, args.output)):
            parser.error("Execute a frozen manifest with --policy, --policy-version and --output only")
        summary = evaluate(
            args.manifest,
            policy=_policy(args.policy),
            policy_name=args.policy,
            policy_version=args.policy_version,
            output=args.output,
            endpoint_provider=_provider(args.endpoint_provider) if args.endpoint_provider else None,
        )
    except (AttributeError, ImportError, OSError, TypeError, ValueError) as error:
        parser.error(f"{type(error).__name__}: {error}")
    print(encode_result(summary["overall"], indent=2))
    return 2 if summary["overall"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
