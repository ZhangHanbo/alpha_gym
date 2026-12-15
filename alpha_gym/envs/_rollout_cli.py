"""Command-line interface for case discovery and evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, TextIO, cast

from . import list_envs, list_tasks
from .batch import encode_result, run_batch
from .cases import Case
from .rollout import Policy, run_rollout


def _object_argument(source: str) -> dict[str, Any]:
    try:
        value = json.loads(source)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected a JSON object. {error}") from error
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return value


def _policy(path: str) -> Policy:
    module, separator, attribute = path.partition(":")
    if not separator or not module or not attribute:
        raise ValueError("Policy must be a Python callable specified as module:attribute")
    policy = getattr(import_module(module), attribute)
    if not callable(policy):
        raise TypeError(f"Policy {path!r} is not callable")
    return cast(Policy, policy)


def _batch(args: argparse.Namespace) -> dict[str, int]:
    if args.env or args.task or args.options or args.seed is not None:
        raise ValueError("Set batch environment, task, options and seed in the cases file")
    if not args.output or not args.policy_version:
        raise ValueError("--batch requires --output and --policy-version")
    cases = []
    with args.batch.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    cases.append(Case.from_record(json.loads(line), runtime_options=args.runtime_options))
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"Invalid batch case on line {number}: {error}") from error
    return run_batch(
        cases,
        _policy(args.policy),
        policy_id=args.policy,
        policy_version=args.policy_version,
        max_steps=args.max_steps,
        mode=args.mode or "strict",
        output=args.output,
        resume=args.resume,
        retries=args.retries,
    )


def run(argv: Sequence[str] | None, output: TextIO) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list-envs", action="store_true", help="List shared environment IDs")
    action.add_argument("--list-tasks", action="store_true", help="List tasks for --env")
    action.add_argument("--batch", type=Path, help="Read one portable case per line from a JSONL file")
    parser.add_argument("--env", choices=list_envs(), help="Shared environment ID")
    parser.add_argument("--task", help="Playground preset or native benchmark task ID")
    parser.add_argument("--task-options", type=_object_argument, default={}, help="JSON catalog options")
    parser.add_argument(
        "--options", type=_object_argument, default={}, help="JSON environment launch options"
    )
    parser.add_argument("--seed", type=int, help="Reset seed when the native task supports it")
    parser.add_argument("--policy", help="Python callable as module:attribute")
    parser.add_argument("--policy-version", help="Policy checkpoint or code revision, required for batches")
    parser.add_argument("--max-steps", type=int, help="Maximum confirmed control steps")
    parser.add_argument("--mode", choices=("strict", "diagnostic"), help="Strict by default for batches")
    parser.add_argument("--output", type=Path, help="Write JSON, or batch attempts in JSONL, to a new file")
    parser.add_argument("--resume", action="store_true", help="Resume the batch at --output")
    parser.add_argument(
        "--retries", type=int, default=0, help="Additional fresh attempts after transport failure"
    )
    parser.add_argument(
        "--runtime-options", type=_object_argument, default={}, help="Batch connection settings"
    )
    args = parser.parse_args(argv)
    if not args.batch and (args.resume or args.retries or args.runtime_options):
        parser.error("--resume, --retries and --runtime-options are for batch evaluation only")
    status = 0
    payload: Any
    try:
        if args.list_envs:
            payload = list_envs()
        elif args.list_tasks:
            if not args.env:
                parser.error("--env is required to list tasks")
            payload = list_tasks(args.env, **args.task_options)
        else:
            if not args.policy or args.max_steps is None:
                parser.error("--policy and --max-steps are required for evaluation")
            if args.batch:
                summary = _batch(args)
                print(encode_result(summary), file=output)
                return 2 if summary["errors"] else 0
            if not args.env or not args.task:
                parser.error("--env and --task are required to run an episode")
            if args.output and args.output.exists():
                parser.error("Choose a new --output file")
            result = run_rollout(
                Case(args.env, args.task, args.options, args.seed),
                _policy(args.policy),
                max_steps=args.max_steps,
                mode=args.mode or "diagnostic",
            )
            payload = {**result.record(), "policy": args.policy, "policy_version": args.policy_version}
            status = 2 if result.error is not None else 0
        encoded = encode_result(payload, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                print(encoded, file=stream)
        else:
            print(encoded, file=output)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return status
