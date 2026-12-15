"""Command-line interface for case discovery and evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, TextIO, cast

from alpha_gym.catalog import ALIASES, PLAYGROUNDS, PROTOCOLS, canonical_id, list_benchmarks, list_instances
from alpha_gym.core.cases import Case as PortableCase
from alpha_gym.core.cases import resolve_case
from alpha_gym.core.options import RUNTIME_OPTIONS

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


def _selection(args: argparse.Namespace) -> dict[str, Any]:
    settings = dict(args.options)
    for key in ("split", "instance", "seed"):
        value = getattr(args, key)
        if value is not None:
            if key in settings:
                raise ValueError(f"Specify {key} once, in --{key} or --options")
            settings[key] = value
    if "split" in args.task_options:
        if settings.setdefault("split", args.task_options["split"]) != args.task_options["split"]:
            raise ValueError("Conflicting split filters")
    return settings


def _environment(name: str) -> str:
    return name if name in PROTOCOLS else canonical_id(name)


def _launch(args: argparse.Namespace) -> Case | PortableCase:
    settings = _selection(args)
    runtime = {key: settings.pop(key) for key in RUNTIME_OPTIONS if key in settings}
    if runtime.keys() & args.runtime_options.keys():
        raise ValueError("Duplicate runtime option in --runtime-options and --options")
    runtime.update(args.runtime_options)
    if runtime.keys() - RUNTIME_OPTIONS:
        raise ValueError("Only runtime paths, endpoints and timeouts can be bound")
    # Local plug-ins define their own argument schemas and are outside the portable catalog.
    from . import _PRESETS, _load_presets

    name = _environment(args.env)
    if name in PLAYGROUNDS:
        _load_presets()
        if (ALIASES[name], args.task) in _PRESETS:
            seed = settings.pop("seed", None)
            return Case(ALIASES[name], args.task, {**settings, **runtime}, seed)
    return resolve_case(name, task=args.task, **settings).bind(**runtime)


def _tasks(args: argparse.Namespace, settings: dict[str, Any]) -> list[str]:
    filters = dict(args.task_options)
    if "split" in settings:
        filters["split"] = settings["split"]
    return list_tasks(_environment(args.env), **filters)


def _export(args: argparse.Namespace) -> list[str]:
    name = _environment(args.env)
    settings = _selection(args)
    if args.task_options and args.task:
        raise ValueError("Use --task or filter a collection with --task-options")
    tasks = [args.task] if args.task else _tasks(args, settings)
    if not tasks:
        raise ValueError("No tasks match the requested filters")
    selected = any(key in settings for key in ("instance", "instance_id", "replica_index"))
    lines = []
    for task in tasks:
        first = resolve_case(name, task=task, **settings)
        if selected or first.instance is None:
            lines.append(encode_result(first.record()))
            continue
        for instance in list_instances(name, task=first.task_id, split=first.split):
            case = (
                first
                if instance == first.instance
                else resolve_case(name, task=task, instance=instance, **settings)
            )
            lines.append(encode_result(case.record()))
    if not lines:
        raise ValueError("No cases match the requested filters")
    return lines


def _migrate(path: Path) -> list[str]:
    # Validate all input before opening an output file or emitting any lines.
    lines = []
    text = path.read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        # Multiple JSON objects are the normal JSONL format.
        records = text.splitlines()
    else:
        records = [json.dumps(item) for item in document] if isinstance(document, list) else [text]
    for number, line in enumerate(records, 1):
        if not line.strip():
            continue
        try:
            item = PortableCase.from_record(json.loads(line))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid case on line {number}: {error}") from error
        lines.append(encode_result(item.record()))
    if not lines:
        raise ValueError("No cases to migrate")
    return lines


def _instance(value: str) -> int | str:
    return int(value) if value.isascii() and value.isdecimal() else value


def _batch(args: argparse.Namespace) -> dict[str, int]:
    if args.env or args.task or _selection(args):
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list-envs", action="store_true", help="List shared environment IDs")
    action.add_argument("--list-benchmarks", action="store_true", help="List versioned benchmark IDs")
    action.add_argument("--list-instances", action="store_true", help="List finite instances for --task")
    action.add_argument("--resolve", action="store_true", help="Print a portable case without simulation")
    action.add_argument(
        "--export-cases",
        nargs="?",
        const="-",
        metavar="PATH",
        help="Export matching cases as JSONL to stdout or a new file",
    )
    action.add_argument("--migrate", type=Path, help="Read JSON or JSONL cases and emit v2 JSONL")
    action.add_argument("--list-tasks", action="store_true", help="List tasks for --env")
    action.add_argument("--batch", type=Path, help="Read one portable case per line from a JSONL file")
    choices = [*list_envs(), *list_benchmarks(), *list_envs(legacy=True)]
    parser.add_argument("--env", choices=choices, help="Environment, alias or versioned benchmark")
    parser.add_argument("--split", help="Task or kitchen split")
    parser.add_argument("--instance", type=_instance, help="Integer instance or archive layout ID")
    parser.add_argument("--dry-run", action="store_true", help="Preview migration on stdout without writing")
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
        "--runtime-options",
        type=_object_argument,
        default={},
        help="Runtime paths and connection settings for evaluation",
    )
    return parser


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.batch and (args.resume or args.retries):
        parser.error("--resume and --retries are for batch evaluation only")
    if args.dry_run and not args.migrate:
        parser.error("--dry-run requires --migrate")
    if args.export_cases and args.export_cases != "-":
        if args.output:
            parser.error("Provide a path after --export-cases or with --output, once")
        args.output = Path(args.export_cases)
    if args.dry_run:
        args.output = None
    if args.runtime_options and (
        args.list_envs
        or args.list_benchmarks
        or args.list_tasks
        or args.list_instances
        or args.resolve
        or args.export_cases
        or args.migrate
    ):
        parser.error("--runtime-options is only for evaluation")
    if args.task_options and not (args.list_tasks or args.list_instances or args.export_cases):
        parser.error("--task-options filters task, instance or case discovery")
    if args.list_instances and args.task_options.keys() - {"split"}:
        parser.error("Use --split to list instances on a specific split")
    if args.list_tasks and (
        args.task or args.instance is not None or args.seed is not None or args.options.keys() - {"split"}
    ):
        parser.error("Use --task-options to filter --list-tasks")
    if (args.list_tasks or args.list_instances or args.resolve or args.export_cases) and not args.env:
        parser.error("--env is required for this action")
    if (args.list_instances or args.resolve) and not args.task:
        parser.error("--task is required for this action")


def run(argv: Sequence[str] | None, output: TextIO) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _validate(parser, args)
    status = 0
    payload: Any
    lines = None
    try:
        if args.list_envs:
            payload = list_envs()
        elif args.list_benchmarks:
            payload = list_benchmarks()
        elif args.list_tasks:
            payload = _tasks(args, _selection(args))
        elif args.list_instances:
            payload = list_instances(_environment(args.env), task=args.task, **_selection(args))
        elif args.resolve:
            payload = resolve_case(_environment(args.env), task=args.task, **_selection(args)).record()
        elif args.export_cases:
            lines = _export(args)
        elif args.migrate:
            if args.env or args.task or _selection(args):
                parser.error("Migration reads selections only from the input file")
            lines = _migrate(args.migrate)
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
                _launch(args),
                _policy(args.policy),
                max_steps=args.max_steps,
                mode=args.mode or "diagnostic",
            )
            payload = {**result.record(), "policy": args.policy, "policy_version": args.policy_version}
            status = 2 if result.error is not None else 0
        encoded = "\n".join(lines) if lines is not None else encode_result(payload, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                print(encoded, file=stream)
        else:
            print(encoded, file=output)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return status
