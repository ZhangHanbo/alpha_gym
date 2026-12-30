"""Command line for one simulator installation. Keep stdout available for a JSON result."""

from __future__ import annotations

import argparse
import errno
import os
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path

from ..harness.contracts import PROFILES
from ..recording.space import CAPACITY_EXIT, collection_budget
from ..util import encode
from .dataset import Dataset
from .release import export_dataset


@contextmanager
def _logs(*, standalone=False):
    """Reserve a non-inheritable descriptor for the single JSON document.

    In the CLI, leave fd 1 pointing at the log until process exit. MuJoCo
    can flush a buffered C warning *after* Python has returned from main.
    Embedded callers keep their original descriptors.
    """
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf8") as result:
        try:
            os.dup2(2, 1)
            with redirect_stdout(sys.stderr):
                yield result
        finally:
            if not standalone:
                os.dup2(result.fileno(), 1)


def _progress(record):
    print(
        encode(
            dict(
                slot=record["slot"],
                public=record["status"],
                private=record["teacher_status"],
                accepted=record["accepted"],
                resumed=record["resumed"],
            )
        ),
        file=sys.stderr,
        flush=True,
    )


def _run(args):
    from .pipeline import run_batch

    return run_batch(**args, on_result=_progress)


def _prepare(args):
    from .setup import prepare

    result = prepare(**args)
    return {k: result[k] for k in ("task", "profile", "freeze", "bundle", "identity")}


def _catalog(task, environment, scenes):
    from ..planning.methods import compile_methods
    from ..tasks.language import CORRECTIONS, SUFFIX, source_ref
    from ..tasks.upstream import admission, environments, references, summary

    if task:
        ref = source_ref(task)
        result = dict(compile_methods(ref))
        if ref in CORRECTIONS:
            result["training_annotation"] = dict(
                ref=ref + SUFFIX, **CORRECTIONS[ref]._asdict(), reason="instruction_goal_conflict"
            )
        if scenes:
            result["scenes"] = list(environments(ref))
        return result
    if scenes:
        raise ValueError("--scenes needs --task")
    if environment:
        return [dict(task=ref, **admission(ref)) for ref in references(environment)]
    return summary()


def _build():
    parser = argparse.ArgumentParser(
        prog="alpha-gym-rua", description="Generate verified RUA trajectories in simulation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    multi = commands.add_parser("campaign", help="Run resumable batches across isolated simulators")
    multi.add_argument("config", type=Path, help="Campaign manifest with task, profile and batch size")
    multi.add_argument("--root", type=Path, required=True)
    multi.add_argument("--batches", type=int, default=1)
    multi.add_argument("--start-batch", type=int, default=0)
    multi.add_argument(
        "--min-pairs",
        type=int,
        help="Stop each job at this many successful pairs in the interval. --batches remains a hard limit.",
    )
    multi.add_argument(
        "--reserve-gib", type=int, default=4, help="Free GiB to protect during acquisition and export"
    )
    multi.add_argument("--launcher", type=Path, default=os.environ.get("ALPHA_GYM_RUA_LAUNCHER"))
    multi.add_argument(
        "--check", action="store_true", help="Validate range and configuration without running simulation"
    )
    scale = commands.add_parser("scale", help="Compare two sealed service and parent production reports")
    scale.add_argument("baseline", type=Path)
    scale.add_argument("extended", type=Path)
    catalog = commands.add_parser("catalog", help="Inspect pinned goals and candidate methods on the host")
    select = catalog.add_mutually_exclusive_group()
    select.add_argument("--task")
    select.add_argument("--environment")
    catalog.add_argument("--scenes", action="store_true")
    coverage = commands.add_parser("coverage", help="Separate controller bindings from verified paired runs")
    coverage.add_argument("--report", dest="reports", action="append", type=Path, default=[])
    coverage.add_argument("--environment")
    coverage.add_argument("--details", action="store_true", help="Include one row per upstream task")
    schedule = commands.add_parser("schedule", help="Generate campaign files and an exclusion ledger")
    schedule.add_argument("--output", required=True, type=Path, help="New directory for the plans")
    schedule.add_argument(
        "--environment", dest="environments", action="append", help="Repeat to combine benchmarks"
    )
    schedule.add_argument(
        "--task", dest="tasks", action="append", help="Restrict to exact training references"
    )
    schedule.add_argument(
        "--profile",
        choices=[*PROFILES, "both"],
        default="robot_rgbd",
        help="With both, schedule every supported profile and record unavailable ones",
    )
    schedule.add_argument(
        "--extensions",
        action="store_true",
        help="Also include long tasks and corrected training instructions",
    )
    schedule.add_argument("--tasks-per-plan", type=int, default=8)
    schedule.add_argument("--first-slot", type=int, default=0)
    schedule.add_argument("--batch-size", type=int, default=4)
    schedule.add_argument("--workers", type=int, default=1)
    schedule.add_argument("--teacher-attempts", type=int, choices=range(1, 4), default=3)
    schedule.add_argument("--managed", type=Path, help="Managed simulator profile for BEHAVIOR only")
    collect = commands.add_parser(
        "collect", help="Run selected plans, assemble complete jobs and verify every pair"
    )
    collect.add_argument("schedule", type=Path, help="Original schedule.json")
    collect.add_argument("--root", required=True, type=Path, help="Private collection directory")
    collect.add_argument("--first-plan", type=int, default=0, help="Zero-based plan index")
    collect.add_argument("--plans", type=int, default=1, help="Number of consecutive plans")
    collect.add_argument("--start-batch", type=int, default=0)
    collect.add_argument("--batches", type=int, default=1)
    collect.add_argument("--min-pairs", type=int, help="Optional target per job within this batch range")
    collect.add_argument("--reserve-gib", type=int, default=4)
    collect.add_argument("--launcher", type=Path, default=os.environ.get("ALPHA_GYM_RUA_LAUNCHER"))
    collect.add_argument(
        "--check", action="store_true", help="Preflight all selected plans without collecting"
    )
    pilot = commands.add_parser("pilot", help="Test a development reset without retaining trajectory files")
    pilot.add_argument("task")
    pilot.add_argument("--root", type=Path, required=True, help="Private scratch directory")
    pilot.add_argument("--ordinal", type=int, choices=range(4), default=3)
    pilot.add_argument(
        "--profile", choices=sorted(PROFILES), help="Default is every supported sensor profile"
    )
    pilot.add_argument("--teacher-attempts", type=int, choices=range(1, 4), default=1)
    pilot.add_argument("--reserve-gib", type=int, default=4)
    for name, help_text in (
        ("prepare", "Screen and freeze a public program"),
        ("run", "Prepare, collect both tracks and export a local training shard"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("task", help="Training reference such as libero_classic/libero_goal/0")
        cmd.add_argument(
            "--root",
            required=True,
            type=Path,
            help="Private run root. Learners use the returned training path only",
        )
        cmd.add_argument("--profile", choices=sorted(PROFILES), default="robot_rgbd")
        cmd.add_argument("--reserve-gib", type=int, default=4, help="Free GiB to protect while writing")
        cmd.add_argument("--bundle", type=Path, help="Reuse an existing v2 bundle and its screening receipts")
        cmd.add_argument("--workers", type=int, default=1)
        cmd.add_argument("--branches", type=int, default=2, help="Program candidates to screen, 1–8")
        cmd.add_argument(
            "--teacher-attempts", type=int, dest="k", default=1, help="Independent geometric refinements, 1–3"
        )
        cmd.add_argument("--managed", type=Path, help="Managed simulator profile for BEHAVIOR")
    cmd.add_argument("--start", type=int, default=0)
    cmd.add_argument("--count", type=int, default=8, help="Number of independent slots, including failures")
    cmd.add_argument("--shard", default="0/1", help="Zero-based partition i/n of this range")
    cmd.add_argument(
        "--retries", type=int, default=1, help="Fresh-reset retries for infrastructure interruptions, 0–3"
    )
    cmd.add_argument("--raw-only", action="store_true", help="Skip the local training export")
    pack = commands.add_parser("export", help="Build a training set from sealed raw production roots")
    pack.add_argument("roots", type=Path, nargs="+")
    pack.add_argument("--output", required=True, type=Path)
    pack.add_argument("--reserve-gib", type=int, default=4)
    pack.add_argument("--profile", choices=sorted(PROFILES), default="robot_rgbd")
    pack.add_argument("--publish", action="store_true", help="Require independent research release evidence")
    pack.add_argument("--teacher", type=Path, action="append", dest="teachers", default=[])
    pack.add_argument("--evidence", type=Path, action="append", default=[])
    pack.add_argument("--block", type=int, default=16)
    combine = commands.add_parser("assemble", help="Verify acquisitions and build isolated training mounts")
    combine.add_argument("reports", nargs="+", type=Path, help="Original job or campaign reports")
    combine.add_argument("--output", required=True, type=Path)
    combine.add_argument("--reserve-gib", type=int, default=4)
    combine.add_argument("--pairs-only", action="store_true", help="Keep only scenes solved by both policies")
    merge = commands.add_parser("merge", help="Consolidate trusted paired corpora and verify every episode")
    merge.add_argument("inputs", nargs="+", type=Path, help="Corpora assembled with --pairs-only")
    merge.add_argument("--output", required=True, type=Path)
    merge.add_argument("--reserve-gib", type=int, default=4)
    merge.add_argument(
        "--compact", action="store_true", help="Losslessly upgrade earlier .rua and .jsonl.gz pairs"
    )
    merge.add_argument(
        "--one-per-task",
        action="store_true",
        help="Curate one verified pair per task, preferring RGB-D then input order. Keep sources intact.",
    )
    check = commands.add_parser("verify-corpus", help="Check public archives, private actions and pair links")
    check.add_argument("root", type=Path)
    check.add_argument(
        "--against", type=Path, action="append", help="Compare pairs to a source report. Repeat per report"
    )
    verify = commands.add_parser("verify", help="Check every index, observation, action and checksum")
    verify.add_argument("root", type=Path)
    verify.add_argument("--require-published", action="store_true")
    inspect = commands.add_parser("inspect", help="Follow a public decision to its actual controller steps")
    inspect.add_argument("root", type=Path)
    inspect.add_argument("--episode", type=int, default=0)
    inspect.add_argument("--decision", type=int, default=0)
    rigo = commands.add_parser("rigo", help="Export one-tool demonstrations for alpha_agent Rigo SFT")
    rigo.add_argument("root", type=Path)
    rigo.add_argument("--output", type=Path, required=True)
    rigo.add_argument("--reserve-gib", type=int, default=4)
    rigo.add_argument("--require-published", action="store_true")
    return parser


def entrypoint():
    return main(standalone=True)


def main(argv=None, *, standalone=False):
    args = vars(_build().parse_args(argv))
    command = args.pop("command")
    try:
        budget = (
            collection_budget(args.get("output") or args.get("root"), args.pop("reserve_gib"))
            if command not in {"campaign", "collect"} and "reserve_gib" in args
            else nullcontext()
        )
        with _logs(standalone=standalone) as output, budget:
            if command == "run":
                result = _run(args)
            elif command == "pilot":
                from .pilot import pilot

                result = pilot(**args)
            elif command == "campaign":
                from .campaign import campaign

                result = campaign(**args)
            elif command == "schedule":
                from .schedule import schedule

                result = schedule(**args)
            elif command == "collect":
                from .collection import collect

                result = collect(**args)
            elif command == "prepare":
                result = _prepare(args)
            elif command == "scale":
                from .scaling import compare

                result = compare(**args)
            elif command == "catalog":
                result = _catalog(**args)
            elif command == "coverage":
                from .coverage import coverage

                result = coverage(**args)
            elif command == "export":
                result = export_dataset(**args)
            elif command == "assemble":
                from .corpus import assemble

                result = assemble(**args)
            elif command == "merge":
                from .merge import merge

                result = merge(**args)
            elif command == "verify-corpus" and args.get("against"):
                from .roundtrip import check

                result = check(args["root"], args["against"])
            elif command == "verify-corpus":
                from .corpus import verify_corpus

                result = verify_corpus(args["root"])
            elif command == "inspect":
                from .inspection import inspect_sample

                result = inspect_sample(**args)
            elif command == "rigo":
                from .rigo import export_rigo

                result = export_rigo(**args)
            else:
                result = Dataset(**args).verify()
            print(encode(result), file=output)
        if command == "schedule" and not result["jobs"]:
            return 4
        if command == "collect" and not args["check"]:
            if result["failed_jobs"]:
                return 3
            if result["below_target"]:
                return 4
        if command == "campaign" and not args["check"]:
            if result["failed"]:
                return 3
            if result["shortfalls"] or (
                args["min_pairs"] is None and any(entry["code"] for entry in result["jobs"])
            ):
                return 4
        if command == "run":
            metrics = result["metrics"]
            if metrics["infrastructure"]:
                return 3
            if not metrics["paired_success"]:
                return 4
        return 0
    except (ValueError, TypeError, KeyError, RuntimeError, OSError, ImportError) as exc:
        print(encode(dict(error=type(exc).__name__, detail=str(exc))), file=sys.stderr)
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            return CAPACITY_EXIT
        return 2
