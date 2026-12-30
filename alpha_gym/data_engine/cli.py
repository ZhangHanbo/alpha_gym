"""Run under the Python interpreter for the target simulator. No simulator for offline jobs."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from alpha_gym.simulations.pool.threads import configure_worker

from .cases import PILOTS, ROLES, build_manifest
from .datasets.export import VIEWS, export
from .datasets.verify import TRACE_PHASE_ROLES, verify
from .evaluation.report import discover, report
from .execution.host import attempt
from .harness.contracts import PROFILES
from .harness.registry import CATALOG, registry
from .planning.backtracking import search
from .util import digest, encode, read, write


def parser():
    cli = argparse.ArgumentParser(
        prog="alpha-gym-data",
        epilog=(
            "Use generate, qualify, teacher, search --config, freeze, collect --config, "
            "metrics, compare, readiness, failures, derive, generate-pairs, compare-programs "
            "or audit-decisions. See COMMAND --help."
        ),
    )
    modes = cli.add_subparsers(dest="command", required=True)
    reset = modes.add_parser("audit-resets")
    reset.add_argument("--task", type=int, choices=range(len(PILOTS)), required=True)
    reset.add_argument("--output", type=Path, required=True)
    reset.add_argument("--managed")
    reset.add_argument("--production-count", type=int, help="Also audit pilot and first N production resets")
    for name in ("cohort", "bundle", "verify-bundle", "utility", "study-plan", "study-score", "replay-audit"):
        p = modes.add_parser(name)
        if name == "cohort":
            p.add_argument("roots", type=Path, nargs="+")
            p.add_argument("--tasks", nargs="+", type=int, required=True)
            p.add_argument("--production-count", type=int, required=True)
            p.add_argument("--collect-count", type=int)
            p.add_argument("--freezes", type=Path, nargs="+", default=[])
            p.add_argument("--ancestor", nargs=2, action="append", default=[], metavar=("PATH", "PIN"))
        if name == "bundle":
            p.add_argument("roots", type=Path, nargs="+")
            p.add_argument("--replays", nargs="+", type=Path, required=True)
            p.add_argument("--within-layout", action="store_true", help="Allow restricted feasibility data")
        if name in ("bundle", "study-plan", "study-score"):
            p.add_argument("--cohort", type=Path, required=True)
        if name in ("verify-bundle", "utility", "study-plan", "study-score"):
            p.add_argument("--release", type=Path, required=True, help="Paired learner directory")
        if name == "study-plan":
            p.add_argument("--protocol", type=Path, required=True)
        if name == "study-score":
            p.add_argument("--plan", type=Path, required=True)
            p.add_argument("--adjudications-digest", required=True)
            p.add_argument("--outcomes", type=Path, required=True)
        if name == "replay-audit":
            p.add_argument("episode", type=Path)
            p.add_argument("--check-rgb", action="store_true", help="Render each camera for exact comparison")
        if name in ("bundle", "verify-bundle", "utility", "study-score"):
            p.add_argument("--expected-digest", required=True)
        p.add_argument("--output", type=Path, required=name in ("cohort", "bundle", "study-plan"))
    for name in ("manifest", "tools", "search", "collect", "verify", "report", "export", "mine", "release"):
        p = modes.add_parser(name)
        if name in ("manifest", "report", "collect"):
            p.add_argument("--role", choices=(*ROLES, "production"), default="pilot")
        if name in ("search", "tools", "collect", "export", "report"):
            p.add_argument("--profile", choices=PROFILES, default="robot_rgbd")
        if name in ("search", "tools", "collect"):
            p.add_argument("--task", type=int, choices=range(len(PILOTS)), required=True)
            p.add_argument("--models", type=Path)
        if name in ("search", "collect"):
            p.add_argument("--managed", type=str)
            p.add_argument("--workers", type=int, default=1)
        if name == "tools":
            p.add_argument("--toolset", choices=("minimal", "atomic", "skills"), default="skills")
        if name == "search":
            p.add_argument("--branches", type=int, default=8)
        if name == "collect":
            p.add_argument("--shard", default="0/1")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--cohort", type=Path)
            p.add_argument("--expected-digest")
            p.add_argument(
                "--stress",
                choices=["sensor-outage"],
                help="Evaluate public sensor loss. Never export as training data.",
            )
            p.add_argument(
                "--transfer",
                action="store_true",
                help="Evaluate a frozen program on a different task. Never export these trials.",
            )
            mode = p.add_mutually_exclusive_group(required=True)
            mode.add_argument("--frozen", type=Path)
            mode.add_argument("--diagnostic", action="store_true")
            p.add_argument("--variant", type=int, default=0)
            p.add_argument("--qualification", action="store_true", help="Experimental, never trainable")
        if name in ("report", "verify", "export", "mine"):
            p.add_argument("roots", nargs="+", type=Path)
        if name == "report":
            p.add_argument("--phase", choices=sorted(TRACE_PHASE_ROLES))
        if name == "release":
            p.add_argument("snapshot", type=Path)
        if name in ("release", "mine"):
            p.add_argument("--batch", type=int, required=True)
        if name == "export":
            p.add_argument("--view", choices=VIEWS, required=True)
            kind = p.add_mutually_exclusive_group()
            kind.add_argument("--diagnostic", action="store_true")
            kind.add_argument("--publish", action="store_true", help="Require per-program release evidence")
            p.add_argument("--teachers", type=Path, action="append", default=[])
            p.add_argument("--evidence", type=Path, action="append", default=[])
            p.add_argument(
                "--split-audits", type=Path, nargs="+", help="Private reset roots for strict export"
            )
        if name != "verify":
            p.add_argument("--output", type=Path, required=name in ("export", "collect", "search"))
    return cli


def _collect(job):
    row, folder, kwargs, resume = job
    if folder.exists() and resume:
        cached = verify(folder)
        if cached["profile"] != kwargs["profile"] or read(folder / "metadata.json")["row"] != row:
            raise ValueError("Resume identity mismatch")
        expected_phase = (
            "stress"
            if kwargs["stress"]
            else (
                "transfer"
                if kwargs["transfer"]
                else ("test" if row["role"] == "research_test" else "collection")
            )
        )
        if cached["phase"] != expected_phase:
            raise ValueError("Resume phase mismatch")
        if kwargs["lock"]:
            from .planning.backtracking import load_frozen

            locked = load_frozen(
                kwargs["lock"], int(row["id"].split("-")[0]), cached["profile"], transfer=kwargs["transfer"]
            )
            if cached.get("freeze_digest") != digest(locked):
                raise ValueError("Resume freeze mismatch")
        else:
            raise ValueError("Only frozen jobs may resume")
        if kwargs.get("expected_reset") and cached["reset"] != kwargs["expected_reset"]:
            raise ValueError("Resume reset mismatch")
        return cached
    return attempt(row, folder, **kwargs)


def collect(args, options):
    shard, n = map(int, args.shard.split("/"))
    if not 0 <= shard < n or args.workers < 1 or (args.task == 9 and args.workers > 1):
        raise ValueError("Invalid shard or worker count")
    if (args.stress or args.transfer) and not args.frozen:
        raise ValueError("Evaluation requires a frozen program")
    if args.stress and (args.transfer or args.role != "pilot"):
        raise ValueError("Use the pilot split for the sensor stress test")
    if args.frozen and (args.qualification or args.variant):
        raise ValueError("Do not override a frozen program")
    batch = build_manifest(args.role)
    task = [r for r in batch["records"] if int(r["id"][:2]) == args.task]
    if args.cohort or args.expected_digest:
        from .datasets.cohort import checked
        from .planning.backtracking import load_frozen

        if not args.cohort or not args.expected_digest or not args.frozen or args.role != "production":
            raise ValueError("Cohort collection requires frozen production and an independent pin")
        cohort = checked(read(args.cohort), args.expected_digest)
        lock = load_frozen(args.frozen, args.task, args.profile)
        if cohort["profile"] != args.profile or cohort["freezes"].get(str(args.task)) != digest(lock):
            raise ValueError("Unscheduled freeze or profile")
        scheduled = set(cohort["scheduled"])
        task = [r for r in task if r["id"] in scheduled]
        if not task or any(digest(r) != cohort["inventory"][r["id"]]["assignment"] for r in task):
            raise ValueError("Changed collection schedule")
        batch = dict(batch, records=task, sha256=digest(task), cohort_digest=args.expected_digest)
    opts = dict(
        **options,
        managed=args.managed,
        qualification=args.qualification,
        lock=args.frozen,
        transfer=args.transfer,
        stress=args.stress,
        variant=args.variant,
        phase="diagnostic",
    )
    jobs = [(r, args.output / "episodes" / r["id"], opts, args.resume) for r in task[shard::n]]
    if not jobs:
        raise ValueError("No cases in shard")
    path = args.output / "splits" / (args.role + ".json")
    if path.exists() and read(path) != batch:
        raise ValueError("Manifest changed")
    write(path, batch)
    if args.cohort:
        jobs = [
            (r, folder, dict(kw, expected_reset=cohort["inventory"][r["id"]]["reset"]), resume)
            for r, folder, kw, resume in jobs
        ]
    if args.workers == 1:
        results = list(map(_collect, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
        ) as pool:
            results = list(pool.map(_collect, jobs))
    return [{k: v for k, v in r.items() if k != "checksums"} for r in results]


def main(argv=None):
    from . import commands

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and (argv[0] in commands.MODES or any(x.split("=")[0] == "--config" for x in argv)):
        return commands.main(argv)
    args = parser().parse_args(argv)
    command = args.command
    data: dict
    if command == "audit-resets":
        from .datasets.splits import reset_inventory

        print(
            encode(
                reset_inventory(args.task, args.output, args.managed, production_count=args.production_count)
            )
        )
        return 0
    if command == "cohort":
        from .datasets.cohort import cohort

        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        data = cohort(
            discover(args.roots, include_resets=True),
            args.tasks,
            args.production_count,
            collect_count=args.collect_count,
            freezes=args.freezes,
            ancestors=args.ancestor,
        )
        print(encode(dict(digest=data["digest"], scope=data["scope"], scheduled=len(data["scheduled"]))))
    elif command == "bundle":
        from .datasets.bundle import bundle

        summary = bundle(
            discover(args.roots),
            args.output,
            read(args.cohort),
            expected_digest=args.expected_digest,
            within_layout=args.within_layout,
            replays=args.replays,
        )
        print(encode(summary))
        return 0
    elif command == "verify-bundle":
        from .datasets.bundle import verify_bundle

        manifest = verify_bundle(args.release, expected_digest=args.expected_digest)
        data = {k: v for k, v in manifest.items() if k != "files"}
    elif command == "utility":
        from .evaluation.utility import utility

        data = utility(args.release, expected_digest=args.expected_digest)
    elif command == "study-plan":
        from .evaluation.paired import linked_schedule

        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(args.output)
        data = linked_schedule(read(args.protocol), read(args.cohort), args.release)
        print(encode(dict(digest=data["digest"], scheduled=len(data["slots"]))))
    elif command == "study-score":
        from .evaluation.paired import score_study

        data = score_study(
            read(args.plan),
            read(args.cohort),
            args.release,
            args.outcomes,
            expected_digest=args.expected_digest,
            adjudications_digest=args.adjudications_digest,
        )
    elif command == "replay-audit":
        from .evaluation.replay import replay_audit

        audit = replay_audit(args.episode, check_rgb=args.check_rgb)
        if args.output:
            write(args.output, audit)
        print(encode(audit))
        return int(not audit["matched"])
    elif command in ("collect", "search", "tools"):
        options = dict(profile=args.profile, models=read(args.models) if args.models else {})
        if command == "collect":
            results = collect(args, options)
            print(encode(results))
            return int(any(r["status"] == "error" for r in results))
        if command == "search":
            result = search(
                args.task,
                args.output,
                **options,
                managed=args.managed,
                budget=args.branches,
                workers=args.workers,
            )
            print(encode(result))
            return int(result["status"] != "frozen")
        from .harness.registry import layer

        specs = registry(PILOTS[args.task][0], toolset=args.toolset, **options)
        data = dict(
            tools=[dict(**asdict(v), layer=layer(v)) for v in specs.values()],
            unsupported=sorted(set(" ".join(CATALOG.values()).split()) - set(specs)),
        )
    elif command == "manifest":
        data = build_manifest(args.role)
    elif command == "release":
        from .evaluation.skills import release

        data = release(read(args.snapshot), args.batch)
    else:
        paths = discover(args.roots)
        if command == "verify":
            if not paths:
                raise ValueError("No episodes")
            for path in paths:
                verify(path)
            print(encode(dict(verified=len(paths))))
            return 0
        if command == "export":
            audits = discover(args.split_audits, include_resets=True) if args.split_audits else None
            summary = export(
                paths,
                args.output,
                args.view,
                args.profile,
                diagnostic=args.diagnostic,
                publish=args.publish,
                teacher_roots=args.teachers,
                evidence=discover(args.evidence),
                split_paths=audits,
            )
            print(encode(summary))
            return 0
        if command == "report":
            if any(read(path / "metadata.json")["row"].get("task_ref") for path in paths):
                from .evaluation.metrics import measure

                if args.phase:
                    paths = [p for p in paths if read(p / "metadata.json")["phase"] == args.phase]
                data = measure(paths)
            else:
                data = report(paths, args.role, args.profile, phase=args.phase)
        else:
            from .evaluation.skills import mine

            data = mine(paths, args.batch)
    if args.output:
        write(args.output, data)
    else:
        print(encode(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
