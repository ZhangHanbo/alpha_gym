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
from .datasets.verify import verify
from .evaluation.report import discover, report
from .execution.host import attempt
from .harness.contracts import PROFILES
from .harness.registry import CATALOG, registry
from .planning.backtracking import search
from .util import encode, read, write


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
            from .util import digest

            locked = load_frozen(
                kwargs["lock"], int(row["id"].split("-")[0]), cached["profile"], transfer=kwargs["transfer"]
            )
            if cached.get("freeze_digest") != digest(locked):
                raise ValueError("Resume freeze mismatch")
        else:
            raise ValueError("Only frozen jobs may resume")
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
    data: object
    if command in ("collect", "search", "tools"):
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
            print(
                encode(
                    export(
                        paths,
                        args.output,
                        args.view,
                        args.profile,
                        diagnostic=args.diagnostic,
                        publish=args.publish,
                        teacher_roots=args.teachers,
                        evidence=discover(args.evidence),
                    )
                )
            )
            return 0
        if command == "report":
            if any(read(path / "metadata.json")["row"].get("task_ref") for path in paths):
                from .evaluation.metrics import measure

                data = measure(paths)
            else:
                data = report(paths, args.role, args.profile)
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
