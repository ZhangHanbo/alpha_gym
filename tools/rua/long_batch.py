"""Collect and verify a fixed cohort of long tasks and their original controls.

Use python -m tools.rua.long_batch from the repo. Keep the output private.
Repeat the same invocation to resume. Exit 3 means a completed cohort has
exclusions. Only the strict public groups are eligible for learner access.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext
from pathlib import Path


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--installation", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--first-slot", type=int, required=True)
    cli.add_argument("--family", choices=("libero", "robocasa", "both"), default="both")
    cli.add_argument("--profile", choices=("benchmark_rgb", "robot_rgbd", "both"), default="both")
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--batches", type=int, default=1)
    cli.add_argument(
        "--screen-contacts",
        action="store_true",
        help="Exclude RoboCasa pairs with recorded contact against the board or other scene bodies",
    )
    cli.add_argument(
        "--reserve-gib",
        type=int,
        default=os.environ.get("ALPHA_GYM_RUA_RESERVE_GIB", "4"),
        help="Free-space floor for workers and staging, defaults to ALPHA_GYM_RUA_RESERVE_GIB or 4",
    )
    cli.add_argument(
        "--collection",
        type=Path,
        action="append",
        default=[],
        help="Use completed collections instead of dispatching. Repeat for separate jobs.",
    )
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Pin the request and check plans without rollout")
    modes.add_argument("--verify-only", action="store_true", help="Recheck existing evidence without rollout")
    args = cli.parse_args(argv)
    if args.screen_contacts and args.family == "libero":
        cli.error("Contact screening requires a RoboCasa cohort")
    if (
        min(args.batch_size, args.batches) < 1
        or args.reserve_gib < 0
        or args.first_slot < 0
        or args.first_slot + args.batch_size * args.batches > 100_000_000
    ):
        cli.error("Invalid cohort or reserve")
    return args


def _store(path, document, verify_only):
    from alpha_gym.data_engine.util import read, write

    if path.is_symlink():
        raise ValueError(f"Unexpected symlink at {path}")
    if verify_only or path.exists():
        if read(path) != document:
            raise ValueError(f"Changed cohort or evidence at {path}")
    else:
        write(path, document)


def _collect(args, prefix, root, tasks, profiles):
    from alpha_gym.data_engine.rua.collection import collect
    from alpha_gym.data_engine.rua.schedule import schedule
    from alpha_gym.data_engine.util import read

    plans = root / "plans"
    if not plans.exists():
        if args.verify_only:
            raise ValueError("Missing plans")
        schedule(
            plans,
            tasks=tasks,
            profile=args.profile,
            extensions=True,
            tasks_per_plan=1,
            first_slot=args.first_slot,
            batch_size=args.batch_size,
        )
    ledger = plans / "schedule.json"
    expected = {(task, profile) for task in tasks for profile in profiles}
    # The collector also validates the full schedule digest and installed ABI.
    jobs = [job for path in sorted(plans.glob("campaign-*.json")) for job in read(path)["jobs"]]
    if (
        len(jobs) != len(expected)
        or {(j["task"], j["profile"]) for j in jobs} != expected
        or any(
            j["first_slot"] != args.first_slot or j["batch_size"] != args.batch_size or j["workers"] != 1
            for j in jobs
        )
    ):
        raise ValueError("Schedule does not match the requested tasks, slots and profiles")
    source = root / "collection"
    run = dict(
        schedule=ledger,
        root=source,
        launcher=prefix / "rua",
        plans=len(tasks),
        batches=args.batches,
        reserve_gib=args.reserve_gib,
    )
    preflight = collect(**run, check=True)
    if not args.verify_only:
        if not preflight["above_reserve"]:
            raise OSError("Insufficient space above requested reserve")
        if not args.check:
            completed = collect(**run)
            if completed["failed_jobs"] or completed["omitted_failed_slots"] or completed["not_dispatched"]:
                raise RuntimeError("Incomplete collection. Inspect the worker receipts before resuming")
    # A verify-only run must also reject a different plan or deployment.
    if not args.check:
        frozen = read(source / "collection.json")
        if any(frozen[k] != preflight[k] for k in ("wheel", "schedule")):
            raise ValueError("Collection does not correspond to its plans")
    return [source]


def _select(args, root, prefix, audit, proof):
    """Record a failed cohort without ever mounting an empty or stale corpus."""
    from alpha_gym.data_engine.util import digest, file_hash

    from . import check_replay, select_long

    replay, strict = root / "replay", root / "strict"
    paired = sum(g["extended"]["rates"]["paired"]["count"] for g in proof["groups"].values())
    if paired:
        native = check_replay.check(
            audit, prefix, replay, verify_only=args.verify_only or (replay / audit.name).exists()
        )
        if native["pairs"] != paired:
            raise ValueError("Incomplete native replay")
    else:
        if replay.exists():
            raise ValueError("Unexpected replay for an unpaired cohort")
        native = dict(pairs=0, states=0, records=[])
    decisions = select_long._decide(proof, native)
    contacts = None
    if args.screen_contacts:
        from . import check_contacts

        contacts = root / "contacts.json"
        if not args.verify_only and not contacts.exists():
            _store(contacts, check_contacts.audit(audit, prefix), False)
        select_long._contact_filter(proof, audit, contacts, decisions)
    exclusions = root / "exclusions.json"
    if any(item["admitted"] for item in decisions.values()):
        if exclusions.exists():
            raise ValueError("Unexpected empty selection")
        selection = select_long.select(
            audit, replay, prefix, strict, verify_only=args.verify_only or strict.exists(), contacts=contacts
        )
    else:
        if strict.exists():
            raise ValueError("Unexpected training data for an empty selection")
        data = dict(
            schema="alpha_gym.rua.long_exclusions/v1",
            audit=file_hash(audit),
            replay=digest(native) if paired else None,
            attempts=len(decisions),
            paired=paired,
            selected=0,
            decisions=list(decisions.values()),
        )
        if contacts is not None:
            data["contact_report"] = file_hash(contacts)
        selection = dict(**data, sha256=digest(data))
        _store(exclusions, selection, args.verify_only)
    return native, selection


def _release(args, root, prefix, collections, request):
    from alpha_gym.data_engine.util import digest

    from . import check_horizon, check_order_bias, index_pairs

    proof = check_horizon.audit(
        collections, prefix, args.first_slot, request["count"], request["extensions"], request["profiles"]
    )
    audit = root / "horizon.json"
    _store(audit, dict(**proof, sha256=digest(proof)), args.verify_only)
    native, selection = _select(args, root, prefix, audit, proof)
    strict = root / "strict"
    expected = request["long_attempts"]
    controls = sum(g["baseline"]["rates"]["paired"]["count"] for g in proof["groups"].values())
    if selection["attempts"] != expected or selection["paired"] != native["pairs"]:
        raise ValueError("Unmatched long cohort")
    allowed = selection["selected"]
    if allowed:
        corpus = strict / "corpus"
        _store(root / "private-index.json", index_pairs.index_pairs(corpus), args.verify_only)
        _store(root / "order-bias.json", check_order_bias.audit(corpus), args.verify_only)
    elif any((root / name).exists() for name in ("private-index.json", "order-bias.json")):
        raise ValueError("Unexpected training index for an empty selection")
    receipt = dict(
        request=digest(request),
        attempts=expected,
        controls_paired=controls,
        long_paired=native["pairs"],
        native_states=native["states"],
        eligible=allowed,
        selection=selection["sha256"],
        public=str(strict / "corpus/public") if allowed else None,
    )
    _store(root / "result.json", dict(**receipt, sha256=digest(receipt)), args.verify_only)
    return receipt


def run(args):
    from alpha_gym.data_engine.recording.space import collection_budget
    from alpha_gym.data_engine.rua.setup import exclusive
    from alpha_gym.data_engine.util import digest, read

    from . import check_horizon, check_replay

    prefix, cfg = check_replay.verified_installation(args.installation)
    root = args.output.resolve()
    inputs = [p.resolve(strict=True) for p in args.collection]
    if (
        len(inputs) != len(set(inputs))
        or args.output.is_symlink()
        or any(p.is_symlink() for p in args.collection)
        or any(root.is_relative_to(p) or p.is_relative_to(root) for p in (prefix, *inputs))
    ):
        raise ValueError("Keep output, installation and input collections separate")
    if args.verify_only and not (root / "result.json").is_file():
        raise ValueError("No completed batch to verify")
    if root.exists() and any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Unexpected symlink in batch directory")
    if not args.check and (root / "result.json").is_file():
        # A sealed batch is immutable. Repeating the command only verifies it,
        # even if some of its source collection was removed after release.
        args = argparse.Namespace(**{**vars(args), "verify_only": True})
    if (
        root.exists()
        and not (root / "request.json").is_file()
        and any(p.name != ".lock" for p in root.iterdir())
    ):
        raise ValueError("A new batch needs an empty directory")
    candidates = {"libero": check_horizon.SERVICE, "robocasa": check_horizon.RESTOCK}
    extensions = list(candidates.values()) if args.family == "both" else [candidates[args.family]]
    profiles = list(check_horizon.PROFILES) if args.profile == "both" else [args.profile]
    count = args.batches * args.batch_size
    request = dict(
        schema="alpha_gym.rua.long_batch/v1",
        wheel=cfg["wheel"],
        extensions=extensions,
        profiles=profiles,
        first_slot=args.first_slot,
        batch_size=args.batch_size,
        count=count,
        long_attempts=len(extensions) * len(profiles) * count,
        collections=sorted(map(str, inputs)),
    )
    if args.screen_contacts:
        request["screen_contacts"] = True
    budget = nullcontext() if args.verify_only else collection_budget(root, args.reserve_gib)
    with budget, exclusive(root / ".lock"):
        if inputs:
            if any(read(p / "collection.json")["wheel"] != cfg["wheel"] for p in inputs):
                raise ValueError("Input collections use a different wheel")
            if args.check:
                check_horizon.audit(inputs, prefix, args.first_slot, count, extensions, profiles)
        _store(root / "request.json", dict(**request, sha256=digest(request)), args.verify_only)
        if not inputs:
            tasks = [task for ext in extensions for task in (ext.partition("@")[0], ext)]
            inputs = _collect(args, prefix, root, tasks, profiles)
        if args.check:
            return dict(preflight=True, **request)
        return _release(args, root, prefix, inputs, request)


def main():
    args = arguments()
    prefix = args.installation.resolve(strict=True)
    sys.path.insert(0, str(prefix / "site"))
    import alpha_gym
    from alpha_gym.data_engine.util import encode

    if Path(alpha_gym.__file__).resolve() != prefix / "site/alpha_gym/__init__.py":
        raise ValueError("Run this command in a fresh interpreter using the installed collector")
    result = run(args)
    print(encode(result))
    if not args.check and not result["eligible"] == result["attempts"] == result["controls_paired"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
