"""One development failure per initial state. Retry, adjust and reobserve share a verified prefix."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from ..datasets.turns import aligned
from ..datasets.verify import verify
from ..failures import comparable, comparison
from ..intervention import intervene
from ..planning.conditional import repair
from ..util import read, write

STRATEGIES = ("retry", "adjust", "replan")


def respond(strategy, session):
    """Runs inside the public worker, with no branch metadata."""
    previous = session.history()[-1]

    def call(name, **args):
        return session.act([dict(tool=name, arguments=args)])[0]

    if previous["action"]["tool"] == "execute_trajectory":
        # A plan ID expires on the first tick. Retry reuses public parameters only.
        prior = session.history()[-2]["action"]
        if prior["tool"] != "plan_motion":
            raise ValueError("No public parameters to retry")
        if strategy == "retry":
            plan = session.act([prior])[0]
            if plan["status"] == "success":
                call("execute_trajectory", plan_id=plan["plan_id"])
        else:
            repair(call, session.observe, "placed", previous["receipt"], strategy)
    elif strategy == "retry":
        session.act([previous["action"]])
    else:
        repair(call, session.observe, "inside", previous["receipt"], strategy)
    session.finish()


def incident(folder):
    result = verify(folder)
    meta = read(folder / "metadata.json")
    if (
        not meta["row"].get("pair_id")
        or meta["row"]["case"]["env_id"] not in ("libero_classic", "dual_franka")
        or meta["phase"] not in ("search", "validation")
        or not result["public_only"]
        or (folder / "private/uncertain.json").exists()
    ):
        return None
    for turn, seq in aligned(folder / "public"):
        response = seq[-1]["receipt"]
        if (
            response.get("reason") == "tracking_error"
            and response["status"] == "failed"
            and turn["end_step"] > turn["observation_step"]
            and seq[-1]["action"]["tool"] in ("carry", "open", "execute_trajectory")
        ):
            return turn["decision_id"] + 1
    return None


def compare_branches(source, destination):
    decision = incident(source)
    if decision is None:
        return None
    branches = {}
    comparisons = {}
    for strategy in STRATEGIES:
        branch = destination / strategy
        try:
            if not branch.exists():
                intervene(source, decision, branch, partial(respond, strategy), max_decisions=6)
            result = verify(branch)
            link = read(branch / "private/branch.json")
            if (
                link["parent_digest"] != read(source / "result.json")["digest"]
                or link["decision"] != decision
                or not link["verified"]
            ):
                raise ValueError("Branch linked to a different failure")
            comparisons[strategy] = comparison(branch, result)
            branches[strategy] = dict(
                status=result["status"], steps=result["steps"], success=result["success"]
            )
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            branches[strategy] = dict(status="unverified", reason=str(e)[:200])
    alternatives = [
        s for s in STRATEGIES[1:] if comparable(comparisons.get("retry", ()), comparisons.get(s, ()))
    ]
    summary = dict(
        case=source.name,
        source=source.parent.name,
        decision=decision,
        branches=branches,
        matched=alternatives,
    )
    write(destination / "comparison.json", summary)
    return summary


def run(root, environment="libero_classic"):
    from ..tasks import generate_pairs

    env = root / environment
    results = []
    for row in generate_pairs()["records"]:
        if row["case"]["env_id"] != environment or row["role"] not in ("search", "validation"):
            continue
        base = env / row["role"]
        if not all((base / key / row["id"] / "result.json").exists() for key in ("D", "C", "A", "B0", "B1")):
            continue
        for arm in ("D", "C", "B0", "B1") if environment == "dual_franka" else ("D", "C", "A", "B0", "B1"):
            item = compare_branches(base / arm / row["id"], root / "branches" / row["id"])
            if item:
                print(item, flush=True)
                results.append(item)
                break
    write(root / "reports" / (environment + "-branches.json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--environment", choices=("dual_franka", "libero_classic"), default="libero_classic")
    run(**vars(parser.parse_args()))
