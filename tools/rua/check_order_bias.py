"""Measure how predictable long-task root calls are from turn number alone.

Run on a trusted host with a paired corpus. This is a label diagnostic, never
an execution policy. Task and profile define a stratum. Reset IDs only define
the held-out folds. Neither observations nor results nor other strata are
available to the predictor. A prior status is used only for reporting slices.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from alpha_gym.data_engine.rua.dataset import Dataset
from alpha_gym.data_engine.util import digest, encode, read, write

from .check_horizon import EXTENSIONS


@dataclass(frozen=True)
class Request:
    tool: str
    arguments: str
    after_non_success: bool


def _requests(ep):
    result: list[Request] = []
    previous_ok = True
    for c in ep.tool_calls(include_results=True):
        if c["parent_call_id"] is not None:
            continue
        if c["caller"] != "agent" or c["decision_id"] != len(result):
            raise ValueError("Requires one issued agent request per decision")
        result.append(Request(c["tool"], encode(c["arguments"]), not previous_ok))
        previous_ok = c["outcome"]["result"]["status"] == "success"
    if not result or len(result) != ep.decision_count:
        raise ValueError("Missing agent request")
    return tuple(result)


def _unique_mode(counts, held_out):
    """Each episode has a distinct initial state within this task and profile."""
    training = counts.copy()
    training[held_out] -= 1
    if training.total() < 2:
        return None
    ranked = training.most_common(2)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def _empty():
    return dict(turns=0, tool_matches=0, tool_abstentions=0, exact_matches=0, exact_abstentions=0)


def _score(episodes):
    names: dict[int, Counter] = defaultdict(Counter)
    requests: dict[int, Counter] = defaultdict(Counter)
    for seq in episodes:
        for i, r in enumerate(seq):
            names[i][r.tool] += 1
            requests[i][r.tool, r.arguments] += 1
    total, feedback = _empty(), _empty()
    for seq in episodes:
        for i, r in enumerate(seq):
            predicted_tool = _unique_mode(names[i], r.tool)
            target = (r.tool, r.arguments)
            predicted_request = _unique_mode(requests[i], target)
            for group in (total, feedback) if r.after_non_success else (total,):
                group["turns"] += 1
                group["tool_matches"] += predicted_tool == r.tool
                group["tool_abstentions"] += predicted_tool is None
                group["exact_matches"] += predicted_request == target
                group["exact_abstentions"] += predicted_request is None
    return dict(episodes=len(episodes), all_turns=total, after_non_success=feedback)


def _manifest(folder, expected=None):
    body = read(folder / "manifest.json")
    source = body.pop("sha256")
    if source != digest(body) or (expected is not None and source != expected):
        raise ValueError("Changed manifest")
    return body, source


def _strata(root, group, meta):
    private, _ = _manifest(root / "private" / group, meta["teachers"]["sha256"])
    public = Dataset(root / "public" / group)
    if (
        private["public"] != public.digest
        or public.digest != meta["public"]["sha256"]
        or len(public) != meta["paired"]
        or sorted(r["public_episode"] for r in private["episodes"]) != list(range(len(public)))
    ):
        raise ValueError("Mismatched public and private indices")
    resets = set()
    samples: dict[str, list] = defaultdict(list)
    for row in private["episodes"]:
        key = row["task"], row["reset"]
        if row["task"] not in EXTENSIONS or not row["reset"] or key in resets:
            raise ValueError("Expected distinct resets for each long task and profile")
        resets.add(key)
        with public.open(row["public_episode"]) as ep:
            samples[row["task"]].append(_requests(ep))
    if sum(len(s) for group_rows in samples.values() for s in group_rows) != meta["public"]["decisions"]:
        raise ValueError("Unmatched decision count")
    return {f"{public.profile}/{task}": _score(seq) for task, seq in samples.items()}


def audit(root):
    data, source = _manifest(root)
    if not data["pairs_only"]:
        raise ValueError("Use a paired-only long-task corpus")
    strata: dict[str, dict] = {}
    for group, meta in sorted(data["groups"].items()):
        if not meta["paired"]:
            continue
        if group not in {
            f"{p}/{r}" for p in ("benchmark_rgb", "robot_rgbd") for r in ("libero", "robocasa365")
        }:
            raise ValueError("Unexpected sensor or robot")
        part = _strata(root, group, meta)
        if part.keys() & strata.keys():
            raise ValueError("Duplicate task and profile")
        strata.update(part)
    if not strata:
        raise ValueError("No paired long tasks")
    overall = {}
    for view in ("all_turns", "after_non_success"):
        overall[view] = {k: sum(s[view][k] for s in strata.values()) for k in _empty()}
    body = dict(
        schema="alpha_gym.rua.request_by_ordinal/v1",
        corpus=source,
        by_task=strata,
        min_other_resets=2,
        ties="abstain",
        overall=overall,
    )
    return dict(**body, sha256=digest(body))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    if args.output.is_symlink() or args.output.resolve().is_relative_to(args.corpus.resolve()):
        raise ValueError("Store this report outside the corpus")
    if not args.verify_only and args.output.exists():
        raise FileExistsError("Use --verify-only to check an existing report")
    result = audit(args.corpus)
    if args.verify_only:
        if result != read(args.output):
            raise ValueError("Order report changed")
    else:
        write(args.output, result)
    print(encode(result["overall"]))


if __name__ == "__main__":
    main()
