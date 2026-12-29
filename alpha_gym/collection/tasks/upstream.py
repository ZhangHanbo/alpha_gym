"""Read-only upstream inventory. Membership never authorizes a simulator or training split."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from alpha_gym.benchmarks.robocasa365 import kitchen_pairs
from alpha_gym.catalog import rows as catalog

from ..util import rows
from .catalog import generate_tasks

DATA = Path(__file__).with_name("data") / "upstream.jsonl"
ENVIRONMENTS = ("libero_classic", "libero_pro", "robocasa365", "behavior_1k")


@lru_cache(maxsize=1)
def _index():
    records = {}
    for item in rows(DATA):
        ref = f"{item['environment']}/{item['task']}"
        if ref in records or item["environment"] not in ENVIRONMENTS:
            raise ValueError("Invalid or duplicate upstream task")
        records[ref] = item
    return records


@lru_cache(maxsize=1)
def _admission():
    native = {f"{env}/{t['id']}" for env in ENVIRONMENTS for t in catalog(env)}
    eligible = {
        t["id"] for env in ENVIRONMENTS for t in generate_tasks(env, "all") if t["origin"] == "native"
    }
    if not eligible <= native <= _index().keys():
        raise ValueError("Inconsistent upstream, native and training task sets")
    return native, eligible


def references(environment=None):
    if environment and environment not in ENVIRONMENTS:
        raise ValueError(f"Unknown benchmark {environment}")
    return tuple(k for k, v in _index().items() if not environment or v["environment"] == environment)


def definition(ref):
    if ref not in _index():
        raise ValueError(f"Unknown upstream task {ref!r}")
    return deepcopy(_index()[ref])


def environments(ref, split=None):
    """Iterate compatible scenes without allocating a kitchen cross-product across tasks."""
    item = definition(ref)
    if item["environment"] == "robocasa365":
        if split not in (None, "pretrain", "target"):
            raise ValueError("Expected pretrain or target kitchens")
        for track in [split] if split else ["pretrain", "target"]:
            for layout, style in kitchen_pairs(item["task"], track):
                yield dict(split=track, layout=layout, style=style, source="native_kitchen")
    elif item["environment"] == "behavior_1k":
        if split not in (None, "knowledge_base", "challenge"):
            raise ValueError("Expected knowledge_base or challenge")
        if split != "challenge":
            for scene in item["scenes"]:
                yield dict(scene=scene, source="knowledge_base")
        if split != "knowledge_base" and item["challenge_scene"]:
            yield dict(scene=item["challenge_scene"], source="challenge")
    else:
        if split:
            raise ValueError("LIBERO environments use a pinned BDDL definition")
        yield dict(scene=item["scenes"][0], source="bddl", sha256=item["sha256"])


def admission(ref):
    native, eligible = _admission()
    if ref not in _index():
        raise ValueError("Unknown upstream task")
    return dict(
        native=ref in native,
        training=ref in eligible,
        restriction=None
        if ref in eligible
        else "outside_training_split"
        if ref in native
        else "requires_general_behavior_runtime",
    )


def summary():
    native, eligible = _admission()
    output = {}
    for env in ENVIRONMENTS:
        refs = references(env)
        stats: dict[str, object] = dict(
            upstream=len(refs),
            native=len(native.intersection(refs)),
            training=len(eligible.intersection(refs)),
        )
        if env == "behavior_1k":
            places = Counter(s for ref in refs for s in _index()[ref]["scenes"])
            stats.update(
                scenes=len(places),
                matches=sum(places.values()),
                no_scene=[ref for ref in refs if not _index()[ref]["scenes"]],
                challenge_overrides=[
                    ref
                    for ref in refs
                    if _index()[ref]["challenge_scene"]
                    and _index()[ref]["challenge_scene"] not in _index()[ref]["scenes"]
                ],
            )
        if env == "robocasa365":
            stats["kitchens"] = {
                track: sum(len(kitchen_pairs(_index()[ref]["task"], track)) for ref in refs)
                for track in ("pretrain", "target")
            }
        output[env] = stats
    return dict(upstream=len(_index()), native=len(native), training=len(eligible), environments=output)
