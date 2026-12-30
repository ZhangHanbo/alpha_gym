"""Materialize disjoint, public-only training and validation views on the trusted host.

Input is a verified pairs-only corpus. Splitting does not certify quality.
Choose the screened corpus for long jobs. Never mount the private index or
a common parent of the training and validation directories for a learner.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

from alpha_gym.data_engine.recording.space import check_space, collection_budget
from alpha_gym.data_engine.rua.corpus import _metadata, _staging
from alpha_gym.data_engine.rua.dataset import DATASET, Dataset
from alpha_gym.data_engine.rua.merge import _transfer
from alpha_gym.data_engine.util import digest, encode, read, write

from .index_pairs import index_pairs


def _assign(index):
    """The same reset stays on one side across profiles, versions and incremental shards."""
    by_group: defaultdict[str, dict[int, str]] = defaultdict(dict)
    folds: dict[str, dict[str, list[dict]]] = {"train": {}, "validation": {}}
    for reset, entries in sorted(index["splits"].items()):
        if len(reset) != 64 or any(c not in "0123456789abcdef" for c in reset):
            raise ValueError("Expected a reset fingerprint")
        fold = "validation" if int(reset, 16) % 5 == 0 else "train"
        folds[fold][reset] = entries
        for item in entries:
            group = by_group[item["group"]]
            i = item["public"]
            if type(i) is not int or i < 0 or i in group:
                raise ValueError("Missing or reused public episode")
            group[i] = fold
    if sum(map(len, by_group.values())) != index["pairs"]:
        raise ValueError("Incomplete split")
    return by_group, folds


def _view(source, target, indices, *, verify_only):
    """Keep byte-identical archives and rebase only the episode filenames."""
    if source.published:
        raise ValueError("Do not use published data as a training source")
    if not verify_only:
        target.mkdir(parents=True)
    entries: list[dict] = []
    for i in indices:
        entry = source._items[i]
        name = f"episode-{len(entries):09d}.rua"
        if not verify_only:
            _transfer(source.root / entry["file"], target / name)
        entries.append(dict(entry, file=name))
    manifest = dict(schema=DATASET, profile=source.profile, published=False, episodes=entries)
    if not verify_only:
        write(target / "manifest.json", dict(**manifest, sha256=digest(manifest)))
    view = Dataset(target)
    if view.digest != digest(manifest):
        raise ValueError("Split does not match source archives")
    for i in range(len(view)):
        with view.open(i):
            # Source was decoded by index_pairs. Dataset.open verifies the copy by hash.
            pass
    return view.summary()


def _check_contents(root, expected):
    """Reject extra private files, aliases and unassigned groups in either public mount."""
    paths = {root / name for name in expected}
    dirs = {parent for path in paths for parent in path.relative_to(root).parents if parent != Path(".")}
    allowed = paths | {root / p for p in dirs}
    if (
        root.is_symlink()
        or set(root.rglob("*")) != allowed
        or any(p.is_symlink() for p in allowed)
        or any(not p.is_file() or p.stat().st_nlink != 1 for p in paths)
    ):
        raise ValueError("Unexpected split contents")


def _produce(source, dest, index, *, verify_only):
    metadata = _metadata(source)
    if digest(metadata) != index["corpus"]:
        raise ValueError("Source corpus changed after indexing")
    groups, folds = _assign(index)
    counts = {
        fold: dict(resets=len(members), episodes=0, unique_teachers=0) for fold, members in folds.items()
    }
    for fold, members in folds.items():
        counts[fold]["unique_teachers"] = sum(
            row["use_teacher_once"] for items in members.values() for row in items
        )
    public = dest / "public"
    if verify_only and (public.is_symlink() or any(p.is_symlink() for p in public.rglob("*"))):
        raise ValueError("Indirect training split")
    expected = set()
    views = {}
    for group, assignments in sorted(groups.items()):
        original = Dataset(source / "public" / group)
        if original.summary() != metadata["groups"][group]["public"]:
            raise ValueError("Source group changed after indexing")
        if set(assignments) != set(range(len(original))):
            raise ValueError("Split does not cover every public episode")
        for fold in folds:
            indices = [i for i in range(len(original)) if assignments[i] == fold]
            if not indices:
                continue
            folder = Path(fold) / group
            summary = _view(original, public / folder, indices, verify_only=verify_only)
            views[str(folder)] = dict(source_indices=indices, **summary)
            counts[fold]["episodes"] += len(indices)
            expected.add(folder / "manifest.json")
            expected.update(folder / f"episode-{n:09d}.rua" for n in range(len(indices)))
    _check_contents(public, expected)
    result = dict(
        schema="alpha_gym.rua.reset_split/v1",
        index=index["sha256"],
        rule="validation if int(reset, 16) % 5 == 0 else train",
        counts=counts,
        folds=folds,
        views=views,
    )
    path = dest / "private" / "partitions.json"
    receipt = dict(**result, sha256=digest(result))
    if verify_only:
        if path.parent.is_symlink() or path.is_symlink() or read(path) != receipt:
            raise ValueError("Split receipt changed")
    else:
        write(path, receipt)
        check_space(dest)
    return receipt


def partition(source, output, *, verify_only=False, reserve_gib=4):
    source, output = Path(source), Path(output)
    a, b = source.resolve(strict=True), output.resolve()
    if source.is_symlink() or output.is_symlink() or a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError("Keep public splits separate from the source corpus")
    if not verify_only and b.exists():
        raise FileExistsError(output)
    if verify_only and not b.is_dir():
        raise FileNotFoundError(output)
    budget = nullcontext() if verify_only else collection_budget(b, reserve_gib)
    with budget:
        index = index_pairs(a)
        with nullcontext(b) if verify_only else _staging(b) as target:
            return _produce(a, target, index, verify_only=verify_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve-gib", type=int, default=os.environ.get("ALPHA_GYM_RUA_RESERVE_GIB", "4"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = partition(args.corpus, args.output, verify_only=args.verify_only, reserve_gib=args.reserve_gib)
    print(encode({k: result[k] for k in ("counts", "sha256")}))


if __name__ == "__main__":
    main()
