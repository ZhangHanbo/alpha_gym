"""Make a private split index without duplicating or deleting any paired episode.

Keep all members of a reset on the same side of a data split. Indexing preserves
every public view. Only byte-identical uncompressed teachers for the same task
and reset share a training example. Never mount this index for a public actor.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path

from alpha_gym.collection.rua.corpus import verify_corpus
from alpha_gym.collection.util import digest, encode, file_hash, read, write


def _unique(rows):
    by_reset: dict[str, list] = defaultdict(list)
    teachers: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (row["reset"], row["task"], row["content"])
        first = key not in teachers
        chosen = teachers.setdefault(key, row)
        if chosen["steps"] != row["steps"]:
            raise ValueError("Duplicate teacher length mismatch")
        by_reset[row["reset"]].append(
            dict(
                group=row["group"],
                public=row["public"],
                teacher=row["teacher"],
                use_teacher_once=first,
            )
        )
    if not teachers:
        raise ValueError("Empty paired dataset")
    return dict(
        pairs=sum(map(len, by_reset.values())),
        reset_groups=len(by_reset),
        unique_teachers=len(teachers),
        unique_teacher_steps=sum(row["steps"] for row in teachers.values()),
        splits=dict(by_reset),
        teachers=list(teachers.values()),
    )


def index_pairs(root):
    info = verify_corpus(root)
    if not info["pairs_only"]:
        raise ValueError("Use a paired-only corpus")
    rows = []
    for group, expected in sorted(info["groups"].items()):
        if not expected["paired"]:
            continue
        src = root / "private" / group
        manifest = read(src / "manifest.json")
        if (
            manifest.pop("sha256") != expected["teachers"]["sha256"]
            or digest(manifest) != expected["teachers"]["sha256"]
        ):
            raise ValueError("Teacher manifest changed")
        for teacher, item in enumerate(manifest["episodes"]):
            path = src / item["file"]
            checksum = hashlib.sha256()
            with gzip.open(path, "rb") as data:
                while chunk := data.read(1024 * 1024):
                    checksum.update(chunk)
            content = checksum.hexdigest()
            if file_hash(path) != item["sha256"]:
                raise ValueError("Teacher archive changed")
            rows.append(
                dict(
                    group=group,
                    teacher=teacher,
                    public=item["public_episode"],
                    task=item["task"],
                    reset=item["reset"],
                    steps=item["steps"],
                    content=content,
                )
            )
    body = dict(
        schema="alpha_gym.rua.pair_index/v1",
        corpus=digest({k: v for k, v in info.items() if k != "root"}),
        **_unique(rows),
    )
    return dict(**body, sha256=digest(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (
        args.output.resolve().is_relative_to(args.corpus.resolve())
        or args.output.exists()
        or args.output.is_symlink()
    ):
        raise ValueError("Choose a new private index path outside the corpus")
    index = index_pairs(args.corpus)
    write(args.output, index)
    print(encode({k: v for k, v in index.items() if k not in ("teachers", "splits")}))


if __name__ == "__main__":
    main()
