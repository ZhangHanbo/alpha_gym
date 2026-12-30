"""Consolidate trusted, already admitted pair corpora without replaying raw simulators.

Every input manifest and link is checked before use. Decode the resulting
copies in full, once, before renaming. Integrity checks do not authenticate
an untrusted producer or certify a benchmark score.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

from ..recording.records import read_records, write_records
from ..recording.space import check_space
from ..util import digest, file_hash, write
from .corpus import _finish, _metadata, _read_group, _staging, verify_corpus
from .dataset import DATASET, Dataset
from .private_store import TeacherDataset, _seal, teacher_name
from .reflink import _clone


def _transfer(source, destination):
    """Never share a writable inode with the input or follow an indirect file."""
    if source.is_symlink() or not source.is_file():
        raise ValueError("Expected a regular episode")
    check_space(destination.parent)
    if not _clone(source, destination):
        # Some filesystems create an empty target before rejecting FICLONE.
        destination.unlink(missing_ok=True)
        check_space(destination.parent, source.stat().st_size)
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024**2)
        destination.chmod(0o600)


def _collect(inputs, target, *, verify_all):
    groups = defaultdict(list)
    roots, manifests = set(), set()
    for path in inputs:
        root = Path(path).absolute()
        real = root.resolve(strict=True)
        if target.is_relative_to(real) or real.is_relative_to(target):
            raise ValueError("Keep merged data outside source corpora")
        manifest = _metadata(root)
        identity = digest(manifest)
        if real in roots or identity in manifests:
            raise ValueError("Duplicate input corpus")
        if not manifest["pairs_only"]:
            raise ValueError("Merge requires corpora assembled with --pairs-only")
        if verify_all:
            # A representative selection must never hide damaged skipped samples.
            verify_corpus(root)
        roots.add(real)
        manifests.add(identity)
        for name, group in manifest["groups"].items():
            public, teachers = _read_group(root, name, group, True)
            if public and public.published:
                raise ValueError("Cannot combine published datasets as training inputs")
            groups[name].append((group["attempts"], public, teachers))
    return groups


def _teacher(root, item, private, index, *, compact):
    legacy = item["file"].endswith(".gz")
    src = root / item["file"]
    dst = private / teacher_name(index, legacy=legacy and not compact)
    if compact and legacy:
        if src.is_symlink() or file_hash(src) != item["sha256"]:
            raise ValueError("Teacher checksum mismatch")
        with write_records(dst) as append:
            for row in read_records(src):
                append(row)
        dst.chmod(0o600)
        return dict(item, file=dst.name, sha256=file_hash(dst))
    _transfer(src, dst)
    return dict(item, file=dst.name)


def _public(dataset, old, pub, index, *, compact):
    entry = dataset._items[old]
    dst = pub / f"episode-{index:09d}.rua"
    if compact:
        with dataset.open(old) as episode:
            if episode.upgrade(dst):
                return dict(entry, file=dst.name, sha256=file_hash(dst), bytes=dst.stat().st_size)
    _transfer(dataset.root / entry["file"], dst)
    return dict(entry, file=dst.name)


def _group(staging, name, sources, *, selected, compact):
    profile = name.split("/")[0]
    pub, private = (staging / role / name for role in ("public", "private"))
    attempts = 0
    entries: list[dict] = []
    links: list[dict] = []
    scenes, contents = set(), set()
    for count, dataset, teachers in sources:
        attempts += count
        if dataset is None:
            continue
        keep = {}
        for item in teachers._items:
            if selected is not None:
                if item["task"] in selected:
                    continue
                selected.add(item["task"])
            scene = (item["task"], item["reset"])
            if scene in scenes:
                raise ValueError("Duplicate task and reset within an observation profile")
            scenes.add(scene)
            keep[item["public_episode"]] = item
        if not keep:
            continue
        pub.mkdir(parents=True, exist_ok=True)
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        indices = {old: len(entries) + i for i, old in enumerate(sorted(keep))}
        for old, item in keep.items():
            teacher = _teacher(teachers.root, item, private, len(links), compact=compact)
            links.append(dict(teacher, public_episode=indices[old]))
        for old in indices:
            entry = dataset._items[old]
            if entry["sha256"] in contents:
                raise ValueError("Duplicate public episode")
            contents.add(entry["sha256"])
            entries.append(_public(dataset, old, pub, len(entries), compact=compact))
    public_summary = teacher_summary = None
    if entries:
        check_space(staging)
        manifest = dict(schema=DATASET, profile=profile, published=False, episodes=entries)
        write(pub / "manifest.json", dict(**manifest, sha256=digest(manifest)))
        public = Dataset(pub)
        _seal(private, links, public)
        public_summary = public.summary()
        teacher_summary = TeacherDataset(private, public=pub).summary()
    return dict(attempts=attempts, paired=len(entries), public=public_summary, teachers=teacher_summary)


def merge(inputs, output, *, one_per_task=False, compact=False):
    """Keep input order. For examples prefer RGB-D, then the first verified pair per task."""
    target = Path(output).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    groups = _collect(inputs, target.resolve(), verify_all=one_per_task)
    selected: set[str] | None = set() if one_per_task else None
    result = {}
    with _staging(target) as staging:
        data = {}
        for name in sorted(groups, key=lambda key: (not key.startswith("robot_rgbd/"), key)):
            group = _group(staging, name, groups[name], selected=selected, compact=compact)
            if one_per_task:
                if not group["paired"]:
                    continue
                # These counts describe a curated set. Report acquisition totals separately.
                group["attempts"] = group["paired"]
            data[name] = group
        if selected is not None:
            result["selection"] = dict(
                source_attempts=sum(n for sources in groups.values() for n, _, _ in sources),
                source_pairs=sum(len(ds) for sources in groups.values() for _, ds, _ in sources if ds),
                retained_tasks=len(selected),
            )
        manifest = _finish(staging, data, True)
        verify_corpus(staging)
        check_space(staging)
    return dict(root=str(target), **manifest, **result)
