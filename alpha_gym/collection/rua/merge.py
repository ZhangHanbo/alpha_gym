"""Consolidate trusted, already admitted pair corpora without replaying raw simulators.

Every input manifest and link is checked before use. Decode the resulting
copies in full, once, before renaming. Integrity checks do not authenticate
an untrusted producer or certify a benchmark score.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

from ..recording.space import check_space
from ..util import digest, write
from .corpus import _finish, _metadata, _read_group, _staging, verify_corpus
from .dataset import DATASET, Dataset
from .private_store import TeacherDataset, _seal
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


def _collect(inputs, target):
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
        roots.add(real)
        manifests.add(identity)
        for name, group in manifest["groups"].items():
            public, teachers = _read_group(root, name, group, True)
            if public and public.published:
                raise ValueError("Cannot combine published datasets as training inputs")
            groups[name].append((group["attempts"], public, teachers))
    return groups


def _group(staging, name, sources):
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
        pub.mkdir(parents=True, exist_ok=True)
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        offset = len(entries)
        for item in teachers._items:
            scene = (item["task"], item["reset"])
            if scene in scenes:
                raise ValueError("Duplicate task and reset within an observation profile")
            scenes.add(scene)
            filename = f"teacher-{len(links):09d}.jsonl.gz"
            _transfer(teachers.root / item["file"], private / filename)
            links.append(dict(item, file=filename, public_episode=offset + item["public_episode"]))
        for entry in dataset._items:
            if entry["sha256"] in contents:
                raise ValueError("Duplicate public episode")
            contents.add(entry["sha256"])
            filename = f"episode-{len(entries):09d}.rua"
            _transfer(dataset.root / entry["file"], pub / filename)
            entries.append(dict(entry, file=filename))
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


def merge(inputs, output):
    """Keep input order within each profile/robot. Attempts include unsuccessful slots."""
    target = Path(output).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    groups = _collect(inputs, target.resolve())
    with _staging(target) as staging:
        data = {k: _group(staging, k, sources) for k, sources in sorted(groups.items())}
        manifest = _finish(staging, data, True)
        verify_corpus(staging)
        check_space(staging)
    return dict(root=str(target), **manifest)
