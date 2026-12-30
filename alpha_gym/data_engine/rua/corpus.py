"""Offline assembly from complete acquisition reports with disjoint mount points for each authority."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from ..util import digest, read, write
from .dataset import Dataset
from .evidence import verified_report
from .private_store import TeacherDataset, _pack, _seal
from .receipts import review
from .release import export_dataset

SCHEMA = "alpha_gym.rua.corpus/v1"


def _reports(path):
    """Accept original per-job reports or their campaign coordinator's report."""
    doc = read(path)
    if "items" in doc:
        yield path
        return
    verified = review(path)
    if verified.failed:
        raise ValueError("Incomplete campaign. Use individual completed job reports")
    yield from verified.reports


def _sources(paths, target):
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        for report in _reports(Path(path).resolve(strict=True)):
            if target.is_relative_to(report.parent.parent):
                raise ValueError("Keep the training corpus outside the acquisition run")
            name = report.stem.removesuffix(".resume")
            training = report.parent.parent / "snapshots" / name / "training"
            public_index = 0
            for run, slot, row, item in verified_report(report):
                profile = run["profile"]
                environment = row["case"]["env_id"]
                robot = "libero" if environment in {"libero_classic", "libero_pro"} else environment
                if robot not in {"libero", "robocasa365", "behavior_1k"} or profile not in {
                    "robot_rgbd",
                    "benchmark_rgb",
                }:
                    raise ValueError("Unsupported training group")
                # Record every requested slot, including losses. Reject overlapping
                # reports even if their successful subsets happen to be disjoint.
                identity = (profile, row["parent_task"], item["reset"] or item["case"])
                if identity in seen:
                    raise ValueError("Duplicate training scene or overlapping report ranges")
                seen.add(identity)
                hint = None
                if item["accepted"]:
                    # The original snapshot also included public-only successes.
                    hint = training / f"episode-{public_index:09d}.rua"
                    public_index += 1
                groups[f"{profile}/{robot}"].append((slot, item, row["task_ref"], hint))
    return groups


def _build(root, name, rows, pairs_only):
    # export_dataset orders the canonical raw directories lexicographically.
    # Use the same ordering for private links even when one policy failed.
    ordered = sorted(rows, key=lambda record: record[0] / record[1]["rollout"])
    accepted = {
        slot: slot / item["rollout"]
        for slot, item, _, _ in ordered
        if item["accepted"] and (not pairs_only or item["teacher_success"])
    }
    public_root = root / "public" / name
    private_root = root / "private" / name
    public = None
    indices = {}
    if accepted:
        snapshots = {accepted[s]: hint for s, _, _, hint in ordered if s in accepted}
        export_dataset(accepted.values(), public_root, profile=name.split("/")[0], snapshots=snapshots)
        public = Dataset(public_root)
        if len(public) != len(accepted):
            raise ValueError("Unmatched public training indices")
        indices = {slot: i for i, slot in enumerate(accepted)}
    entries: list[dict] = []
    for slot, item, task, _ in ordered:
        if not item["teacher_success"] or (pairs_only and not item["accepted"]):
            continue
        private_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        entry = _pack(
            slot / item["expert"] / "private/teacher",
            private_root,
            count=item["teacher_training_steps"],
            index=len(entries),
            public_index=indices.get(slot),
            task=task,
            reset=item["reset"],
        )
        entries.append(entry)
    teachers = None
    if entries:
        _seal(private_root, entries, public)
        teachers = TeacherDataset(private_root, public=public_root if public else None).verify()
    return dict(
        attempts=len(rows),
        public=public.summary() if public else None,
        teachers=teachers,
        paired=sum(item["accepted"] and item["teacher_success"] for _, item, _, _ in rows),
    )


@contextmanager
def _staging(target):
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".corpus-", dir=target.parent))
    try:
        (staging / "private").mkdir(mode=0o700)
        (staging / "public").mkdir()
        yield staging
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        os.rename(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _finish(staging, data, pairs_only):
    if not any(g["public"] or g["teachers"] for g in data.values()):
        raise ValueError("No successful episodes matching the selection")
    manifest = dict(schema=SCHEMA, pairs_only=pairs_only, groups=data)
    write(staging / "manifest.json", dict(**manifest, sha256=digest(manifest)))
    return manifest


def assemble(reports, output, *, pairs_only=False):
    target = Path(output).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    groups = _sources(reports, target.resolve())
    with _staging(target) as staging:
        data = {k: _build(staging, k, v, pairs_only) for k, v in sorted(groups.items())}
        manifest = _finish(staging, data, pairs_only)
    return dict(root=str(target), **manifest)


def _metadata(root):
    path = root / "manifest.json"
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Invalid corpus path")
    manifest = read(path)
    if (
        not isinstance(manifest, dict)
        or manifest.pop("sha256", None) != digest(manifest)
        or set(manifest) != {"schema", "groups", "pairs_only"}
        or manifest["schema"] != SCHEMA
        or not isinstance(manifest["groups"], dict)
        or not manifest["groups"]
        or type(manifest["pairs_only"]) is not bool
        or {f.name for f in root.iterdir()} != {"manifest.json", "public", "private"}
    ):
        raise ValueError("Invalid corpus manifest")
    allowed = {
        f"{profile}/{robot}"
        for profile in ("robot_rgbd", "benchmark_rgb")
        for robot in ("libero", "robocasa365", "behavior_1k")
    }
    if set(manifest["groups"]) - allowed:
        raise ValueError("Invalid training group")
    for group in manifest["groups"].values():
        if (
            not isinstance(group, dict)
            or set(group) != {"attempts", "paired", "public", "teachers"}
            or type(group["attempts"]) is not int
            or group["attempts"] < 1
            or type(group["paired"]) is not int
            or not 0 <= group["paired"] <= group["attempts"]
            or any(group[k] is not None and not isinstance(group[k], dict) for k in ("public", "teachers"))
        ):
            raise ValueError("Invalid training counts")
    for folder, field in (("public", "public"), ("private", "teachers")):
        directory = root / folder
        expected = {name for name, g in manifest["groups"].items() if g[field] is not None}
        actual = {f.relative_to(directory).as_posix() for f in directory.glob("*/*")}
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or actual != expected
            or {p.name for p in directory.iterdir()} != {key.split("/")[0] for key in expected}
            or any(p.is_symlink() for p in directory.iterdir())
        ):
            raise ValueError("Unexpected training mount contents")
    return manifest


def _read_group(root, name, group, pairs_only):
    path = root / "public" / name if group["public"] is not None else None
    public = Dataset(path) if path else None
    teachers = TeacherDataset(root / "private" / name, public=path) if group["teachers"] is not None else None
    if public and (
        public.profile != name.split("/")[0] or digest(public.summary()) != digest(group["public"])
    ):
        raise ValueError("Public snapshot changed")
    if teachers and (
        teachers.public_digest != (public.digest if public else None)
        or digest(teachers.summary()) != digest(group["teachers"])
    ):
        raise ValueError("Teacher snapshot changed")
    counts = [len(part) if part else 0 for part in (public, teachers)]
    pairs = group["paired"]
    if (
        pairs != (teachers.summary()["paired"] if teachers else 0)
        or pairs > min(counts)
        or sum(counts) - pairs > group["attempts"]
        or (pairs_only and counts != [pairs, pairs])
    ):
        raise ValueError("Mismatched pairing counts")
    return public, teachers


def verify_corpus(root):
    root = Path(root)
    manifest = _metadata(root)
    for name, group in manifest["groups"].items():
        public, teachers = _read_group(root, name, group, manifest["pairs_only"])
        robots = {"libero_classic", "libero_pro"} if name.endswith("/libero") else {name.split("/")[1]}
        links = {}
        if teachers:
            teachers.verify()
            for entry in teachers._items:
                robot = entry["task"].split("/")[0]
                if robot not in robots:
                    raise ValueError("Wrong teacher robot")
                if entry["public_episode"] is not None:
                    links[entry["public_episode"]] = robot, entry["dimension"]
        if public:
            for i in range(len(public)):
                with public.open(i) as episode:
                    actual = episode.robot, episode.action_dim
                    if episode.robot not in robots or links.get(i, actual) != actual:
                        raise ValueError("Wrong public robot or teacher action dimension")
                    episode.verify()
    return dict(root=str(root), **manifest)
