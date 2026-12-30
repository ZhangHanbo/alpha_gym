"""Portable privileged training stream. Never mount this directory in a public policy process."""

from __future__ import annotations

import re
from contextlib import closing
from pathlib import Path

import numpy as np

from ..recording.records import read_records, write_records
from ..recording.space import check_space
from ..util import digest, read, write
from .dataset import Dataset, file_hash
from .teacher import _samples

LEGACY = "alpha_gym.rua.teachers/v1"
SCHEMA = "alpha_gym.rua.teachers/v2"


def teacher_name(index, *, legacy=False):
    suffix = "jsonl.gz" if legacy else "ruat"
    return f"teacher-{index:09d}.{suffix}"


def _pack(root, destination, *, count, index, public_index, task, reset):
    """Use only after sealed-pair verification. Store the pre-action state once per tick."""
    name = teacher_name(index)
    path = destination / name
    (context,) = _samples(root, "context")
    width = steps = 0
    check_space(destination)
    with write_records(path) as append:
        append(context)
        for action in _samples(root, "actions"):
            if steps % 16 == 0:
                check_space(destination)
            width = width or len(action["target"])
            if len(action["target"]) != width or action["step"] != steps:
                raise ValueError("Expert action width or clock changed")
            append(action)
            steps += 1
    if steps != count or not steps:
        raise ValueError("Unexpected expert length")
    return dict(
        file=name,
        sha256=file_hash(path),
        steps=steps,
        dimension=width,
        reset=reset,
        task=task,
        public_episode=public_index,
    )


def _seal(root, entries, public):
    manifest = dict(schema=SCHEMA, public=public.digest if public is not None else None, episodes=entries)
    write(root / "manifest.json", dict(**manifest, sha256=digest(manifest)))


class TeacherDataset:
    """Private-only data, optionally linked to the exact public snapshot by ordinal.

    The two policies act independently. Public indices identify equal initial
    conditions. They are never a mapping from teacher time to public time.
    """

    def __init__(self, root, *, public=None):
        self.root = Path(root)
        path = self.root / "manifest.json"
        if self.root.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Indirect teacher dataset")
        data = read(path)
        self.digest = data.pop("sha256")
        if (
            set(data) != {"schema", "public", "episodes"}
            or data["schema"] not in (LEGACY, SCHEMA)
            or self.digest != digest(data)
            or not isinstance(data["episodes"], list)
            or not data["episodes"]
        ):
            raise ValueError("Invalid teacher dataset")
        linked = data["public"]
        if linked is not None and not re.fullmatch("[0-9a-f]{64}", linked):
            raise ValueError("Invalid public link")
        source = Dataset(public) if public is not None else None
        if source is not None and source.digest != linked:
            raise ValueError("Incorrect public snapshot for these teachers")
        files = {"manifest.json"}
        seen = set()
        paired = set()
        for i, item in enumerate(data["episodes"]):
            if set(item) != {"file", "sha256", "steps", "dimension", "reset", "task", "public_episode"}:
                raise ValueError("Invalid teacher entry")
            name = item["file"]
            idx = item["public_episode"]
            key = (item["task"], item["reset"])
            if (
                (
                    name != teacher_name(i, legacy=True)
                    and (data["schema"] == LEGACY or name != teacher_name(i))
                )
                or (self.root / name).is_symlink()
                or not (self.root / name).is_file()
                or not all(re.fullmatch("[0-9a-f]{64}", item[k]) for k in ("sha256", "reset"))
                or any(type(item[k]) is not int or item[k] < 1 for k in ("steps", "dimension"))
                or not isinstance(item["task"], str)
                or key in seen
            ):
                raise ValueError("Invalid or duplicate teacher episode")
            if idx is not None:
                if (
                    linked is None
                    or type(idx) is not int
                    or idx < 0
                    or idx in paired
                    or (source is not None and idx >= len(source))
                ):
                    raise ValueError("Invalid public episode link")
                paired.add(idx)
            seen.add(key)
            files.add(name)
        if {f.name for f in self.root.iterdir()} != files:
            raise ValueError("Unexpected teacher dataset member")
        self.public_digest = linked
        self._items = tuple(data["episodes"])

    def __len__(self):
        return len(self._items)

    def public_index(self, episode):
        """Return None when only the teacher succeeded on this reset."""
        return self._items[episode]["public_episode"]

    def _read(self, index, view):
        item = self._items[index]
        path = self.root / item["file"]
        if path.is_symlink() or file_hash(path) != item["sha256"]:
            raise ValueError("Teacher checksum mismatch")
        with closing(read_records(path)) as src:
            context = next(src, None)
            if (
                not context
                or context["target"]["source"] != "privileged_tamp"
                or not context["target"]["calls"]
                or digest(context["input"]["world"]) != item["reset"]
            ):
                raise ValueError("Invalid expert context")
            if view == "context":
                yield context
                return
            for step in range(item["steps"]):
                row = next(src, None)
                if not row or row["step"] != step or not row["input"]["phase"]:
                    raise ValueError("Invalid expert clock or phase")
                if step == 0 and any(
                    row["input"][key] != context["input"][key] for key in ("world", "proprioception")
                ):
                    raise ValueError("Expert context does not match first action")
                target = np.asarray(row["target"])
                if target.shape != (item["dimension"],) or not np.isfinite(target).all():
                    raise ValueError("Invalid expert command")
                yield dict(row, target=target)
            if next(src, None) is not None:
                raise ValueError("Extra expert command")

    def samples(self, view="context", *, rank=0, workers=1):
        if view not in {"context", "actions"} or not 0 <= rank < workers:
            raise ValueError("Invalid view or worker partition")
        for i in range(rank, len(self), workers):
            for row in self._read(i, view):
                yield dict(episode=i, **row)

    def summary(self):
        return dict(
            episodes=len(self),
            steps=sum(t["steps"] for t in self._items),
            paired=sum(t["public_episode"] is not None for t in self._items),
            sha256=self.digest,
            public=self.public_digest,
        )

    def verify(self):
        summary = self.summary()
        if sum(1 for _ in self.samples("actions")) != summary["steps"]:
            raise ValueError("Unexpected teacher step count")
        return summary
