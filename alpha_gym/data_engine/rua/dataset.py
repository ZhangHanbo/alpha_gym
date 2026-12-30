"""Versioned training-set reader. It never needs a simulation installation or raw episode access."""

from __future__ import annotations

import re
from pathlib import Path

from ..harness.contracts import PROFILES
from ..util import digest, read
from ..util import file_hash as file_hash
from .archive import Episode

DATASET = "alpha_gym.rua.dataset/v1"


class Dataset:
    """Re-openable source for minibatches. Split workers by episode to avoid overlapping frames."""

    def __init__(self, root, *, require_published=False):
        self.root = Path(root)
        path = self.root / "manifest.json"
        if self.root.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Indirect dataset manifest")
        data = read(path)
        checksum = data.pop("sha256", None)
        if (
            set(data) != {"schema", "profile", "published", "episodes"}
            or data["schema"] != DATASET
            or checksum != digest(data)
            or data["profile"] not in PROFILES
            or type(data["published"]) is not bool
        ):
            raise ValueError("Invalid dataset identity")
        if require_published and data["published"] is not True:
            raise ValueError("This dataset has not passed publication gates")
        entries = data["episodes"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("Empty training dataset")
        files = set()
        contents = set()
        for entry in entries:
            counts = ("bytes", "steps", "decisions", "segments")
            if (
                not isinstance(entry, dict)
                or set(entry) != {"file", "sha256", "contract", *counts}
                or any(type(entry[k]) is not int or entry[k] < 1 for k in counts)
                or not all(isinstance(entry[k], str) for k in ("file", "sha256", "contract"))
            ):
                raise ValueError("Invalid training episode metadata")
            name = entry["file"]
            if (
                not re.fullmatch(r"episode-[0-9]{9}\.rua", name)
                or name in files
                or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
                or entry["sha256"] in contents
                or (self.root / name).is_symlink()
                or not (self.root / name).is_file()
            ):
                raise ValueError("Invalid or duplicate dataset item")
            files.add(name)
            contents.add(entry["sha256"])
        if {f.name for f in self.root.iterdir()} != files | {"manifest.json"}:
            raise ValueError("Unlisted or missing dataset member")
        self.profile = data["profile"]
        self.published = data["published"]
        self.digest = checksum
        self._items = tuple(entries)

    def __len__(self):
        return len(self._items)

    def open(self, index):
        item = self._items[index]
        path = self.root / item["file"]
        if path.is_symlink() or path.stat().st_size != item["bytes"] or file_hash(path) != item["sha256"]:
            raise ValueError("Episode checksum mismatch")
        episode = Episode(path)
        if (
            episode.profile != self.profile
            or episode.contract != item["contract"]
            or len(episode) != item["steps"]
            or episode.decision_count != item["decisions"]
            or episode.segment_count != item["segments"]
        ):
            episode.close()
            raise ValueError("Episode counts disagree with the dataset")
        return episode

    def samples(self, view="context", *, window=16, history_limit=None, rank=0, workers=1):
        if view not in ("context", "actions") or not 0 <= rank < workers:
            raise ValueError("Invalid view or worker partition")
        for index in range(rank, len(self), workers):
            with self.open(index) as episode:
                source = (
                    episode.decisions(history_limit=history_limit)
                    if view == "context"
                    else episode.action_windows(size=window)
                )
                for sample in source:
                    # Alignment metadata is intentionally outside the policy input.
                    yield dict(episode=index, **sample)

    def verify(self):
        for i in range(len(self)):
            with self.open(i) as episode:
                episode.verify()
        return self.summary()

    def summary(self):
        stats = {
            key: sum(item[key] for item in self._items) for key in ("bytes", "steps", "segments", "decisions")
        }
        return dict(
            profile=self.profile, published=self.published, episodes=len(self), sha256=self.digest, **stats
        )
