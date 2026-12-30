"""Scope a paired experiment to its recorded comparisons, diagnostics and exports."""

from __future__ import annotations

import json
from pathlib import Path

from .data_media import checked

SCHEMA = "alpha_gym.training.pairs/v1"
_PHASE = {"search": "search", "validation": "validation", "production": "collection", "test_scene": "test"}
_DEVELOP = {"search", "validation"}


class PairedRun:
    """Read the schedule without opening a simulator or evaluating held-out programs."""

    def __init__(self, root: Path, manifest: dict):
        from alpha_gym.data_engine.tasks import validate_pairs

        self.root = root
        self.records = {r["id"]: r for r in validate_pairs(manifest)["records"]}
        self.environments = {r["case"]["env_id"] for r in self.records.values()}

    def _test_complete(self, env):
        # The runner writes this report atomically after all four public
        # groups return. Individual early results must not guide development.
        path = self.root / env / "reports/test_scene.json"
        if not path.is_file():
            return False
        expected = {
            (r["id"], arm)
            for r in self.records.values()
            if r["case"]["env_id"] == env and r["role"] == "test_scene"
            for arm in "ABCD"
        }
        try:
            results = json.loads(checked(path).read_bytes())
            return len(results) == len(expected) and {(r["case"], r["arm"]) for r in results} == expected
        except (OSError, ValueError, TypeError, KeyError):
            return False

    def directories(self, path, folders):
        """Prune scratch runs, solver witnesses and lock files before scanning."""
        parts = path.relative_to(self.root).parts
        if not parts:
            allowed = self.environments | {"branches", "rgb", "exports"}
        elif parts[0] in self.environments:
            if len(parts) == 1:
                allowed = set(_PHASE)
                if "test_scene" in folders and not self._test_complete(parts[0]):
                    allowed.remove("test_scene")
            elif len(parts) == 2:
                allowed = {"A", "B0", "B1", "C", "D"} if parts[1] in _DEVELOP else set("ABCD")
            elif len(parts) == 3:
                allowed = set(self.records)
            else:
                return []
        elif parts[0] == "branches":
            if len(parts) == 1:
                allowed = {k for k, row in self.records.items() if row["role"] in _DEVELOP}
            else:
                return folders if len(parts) == 2 else []
        elif parts[0] == "rgb":
            return folders if len(parts) < 3 else []
        else:
            return folders if len(parts) <= 4 else []
        return [name for name in folders if name in allowed]

    def accepts(self, path, meta):
        row = meta["row"]
        role, env, key = row["role"], row["case"]["env_id"], row["id"]
        parts = path.relative_to(self.root).parts
        registered = self.records.get(key) == row
        if meta["schema"] != "alpha_gym.trace/v2" or meta.get("producer") != "agent":
            return False
        if parts == ("rgb", env, key):
            from alpha_gym.data_engine.cases import validate

            return (
                meta["phase"] == "diagnostic"
                and meta["profile"] == "benchmark_rgb"
                and ((registered and role in _DEVELOP) or (role == "pilot" and validate(row) is not None))
            )
        if not registered or meta["profile"] != "robot_rgbd":
            return False
        if len(parts) == 3 and parts[:2] == ("branches", key):
            return role in _DEVELOP and meta["phase"] == "branch" and not meta.get("arm")
        return parts == (env, role, meta.get("arm"), key) and meta["phase"] == _PHASE[role]

    def accepts_export(self, path, manifest):
        parts = path.relative_to(self.root).parts
        return (
            len(parts) == 4
            and parts[0] == "exports"
            and parts[1] in self.environments
            and parts[2] in set("ABCD")
            and parts[3] == manifest.get("view")
            and manifest.get("roles") in ([], ["production"])
            and manifest.get("profile") == "robot_rgbd"
            and manifest.get("diagnostic") is False
        )

    def check_source(self, entry, source):
        """A release within this run must map to this group's frozen production trace."""
        env, arm, view = entry.path.relative_to(self.root).parts[1:4]
        if (
            source is None
            or source.path.parent != self.root / env / "production" / arm
            or not source.summary["qualified"]
            or not source.summary["publicOnly"]
            or source.summary["phase"] != "collection"
            or entry.summary["profile"] != source.summary["profile"]
        ):
            raise ValueError("Export has no unique public production source in this group.")
        # Rebuild both aligned targets from the source's public journals. This
        # also prevents injected labels from displaying in Samples or Files.
        if view in ("agent_tool_call", "controller_segment"):
            from alpha_gym.data_engine.datasets.export import records

            samples = (entry.sample(i, load=True)["row"] for i in entry.samples)
            for row, target in zip(samples, records(source.public, view), strict=True):
                if row != dict(assets=entry.path.name, **target):
                    raise ValueError("Training label differs from its public production trace.")
