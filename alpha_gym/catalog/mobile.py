"""Read a local MobilePush index without loading any simulator or making network requests."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

GROUPS = ("same_room", "cross_room")


def index(ids: list[str], digest: str, *, complete: bool = True) -> dict[str, Any]:
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("MobilePush requires a SHA-256 archive digest")
    entries = []
    if (
        not isinstance(ids, list)
        or not all(isinstance(item, str) for item in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("MobilePush requires unique layout identifiers")
    for group in GROUPS:
        selected = [value for value in ids if value.startswith(group + "_")]
        if complete and len(selected) != 20:
            raise ValueError(f"Expected 20 layouts in {group}")
        for value in selected:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
                raise ValueError("Invalid MobilePush layout ID")
            label = value.removeprefix(group + "_").replace("_setup_", " · setup ").replace("_", " ").title()
            entries.append(dict(id=value, group=group, label=label))
    if len(entries) != len(ids):
        raise ValueError("Unrecognized MobilePush group")
    return dict(sha256=digest, instances=entries, complete=complete)


def from_manifest(path: Path) -> dict[str, Any]:
    return parse_manifest(path.read_bytes())


def parse_manifest(payload: bytes) -> dict[str, Any]:
    archive = json.loads(payload)
    groups = archive["task_groups"]
    if set(groups) != set(GROUPS) or archive.get("dataset_version") != "v1":
        raise ValueError("Expected a MobilePush v1 manifest")
    ids = []
    for group in GROUPS:
        for item in groups[group]:
            key = item["task_group_id"]
            if not isinstance(key, str) or item["task_type"] != group or not key.startswith(group + "_"):
                raise ValueError("MobilePush layout group mismatch")
            ids.append(key)
    return index(ids, sha256(payload).hexdigest())


@lru_cache(maxsize=1)
def mobile_archive() -> dict[str, Any]:
    """Prefer the operator's local index. Never send paths or SSH options to clients."""
    configured = os.getenv("ALPHA_GYM_MOBILE_PUSH_INDEX")
    if configured:
        data = json.loads(Path(configured).expanduser().read_text(encoding="utf-8"))
        return index([row["id"] for row in data["instances"]], data["sha256"])
    if config := os.getenv("ALPHA_GYM_MOBILE_PUSH_CONFIG"):
        from alpha_gym.simulations.isaac.mobile_push.config import load_paths

        return from_manifest(load_paths(config).paths["archive_root"] / "manifest.json")
    if profile := os.getenv("ALPHA_GYM_MANAGED_PROFILE"):
        try:
            settings = json.loads(Path(profile).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Runtime validation reports a broken profile independently of browsing.
            settings = {}
        if isinstance(settings, dict) and settings.get("mobile_manifest"):
            cache = Path(profile).expanduser().with_suffix(".mobile-index.json")
            if cache.exists():
                data = json.loads(cache.read_text(encoding="utf-8"))
                if data["sha256"] != settings.get("mobile_sha256"):
                    raise ValueError("The MobilePush index belongs to another archive")
                return index([row["id"] for row in data["instances"]], data["sha256"])
        if isinstance(settings, dict) and (archive := settings.get("archive")):
            ids = [row["id"] if isinstance(row, dict) else row for row in archive["instances"]]
            return index(ids, archive["sha256"])
    bundled = Path(__file__).with_name("data") / "mobile_push.json"
    if not bundled.exists():
        return {"sha256": None, "instances": [], "complete": False}
    data = json.loads(bundled.read_text(encoding="utf-8"))
    return index(
        [row["id"] for row in data["instances"]], data["sha256"], complete=data.get("complete", True)
    )
