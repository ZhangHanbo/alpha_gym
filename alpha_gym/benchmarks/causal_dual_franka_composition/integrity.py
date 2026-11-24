"""Fail-closed verification of a completed, content-sealed training dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    FORMAT_VERSION,
    STATE_STORAGE_CONTRACT,
    canonical_json_sha256,
    sha256_file,
    shard_file_checksums,
)


def verify_completed_dataset(root: Path, *, full_content: bool = True) -> dict[str, Any]:
    root = root.resolve()
    complete_path = root / "COMPLETE.json"
    if not complete_path.is_file():
        raise ValueError("training requires a completed, globally audited dataset")
    complete = json.loads(complete_path.read_text())
    if complete.get("status") != "PASS":
        raise ValueError("dataset completion audit is not PASS")
    if complete.get("seal_version") != 2:
        raise ValueError("training requires a complete v2 content and attempt-population seal")
    objects = {}
    for name in ("metadata", "audit", "protocol", "task_catalog", "normalization"):
        path = root / f"{name}.json"
        if not path.is_file():
            raise ValueError(f"frozen dataset lacks {name}.json")
        objects[name] = json.loads(path.read_text())
        if complete.get(f"{name}_sha256") != canonical_json_sha256(objects[name]):
            raise ValueError(f"frozen dataset content changed: {name}.json")
    if objects["metadata"].get("schema_version") != FORMAT_VERSION:
        raise ValueError("legacy ambiguous action labels are not trainable; regenerate v2 data")
    if objects["protocol"].get("state_storage_contract") != STATE_STORAGE_CONTRACT:
        raise ValueError("sealed consumer requires native float64 individual-finger state; regenerate data")
    if objects["audit"].get("state_storage_contract") != STATE_STORAGE_CONTRACT:
        raise ValueError("global audit does not verify the exact native-state storage contract")
    episode_count = objects["metadata"].get("episodes")
    checked_count = objects["audit"].get("actuator_domain_checked")
    if (
        type(episode_count) is not int
        or type(checked_count) is not int
        or episode_count < 0
        or checked_count != episode_count
    ):
        raise ValueError("global audit must verify every episode's native actuator parameter domain")
    action_count = objects["metadata"].get("actions")
    fixed_count = objects["audit"].get("native_fixed_point_actions_checked")
    if (
        type(action_count) is not int
        or type(fixed_count) is not int
        or action_count < 0
        or fixed_count != action_count
    ):
        raise ValueError("global audit must verify every action's native command fixed point")
    if objects["metadata"].get("configuration", {}).get("dataset_root") != str(root):
        raise ValueError("dataset root moved after its producer/path contract was frozen")
    normalization = objects["normalization"]
    if normalization.get("fit_split") != "train" or normalization.get("status") != "fitted":
        raise ValueError("training normalization must be fitted only on the frozen train split")
    expected = complete.get("shard_manifest_sha256")
    actual = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.glob("shards/shard_*/manifest.json"))
    }
    if not expected or actual != expected:
        raise ValueError("frozen shard population or manifest content changed")
    attempts = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted((root / "attempts").glob("episode_*.json"))
    }
    if complete.get("attempt_journal_sha256") != attempts:
        raise ValueError("frozen generation attempt population changed")
    if full_content:
        for relative in actual:
            shard = (root / relative).parent
            manifest = json.loads((root / relative).read_text())
            if manifest["checksums"] != shard_file_checksums(shard):
                raise ValueError(f"frozen shard bytes changed: {shard.name}")
    return {
        "status": "PASS",
        "dataset_root": str(root),
        "complete_sha256": sha256_file(complete_path),
        "shards": len(actual),
        "full_content_verified": full_content,
    }
