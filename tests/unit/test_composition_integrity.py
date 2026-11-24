import json

import pytest

from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    FORMAT_VERSION,
    STATE_STORAGE_CONTRACT,
    canonical_json_sha256,
    sha256_file,
    shard_file_checksums,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.integrity import verify_completed_dataset


def sealed_fixture(root):
    shard = root / "shards/shard_00000"
    shard.mkdir(parents=True)
    member = shard / "signals.bin"
    member.write_bytes(b"original signals")
    manifest = shard / "manifest.json"
    manifest.write_text(json.dumps({"checksums": shard_file_checksums(shard)}))
    complete = {
        "seal_version": 2,
        "status": "PASS",
        "attempt_journal_sha256": {},
        "shard_manifest_sha256": {"shards/shard_00000/manifest.json": sha256_file(manifest)},
    }
    for name, value in {
        "metadata": {
            "schema_version": FORMAT_VERSION,
            "episodes": 0,
            "actions": 0,
            "configuration": {"dataset_root": str(root.resolve())},
        },
        "audit": {
            "status": "PASS",
            "state_storage_contract": STATE_STORAGE_CONTRACT,
            "actuator_domain_checked": 0,
            "native_fixed_point_actions_checked": 0,
        },
        "protocol": {"schema_version": FORMAT_VERSION, "state_storage_contract": STATE_STORAGE_CONTRACT},
        "task_catalog": {},
        "normalization": {"fit_split": "train", "status": "fitted"},
    }.items():
        (root / f"{name}.json").write_text(json.dumps(value))
        complete[f"{name}_sha256"] = canonical_json_sha256(value)
    (root / "COMPLETE.json").write_text(json.dumps(complete))
    return member


def test_full_content_guard_accepts_seal_then_rejects_same_size_change(tmp_path):
    member = sealed_fixture(tmp_path)
    assert verify_completed_dataset(tmp_path)["full_content_verified"]
    member.write_bytes(b"modified signals")
    with pytest.raises(ValueError, match="shard bytes changed"):
        verify_completed_dataset(tmp_path)


def test_replacing_member_and_manifest_cannot_rewrite_root_seal(tmp_path):
    member = sealed_fixture(tmp_path)
    member.write_bytes(b"modified signals")
    manifest = member.parent / "manifest.json"
    manifest.write_text(json.dumps({"checksums": shard_file_checksums(member.parent)}))
    with pytest.raises(ValueError, match="manifest content changed"):
        verify_completed_dataset(tmp_path)


def test_normalization_changes_require_new_dataset_identity(tmp_path):
    sealed_fixture(tmp_path)
    (tmp_path / "normalization.json").write_text('{"fit_split":"test_id"}')
    with pytest.raises(ValueError, match="normalization.json"):
        verify_completed_dataset(tmp_path)


def test_generation_attempt_population_is_bound_by_completion_seal(tmp_path):
    sealed_fixture(tmp_path)
    (tmp_path / "attempts").mkdir()
    (tmp_path / "attempts/episode_00000.json").write_text('{"status":"rejected"}')
    with pytest.raises(ValueError, match="attempt population changed"):
        verify_completed_dataset(tmp_path)


def test_sealed_consumer_requires_all_action_fixed_point_evidence(tmp_path):
    sealed_fixture(tmp_path)
    audit = json.loads((tmp_path / "audit.json").read_text())
    audit.pop("native_fixed_point_actions_checked")
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    seal = json.loads((tmp_path / "COMPLETE.json").read_text())
    seal["audit_sha256"] = canonical_json_sha256(audit)
    (tmp_path / "COMPLETE.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="every action's native command fixed point"):
        verify_completed_dataset(tmp_path)
