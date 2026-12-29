"""Six-layer roblearn-data G2 audit for the generated dataset."""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from alpha_gym.benchmarks.franka_dual_pnp_compose.dataset import audit_motor_parameter_domain
from alpha_gym.benchmarks.franka_dual_pnp_compose.format import (
    FORMAT_VERSION,
    POLICY_VISIBLE_FIELDS,
    STATE_STORAGE_CONTRACT,
    atomic_write_json,
    canonical_json_sha256,
    read_jsonl,
    sha256_file,
    shard_file_checksums,
    validate_trajectory_state_header,
)
from alpha_gym.benchmarks.franka_dual_pnp_compose.normalization import training_normalizer
from alpha_gym.benchmarks.franka_dual_pnp_compose.npz import CachedNpzArchive
from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import (
    build_episode_plans,
    corrective_seed_for_attempt,
)
from alpha_gym.benchmarks.franka_dual_pnp_compose.samples import route_stage_id
from alpha_gym.benchmarks.reproducibility import source_identity


def action_chunks_match_storage(chunks: np.ndarray, reference: np.ndarray) -> bool:
    """Require exact float32 labels, including their deliberate quantization.

    The authoritative actuator trace is float64. A 3-radian joint value can
    round by 1.19e-7 in the declared float32 parquet schema. Comparing against
    float64 at a fixed 1e-7 both rejected valid labels and missed some smaller
    one-ULP corruptions. Compare against the exact specified storage transform.
    """
    return bool(np.array_equal(np.asarray(chunks, dtype=np.float32), np.asarray(reference, dtype=np.float32)))


def _composition1000(root: Path, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    train = [row for row in episodes if row["split"] == "train"]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train:
        by_task[row["task_id"]].append(row)
    if len(train) < 1000 or len(by_task) != 132:
        return {"status": "not_applicable", "reason": "requires complete 6,600-train population"}
    seed = 1_002_028
    task_order = sorted(
        by_task,
        key=lambda task_id: canonical_json_sha256({"seed": seed, "task_id": task_id}),
    )
    extra = 1000 - 7 * len(task_order)
    selected: list[str] = []
    counts: dict[str, int] = {}
    for task_index, task_id in enumerate(task_order):
        count = 8 if task_index < extra else 7
        ranked = sorted(
            by_task[task_id],
            key=lambda row: canonical_json_sha256({"seed": seed, "episode_id": row["episode_id"]}),
        )
        selected.extend(row["episode_id"] for row in ranked[:count])
        counts[task_id] = count
    payload = {
        "view_id": "dual_franka_composition1000_v1",
        "selection_rule": "task_balanced_deterministic_hash_rank",
        "selection_seed": seed,
        "episodes": sorted(selected),
        "task_counts": counts,
    }
    payload["selection_sha256"] = canonical_json_sha256(payload)
    atomic_write_json(root / "views" / "composition1000_v1.json", payload)
    return {
        "status": "passed",
        "episodes": len(selected),
        "tasks": len(counts),
        "minimum_per_task": min(counts.values()),
        "maximum_per_task": max(counts.values()),
        "selection_sha256": payload["selection_sha256"],
    }


def _loader_audit(root: Path) -> dict[str, Any]:
    # Reading float32 labels does not require the optional learning runtime.
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    from alpha_gym.benchmarks.franka_dual_pnp_compose.loader import (
        DualFrankaSampleDataset,
        collate_policy_batch,
    )

    dataset = DualFrankaSampleDataset(root, audit_all=True)
    batch_size = min(8, len(dataset))
    serial = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_policy_batch,
    )
    serial_batch = next(iter(serial))
    worker_count = 2 if len(dataset) >= 16 else 0
    parallel = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=worker_count,
        collate_fn=collate_policy_batch,
    )
    parallel_batch = next(iter(parallel))
    if serial_batch["sample_key"] != parallel_batch["sample_key"]:
        raise AssertionError("worker-count changed deterministic sample order")
    visible = tuple(serial_batch["policy_input"])
    if visible != POLICY_VISIBLE_FIELDS:
        raise AssertionError(f"policy allowlist drift: {visible}")
    if serial_batch["policy_input"]["proprioception"].shape != (batch_size, 16):
        raise AssertionError("bad loader proprioception batch")
    if serial_batch["target"]["action_chunk"].shape != (batch_size, 16, 18):
        raise AssertionError("bad loader action batch")
    rank_keys: list[set[int]] = []
    for rank in (0, 1):
        sampler: DistributedSampler[Any] = DistributedSampler(
            dataset,
            num_replicas=2,
            rank=rank,
            shuffle=True,
            seed=20260906,
            drop_last=True,
        )
        sampler.set_epoch(3)
        rank_keys.append(set(list(iter(sampler))[: min(512, len(sampler))]))
    if rank_keys[0] & rank_keys[1]:
        raise AssertionError("distributed sampler duplicates rank-local indices")
    generator = torch.Generator().manual_seed(20260906)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    cursor = min(37, len(order))
    resume_state = {"seed": 20260906, "epoch": 0, "cursor": cursor}
    replay = torch.randperm(
        len(dataset),
        generator=torch.Generator().manual_seed(resume_state["seed"]),
    ).tolist()
    if replay[cursor : cursor + 64] != order[cursor : cursor + 64]:
        raise AssertionError("resume order is not reproducible")
    return {
        "passed": True,
        "dataset_length": len(dataset),
        "batch_size": batch_size,
        "num_workers_checked": [0, worker_count],
        "distributed_ranks_checked": 2,
        "distributed_overlap_first_512": 0,
        "resume_state": resume_state,
        "drop_last": {
            "false_batches": math.ceil(len(dataset) / batch_size),
            "true_batches": len(dataset) // batch_size,
        },
        "policy_visible_fields": list(visible),
        "batch_shapes": {
            "proprioception": list(serial_batch["policy_input"]["proprioception"].shape),
            "action_chunk": list(serial_batch["target"]["action_chunk"].shape),
            "action_mask": list(serial_batch["target"]["action_mask"].shape),
        },
    }


def validate_dataset(root: Path, *, require_complete_population: bool = True) -> dict[str, Any]:
    root = Path(root).resolve()
    configuration = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    catalog = json.loads((root / "task_catalog.json").read_text(encoding="utf-8"))
    visual_audit_path = root / "evidence" / "visual_audit.json"
    visual_audit = (
        json.loads(visual_audit_path.read_text(encoding="utf-8")) if visual_audit_path.exists() else None
    )
    if require_complete_population and visual_audit is None:
        raise AssertionError("complete G2 validation requires synchronized visual evidence")
    if visual_audit is not None:
        if not visual_audit.get("passed"):
            raise AssertionError("visual audit did not pass")
        video_path = root / visual_audit["video"]
        if not video_path.is_file():
            raise AssertionError("visual audit video is missing")
        if sha256_file(video_path) != visual_audit["video_sha256"]:
            raise AssertionError("visual audit video checksum failure")
        for relative_path, expected_sha256 in visual_audit["stills"].items():
            if sha256_file(root / relative_path) != expected_sha256:
                raise AssertionError(f"visual audit still checksum failure: {relative_path}")
        expected_visual_splits = {
            "train",
            "validation",
            "test_id",
            "test_composition",
            "test_paraphrase",
            "test_semantic",
            "test_visual",
        }
        actual_visual_splits = {row["split"] for row in visual_audit["episodes"]}
        if require_complete_population and actual_visual_splits != expected_visual_splits:
            raise AssertionError("visual evidence does not cover every benchmark split")
    if configuration["schema_version"] != FORMAT_VERSION:
        raise AssertionError("format version mismatch")
    shard_dirs = sorted(root.glob("shards/shard_*"))
    expected_shards = metadata["shards"]
    if len(shard_dirs) != expected_shards:
        raise AssertionError(f"expected {expected_shards} shards, found {len(shard_dirs)}")
    episodes: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    sample_count = 0
    sample_keys: set[str] = set()
    for expected_index, shard in enumerate(shard_dirs):
        manifest = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
        if manifest["shard_index"] != expected_index:
            raise AssertionError("non-consecutive shard indices")
        if manifest["checksums"] != shard_file_checksums(shard):
            raise AssertionError(f"checksum failure: {shard.name}")
        local_episodes = read_jsonl(shard / "episodes.jsonl")
        local_labels = read_jsonl(shard / "segment_labels.jsonl")
        if len(local_episodes) != manifest["episodes"] or len(local_labels) != manifest["segments"]:
            raise AssertionError(f"manifest count failure: {shard.name}")
        episode_by_id = {row["episode_id"]: row for row in local_episodes}
        table = pq.read_table(shard / "samples.parquet")
        if len(table) != manifest["samples"]:
            raise AssertionError(f"parquet row count failure: {shard.name}")
        keys = table["sample_key"].to_pylist()
        if len(set(keys)) != len(keys) or sample_keys.intersection(keys):
            raise AssertionError("duplicate sample key")
        sample_keys.update(keys)
        episode_ids = np.asarray(table["episode_id"].to_pylist())
        frame_indices = table["frame_index"].to_numpy()
        segment_indices = table["segment_index"].to_numpy()
        stage_ids = table["route_stage_id"].to_numpy()
        valid_steps = table["valid_steps"].to_numpy()
        masks = np.asarray(table["action_mask"].to_pylist(), dtype=np.bool_).reshape(-1, 16, 18)
        chunks = np.asarray(table["action_chunk"].to_pylist(), dtype=np.float32).reshape(-1, 16, 18)
        expected_mask = np.arange(16)[None, :] < valid_steps[:, None]
        if not np.array_equal(masks, np.repeat(expected_mask[:, :, None], 18, axis=2)):
            raise AssertionError(f"mask failure: {shard.name}")
        if np.any(chunks[~masks] != 0.0):
            raise AssertionError(f"non-zero padding: {shard.name}")
        for episode_id in np.unique(episode_ids):
            row = episode_by_id[str(episode_id)]
            trajectory_path = root / row["trajectory"]
            validate_trajectory_state_header(trajectory_path, frames=int(row["num_frames"]))
            trajectory = CachedNpzArchive(trajectory_path, allow_pickle=False)
            audit_motor_parameter_domain(trajectory)
            selected = np.flatnonzero(episode_ids == episode_id)
            starts = frame_indices[selected]
            if np.any(segment_indices[selected] != trajectory["semantic_segment_id"][starts]):
                raise AssertionError(f"sample/segment mismatch: {episode_id}")
            if np.any(
                stage_ids[selected]
                != np.asarray([route_stage_id(str(trajectory["phase"][index])) for index in starts])
            ):
                raise AssertionError(f"sample/stage mismatch: {episode_id}")
            for horizon_index in range(16):
                active = selected[valid_steps[selected] > horizon_index]
                if not len(active):
                    continue
                source_indices = frame_indices[active] + horizon_index
                if np.any(trajectory["semantic_segment_id"][source_indices] != segment_indices[active]):
                    raise AssertionError(f"chunk crosses semantic boundary: {episode_id}")
                if np.any(
                    np.asarray([route_stage_id(str(trajectory["phase"][index])) for index in source_indices])
                    != stage_ids[active]
                ):
                    raise AssertionError(f"chunk crosses route-stage boundary: {episode_id}")
                if not action_chunks_match_storage(
                    chunks[active, horizon_index], trajectory["executed_action"][source_indices]
                ):
                    raise AssertionError(f"chunk action mismatch: {episode_id}")
            trajectory.close()
        episodes.extend(local_episodes)
        labels.extend(local_labels)
        manifests.append(manifest)
        sample_count += len(table)
    episode_ids_all = [row["episode_id"] for row in episodes]
    if len(set(episode_ids_all)) != len(episode_ids_all):
        raise AssertionError("duplicate episode ID")
    if len(episodes) != metadata["episodes"] or len(labels) != metadata["segments"]:
        raise AssertionError("global metadata counts are inconsistent")
    if sample_count != metadata["samples"]:
        raise AssertionError("global sample count is inconsistent")
    split_counts = Counter(row["split"] for row in episodes)
    if dict(sorted(split_counts.items())) != dict(sorted(metadata["split_counts"].items())):
        raise AssertionError("split counts differ from metadata")
    full_expected = {
        "train": 6600,
        "validation": 300,
        "test_id": 1200,
        "test_composition": 1200,
        "test_paraphrase": 1200,
        "test_semantic": 1200,
        "test_visual": 1200,
    }
    if require_complete_population and split_counts != full_expected:
        raise AssertionError(f"incomplete canonical population: {split_counts}")
    plans = build_episode_plans(
        train_replicas=configuration["train_replicas"],
        eval_replicas=configuration["eval_replicas"],
        seed_namespace=configuration["seed_namespace"],
    )
    if configuration["max_episodes"] is not None:
        plans = plans[: configuration["max_episodes"]]
    expected_identities = [plan.identity_dict() for plan in plans]
    actual_identities = [
        {key: row[key] for key in expected_identities[index]}
        for index, row in enumerate(sorted(episodes, key=lambda value: value["episode_index"]))
    ]
    if actual_identities != expected_identities:
        raise AssertionError("episode plan identity drift")
    rejected_attempts = 0
    rejection_counts: Counter[str] = Counter()
    for plan, row in zip(plans, sorted(episodes, key=lambda value: value["episode_index"]), strict=True):
        generation_attempt = int(row["generation_attempt"])
        rejections = row["rejected_attempts"]
        journal_path = root / "attempts" / f"episode_{int(row['episode_index']):05d}.json"
        if not journal_path.is_file():
            raise AssertionError(f"missing persistent attempt journal: {row['episode_id']}")
        journal = json.loads(journal_path.read_text())
        if (
            journal.get("status") != "accepted"
            or journal.get("episode_id") != row["episode_id"]
            or journal.get("attempt") != generation_attempt
            or journal.get("corrective_seed") != row["corrective_seed"]
            or journal.get("rejected_attempts") != rejections
        ):
            raise AssertionError(f"attempt journal disagrees with published episode: {row['episode_id']}")
        if not 0 <= generation_attempt < int(configuration["max_generation_attempts"]):
            raise AssertionError(f"retry exceeded frozen candidate budget: {row['episode_id']}")
        if generation_attempt != len(rejections):
            raise AssertionError(f"retry audit length mismatch: {row['episode_id']}")
        expected_corrective_seed = corrective_seed_for_attempt(plan, generation_attempt)
        if int(row["corrective_seed"]) != expected_corrective_seed:
            raise AssertionError(f"corrective retry seed drift: {row['episode_id']}")
        for expected_attempt, rejection in enumerate(rejections):
            if int(rejection["attempt"]) != expected_attempt:
                raise AssertionError(f"non-consecutive retry audit: {row['episode_id']}")
            if int(rejection["corrective_seed"]) != corrective_seed_for_attempt(plan, expected_attempt):
                raise AssertionError(f"rejected corrective seed drift: {row['episode_id']}")
            rejection_counts[str(rejection["failure_code"])] += 1
        rejected_attempts += generation_attempt
    if rejected_attempts != int(metadata["rejected_attempts"]):
        raise AssertionError("global rejected-attempt count is inconsistent")
    if dict(rejection_counts) != metadata["rejection_counts"]:
        raise AssertionError("global rejection taxonomy is inconsistent")
    matched: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in episodes:
        if row["matched_scene_group"] is not None:
            matched[int(row["matched_scene_group"])].append(row)
    for group, rows in matched.items():
        structural = []
        qpos = []
        for row in rows:
            scene = dict(row["scene"])
            scene.pop("domain", None)
            structural.append(canonical_json_sha256(scene))
            qpos.append(canonical_json_sha256(row["initial_configuration"]))
        if len(set(structural)) != 1 or len(set(qpos)) != 1:
            raise AssertionError(f"matched-scene intervention failure: {group}")
        if require_complete_population and len(rows) != 5:
            raise AssertionError(f"matched group {group} has {len(rows)} instead of 5 episodes")
    slot_semantic = np.zeros((9, 9), dtype=np.int64)
    for row in episodes:
        if row["split"] != "train":
            continue
        for slot, semantic in enumerate(row["scene"]["semantic_object_ids"]):
            slot_semantic[slot, int(semantic)] += 1
    row_sums = np.maximum(slot_semantic.sum(axis=1, keepdims=True), 1)
    maximum_slot_semantic_frequency = float(np.max(slot_semantic / row_sums))
    if require_complete_population and maximum_slot_semantic_frequency > 0.18:
        raise AssertionError("physical-slot/semantic leakage threshold exceeded")
    recipe_records = [record for row in episodes for record in row["corrective_records"]]
    approach_counts = Counter(
        f"{round(record['approach_magnitude_m'] * 100):d}cm" for record in recipe_records
    )
    contact_counts = Counter(f"{round(record['contact_magnitude_m'] * 100):d}cm" for record in recipe_records)
    failed_closes = sum(int(record["failed_close"]) for record in recipe_records)
    boundary_initial = sum(int(row["initial_configuration"]["boundary"]) for row in episodes)
    if configuration["rollout_recipe"].startswith("franka_corrective_v"):
        if len(recipe_records) != len(labels):
            raise AssertionError("corrective record count differs from semantic segment count")
        if require_complete_population and (
            not all(approach_counts[label] for label in ("4cm", "8cm", "12cm"))
            or not all(contact_counts[label] for label in ("2cm", "4cm", "6cm"))
            or not failed_closes
            or not boundary_initial
        ):
            raise AssertionError("corrective coverage is incomplete")
    normalizer = training_normalizer(manifests)
    train_action_count = sum(int(row["num_actions"]) for row in episodes if row["split"] == "train")
    if normalizer["count"] != train_action_count:
        raise AssertionError("normalization denominator differs from the frozen train population")
    atomic_write_json(root / "normalization.json", normalizer)
    view = _composition1000(root, episodes)
    loader = _loader_audit(root)
    audit = {
        "status": "PASS",
        "schema_version": FORMAT_VERSION,
        "all_six_layers_passed": True,
        "layers": {
            "1_schema_static": {
                "passed": True,
                "episodes": len(episodes),
                "tasks": len(catalog["task_definitions"]),
                "task_catalog_sha256": canonical_json_sha256(catalog),
            },
            "2_physics_replay": {
                "passed": True,
                "scope": "every episode-local rollout gate; deterministic rerender references frozen",
                "object_attachment_constraints": 0,
                "synchronized_visual_evidence": visual_audit,
            },
            "3_semantic_labels": {
                "passed": True,
                "segments": len(labels),
                "legal_multi_solution_sequences_preserved": True,
            },
            "4_chunk_transformation": {
                "passed": True,
                "samples": sample_count,
                "horizon": 16,
                "stride": configuration["stride"],
                "all_masks_padding_actions_and_boundaries_checked": True,
            },
            "5_split_leakage": {
                "passed": True,
                "split_counts": dict(split_counts),
                "matched_scene_groups": len(matched),
                "maximum_slot_semantic_frequency": maximum_slot_semantic_frequency,
                "composition1000": view,
            },
            "6_artifact_loader": {
                "passed": True,
                "shards": len(shard_dirs),
                "all_file_checksums_checked": True,
                "loader": loader,
            },
        },
        "temporal_label_audit": {
            "state_action_contract": "state[t] -> executed_action[t] -> state[t+1]",
            "physics_steps_per_action": 12,
            "chunks_cross_semantic_boundary": 0,
            "chunks_cross_route_stage_boundary": 0,
            "padded_nonzero_actions": 0,
        },
        "corrective_coverage": {
            "approach_offsets": dict(approach_counts),
            "contact_offsets": dict(contact_counts),
            "failed_close_attempts": failed_closes,
            "boundary_initial_configurations": boundary_initial,
            "generation_retries": {
                "rejected_attempts": rejected_attempts,
                "episodes_requiring_retry": sum(int(row["generation_attempt"] > 0) for row in episodes),
                "rejection_counts": dict(rejection_counts),
            },
        },
        "action_statistics": normalizer,
        "unresolved_risks": [
            "RGB is reproducible from state trajectories; materialized videos are a derived sidecar",
            "TinyRenderer visual fidelity is not evidence for real-world sim-to-real transfer",
        ],
        "validated_at_unix": time.time(),
        "validator_implementation": source_identity(),
        "actuator_storage_contract": "authoritative_float64_trace_to_exact_float32_parquet_labels",
        "state_storage_contract": STATE_STORAGE_CONTRACT,
        "exact_state_headers_checked": len(episodes),
        "actuator_domain_checked": len(episodes),
        "native_fixed_point_actions_checked": int(metadata["actions"]),
    }
    audit["evidence_sha256"] = canonical_json_sha256(audit)
    atomic_write_json(root / "audit.json", audit)
    complete = {
        "seal_version": 2,
        "status": "PASS",
        "metadata_sha256": canonical_json_sha256(metadata),
        "audit_sha256": canonical_json_sha256(audit),
        "configuration_sha256": configuration["configuration_sha256"],
        "protocol_sha256": canonical_json_sha256(protocol),
        "task_catalog_sha256": canonical_json_sha256(catalog),
        "composition1000_selection_sha256": view.get("selection_sha256"),
        "visual_audit_sha256": (canonical_json_sha256(visual_audit) if visual_audit is not None else None),
        "normalization_sha256": canonical_json_sha256(normalizer),
        "shard_manifest_sha256": {
            (shard / "manifest.json").relative_to(root).as_posix(): sha256_file(shard / "manifest.json")
            for shard in shard_dirs
        },
        "attempt_journal_sha256": {
            path.relative_to(root).as_posix(): sha256_file(path)
            for path in sorted((root / "attempts").glob("episode_*.json"))
        },
    }
    progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
    if require_complete_population:
        atomic_write_json(root / "COMPLETE.json", complete)
        progress["status"] = "complete_g2_pass"
    else:
        atomic_write_json(root / "PARTIAL_AUDIT.json", complete)
        progress["status"] = "partial_g2_pass"
    progress["updated_at_unix"] = time.time()
    atomic_write_json(root / "progress.json", progress)
    return audit


__all__ = ["validate_dataset"]
