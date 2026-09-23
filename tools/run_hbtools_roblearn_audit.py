"""Run the hbtools roblearn-data manifest audits over a sharded dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _join_manifests(root: Path, filename: str, output: Path) -> int:
    count = 0
    with output.open("wb") as destination:
        for shard in sorted(root.glob("shards/shard_*")):
            source = shard / filename
            if not source.is_file():
                raise FileNotFoundError(f"missing {filename} in {shard}")
            with source.open("rb") as handle:
                for line in handle:
                    if line.strip():
                        destination.write(line)
                        count += 1
    return count


def _run_audit(
    auditor: Path,
    manifest: Path,
    *,
    id_field: str,
    source_field: str,
    required: tuple[str, ...],
    group_by: tuple[str, ...],
) -> dict[str, object]:
    command = [
        sys.executable,
        str(auditor),
        str(manifest),
        "--id-field",
        id_field,
        "--source-field",
        source_field,
    ]
    for field in required:
        command.extend(("--required", field))
    for field in group_by:
        command.extend(("--group-by", field))
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"hbtools audit emitted invalid JSON: {result.stdout}") from exc
    if result.returncode != 0 or not report.get("ok"):
        raise RuntimeError(f"hbtools audit failed: {json.dumps(report, ensure_ascii=False)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--auditor",
        type=Path,
        default=os.environ.get("HBTOOLS_ROBLEARN_AUDITOR"),
        help="path to audit_records.py (or set HBTOOLS_ROBLEARN_AUDITOR)",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    if args.auditor is None:
        parser.error("--auditor is required unless HBTOOLS_ROBLEARN_AUDITOR is set")
    auditor = args.auditor.resolve()
    if not (root / "COMPLETE.json").is_file():
        raise RuntimeError("refusing hbtools final audit without COMPLETE.json")
    if not auditor.is_file():
        raise FileNotFoundError(auditor)

    evidence = root / "evidence" / "hbtools_roblearn_data"
    evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="alpha_gym_hbtools_audit_") as temp_name:
        temporary = Path(temp_name)
        episode_manifest = temporary / "episodes.jsonl"
        segment_manifest = temporary / "segment_labels.jsonl"
        episode_count = _join_manifests(root, "episodes.jsonl", episode_manifest)
        segment_count = _join_manifests(root, "segment_labels.jsonl", segment_manifest)

        episode_report = _run_audit(
            auditor,
            episode_manifest,
            id_field="episode_id",
            source_field="task_id",
            required=(
                "split",
                "task_kind",
                "scene_sha256",
                "trajectory",
                "rollout_audit",
                "generation_attempt",
            ),
            group_by=("split", "task_kind", "generation_attempt"),
        )
        segment_report = _run_audit(
            auditor,
            segment_manifest,
            id_field="segment_id",
            source_field="episode_id",
            required=(
                "split",
                "task_id",
                "route",
                "teacher_input.start_observation.frame_index",
                "teacher_input.end_observation.frame_index",
            ),
            group_by=("split", "route"),
        )

    episode_path = evidence / "episode_manifest_audit.json"
    segment_path = evidence / "segment_manifest_audit.json"
    episode_path.write_text(
        json.dumps(episode_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    segment_path.write_text(
        json.dumps(segment_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": "PASS",
        "skill": "hbtools/skills/roblearn-data",
        "auditor": str(auditor),
        "auditor_sha256": _sha256(auditor),
        "episode_count": episode_count,
        "segment_count": segment_count,
        "episode_report": str(episode_path.relative_to(root)),
        "episode_report_sha256": _sha256(episode_path),
        "segment_report": str(segment_path.relative_to(root)),
        "segment_report_sha256": _sha256(segment_path),
    }
    summary_path = evidence / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
