"""Validate PhysX action-rollout artifacts and measure cross-engine differences.

Placement checks are endpoint diagnostics, not the original benchmark's full
safety, contact-history, and collateral-motion certification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(inputs: Path, output: Path, *, partial=False, episode_id=None):
    manifest = json.loads((inputs / "selection.json").read_text(encoding="utf-8"))
    results = []
    for record in manifest["episodes"]:
        if episode_id is not None and record["episode_id"] != episode_id:
            continue
        directory = output / record["episode_id"]
        if partial and not (directory / "result.json").exists():
            continue
        result = json.loads((directory / "result.json").read_text())
        source = inputs / record["episode_id"] / "trajectory.npz"
        assert digest(source) == record["trajectory_sha256"] == result["source_trajectory_sha256"]
        with np.load(source, allow_pickle=False) as f:
            original = {k: f[k] for k in f.files}
        with np.load(directory / "physx_trajectory.npz", allow_pickle=False) as f:
            actual = {k: f[k] for k in f.files}
        actions = len(original["executed_action"])
        assert result["full_trajectory"] and result["actions"] == actions
        if result.get("control_mode", "cartesian-delta") == "joint-reference":
            assert result["reference_state_used_as_motor_target"]
            assert "executed_action" not in actual
            np.testing.assert_array_equal(actual["source_action"], original["executed_action"])
            np.testing.assert_array_equal(actual["requested_joint_positions"], original["arm_qpos"][1:])
        else:
            np.testing.assert_array_equal(actual["executed_action"], original["executed_action"])
        np.testing.assert_array_equal(actual["physics_step"], np.arange(actions + 1) * 12)
        np.testing.assert_allclose(actual["simulation_time"], np.arange(actions + 1) / 20, atol=1e-4)
        for key in ("arm_qpos", "arm_qvel", "object_pose_wxyz", "object_velocity"):
            np.testing.assert_allclose(actual[key][0], original[key][0], atol=2e-6)
        for array in actual.values():
            assert np.isfinite(array).all()
        assert result["physics"]["device"] == "cpu" and not result["physics"]["gpu_dynamics"]
        assert result["later_state_corrections"] == result["physics"]["object_attachment_constraints"] == 0
        assert result["max_render_pose_error_m"] <= 1e-5
        video = directory / f"{record['episode_id']}_physx.mp4"
        assert digest(video) == result["video_sha256"]
        assert digest(directory / "physx_trajectory.npz") == result["trajectory_sha256"]
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration",
                    "-of",
                    "json",
                    str(video),
                ],
                text=True,
            )
        )["streams"][0]
        assert int(probe["nb_read_frames"]) == actions + 1
        assert probe["r_frame_rate"] == "20/1"
        assert abs(float(probe["duration"]) - (actions + 1) / 20) < 0.01
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"],
            check=True,
            capture_output=True,
        )
        frames = [json.loads(s) for s in (directory / "frames.jsonl").read_text().splitlines()]
        assert len(frames) == actions + 1
        assert [frame["frame"] for frame in frames] == list(range(actions + 1))
        assert [frame["physics_step"] for frame in frames] == actual["physics_step"].tolist()
        ee_error = np.linalg.norm(
            actual["ee_pose_wxyz"][..., :3] - original["ee_pose_wxyz"][..., :3], axis=-1
        )
        object_error = np.linalg.norm(
            actual["object_pose_wxyz"][..., :3] - original["object_pose_wxyz"][..., :3], axis=-1
        )
        shard = Path(record["source_trajectory"]).parents[2]
        label_file = shard / "segment_labels.jsonl"
        shard_manifest = json.loads((shard / "manifest.json").read_text())
        assert digest(label_file) == shard_manifest["checksums"]["segment_labels.jsonl"]
        labels = [
            r for line in label_file.open() if (r := json.loads(line))["episode_id"] == record["episode_id"]
        ]
        placements = []
        for label in labels:
            i, obj = label["action_end"], label["object_id"]
            position = actual["object_pose_wxyz"][i, obj, :3]
            target = np.asarray(label["target_position_m"])
            xy_error = float(np.max(np.abs(position[:2] - target[:2])))
            z_error = float(abs(position[2] - target[2]))
            speed = float(np.linalg.norm(actual["object_velocity"][i, obj, :3]))
            placements.append(
                {
                    "object_id": obj,
                    "target_id": label["target_id"],
                    "step": i,
                    "target_position_m": target.tolist(),
                    "actual_position_m": position.tolist(),
                    "xy_error_inf_m": xy_error,
                    "z_error_m": z_error,
                    "speed_m_s": speed,
                    "source_xy_endpoint_check": xy_error <= 0.10,
                    "on_table_placement_check": xy_error <= 0.10 and z_error <= 0.03 and speed < 0.02,
                }
            )
        result.update(
            {
                "video_probe": probe,
                "video_full_decode": "PASS",
                "artifact_validation": "PASS",
                "ee_error_mean_m": np.mean(ee_error, axis=0).tolist(),
                "ee_error_max_m": np.max(ee_error, axis=0).tolist(),
                "object_final_error_max_m": float(object_error[-1].max()),
                "object_height_gain_max_m": float(
                    (actual["object_pose_wxyz"][..., 2] - actual["object_pose_wxyz"][0, :, 2]).max()
                ),
                "object_net_contact_force_max_n": float(
                    np.linalg.norm(actual["object_net_contact_force"], axis=-1).max()
                ),
                "placement_checks": placements,
                "placement_checks_passed": sum(p["on_table_placement_check"] for p in placements),
                "all_placement_endpoints_passed": all(p["on_table_placement_check"] for p in placements),
                "original_benchmark_full_success_certified": False,
                "unique_overhead_frames": len({f["rgb_sha256"] for f in frames}),
            }
        )
        (directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "episode_id",
                        "actions",
                        "artifact_validation",
                        "invalid_ik_actions",
                        "placement_checks_passed",
                        "ee_error_mean_m",
                    )
                }
            ),
            flush=True,
        )
        results.append(result)
    summary = {
        "episodes": len(results),
        "actions": sum(r["actions"] for r in results),
        "frames": sum(r["frames"] for r in results),
        "physics_substeps": sum(r["physics_substeps"] for r in results),
        "all_placement_endpoints_passed": sum(r["all_placement_endpoints_passed"] for r in results),
        "placement_checks_passed": sum(r["placement_checks_passed"] for r in results),
        "placement_checks_total": sum(len(r["placement_checks"]) for r in results),
        "invalid_ik_actions": sum(r["invalid_ik_actions"] for r in results),
        "results": results,
    }
    (output / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("artifacts/isaac_dataset_replay_20261002/inputs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/isaac_physx_actions_20261002/videos"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    evaluate(args.inputs, args.output, partial=args.partial)


if __name__ == "__main__":
    main()
