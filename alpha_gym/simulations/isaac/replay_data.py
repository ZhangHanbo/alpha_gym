"""Prepare immutable recorded-state inputs for Isaac RTX dataset rerendering.

This restores measured PyBullet states; it does not execute a policy in PhysX.
Run preparation in the alpha_gym development environment, not Isaac's Python.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_matrices(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses)
    shape = poses.shape[:-1]
    matrices = np.broadcast_to(np.eye(4), (*shape, 4, 4)).copy()
    matrices[..., :3, 3] = poses[..., :3]
    matrices[..., :3, :3] = (
        Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix().reshape(*shape, 3, 3)
    )
    return matrices


def forward_kinematics(
    urdf: Path, qpos: np.ndarray, widths: np.ndarray, base_pose: np.ndarray
) -> dict[str, np.ndarray]:
    """URDF link frames, without link inertial/COM offsets; all T states in one pass."""
    root = ET.parse(urdf).getroot()
    joints = list(root.findall("joint"))
    children = {j.find("child").attrib["link"] for j in joints}
    base = next(link.attrib["name"] for link in root.findall("link") if link.attrib["name"] not in children)
    transforms = {base: np.broadcast_to(pose_matrices(base_pose), (len(qpos), 4, 4)).copy()}
    values = {f"panda_joint{i + 1}": qpos[:, i] for i in range(7)}
    values.update(panda_finger_joint1=widths / 2, panda_finger_joint2=widths / 2)
    while joints:
        pending = []
        for joint in joints:
            parent, child = joint.find("parent").attrib["link"], joint.find("child").attrib["link"]
            if parent not in transforms:
                pending.append(joint)
                continue
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            constant = np.eye(4)
            constant[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            constant[:3, 3] = xyz
            motion = np.broadcast_to(np.eye(4), (len(qpos), 4, 4)).copy()
            if joint.attrib["type"] != "fixed":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                q = values[joint.attrib["name"]]
                if joint.attrib["type"] == "prismatic":
                    motion[:, :3, 3] = q[:, None] * axis
                else:
                    motion[:, :3, :3] = Rotation.from_rotvec(q[:, None] * axis).as_matrix()
            transforms[child] = transforms[parent] @ constant @ motion
        if len(pending) == len(joints):
            raise ValueError("URDF has disconnected/cyclic joints")
        joints = pending
    return transforms


def prepare(root: Path, output: Path, count: int = 10) -> dict:
    import pybullet_data

    from alpha_gym.benchmarks.causal_dual_franka_composition.render import _scene_from_row

    root, output = root.resolve(), output.resolve()
    if count <= 0 or output == root or root in output.parents:
        raise ValueError("positive count and an output outside the immutable dataset required")
    complete = json.loads((root / "COMPLETE.json").read_text())
    if complete["status"] != "PASS":
        raise ValueError("dataset is not complete")
    protocol = json.loads((root / "protocol.json").read_text())
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if protocol_hash != complete["protocol_sha256"]:
        raise ValueError("dataset protocol checksum mismatch")
    rows = []
    for file in sorted(root.glob("shards/shard_*/episodes.jsonl")):
        shard_manifest = json.loads(file.with_name("manifest.json").read_text())
        if sha256(file) != shard_manifest["checksums"]["episodes.jsonl"]:
            raise ValueError(f"episode metadata checksum mismatch: {file}")
        rows.extend(row for line in file.open() if (row := json.loads(line))["split"] == "train")
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: r["episode_index"]):
        if row["program_id"] not in seen:
            selected.append(row)
            seen.add(row["program_id"])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError("insufficient distinct training programs")
    output.mkdir(parents=True, exist_ok=True)
    original_urdf = Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf"
    expected = protocol["implementation_contract"]["panda_urdf_sha256"]
    if sha256(original_urdf) != expected:
        raise ValueError("installed Panda URDF differs from the frozen dataset")
    shutil.copytree(original_urdf.parent, output / "panda", dirs_exist_ok=True)
    records = []
    for index, row in enumerate(selected):
        trajectory = root / row["trajectory"]
        shard = trajectory.parents[2]
        checksums = json.loads((shard / "manifest.json").read_text())["checksums"]
        if sha256(trajectory) != checksums[trajectory.relative_to(shard).as_posix()]:
            raise ValueError(f"trajectory checksum mismatch: {trajectory}")
        scene = _scene_from_row(row)
        if scene.sha256 != row["scene_sha256"]:
            raise ValueError("scene checksum mismatch")
        spec = scene.runtime_scene.to_scene_spec().to_dict()
        with np.load(trajectory, allow_pickle=False) as loaded:
            data = {key: loaded[key] for key in loaded.files}
        frames = len(data["arm_qpos"])
        assert frames == row["num_frames"] == row["num_actions"] + 1
        assert np.all(np.diff(data["physics_step"]) == 12)
        assert np.all(np.diff(data["control_step"]) == 1)
        fk, errors = {}, {}
        for arm, robot in enumerate(spec["robots"]):
            transforms = forward_kinematics(
                original_urdf,
                data["arm_qpos"][:, arm],
                data["gripper_width_m"][:, arm],
                np.asarray(robot["base_pose"]),
            )
            for link, matrices in transforms.items():
                fk[f"{robot['name']}__{link}"] = matrices
            expected_ee = pose_matrices(data["ee_pose_wxyz"][:, arm])
            ee = transforms["panda_grasptarget"]
            pos_error = np.linalg.norm(ee[:, :3, 3] - expected_ee[:, :3, 3], axis=1)
            angle_error = Rotation.from_matrix(
                ee[:, :3, :3].transpose(0, 2, 1) @ expected_ee[:, :3, :3]
            ).magnitude()
            errors[robot["name"]] = {
                "max_ee_position_error_m": float(pos_error.max()),
                "max_ee_rotation_error_rad": float(angle_error.max()),
            }
            if pos_error.max() > 0.001 or angle_error.max() > 0.002:
                raise ValueError(f"Panda kinematics mismatch: {errors}")
        directory = output / row["episode_id"]
        directory.mkdir(exist_ok=True)
        shutil.copy2(trajectory, directory / "trajectory.npz")
        np.savez_compressed(directory / "link_poses.npz", **fk)
        row_copy = {
            k: row[k]
            for k in (
                "episode_id",
                "episode_index",
                "program_id",
                "program",
                "task_kind",
                "route_summary",
                "scene",
                "scene_sha256",
                "split",
                "num_actions",
                "num_frames",
            )
        }
        record = {
            **row_copy,
            "index": index,
            "scene_spec": spec,
            "source_trajectory": str(trajectory),
            "trajectory_sha256": sha256(trajectory),
            "link_poses_sha256": sha256(directory / "link_poses.npz"),
            "kinematic_validation": errors,
        }
        (directory / "episode.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        records.append(record)
        print(json.dumps({"prepared": row["episode_id"], "frames": frames, "errors": errors}), flush=True)
    manifest = {
        "mode": "recorded_state_replay",
        "new_physics_rollout": False,
        "dataset_root": str(root),
        "dataset_id": root.name,
        "selection": "ascending episode_index; first occurrence of each distinct train program_id",
        "fps": 20,
        "frame_stride": 1,
        "episodes": records,
        "panda_urdf_sha256": expected,
        "source_complete": complete,
        "frozen_simulator_configuration": protocol["implementation_contract"]["simulator_configuration"],
    }
    (output / "selection.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    prepare(args.dataset, args.output, args.count)


if __name__ == "__main__":
    main()
