"""Deterministic RGB materialization from an audited state trajectory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
from alpha_gym.benchmarks.causal_dual_franka_composition.format import (
    CAMERA_NAMES,
    atomic_write_json,
    read_jsonl,
    sha256_file,
)
from alpha_gym.benchmarks.causal_dual_franka_composition.npz import CachedNpzArchive
from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config
from alpha_gym.benchmarks.causal_dual_franka_composition.scene import (
    CompositionSceneSpec,
)


def _scene_from_row(row: dict[str, Any]) -> CompositionSceneSpec:
    value = row["scene"]
    return CompositionSceneSpec(
        seed=int(value["seed"]),
        legacy_colors=tuple(value["legacy_colors"]),
        half_extents_m=tuple(value["half_extents_m"]),
        initial_sources=tuple(value["initial_sources"]),
        initial_positions=tuple(tuple(item) for item in value["initial_positions"]),
        initial_yaws=tuple(value["initial_yaws"]),
        semantic_object_ids=tuple(value["semantic_object_ids"]),
        domain=value["domain"],
        geometry_version=value["geometry_version"],
    )


def restore_frame(env: CausalDualFrankaEnv, trajectory: Any, frame_index: int) -> None:
    """Restore one recorded T+1 state without advancing dynamics."""

    if not {"finger_qpos", "finger_qvel"} <= set(trajectory):
        raise ValueError("trajectory lacks individual finger state; regenerate with the exact-state producer")

    for arm_index, name in enumerate(("left", "right")):
        robot = env.world.robots[name]
        robot.reset(
            trajectory["arm_qpos"][frame_index, arm_index],
            width_m=float(trajectory["gripper_width_m"][frame_index, arm_index]),
        )
        for joint_id, velocity in zip(
            robot.arm_joint_ids,
            trajectory["arm_qvel"][frame_index, arm_index],
            strict=True,
        ):
            position = env.world.p.getJointState(
                robot.body_id,
                joint_id,
                physicsClientId=env.world.client,
            )[0]
            env.world.p.resetJointState(
                robot.body_id,
                joint_id,
                targetValue=float(position),
                targetVelocity=float(velocity),
                physicsClientId=env.world.client,
            )
        for joint_id, position, velocity in zip(
            robot.finger_joint_ids,
            trajectory["finger_qpos"][frame_index, arm_index],
            trajectory["finger_qvel"][frame_index, arm_index],
            strict=True,
        ):
            env.world.p.resetJointState(
                robot.body_id,
                joint_id,
                targetValue=float(position),
                targetVelocity=float(velocity),
                physicsClientId=env.world.client,
            )
    for object_index, name in enumerate(env.world.object_names):
        pose = trajectory["object_pose_wxyz"][frame_index, object_index]
        env.world.p.resetBasePositionAndOrientation(
            env.world.object_body_id(name),
            pose[:3].tolist(),
            (pose[4], pose[5], pose[6], pose[3]),
            physicsClientId=env.world.client,
        )
        velocity = trajectory["object_velocity"][frame_index, object_index]
        env.world.p.resetBaseVelocity(
            env.world.object_body_id(name),
            linearVelocity=velocity[:3].tolist(),
            angularVelocity=velocity[3:].tolist(),
            physicsClientId=env.world.client,
        )
    env.world.physics_step = int(trajectory["physics_step"][frame_index])
    env.world.control_step = int(trajectory["control_step"][frame_index])
    env.world.p.performCollisionDetection(physicsClientId=env.world.client)


def render_episode_frames(
    root: Path,
    episode: dict[str, Any],
    frame_indices: list[int],
    *,
    diagnostics: list[dict[str, Any]] | None = None,
) -> list[dict[str, np.ndarray]]:
    protocol_path = root / "protocol.json"
    if protocol_path.is_file():
        from alpha_gym.benchmarks.causal_dual_franka_composition.dataset import _implementation_contract

        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        frozen = protocol.get("implementation_contract", {})
        current = _implementation_contract()
        for key in (
            "source_bundle_sha256",
            "simulator_configuration_sha256",
            "panda_urdf_sha256",
            "loaded_dependencies",
            "renderer",
        ):
            if key not in frozen or frozen[key] != current[key]:
                raise ValueError(
                    f"renderer producer identity changed: {key}; materialize with the frozen producer"
                )
    trajectory = CachedNpzArchive(root / episode["trajectory"])
    scene = _scene_from_row(episode)
    frames: list[dict[str, np.ndarray]] = []
    try:
        with CausalDualFrankaEnv(
            scene=scene.runtime_scene,
            config=composition_sim_config(),
        ) as env:
            for frame_index in frame_indices:
                restore_frame(env, trajectory, frame_index)
                rendered = {camera: env.world.render(camera).rgb for camera in CAMERA_NAMES}
                frames.append(rendered)
                if diagnostics is not None:
                    diagnostics.append(
                        {
                            "frame_index": frame_index,
                            "cameras": {
                                name: dict(value) for name, value in env.world.last_render_diagnostics.items()
                            },
                        }
                    )
    finally:
        trajectory.close()
    return frames


def _composite(images: dict[str, np.ndarray], label: str) -> np.ndarray:
    overhead = images["base_0_rgb"]
    wrists = []
    for name in ("left_wrist_0_rgb", "right_wrist_0_rgb"):
        image = images[name]
        width = round(image.shape[1] * overhead.shape[0] / image.shape[0])
        wrists.append(cv2.resize(image, (width, overhead.shape[0]), interpolation=cv2.INTER_AREA))
    canvas = np.concatenate((overhead, *wrists), axis=1)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (23, 31, 42), -1)
    cv2.putText(
        canvas,
        label,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (244, 246, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_visual_evidence(root: Path, *, episodes_per_split: int = 1) -> dict[str, Any]:
    """Materialize synchronized evidence for every benchmark split."""

    root = Path(root).resolve()
    rows = [
        row for shard in sorted(root.glob("shards/shard_*")) for row in read_jsonl(shard / "episodes.jsonl")
    ]
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for row in rows:
        if counts.get(row["split"], 0) >= episodes_per_split:
            continue
        selected.append(row)
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    output = root / "evidence"
    output.mkdir(parents=True, exist_ok=True)
    video_path = output / "synchronized_visual_audit.mp4"
    still_paths: list[Path] = []
    video_frames: list[np.ndarray] = []
    rendered_records: list[dict[str, Any]] = []
    for episode in selected:
        trajectory = CachedNpzArchive(root / episode["trajectory"])
        try:
            frame_count = len(trajectory["arm_qpos"])
            segment_ids = trajectory["semantic_segment_id"]
            candidates = {0, frame_count - 1}
            candidates.update(int(index) for index in np.linspace(0, frame_count - 1, 7))
            candidates.update(int(index) for index in np.flatnonzero(np.diff(segment_ids) != 0) + 1)
            frame_indices = sorted(candidates)
        finally:
            trajectory.close()
        rendered = render_episode_frames(root, episode, frame_indices)
        for frame_index, images in zip(frame_indices, rendered, strict=True):
            composite = _composite(
                images,
                f"{episode['split']} | {episode['episode_id']} | frame {frame_index}",
            )
            video_frames.extend([composite] * 4)
        still = output / f"{episode['split']}_{episode['episode_id']}_initial.png"
        imageio.imwrite(still, rendered[0]["base_0_rgb"])
        still_paths.append(still)
        rendered_records.append(
            {
                "episode_id": episode["episode_id"],
                "split": episode["split"],
                "frames": frame_indices,
                "scene_sha256": episode["scene_sha256"],
            }
        )
    imageio.mimwrite(
        video_path,
        np.stack(video_frames),
        fps=12,
        codec="libx264",
        quality=8,
        macro_block_size=2,
    )
    evidence = {
        "passed": True,
        "episodes": rendered_records,
        "camera_names": list(CAMERA_NAMES),
        "synchronization": "all three images restored from the same recorded T+1 frame",
        "video": video_path.relative_to(root).as_posix(),
        "video_sha256": sha256_file(video_path),
        "stills": {path.relative_to(root).as_posix(): sha256_file(path) for path in still_paths},
    }
    atomic_write_json(output / "visual_audit.json", evidence)
    return evidence


__all__ = ["render_episode_frames", "render_visual_evidence", "restore_frame"]
