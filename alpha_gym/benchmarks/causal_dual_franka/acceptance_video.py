"""Package-owned dual-Franka visual acceptance and recording workflow."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv, make_scene_spec
from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert
from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task
from alpha_gym.benchmarks.causal_dual_franka.scene import instruction_for, target_position
from alpha_gym.benchmarks.causal_dual_franka.video import DemoVideoRecorder
from alpha_gym.simulations.pybullet.action import (
    ACTION_CONTRACT,
    ArmCartesianAction,
    DualCartesianAction,
    encode_action,
    world_rotation_delta,
)
from alpha_gym.simulations.runtime_v2 import ActionCommand
from alpha_gym.video_artifacts import probe_video, write_review_sheet


@dataclass(frozen=True)
class FrankaPlacementRunConfig:
    """Configuration for one reproducible tabletop placement acceptance run."""

    output_dir: Path = Path("artifacts/causal_dual_franka_tabletop_placement_e2e")
    seed: int = 0
    direction: str = "left_to_right"
    strategy: str = "air"


@dataclass(frozen=True)
class FrankaPlacementRunResult:
    passed: bool
    video_path: Path
    report_path: Path
    review_path: Path
    report: dict[str, object]


def _direct_instruction(scene, source: int, rank: int) -> str:
    members = [index for index, value in enumerate(scene.initial_sources) if value == source]
    physical_id = sorted(members, key=lambda index: scene.half_extents_m[index])[rank]
    return instruction_for(scene.semantic_object_ids[physical_id], source, source)


def _run_expert_clip(
    path: Path,
    *,
    title: str,
    seed: int,
    instruction: str,
    strategy: str = "air",
) -> dict:
    scene = make_scene_spec(seed)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        recorder = DemoVideoRecorder(env, capture_every=7, chapter_title=title)
        recorder.capture("task_start", instruction, True)
        recorder.add_hold(count=12)
        result = ClosedLoopDualFrankaExpert(
            env,
            frame_callback=recorder.capture,
            handover_strategy=strategy,
        ).run(instruction)
        recorder.add_hold(count=16)
        recorder.write(path, fps=12)
        phases = {event.phase for event in result.reasoning}
        return {
            "title": title,
            "seed": seed,
            "strategy": strategy,
            "result": asdict(result),
            "dual_contact": "handover_dual_contact" in phases,
            "load_transfer": "handover_load_transfer" in phases,
            "table_relay_complete": "handover_table_relay_complete" in phases,
            "minimum_forbidden_distance_m": env.minimum_forbidden_distance_m,
            "object_attachment_constraints": env.manifest["constraints"]["object_attachment_constraints"],
        }


def run_tabletop_placement(
    config: FrankaPlacementRunConfig | None = None,
) -> FrankaPlacementRunResult:
    """Execute, record, and audit one cross-table physical placement."""

    config = config or FrankaPlacementRunConfig()
    if config.direction not in {"left_to_right", "right_to_left"}:
        raise ValueError("direction must be 'left_to_right' or 'right_to_left'")
    if config.strategy not in {"air", "table"}:
        raise ValueError("strategy must be 'air' or 'table'")
    output_dir = config.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "franka_tabletop_block_placement_e2e.mp4"
    review_path = output_dir / "video_review_12_frames.png"
    report_path = output_dir / "e2e_report.json"
    scene = make_scene_spec(config.seed)
    task = make_cross_table_task(scene, direction=config.direction)
    chapter = f"FRANKA TABLETOP PLACEMENT | {config.direction} | {config.strategy}"
    episode = _run_expert_clip(
        video_path,
        title=chapter,
        seed=config.seed,
        instruction=task.instruction,
        strategy=config.strategy,
    )
    passed = bool(episode["result"]["success"])
    write_review_sheet(video_path, review_path)
    report: dict[str, object] = {
        "schema": "alpha_gym.causal_dual_franka.tabletop_placement.e2e.v1",
        "passed": passed,
        "task": {
            "instruction": task.instruction,
            "direction": config.direction,
            "strategy": config.strategy,
        },
        "episode": episode,
        "video": {
            "path": str(video_path),
            "review_sheet": str(review_path),
            **probe_video(video_path),
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not passed:
        raise RuntimeError(f"Franka tabletop placement failed; see {report_path}")
    return FrankaPlacementRunResult(
        passed=True,
        video_path=video_path,
        report_path=report_path,
        review_path=review_path,
        report=report,
    )


def _dual_action(env, targets, orientations, widths, *, translation_step: float = 0.008):
    arms = {}
    for name in env.robot_names:
        pose = env.world.robots[name].ee_pose_wxyz()
        delta_position = np.clip(
            np.asarray(targets[name], dtype=np.float64) - pose[:3],
            -translation_step,
            translation_step,
        )
        delta_rotation = world_rotation_delta(pose[3:], orientations[name])
        rotation_norm = float(np.linalg.norm(delta_rotation))
        if rotation_norm > 0.06:
            delta_rotation *= 0.06 / rotation_norm
        arms[name] = ArmCartesianAction(delta_position, delta_rotation, widths[name])
    return encode_action(DualCartesianAction(arms["left"], arms["right"]))


def _move_dual(
    env,
    recorder,
    targets,
    orientations,
    widths,
    *,
    phase: str,
    timeout: int = 240,
    tolerance: float = 0.010,
    translation_step: float = 0.008,
) -> None:
    for _ in range(timeout):
        errors = {
            name: float(np.linalg.norm(np.asarray(targets[name]) - env.world.robots[name].ee_pose_wxyz()[:3]))
            for name in env.robot_names
        }
        if max(errors.values()) <= tolerance:
            recorder.capture(
                phase,
                f"both goals reached; max error {1000 * max(errors.values()):.1f} mm",
                True,
            )
            return
        result = env.step(
            _dual_action(
                env,
                targets,
                orientations,
                widths,
                translation_step=translation_step,
            )
        )
        recorder.capture(phase, f"atomic scale={result.info['supervisor']['executed_scale']:.3f}")
    raise RuntimeError(f"{phase}: synchronized Cartesian tracking timed out")


def _run_simultaneous_clip(path: Path) -> dict:
    scene = make_scene_spec(4)
    selected = {}
    for name, source in (("left", 0), ("right", 2)):
        members = [index for index, value in enumerate(scene.initial_sources) if value == source]
        selected[name] = sorted(members, key=lambda index: scene.half_extents_m[index])[1]
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        recorder = DemoVideoRecorder(
            env,
            capture_every=5,
            chapter_title="04 SIMULTANEOUS DUAL PICK-PLACE",
        )
        recorder.capture("task_start", "two independent objects, one atomic dual-arm command stream", True)
        helper = ClosedLoopDualFrankaExpert(env)
        orientations = {}
        object_names = {}
        pregrasp = {}
        grasp = {}
        for name, physical_id in selected.items():
            object_names[name] = f"block_{physical_id}"
            pose = env.world.entity_state(object_names[name]).pose_wxyz
            yaw = env.world.p.getEulerFromQuaternion((pose[4], pose[5], pose[6], pose[3]))[2]
            orientations[name] = helper._orientation_for(name, float(yaw))
            pregrasp[name] = pose[:3].copy()
            pregrasp[name][2] += 0.18
            grasp[name] = pose[:3].copy()
            grasp[name][2] += 0.020
            env.supervisor.set_allowed_contact(name, object_names[name])
        widths = {"left": 0.08, "right": 0.08}
        _move_dual(env, recorder, pregrasp, orientations, widths, phase="dual_pregrasp")
        _move_dual(
            env,
            recorder,
            grasp,
            orientations,
            widths,
            phase="dual_approach",
            translation_step=0.004,
            tolerance=0.006,
        )
        for _ in range(36):
            env.step(_dual_action(env, grasp, orientations, {"left": 0.0, "right": 0.0}))
            for name in env.robot_names:
                env.grasps.update(name, object_names[name])
            recorder.capture("dual_close", "both physical grippers closing")
        evidence = {name: env.grasps.update(name, object_names[name]) for name in env.robot_names}
        if not all(value.state == "STABLE" for value in evidence.values()):
            raise RuntimeError(f"simultaneous bilateral grasp failed: {evidence}")
        lift = {
            name: env.world.robots[name].ee_pose_wxyz()[:3] + np.asarray((0.0, 0.0, 0.16))
            for name in env.robot_names
        }
        _move_dual(
            env,
            recorder,
            lift,
            orientations,
            {"left": 0.0, "right": 0.0},
            phase="dual_lift",
        )
        desired_objects = {}
        transfer = {}
        descend = {}
        for name, physical_id in selected.items():
            source = 0 if name == "left" else 2
            semantic_id = scene.semantic_object_ids[physical_id]
            extent = scene.half_extents_m[physical_id]
            desired_objects[name] = target_position(semantic_id, source, extent)
            object_pose = env.world.entity_state(object_names[name]).pose_wxyz
            offset = env.world.robots[name].ee_pose_wxyz()[:3] - object_pose[:3]
            transfer[name] = desired_objects[name] + offset + np.asarray((0.0, 0.0, 0.16))
            descend[name] = desired_objects[name] + offset + np.asarray((0.0, 0.0, 0.002))
        _move_dual(
            env,
            recorder,
            transfer,
            orientations,
            {"left": 0.0, "right": 0.0},
            phase="dual_transfer",
            translation_step=0.006,
        )
        _move_dual(
            env,
            recorder,
            descend,
            orientations,
            {"left": 0.0, "right": 0.0},
            phase="dual_descend",
            translation_step=0.003,
            tolerance=0.006,
        )
        for _ in range(28):
            env.step(_dual_action(env, descend, orientations, {"left": 0.08, "right": 0.08}))
            recorder.capture("dual_release", "both objects released without attachment constraints")
        distances = {
            name: float(
                np.linalg.norm(
                    env.world.entity_state(object_names[name]).pose_wxyz[:2] - desired_objects[name][:2]
                )
            )
            for name in env.robot_names
        }
        success = max(distances.values()) <= 0.045
        recorder.capture(
            "verify_success" if success else "failure",
            (
                f"dual target error: left={1000 * distances['left']:.1f} mm, "
                f"right={1000 * distances['right']:.1f} mm"
            ),
            True,
        )
        recorder.add_hold(count=16)
        recorder.write(path, fps=12)
        if not success:
            raise RuntimeError(f"simultaneous target verification failed: {distances}")
        return {
            "title": "04 SIMULTANEOUS DUAL PICK-PLACE",
            "success": success,
            "target_error_m": distances,
            "minimum_forbidden_distance_m": env.minimum_forbidden_distance_m,
            "object_attachment_constraints": env.manifest["constraints"]["object_attachment_constraints"],
        }


def _run_collision_clip(path: Path) -> dict:
    scene = make_scene_spec(7)
    with CausalDualFrankaEnv(scene=scene) as env:
        env.reset()
        recorder = DemoVideoRecorder(env, capture_every=1, chapter_title="09 COLLISION REJECT + RECOVERY")
        recorder.capture(
            "task_start",
            "adversarial inward command; central supervisor remains the only writer",
            True,
        )
        inward = np.zeros(14)
        inward[[0, 7]] = (0.035, -0.035)
        inward[[6, 13]] = 0.08
        rejected = False
        codes = set()
        for _ in range(20):
            result = env.step(ActionCommand(inward, ACTION_CONTRACT, "world"))
            step_codes = {event["code"] for event in result.info["supervisor"]["safety_events"]}
            codes.update(step_codes)
            recorder.capture(
                "collision_supervisor",
                "accepted" if result.info["supervisor"]["accepted"] else "unsafe command rejected atomically",
                not result.info["supervisor"]["accepted"],
            )
            if not result.info["supervisor"]["accepted"]:
                rejected = True
                break
        outward = np.zeros(14)
        outward[[0, 7]] = (-0.035, 0.035)
        outward[[6, 13]] = 0.08
        for _ in range(10):
            env.step(ActionCommand(outward, ACTION_CONTRACT, "world"))
            recorder.capture("safe_recovery", "arms retreat after deterministic rejection")
        recorder.capture(
            "verify_success" if rejected else "failure",
            "zero arm-arm penetration; recovery command accepted",
            True,
        )
        recorder.add_hold(count=18)
        recorder.write(path, fps=12)
        return {
            "title": "09 COLLISION REJECT + RECOVERY",
            "success": rejected and env.minimum_forbidden_distance_m >= -1e-5,
            "safety_codes": sorted(codes),
            "minimum_forbidden_distance_m": env.minimum_forbidden_distance_m,
        }


def _concat(clips: list[Path], output: Path) -> None:
    concat_file = output.with_suffix(".concat.txt")
    concat_file.write_text(
        "".join(f"file '{clip.resolve()}'\n" for clip in clips),
        encoding="utf-8",
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(output),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/dual_franka_visual_acceptance.mp4"))
    parser.add_argument("--report", type=Path, default=Path("output/dual_franka_visual_acceptance.json"))
    args = parser.parse_args()
    clips_dir = args.output.parent / "dual_franka_visual_acceptance_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    report: list[dict] = []

    def save_report(*, complete: bool = False, video: bool = False, error: str | None = None) -> dict:
        payload = {
            "video": str(args.output) if video else None,
            "chapters": report,
            "complete": complete,
            "passed": complete
            and len(report) == 9
            and error is None
            and all(item.get("result", {}).get("success", item.get("success", False)) for item in report),
            "error": error,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(args.report)
        return payload

    def run_chapter(function, clip: Path, **kwargs) -> None:
        try:
            item = function(clip, **kwargs)
        except Exception as exc:
            item = {"video": str(clip), "success": False, "error": f"{type(exc).__name__}: {exc}"}
        report.append(item)
        if clip.is_file() and clip.stat().st_size:
            clips.append(clip)
        save_report()

    save_report()

    direct_cases = (
        ("01 LEFT DIRECT PICK-PLACE", 4, 0, 2),
        ("02 CENTER ASSIGNMENT + PICK-PLACE", 4, 1, 1),
        ("03 RIGHT DIRECT PICK-PLACE", 4, 2, 0),
    )
    for index, (title, seed, source, rank) in enumerate(direct_cases, start=1):
        scene = make_scene_spec(seed)
        clip = clips_dir / f"{index:02d}_direct.mp4"
        run_chapter(
            _run_expert_clip,
            clip,
            title=title,
            seed=seed,
            instruction=_direct_instruction(scene, source, rank),
        )

    simultaneous_clip = clips_dir / "04_simultaneous.mp4"
    run_chapter(_run_simultaneous_clip, simultaneous_clip)

    transfer_cases = (
        ("05 RELIABLE RELAY LEFT TO RIGHT", 0, "left_to_right", "table"),
        ("06 RELIABLE RELAY RIGHT TO LEFT", 0, "right_to_left", "table"),
        ("07 AIR HANDOVER LEFT TO RIGHT", 0, "left_to_right", "air"),
        ("08 AIR HANDOVER RIGHT TO LEFT", 0, "right_to_left", "air"),
    )
    for index, (title, seed, direction, strategy) in enumerate(transfer_cases, start=5):
        scene = make_scene_spec(seed)
        task = make_cross_table_task(scene, direction=direction)
        clip = clips_dir / f"{index:02d}_{strategy}_{direction}.mp4"
        run_chapter(
            _run_expert_clip,
            clip,
            title=title,
            seed=seed,
            instruction=task.instruction,
            strategy=strategy,
        )

    collision_clip = clips_dir / "09_collision.mp4"
    run_chapter(_run_collision_clip, collision_clip)
    # Preserve all chapter outcomes even if encoding fails or a physical
    # gate fails.  The exit status, never existence of an MP4, signals success.
    save_report(complete=True)
    error = None
    video = False
    try:
        if clips:
            _concat(clips, args.output)
            video = True
        else:
            error = "no chapter produced a video"
    except Exception as exc:
        error = f"video assembly failed: {type(exc).__name__}: {exc}"
    payload = save_report(complete=True, video=video, error=error)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
