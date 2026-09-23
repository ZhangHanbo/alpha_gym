"""Package API for solving, executing, auditing, and recording canonical T08."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import platform
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.executor import (
    T08PhysicalExecutor,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.motion_planning import (
    SerialArmMotionPlanner,
    prepare_mplib_urdf,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.tamp import (
    TAMPAction,
    schedule_t08,
    solve_t08,
)
from alpha_gym.benchmarks.causal_dual_flexiv_tabletop_rearrangement.world import (
    TabletopRearrangementWorld,
)
from alpha_gym.video_artifacts import probe_video, write_review_sheet

DEFAULT_OUTPUT = Path("artifacts/dual_flexiv_tabletop_rearrangement_t08_e2e_v1")
SRDF = (
    Path(__file__).resolve().parent / "assets"
    / "r1_dual_flexiv_umi3.srdf"
)
PHASE_LABELS = {
    "clear_table": "Move to clearance plane",
    "clear_table_verify": "Verify clearance pose",
    "approach": "Collision-free approach",
    "align_approach": "Align above target",
    "align_approach_verify": "Verify pre-grasp pose",
    "descend": "Guarded Cartesian descent",
    "descend_verify": "Verify contact pose",
    "close": "Close parallel gripper",
    "preload": "Establish grasp force",
    "lift": "Lift and verify grasp",
    "lift_verify": "Verify stable lift",
    "loaded_lift": "Lift carried object",
    "loaded_translate": "Transport carried object",
    "release": "Release object",
    "settle": "Allow object to settle",
    "retreat": "Retract from contact",
    "clear_receptacle": "Clear receptacle",
    "clear_table_workspace": "Clear source workspace",
    "clear_bin_workspace": "Clear bin workspace",
    "contact": "Contact drawer handle",
    "grasp_handle": "Grasp drawer handle",
    "preload_handle": "Preload handle grasp",
    "actuate": "Constrained drawer motion",
    "release_handle": "Release drawer handle",
    "clear_shared_workspace": "Clear shared workspace",
    "clear_drawer_workspace": "Clear drawer workspace",
}


@dataclass(frozen=True)
class T08RunConfig:
    output_dir: Path = DEFAULT_OUTPUT
    render: bool = True
    solver_timeout_s: float = 60.0
    asset_root: Path | None = None


@dataclass(frozen=True)
class T08RunResult:
    passed: bool
    video_path: Path
    report_path: Path
    report: dict[str, object]


def _git_revision(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _action_record(action: TAMPAction) -> dict[str, object]:
    return {"name": action.name, "arguments": [str(value) for value in action.arguments]}


class VideoRecorder:
    """Throttled annotated RGB recorder driven by executor phase callbacks."""

    def __init__(self, world: TabletopRearrangementWorld, path: Path, *, fps: int = 15) -> None:
        self.world = world
        self.path = path
        self.fps = int(fps)
        self.writer = imageio.get_writer(
            path,
            fps=self.fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=None,
        )
        self.font = ImageFont.load_default(size=24)
        self.small_font = ImageFont.load_default(size=18)
        self.action_index = 0
        self.action = "INITIAL STATE"
        self.target = "tabletop"
        self.phase = "Observe the unsorted objects"
        self.callback_count = 0
        self.last_phase: tuple[str, str, str] | None = None
        self.frame_count = 0
        self.last_frame: np.ndarray | None = None

    def set_action(self, index: int, action: TAMPAction) -> None:
        self.action_index = int(index)
        self.action = action.name
        self.target = str(action.arguments[1])
        self.phase = "Begin action"
        self.last_phase = None

    def _annotate(self, rgb: np.ndarray) -> np.ndarray:
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rounded_rectangle((18, 18, 560, 100), radius=12, fill=(15, 20, 28, 220))
        heading = (
            f"T08 | {self.action}"
            if self.action_index == 0
            else f"Step {self.action_index}/8  |  {self.action}  {self.target}"
        )
        draw.text((34, 30), heading, font=self.font, fill=(255, 255, 255, 255))
        draw.text((34, 67), self.phase, font=self.small_font, fill=(191, 219, 254, 255))
        draw.rounded_rectangle((18, 660, 942, 704), radius=10, fill=(15, 20, 28, 205))
        draw.text(
            (34, 674),
            "PDDLStream Adaptive  |  Fast Downward A* + LM-cut  |  OMPL RRT-Connect",
            font=self.small_font,
            fill=(235, 238, 242, 255),
        )
        return np.asarray(image)

    def capture(self, *, repeat: int = 1) -> None:
        frame = self._annotate(self.world.render("base_0_rgb").rgb)
        for _ in range(int(repeat)):
            self.writer.append_data(frame)
            self.frame_count += 1
        self.last_frame = frame

    def hook(self, action: str, phase: str, target: str) -> None:
        del target
        self.callback_count += 1
        state = (action, phase, self.target)
        changed = state != self.last_phase
        if changed:
            self.action = action
            self.phase = PHASE_LABELS.get(phase, phase.replace("_", " ").title())
            self.last_phase = state
        # Phase changes are always retained.  Intermediate motion is sampled
        # sparsely because TinyRenderer must rasterize the full dual-arm mesh
        # synchronously; denser callback sampling makes a single audit render
        # take close to an hour without adding semantic information.
        if changed or self.callback_count % 50 == 0:
            self.capture()

    def finish(self, *, success: bool) -> np.ndarray:
        self.action_index = 0
        self.action = "FINAL STATE"
        self.phase = "All goal predicates satisfied" if success else "Execution failed"
        self.capture(repeat=3 * self.fps)
        assert self.last_frame is not None
        self.writer.close()
        return self.last_frame


def run_t08(config: T08RunConfig | None = None) -> T08RunResult:
    """Run the full package-owned T08 solve/execute/audit/record workflow."""

    config = config or T08RunConfig()
    output_dir = config.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "T08_three_object_rearrangement_e2e.mp4"
    cover_path = output_dir / "T08_three_object_rearrangement_cover.png"
    review_path = output_dir / "video_review_12_frames.png"
    report_path = output_dir / "e2e_report.json"
    solver_log_path = output_dir / "pddlstream_solver.log"

    solver_stdout = io.StringIO()
    with contextlib.redirect_stdout(solver_stdout):
        solution = solve_t08(max_time_s=config.solver_timeout_s)
    solver_log_path.write_text(solver_stdout.getvalue(), encoding="utf-8")
    schedule = schedule_t08(solution.actions)

    started = time.monotonic()
    with TabletopRearrangementWorld(
        gui=False,
        asset_root=config.asset_root,
    ) as world, tempfile.TemporaryDirectory(
        prefix="alpha_gym_mplib_"
    ) as temp_dir:
        planning_urdf = prepare_mplib_urdf(
            world.model.urdf_path,
            Path(temp_dir) / "r1_dual_flexiv_collision_only.urdf",
        )
        planners = {
            arm: SerialArmMotionPlanner(arm=arm, urdf=planning_urdf, srdf=SRDF)
            for arm in ("left", "right")
        }
        if not config.render:
            if not video_path.is_file() or not cover_path.is_file():
                raise FileNotFoundError("--no-render requires an existing completed video and cover")
            recorder = None
        else:
            recorder = VideoRecorder(world, video_path)
            recorder.capture(repeat=2 * recorder.fps)
        executor = T08PhysicalExecutor(
            world,
            motion_planners=planners,
            frame_hook=recorder.hook if recorder is not None else None,
        )
        for index, action in enumerate(schedule, start=1):
            print(f"BEGIN {index}/8 {action.name} {action.arguments[1]}", flush=True)
            if recorder is not None:
                recorder.set_action(index, action)
                recorder.capture(repeat=4)
            executor.execute_action(action.name, action.arguments)
            if recorder is not None:
                recorder.phase = "Action predicate satisfied"
                recorder.capture(repeat=4)
            print(f"PASS  {index}/8 {executor.audits[-1].detail}", flush=True)

        predicates = {key: bool(value) for key, value in executor.final_predicates().items()}
        task_object_ids = set(world.task_object_body_ids.values())
        constraints = []
        for constraint_index in range(world.p.getNumConstraints(physicsClientId=world.client)):
            unique_id = world.p.getConstraintUniqueId(
                constraint_index,
                physicsClientId=world.client,
            )
            info = world.p.getConstraintInfo(unique_id, physicsClientId=world.client)
            constraints.append(
                {
                    "id": int(unique_id),
                    "parent_body": int(info[0]),
                    "child_body": int(info[2]),
                }
            )
        task_object_constraints = [
            item
            for item in constraints
            if item["parent_body"] in task_object_ids or item["child_body"] in task_object_ids
        ]
        passed = bool(
            len(executor.audits) == 8
            and all(audit.passed for audit in executor.audits)
            and all(predicates.values())
            and not constraints
            and not task_object_constraints
        )
        if recorder is not None:
            final_frame = recorder.finish(success=passed)
            Image.fromarray(final_frame).save(cover_path)
            write_review_sheet(video_path, review_path)
        video_metadata = probe_video(video_path)
        object_poses = {
            name: {
                "position_m": list(
                    world.p.getBasePositionAndOrientation(body, physicsClientId=world.client)[0]
                ),
                "orientation_xyzw": list(
                    world.p.getBasePositionAndOrientation(body, physicsClientId=world.client)[1]
                ),
            }
            for name, body in sorted(world.task_object_body_ids.items())
        }
        report = {
            "schema": "alpha_gym.dual_flexiv.tabletop_rearrangement.t08.e2e.v1",
            "passed": passed,
            "task": {
                "id": "T08",
                "instruction": world.scene.instruction_en,
                "symbolic_plan": [_action_record(action) for action in solution.actions],
                "physical_schedule": [_action_record(action) for action in schedule],
            },
            "solver": {
                "algorithm": solution.algorithm,
                "task_planner": solution.planner,
                "motion_planner": "MPlib/OMPL RRTConnect",
                "symbolic_cost": solution.cost,
                "solve_elapsed_s": solution.elapsed_s,
                "motion_plan_count": executor.motion_plan_count,
                "joint_space_path_length_rad": executor.motion_path_length_rad,
            },
            "execution": {
                "wall_elapsed_s": time.monotonic() - started,
                "physics_steps": world.physics_step,
                "action_audits": [asdict(audit) for audit in executor.audits],
                "final_predicates": predicates,
                "final_object_poses": object_poses,
                "drawer": asdict(world.drawer_state()),
                "constraints": constraints,
                "task_object_constraint_count": len(task_object_constraints),
            },
            "video": {
                "path": str(video_path),
                "cover": str(cover_path),
                "review_sheet": str(review_path),
                **video_metadata,
                "rendered_in_this_execution": recorder is not None,
            },
            "environment": {
                "python": platform.python_version(),
                "pybullet": importlib.metadata.version("pybullet"),
                "mplib": importlib.metadata.version("mplib"),
                "robot_asset_variant": world.model.manifest.get(
                    "asset_variant", "source_cad"
                ),
                "robot_urdf_sha256": world.model.model_sha256,
                "pddlstream_commit": _git_revision(
                    Path(__file__).resolve().parents[3] / "third_party/pddlstream"
                ),
                "fast_downward_commit": _git_revision(
                    Path(__file__).resolve().parents[3] / "third_party/pddlstream/downward"
                ),
            },
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if not passed:
        raise RuntimeError(f"T08 end-to-end gate failed; see {report_path}")
    return T08RunResult(
        passed=True,
        video_path=video_path,
        report_path=report_path,
        report=report,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="rerun physics/audits and reuse an already completed video",
    )
    parser.add_argument("--solver-timeout-s", type=float, default=60.0)
    parser.add_argument(
        "--asset-root",
        type=Path,
        help="optional audited visual-asset cache (primitive fallbacks remain runnable)",
    )
    args = parser.parse_args()
    result = run_t08(
        T08RunConfig(
            output_dir=args.output_dir,
            render=not args.no_render,
            solver_timeout_s=args.solver_timeout_s,
            asset_root=args.asset_root,
        )
    )
    print(
        json.dumps(
            {
                "passed": result.passed,
                "video": str(result.video_path),
                "report": str(result.report_path),
            }
        )
    )


if __name__ == "__main__":
    main()
