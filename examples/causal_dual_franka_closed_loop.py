"""Run and record a complete closed-loop dual-Franka causal manipulation demo."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv, make_scene_spec
from alpha_gym.benchmarks.causal_dual_franka.expert import ClosedLoopDualFrankaExpert
from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task
from alpha_gym.benchmarks.causal_dual_franka.video import DemoVideoRecorder


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--direction", choices=("left_to_right", "right_to_left"), default="left_to_right")
    parser.add_argument("--output", type=Path, default=Path("output/dual_franka_closed_loop.mp4"))
    parser.add_argument("--trace", type=Path, default=Path("output/dual_franka_closed_loop.json"))
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    scene = make_scene_spec(args.seed)
    task = make_cross_table_task(scene, direction=args.direction)
    with CausalDualFrankaEnv(scene=scene, gui=args.gui) as env:
        env.set_task(task)
        env.reset()
        recorder = DemoVideoRecorder(env)
        recorder.capture(
            "perceive_task",
            f"cross-table {args.direction}; selected semantic object {task.semantic_object_id}",
            True,
        )
        expert = ClosedLoopDualFrankaExpert(env, frame_callback=recorder.capture)
        result = expert.run(task.instruction)
        recorder.add_hold(count=18)
        video_path = recorder.write(args.output)
        trace = {
            "result": asdict(result),
            "manifest": env.manifest,
            "events": env.event_log,
            "video": str(video_path),
        }
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        print(f"video={video_path}")
        print(f"trace={args.trace}")
        return 0 if result.success else 2


if __name__ == "__main__":
    raise SystemExit(main())
