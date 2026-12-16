"""Serve a stock 2026 BEHAVIOR-1K case from a dedicated native process."""

from __future__ import annotations

import argparse
import json
import signal
import threading
from pathlib import Path

import numpy as np

from . import ACTION_CONTRACT, ACTION_FRAME, TASKS, Case, native_action, validate_seed
from .driver import OfficialEpisode, inspect_preflight, open_episode


class BehaviorProvider:
    def __init__(self, episode: OfficialEpisode, *, training_snapshot=False) -> None:
        self.episode = episode
        self.training_snapshot = training_snapshot

    def _info(self, info):
        if not self.training_snapshot:
            return info
        from alpha_gym.data_engine.privileged.radio import snapshot

        return dict(info, training_snapshot=snapshot(self.episode))

    def describe(self) -> dict:
        return self.episode.describe()

    def reset(self, seed: int) -> dict:
        from grpc import StatusCode

        from alpha_gym.remote.server import Rejected

        try:
            validate_seed(seed)
        except ValueError as exc:
            raise Rejected(StatusCode.INVALID_ARGUMENT, str(exc)) from exc
        observation, info = self.episode.reset(seed)
        return {"observation": observation, "info": self._info(info)}

    def validate_action(self, values: np.ndarray, contract: str, frame: str) -> None:
        if (contract, frame) != (ACTION_CONTRACT, ACTION_FRAME):
            raise ValueError("Expected the stock R1Pro native action contract and frame")
        native_action(values)

    def step(self, values: np.ndarray, contract: str, frame: str) -> dict:
        from alpha_gym.remote.mapping import to_wire
        from alpha_gym.simulations.runtime_v2 import StepResult

        observation, reward, terminated, truncated, info = self.episode.step(values)
        return {"result": to_wire(StepResult(observation, reward, terminated, truncated, self._info(info)))}

    def render(self, camera: str):
        # Render v1 expects world extrinsics. The native policy receives only camera poses in its base.
        raise NotImplementedError("Use the onboard camera observations from Reset or Step")

    def clock(self) -> tuple[int, int, float]:
        return self.episode.clock()

    def close(self) -> None:
        self.episode.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="pinned editable BEHAVIOR-1K checkout")
    parser.add_argument("--data-root", type=Path, help="installed OmniGibson assets and 2026 task instances")
    parser.add_argument("--task", choices=TASKS, metavar="TASK")
    parser.add_argument("--split", choices=("train", "public_test"))
    parser.add_argument("--instance", type=int, help="native train ID or public-test index")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--training-snapshot", action="store_true", help="Private radio training telemetry")
    parser.add_argument("--mobile-control", action="store_true", help="enable measured R1Pro mobile control")
    parser.add_argument("--keep-alive", action="store_true", help="allow another reset after a client closes")
    inspections = parser.add_mutually_exclusive_group()
    inspections.add_argument(
        "--list-tasks", action="store_true", help="print task names without starting Isaac"
    )
    inspections.add_argument(
        "--preflight", action="store_true", help="check installed inputs without starting Isaac"
    )
    args = parser.parse_args()
    if args.list_tasks:
        print(json.dumps(TASKS))
        return
    if args.source_root is None or args.data_root is None:
        parser.error("--source-root and --data-root are required")
    if args.preflight:
        report = inspect_preflight(source_root=args.source_root, data_root=args.data_root)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["can_attempt_launch"] else 2)
    if None in (args.task, args.split, args.instance):
        parser.error("launch requires --task, --split, and --instance")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        case = Case(args.task, args.split, args.instance)
    except ValueError as exc:
        parser.error(str(exc))

    if args.training_snapshot and (case.split != "train" or case.task != "turning_on_radio"):
        parser.error("Private snapshots require turning_on_radio train")
    from alpha_gym.remote.server import serve

    stop = threading.Event()

    def factory() -> BehaviorProvider:
        episode = open_episode(
            case, source_root=args.source_root, data_root=args.data_root, mobile_control=args.mobile_control
        )
        # OmniGibson registers SIGINT while importing. Keep cleanup on the provider thread.
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: stop.set())
        return BehaviorProvider(episode, training_snapshot=args.training_snapshot)

    def ready(port: int, boot_id: str) -> None:
        payload = {"endpoint": f"127.0.0.1:{port}", "boot_id": boot_id, **case.identity()}
        if args.ready_file is not None:
            temporary = args.ready_file.with_name(f"{args.ready_file.name}.tmp")
            temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            temporary.replace(args.ready_file)
        print(json.dumps({"ready": True, **payload}), flush=True)

    serve(factory, f"127.0.0.1:{args.port}", ready=ready, stop=stop, keep_alive=args.keep_alive)


if __name__ == "__main__":
    main()
