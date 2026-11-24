"""Launch the Isaac Franka service with the installed alpha-gym-isaac command."""

import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path
from typing import cast

from .preflight import inspect_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--dual", action="store_true", help="two Franka arms in one environment")
    parser.add_argument("--position-force", action="store_true", help="explicit 18D dual position contract")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--preflight-json", type=Path)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or args.horizon <= 0:
        parser.error("port must be 0..65535 and horizon must be positive")
    if args.position_force and not args.dual:
        parser.error("--position-force requires --dual")
    report = inspect_environment()
    if args.preflight_json:
        args.preflight_json.parent.mkdir(parents=True, exist_ok=True)
        args.preflight_json.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        raise SystemExit(0 if report["can_attempt_launch"] else 2)
    if report["blockers"]:
        raise SystemExit("Isaac preflight failed: " + "; ".join(report["blockers"]))

    from isaacsim import SimulationApp

    saved_argv = sys.argv
    try:
        sys.argv = sys.argv[:1]  # Keep application CLI flags out of Kit's parser.
        app = SimulationApp(
            {
                "headless": not args.gui,
                "renderer": "RayTracedLighting",
                "limit_cpu_threads": 16,
                "multi_gpu": False,
                "extra_args": ["--/app/vulkan=false"] if sys.platform == "win32" else [],
            }
        )
    finally:
        sys.argv = saved_argv
    try:
        # Kit-dependent imports must come after app construction.
        from alpha_gym.remote.server import serve

        from .adapter import IsaacFrankaProvider
        from .demo_scene import FrankaScene
        from .position import IsaacPositionProvider

        stop = threading.Event()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: stop.set())

        def ready(port: int, boot_id: str) -> None:
            payload = {
                "endpoint": f"127.0.0.1:{port}",
                "boot_id": boot_id,
                "pid": os.getpid(),
                "environment": report,
            }
            if args.ready_file:
                args.ready_file.parent.mkdir(parents=True, exist_ok=True)
                temp = args.ready_file.with_suffix(".tmp")
                temp.write_text(json.dumps(payload) + "\n")
                temp.replace(args.ready_file)
            print(json.dumps({"ready": True, **payload}), flush=True)

        def idle(provider: object) -> None:
            if not app.is_running():
                stop.set()
            else:
                cast(IsaacFrankaProvider, provider).idle()

        def provider_factory():
            engine = FrankaScene(isaac_version=report["installed_isaacsim"], dual=args.dual)
            if args.position_force:
                return IsaacPositionProvider(engine, horizon=args.horizon)
            return IsaacFrankaProvider(engine, horizon=args.horizon, dual=args.dual)

        serve(
            provider_factory,
            endpoint=f"127.0.0.1:{args.port}",
            ready=ready,
            stop=stop,
            idle=idle,
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
