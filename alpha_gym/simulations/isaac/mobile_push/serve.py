"""Start one frozen MobilePush instance through the existing five RemoteSim RPCs."""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import threading
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..preflight import inspect_environment
from .config import PathConfig, load_paths
from .contract import DIAGNOSTIC_HORIZON
from .runtime_tasks import ArchivedTaskCatalog


def _preflight(paths: PathConfig) -> dict:
    report = inspect_environment()
    blockers = report["blockers"]
    if platform.system() not in {"Linux", "Windows"} or platform.machine() not in {"x86_64", "AMD64"}:
        blockers.append("MobilePush requires native Linux or Windows x86-64")
    versions = {}
    for package, expected in (("omnigibson", "3.9.0"), ("bddl", "3.7.0")):
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        versions[package] = installed
        if installed != expected:
            blockers.append(f"MobilePush targets {package} {expected}; installed: {installed}")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        blockers.append("Activate the operator-licensed Isaac environment (OMNI_KIT_ACCEPT_EULA=YES)")
    for label, (path, exists) in paths.checks().items():
        if not exists:
            blockers.append(f"Missing {label}: {path}")
    report["mobile_push_versions"] = versions
    report["can_attempt_launch"] = not blockers
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--task", help="a frozen task instance ID")
    parser.add_argument(
        "--list-tasks", action="store_true", help="list task instance IDs without starting Kit"
    )
    parser.add_argument("--preflight", action="store_true", help="check setup without starting Kit")
    parser.add_argument(
        "--horizon", type=int, default=DIAGNOSTIC_HORIZON, help="diagnostic control-tick limit"
    )
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--gpu-id", type=int, default=0)
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--camera", action="store_true", help="enable the calibrated base_0_rgb view")
    cameras.add_argument("--topdown-camera", action="store_true", help="enable topdown_rgb")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument(
        "--keep-alive", action="store_true", help="release episodes on Close and keep serving"
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or args.horizon <= 0 or args.gpu_id < 0:
        parser.error("port must be 0..65535, horizon positive, and gpu-id nonnegative")
    if not args.task and not (args.list_tasks or args.preflight):
        parser.error("--task is required to launch an Isaac instance")

    try:
        paths = load_paths(args.config)
        catalog = ArchivedTaskCatalog(paths, verify_all=False)
        if args.list_tasks:
            print(
                json.dumps([entry["task_group_id"] for entry in catalog.select(["same_room", "cross_room"])])
            )
            return
        task = catalog.load(args.task) if args.task else None
        if task is not None and task.spec.task_group_id != args.task:
            parser.error("--task must be the archived task instance ID")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    report = _preflight(paths)
    if args.preflight:
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["can_attempt_launch"] else 2)
    if not report["can_attempt_launch"]:
        raise SystemExit("MobilePush preflight failed: " + "; ".join(report["blockers"]))

    from alpha_gym.remote.server import serve

    from ..omnigibson_scene import OmniGibsonScene
    from .provider import MobilePushProvider

    assert task is not None
    stop = threading.Event()
    scene = OmniGibsonScene(
        paths.paths["behavior_deps_root"], behavior_data=paths.behavior_data, gpu_id=args.gpu_id
    )

    def create_provider() -> MobilePushProvider:
        provider = MobilePushProvider(
            scene, task, horizon=args.horizon, camera=args.camera, topdown=args.topdown_camera
        )
        # OmniGibson installs a SIGINT handler during import. Keep RPC/server cleanup on the main thread.
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: stop.set())
        return provider

    def ready(port: int, boot_id: str) -> None:
        details = {
            "endpoint": f"127.0.0.1:{port}",
            "boot_id": boot_id,
            "instance_id": task.spec.task_group_id,
            "pid": os.getpid(),
        }
        if args.ready_file is not None:
            args.ready_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.ready_file.with_name(args.ready_file.name + ".tmp")
            temporary.write_text(json.dumps(details) + "\n", encoding="utf-8")
            temporary.replace(args.ready_file)
        print(json.dumps({"ready": True, **details}), flush=True)

    try:
        serve(
            create_provider,
            endpoint=f"127.0.0.1:{args.port}",
            ready=ready,
            stop=stop,
            keep_alive=args.keep_alive,
        )
    finally:
        if scene.og is not None and scene.og.app is not None:
            scene.og.shutdown()


if __name__ == "__main__":
    main()
