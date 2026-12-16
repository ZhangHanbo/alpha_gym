"""Isolated Windows worker entry point and opt-in publication on the simulator thread."""

from __future__ import annotations

import json
import os
import sys
import time
from importlib import import_module
from pathlib import Path


class WorkerStatus:
    def __init__(self, path: Path):
        self.run = path.parent
        self.identity = json.loads(path.read_text(encoding="utf-8"))["identity"]
        self.retire = self.run / "retire"
        self.last: tuple[bool, bool] | None = None
        self.idle_since = time.monotonic()

    def update(self, service, port):
        """Retire only this launch, only when no active episode or in-flight call exists."""
        if service.lease_deadline is not None and time.monotonic() >= service.lease_deadline:
            service._release_episode()
        busy = bool(service.episode_id)
        state = (busy, service.faulted)
        if state != self.last:
            self.idle_since = time.monotonic()
            self.last = state
            status = dict(
                pid=os.getpid(),
                identity=self.identity,
                boot=service.boot_id,
                port=port,
                busy=busy,
                faulted=service.faulted,
            )
            temp = self.run / "status.tmp"
            temp.write_text(json.dumps(status), encoding="utf-8")
            temp.replace(self.run / "status.json")
        if not busy and (
            time.monotonic() - self.idle_since > 300
            or self.retire.exists()
            and self.retire.read_text(encoding="ascii") == self.run.name
        ):
            service.closed = True


def main(path):
    request = json.loads(path.read_text(encoding="utf-8"))
    runtime = request["runtime"]
    case = request["identity"]["case"]
    package = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(package))
    os.environ["ALPHA_GYM_MANAGED_RUN"] = str(path)
    lib = Path(sys.base_prefix) / "Library" / "bin"
    if sys.platform != "win32":
        raise RuntimeError("Managed Isaac requires native Windows Python.")
    with os.add_dll_directory(str(lib)):
        os.environ["PATH"] = os.pathsep.join(
            (sys.base_prefix, str(lib), str(Path(sys.base_prefix) / "Scripts"), os.environ["PATH"])
        )
        if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
            raise RuntimeError("Set OMNI_KIT_ACCEPT_EULA=YES in the licensed host environment.")
        args = ["--port", "0", "--keep-alive"]
        if case["kind"] == "autolife":
            from alpha_gym.simulations.isaac.mobile_push.config import load_paths
            from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import ArchivedTaskCatalog
            from alpha_gym.simulations.isaac.mobile_push.serve import main as serve

            paths = load_paths(runtime["config"])
            index = ArchivedTaskCatalog(paths, verify_all=False)
            if index.index_hashes[str(index.root / "manifest.json")] != case["archive_sha256"]:
                raise RuntimeError("MobilePush manifest differs from the configured archive.")
            args.extend(["--config", runtime["config"], "--task", case["instance_id"], "--topdown-camera"])
        else:
            if runtime.get("training_snapshot") is True:
                if case["split"] != "train" or case["task"] != "turning_on_radio":
                    raise ValueError("Training snapshots are unavailable for this case")
                args.append("--training-snapshot")
            source = Path(runtime["source"])
            sys.path[1:1] = [str(source / subdir) for subdir in ("OmniGibson", "bddl3", "joylo")]
            os.environ["OMNIGIBSON_APPDATA_PATH"] = str(path.parent / "appdata")
            os.environ["OMNIGIBSON_HEADLESS"] = "1"
            from alpha_gym.simulations.isaac.behavior_challenge.driver import inspect_preflight
            from alpha_gym.simulations.isaac.behavior_challenge.serve import main as serve

            report = inspect_preflight(source_root=source, data_root=runtime["data"])
            if report["blockers"]:
                raise RuntimeError("; ".join(report["blockers"]))
            isaacsim = import_module("isaacsim")

            native_app = isaacsim.SimulationApp

            def launch_d3d12(config=None, *positional, **kwargs):
                settings = dict(config or {})
                settings["extra_args"] = [*settings.get("extra_args", ()), "--/app/vulkan=false"]
                return native_app(settings, *positional, **kwargs)

            isaacsim.SimulationApp = launch_d3d12
            args.extend(
                [
                    "--source-root",
                    str(source),
                    "--data-root",
                    runtime["data"],
                    "--mobile-control",
                    "--task",
                    case["task"],
                    "--split",
                    case["split"],
                    "--instance",
                    str(case["instance"]),
                ]
            )
        sys.argv = [sys.argv[0], *args]
        serve()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
