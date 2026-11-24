"""Read-only environment check; neither imports Kit nor installs any packages."""

import importlib
import importlib.metadata
import importlib.util
import os
import platform
import sys
from pathlib import Path

from .contract import ISAAC_VERSION


def inspect_environment() -> dict:
    system = platform.system()
    libc, libc_version = platform.libc_ver()
    wsl = "microsoft" in platform.release().lower()
    try:
        installed = importlib.metadata.version("isaacsim")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed is None and os.environ.get("ISAAC_PATH"):
        version_file = Path(os.environ["ISAAC_PATH"]) / "VERSION"
        if version_file.is_file():
            installed = version_file.read_text().strip().split("-")[0]
    blockers = []
    if sys.version_info[:2] != (3, 11):
        blockers.append("Isaac Sim 5.1 requires Python 3.11")
    if importlib.util.find_spec("isaacsim") is None:
        blockers.append("isaacsim is not installed in this interpreter")
    if installed is None:
        blockers.append("cannot verify the installed Isaac version (distribution or ISAAC_PATH/VERSION)")
    if installed and tuple(installed.split(".")[:3]) != tuple(ISAAC_VERSION.split(".")):
        blockers.append(f"target is Isaac Sim {ISAAC_VERSION}; installed distribution is {installed}")
    if system == "Linux" and libc == "glibc" and tuple(map(int, libc_version.split("."))) < (2, 35):
        blockers.append("Isaac Sim 5.1 Linux pip wheels require glibc >= 2.35")
    if wsl:
        blockers.append("WSL is the client/test host; this integration targets native Windows/Linux Isaac")
    if system not in {"Linux", "Windows"}:
        blockers.append("requires native Windows or Linux")
    rpc_dependencies = {}
    for module, distribution in (
        ("grpc", "grpcio"),
        ("google.protobuf", "protobuf"),
        ("alpha_gym.remote.remote_sim_pb2_grpc", "alpha_gym"),
    ):
        try:
            available = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            available = False
        error = None
        if available:
            try:
                importlib.import_module(module)
            except Exception as exc:
                available = False
                error = f"{type(exc).__name__}: {exc}"
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        rpc_dependencies[distribution] = {"version": version, "importable": available}
        if error:
            rpc_dependencies[distribution]["error"] = error
        if not available:
            blockers.append(f"missing remote service dependency: {distribution}")
    return {
        "target_isaacsim": ISAAC_VERSION,
        "installed_isaacsim": installed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libc": [libc, libc_version],
        "wsl": wsl,
        "blockers": blockers,
        "can_attempt_launch": not blockers,
        "rpc_dependencies": rpc_dependencies,
        "physics_validated": False,
        "rgbd_validated": False,
        "note": "A passing preflight is not an RTX/physics compatibility test.",
    }


def main():
    import json

    report = inspect_environment()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["can_attempt_launch"] else 2)


if __name__ == "__main__":
    main()
