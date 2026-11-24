"""Verify the locked MobilePush profiles and run opt-in simulator probes."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import os
import re
import subprocess
import sys
from pathlib import Path

BASE_VERSIONS = {
    "isaacsim": "5.1.0.0",
    "omniverse-kit": "107.3.1.206797",
    "omnigibson": "3.9.0",
    "bddl": "3.7.0",
    "torch": "2.7.0+cu128",
    "torchvision": "0.22.0+cu128",
    "torchaudio": "2.7.0+cu128",
    "torchcodec": "0.5+cu128",
    "numpy": "1.26.0",
    "scipy": "1.15.3",
    "PyYAML": "6.0.2",
    "opencv-python": "4.11.0.86",
    "websockets": "15.0.1",
    "Pillow": "11.3.0",
    "packaging": "25.0",
    "cffi": "1.17.1",
    "grpcio": "1.78.0",
    "protobuf": "6.33.6",
}
SHARED_VERSIONS = {
    "mani-skill": "3.0.1",
    "sapien": "3.0.3",
    "gymnasium": "1.4.0",
    "mplib": "0.1.1",
    "pytorch-kinematics": "0.7.6",
}

# Pinned Isaac, OmniGibson, and LeRobot wheels still declare their upstream
# requirements. Keep their metadata intact and allow only these deviations.
EXPECTED_CONFLICTS = (
    r"isaacsim-core 5\.1\.0\.0 has requirement packaging==23\.0, but you have packaging 25\.0\.",
    r"isaacsim-kernel 5\.1\.0\.0 has requirement websockets==12\.0, but you have websockets 15\.0\.1\.",
    r"omnigibson 3\.9\.0 has requirement pillow~=11\.0\.0, but you have pillow 11\.3\.0\.",
    r"(isaacsim-core 5\.1\.0\.0|lerobot \S+) requires opencv-python-headless, which is not installed\.",
)


def verify_install(profile: str) -> None:
    if sys.version_info[:3] != (3, 11, 15):
        raise RuntimeError(f"Expected Python 3.11.15, found {sys.version.split()[0]}")
    versions = BASE_VERSIONS | (SHARED_VERSIONS if profile == "shared" else {})
    for package, expected in versions.items():
        actual = metadata.version(package)
        if actual != expected:
            raise RuntimeError(f"Expected {package}=={expected}, found {actual}")
    for package in ("opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"):
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
        raise RuntimeError(f"Only opencv-python may provide cv2, found {package}")

    result = subprocess.run([sys.executable, "-I", "-m", "pip", "check"], capture_output=True, text=True)
    lines = [line.strip() for line in (result.stdout + "\n" + result.stderr).splitlines() if line.strip()]
    if result.returncode:
        unexpected = [
            line for line in lines if not any(re.fullmatch(p, line.lower()) for p in EXPECTED_CONFLICTS)
        ]
        if result.returncode != 1 or unexpected or not lines:
            raise RuntimeError("Unexpected dependency check result\n" + "\n".join(lines))
        print("Declared dependency overrides\n" + "\n".join(lines))


def configure_kit() -> None:
    """Quarantine Kit's shadow copies in the new environment, as in BEHAVIOR setup."""

    prefix = Path(sys.prefix).resolve()
    extension_dir = Path(metadata.distribution("isaacsim").locate_file("isaacsim/extscache")).resolve()
    if sys.prefix == sys.base_prefix or not extension_dir.is_relative_to(prefix):
        raise RuntimeError("Kit compatibility changes require a dedicated virtual environment")
    candidates = list(extension_dir.glob("*/pip_prebundle/websockets"))
    candidates.append(
        extension_dir / "omni.services.pip_archive-0.16.0+107.0.3.lx64.cp311/pip_prebundle/packaging"
    )
    for source in candidates:
        if not source.is_dir():
            continue
        if source.is_symlink() or not source.resolve().is_relative_to(extension_dir):
            raise RuntimeError(f"Unexpected Kit prebundle path: {source}")
        destination = prefix / ".mobilepush-kit-quarantine" / source.relative_to(extension_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        print(f"Quarantined Kit shadow copy: {source.relative_to(extension_dir)}")


def verify_imports() -> None:
    modules = {
        "numpy": "1.26.0",
        "scipy": "1.15.3",
        "torch": "2.7.0+cu128",
        "yaml": "6.0.2",
        "cv2": "4.11.0",
        "websockets": "15.0.1",
        "PIL": "11.3.0",
        "packaging": "25.0",
        "cffi": "1.17.1",
        "grpc": "1.78.0",
        "google.protobuf": "6.33.6",
    }
    prefix = Path(sys.prefix).resolve()
    for name, expected in modules.items():
        module = importlib.import_module(name)
        location = Path(module.__file__).resolve()
        if module.__version__ != expected or not location.is_relative_to(prefix):
            raise RuntimeError(
                f"Expected {name} {expected} in {prefix}, loaded {module.__version__} from {location}"
            )
    importlib.import_module("alpha_gym.remote.remote_sim_pb2_grpc")


def verify_after_kit() -> None:
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise RuntimeError("Set OMNI_KIT_ACCEPT_EULA=YES after accepting the Isaac Sim license")
    sys.argv[:] = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        verify_imports()
        print("Pinned imports verified after Kit initialization")
    finally:
        app.close()


def verify_maniskill(device: str) -> None:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import numpy as np
    import torch

    env = gym.make("Empty-v1", obs_mode="state", sim_backend=device, render_backend="none")
    try:
        expected_device = "cuda" if device == "gpu" else "cpu"
        if env.unwrapped.device.type != expected_device:
            raise RuntimeError(f"ManiSkill selected {env.unwrapped.device}, expected {expected_device}")
        initial, _ = env.reset(seed=0)
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        observation, reward, _, _, _ = env.step(action)
        if not all(torch.isfinite(torch.as_tensor(value)).all() for value in (initial, observation, reward)):
            raise RuntimeError("ManiSkill reset or step returned nonfinite data")
        print(f"ManiSkill {device.upper()} reset and step passed")
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("service", "shared"), default="service")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--configure-kit", action="store_true")
    mode.add_argument("--kit", action="store_true")
    mode.add_argument("--maniskill", choices=("cpu", "gpu"))
    args = parser.parse_args()
    if args.kit:
        verify_after_kit()
    elif args.maniskill:
        if args.profile != "shared":
            parser.error("--maniskill requires --profile shared")
        verify_maniskill(args.maniskill)
    else:
        verify_install(args.profile)
        if args.configure_kit:
            configure_kit()
        verify_imports()
        print(f"MobilePush {args.profile} package checks passed")


if __name__ == "__main__":
    main()
