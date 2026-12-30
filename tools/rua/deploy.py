#!/usr/bin/env python3
"""Build a versioned local deployment from the current checkout and pinned benchmark sources."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .launch import checksum
else:
    from launch import checksum

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
LOCAL = ("libero_classic", "libero_pro", "robocasa365")


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="New or empty directory for the wheel and interpreters")
    parser.add_argument(
        "--runtime", action="append", choices=LOCAL, help="Select runtimes. Defaults to all three"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Require pre-installed benchmark sources and cached packages"
    )
    parser.add_argument(
        "--reuse-deps",
        type=Path,
        help="Share matching installed environments from an existing deployment. Keep that prefix in place.",
    )
    parser.add_argument("--robocasa", type=Path, default=REPO / ".alpha_gym/robocasa365")
    suite = REPO / ".alpha_gym/robosuite"
    parser.add_argument(
        "--kitchen-suite",
        type=Path,
        default=suite if suite.is_dir() else REPO.parent / "robot-sim-eval/robocasa/src/robosuite",
    )
    parser.add_argument("--libero-pro", type=Path, default=REPO / "outputs/libero-pro-runtime")
    parser.add_argument("--libero-classic", type=Path, default=REPO / "outputs/libero-classic-runtime")
    parser.add_argument("--agent", type=Path, default=REPO.parent / "alpha_agent")
    return parser.parse_args()


def run(*cmd, **kwargs):
    return subprocess.run([str(v) for v in cmd], check=True, **kwargs)


def sources(args, name):
    if name == "host":
        return {}, [
            "numpy==1.26.4",
            "pyyaml",
            "pillow>=10",
            "grpcio==1.78.0",
            "protobuf>=6.31.1,<7",
            "-r",
            TOOLS / "requirements-engine.txt",
        ]
    if name == "robocasa365":
        if (
            not (args.robocasa / "robocasa/models/assets/objects").is_dir()
            or not (args.kitchen_suite / "robosuite/controllers").is_dir()
        ):
            raise ValueError("Supply --robocasa and --kitchen-suite pointing to pinned checkouts with assets")
        return {"sources": [str(args.robocasa.resolve()), str(args.kitchen_suite.resolve())]}, [
            "-r",
            TOOLS / "requirements-robocasa.txt",
        ]
    edition = name.removeprefix("libero_")
    base = getattr(args, name).resolve()
    config = base / "config"
    checkout = base / f"libero-{edition}"
    if not (config / "config.yaml").is_file() or not (checkout / "libero/libero").is_dir():
        raise ValueError(f"Prepare pinned {name} via bash tools/{name}/install.sh {base}")
    peer = "pro" if edition == "classic" else "classic"
    other = getattr(args, "libero_" + peer).resolve() / f"libero-{peer}"
    if not (other / "libero/libero/init_files").is_dir():
        raise ValueError(f"Cross-edition reset protection requires --libero-{peer} with pinned archives")
    item: dict[str, object] = {"config": str(config), "checkout": str(checkout), "peer": str(other)}
    if name == "libero_pro":
        item["sources"] = [str(checkout / "libero"), str(base / "robosuite")]
    return item, ["-r", TOOLS / "requirements-engine.txt", "-r", TOOLS.parent / name / "requirements.txt"]


def build(prefix):
    dist = prefix / "dist"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name in ("pyproject.toml", "README.md", "setup.py"):
            shutil.copy2(REPO / name, root / name)
        # setup.py's DashboardBuild snapshots these files. Without them the
        # data API still serves episodes but every link to the player is a 404.
        shutil.copytree(REPO / "web", root / "web")
        shutil.copytree(
            REPO / "alpha_gym", root / "alpha_gym", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        run("uv", "build", "--wheel", "--out-dir", dist, cwd=root)
    (wheel,) = dist.glob("*.whl")
    # Keep the application wheel independent of each simulator's NumPy ABI.
    run("uv", "pip", "install", "--no-deps", "--target", prefix / "site", wheel)
    verify_dashboard(REPO / "web", prefix / "site/alpha_gym/dashboard/web")
    return wheel


def verify_dashboard(source, installed):
    """Check the published files, including nested styles, before sealing the wheel."""

    def manifest(root):
        return {
            f.relative_to(root).as_posix(): checksum(f)
            for f in root.rglob("*")
            if f.is_file() and f.suffix in {".html", ".js", ".css"}
        }

    files = manifest(source)
    if (
        not {"index.html", "data_engine.js", "styles/data_engine.css"} <= files.keys()
        or manifest(installed) != files
    ):
        raise ValueError("Incomplete or changed dashboard in the application wheel")


def _reuse(source, name, dependencies):
    """Verify the complete resolved package set without modifying a prior installation."""
    source = source.resolve()
    previous = json.loads((source / "deployment.json").read_text(encoding="utf8"))
    if previous.get("schema") != "alpha_gym.rua.deploy/v1" or previous.get("prefix") != str(source):
        raise ValueError("Invalid dependency source. Use a verified deployment in its original directory")
    record = previous["runtimes"].get(name)
    if not record:
        raise ValueError(f"No {name} environment in {source}")
    python = source / record["python"]
    lock = source / "venvs" / name / "packages.txt"
    if not python.is_file() or not lock.is_file():
        raise ValueError(f"Missing {name} interpreter or package list in {source}")
    if checksum(lock) != previous["files"].get(str(lock.relative_to(source))):
        raise ValueError(f"Changed {name} dependency lock in {source}")
    files, requirements = [], []
    args = iter(dependencies)
    for arg in args:
        if arg == "-r":
            files.append(next(args))
        else:
            requirements.append(arg)
    resolved = run(
        "uv",
        "pip",
        "compile",
        "--python",
        python,
        "--no-header",
        "--no-annotate",
        "--constraint",
        lock,
        *files,
        "-",
        input=("\n".join(requirements) + "\n").encode(),
        capture_output=True,
    ).stdout
    actual = run("uv", "pip", "freeze", "--python", python, capture_output=True).stdout
    if actual != lock.read_bytes() or set(resolved.splitlines()) != set(actual.splitlines()):
        raise ValueError(f"{name} dependencies changed. Rebuild without --reuse-deps")
    return python, actual


def install(prefix, name, config, dependencies, *, reuse=None):
    home = prefix / "venvs" / name
    if reuse:
        python, frozen = _reuse(reuse, name, dependencies)
        home.mkdir(parents=True)
        executable = str(python)
    else:
        python = home / "bin/python"
        run("uv", "venv", "--python", "3.11", home)
        run("uv", "pip", "install", "--python", python, *dependencies)
        frozen = run("uv", "pip", "freeze", "--python", python, capture_output=True).stdout
        executable = str(python.relative_to(prefix))
    run("uv", "pip", "check", "--python", python)
    (home / "packages.txt").write_bytes(frozen)
    return {**config, "python": executable}


def main():
    args = _arguments()
    if args.offline:
        os.environ["UV_OFFLINE"] = "1"
    names = ["host", *dict.fromkeys(args.runtime or LOCAL)]
    inputs = {name: sources(args, name) for name in names}
    prefix = args.prefix.resolve()
    prefix.mkdir(parents=True, exist_ok=True)
    if any(prefix.iterdir()):
        raise ValueError("Choose an empty deployment prefix. Existing releases are never overwritten")
    wheel = build(prefix)
    runtimes = {name: install(prefix, name, *inputs[name], reuse=args.reuse_deps) for name in names}
    launcher = prefix / "rua"
    shutil.copyfile(TOOLS / "launch.py", launcher)
    launcher.chmod(0o755)
    assets = [x for x in (prefix / "site/alpha_gym").rglob("*") if x.is_file() and x.suffix != ".pyc"]
    locks = [prefix / "venvs" / name / "packages.txt" for name in names]
    files = {str(x.relative_to(prefix)): checksum(x) for x in sorted([wheel, launcher, *assets, *locks])}
    config = dict(
        schema="alpha_gym.rua.deploy/v1",
        prefix=str(prefix),
        agent=str(args.agent.resolve()),
        wheel=checksum(wheel),
        files=files,
        runtimes=runtimes,
    )
    (prefix / "deployment.json").write_text(
        json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    run(launcher, "doctor", cwd=prefix)
    print(f"Verified launcher at {launcher}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
