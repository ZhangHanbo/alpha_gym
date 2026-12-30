"""Serve the raw RUA player with replay processes from the recorded deployment.

The local checkout may have advanced since a review snapshot was recorded.
Use the deployment's interpreters, environments and task definitions for
re-execution. Only legacy releases lacking static assets need the checkout UI.
"""

from __future__ import annotations

import argparse
import os
import runpy
import shlex
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNTIMES = {
    "classic_python": "libero_classic",
    "libero_python": "libero_pro",
    "robocasa_python": "robocasa365",
}
LEGACY_WORLD_COMPARISON = "ab283e2ae715d68c86a331a12fb9b29935f3e0aa27c0e3701459e5358a28e6b0"


def worker_arguments(name, config, args):
    # Only the old viewer confused mobile world and base coordinates. Keep
    # the pinned simulator, task, sensor projection and journal reader.
    worker = "alpha_gym/dashboard/data_replay_worker.py"
    if (
        name == "robocasa365"
        and args[:2] == ["-m", "alpha_gym.dashboard.data_replay_worker"]
        and config["files"].get("site/" + worker) == LEGACY_WORLD_COMPARISON
    ):
        return [str(REPO / worker), *args[2:]]
    return args


def run_interpreter(installation, wheel, name, args):
    """Keep the inherited worker pipe and environment. Never store credentials on disk."""
    from tools.rua.check_replay import verified_installation

    root, config = verified_installation(installation, wheel)
    if name not in RUNTIMES.values() or name not in config["runtimes"]:
        raise ValueError(f"Missing simulator runtime: {name}")
    runtime = config["runtimes"][name]
    launch = runpy.run_path(str(root / "rua"))
    environment = launch["environment"](name, runtime)
    python = launch["command"](name, runtime)[0]
    arguments = worker_arguments(name, config, args)
    # Python 3.10 has no -P flag. Keep its implicit -c/-m search directory
    # inside the verified deployment. Newer runtimes also honor PYTHONSAFEPATH.
    os.chdir(root / "site")
    os.execve(python, [python, "-s", *arguments], environment)


def interpreters(directory, installation, config):
    """EnvRuntime takes an executable path, but the launcher also binds paths and flags."""
    result = {}
    for field, name in RUNTIMES.items():
        if name not in config["runtimes"]:
            continue
        path = directory / name
        command = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--interpreter",
            str(installation),
            config["wheel"],
            name,
        ]
        path.write_text("#!/bin/sh\nexec " + shlex.join(command) + ' "$@"\n', encoding="utf-8")
        path.chmod(0o700)
        result[field] = str(path)
    return result


def dashboard(root, installation, port, temp):
    from tools.rua.check_replay import verified_installation
    from tools.rua.review import _sealed

    snapshot = _sealed(root / "current.json")
    if snapshot["schema"] != "alpha_gym.rua.review/v1":
        raise ValueError("Expected a RUA review snapshot")
    prefix, config = verified_installation(installation, snapshot["wheel"])
    from alpha_gym.dashboard.server import REPOSITORY, STATIC_ASSETS, ReplayServer

    if REPOSITORY != prefix / "site":
        raise ValueError("Start the player with the recorded deployment's site first on PYTHONPATH")
    bundled = "site/alpha_gym/dashboard/web/index.html" in config["files"]
    server = ReplayServer(
        port,
        repository=REPOSITORY if bundled else REPO,
        data_root=root / "episodes",
        **interpreters(temp, prefix, config),
    )
    if missing := {name for name, _ in STATIC_ASSETS.values()} - server.assets.keys():
        server.server_close()
        raise ValueError(f"Incomplete raw dashboard: {sorted(missing)}")
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rua-review-") as d:
        with dashboard(args.root.resolve(strict=True), args.installation, args.port, Path(d)) as server:
            print(f"RUA raw replay http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--interpreter"]:
        # Executed under -I. Use the trusted local verifier before entering
        # the collector's runtime, regardless of the player's working directory.
        sys.path.insert(0, str(REPO))
        run_interpreter(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    else:
        main()
