#!/usr/bin/env python3
"""Installed as <prefix>/rua. Run the correct interpreter for a task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULE = "alpha_gym.data_engine.rua"


def checksum(file):
    hasher = hashlib.sha256()
    with file.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(data)
    return hasher.hexdigest()


def environment(name, record):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("ALPHA_GYM_LIBERO_", "RIGO_SIM_LIBERO_")) or key in (
            "PYTHONHOME",
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "ALPHA_GYM_ROBOCASA_PYTHONPATH",
            "LIBERO_CONFIG_PATH",
            "ALPHA_GYM_PDDLSTREAM_ROOT",
        ):
            del env[key]
    paths = [str(ROOT / "site"), *record.get("sources", [])]
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONFAULTHANDLER="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    if name.startswith("libero_"):
        env["LIBERO_CONFIG_PATH"] = record["config"]
        key = name.upper()
        env[f"ALPHA_GYM_{key}_ROOT"] = record["checkout"]
        peer = "PRO" if name == "libero_classic" else "CLASSIC"
        env[f"ALPHA_GYM_LIBERO_{peer}_ROOT"] = record["peer"]
        if name == "libero_classic":
            env["ALPHA_GYM_LIBERO_CLASSIC_CONFIG_ROOT"] = record["config"]
    if name == "robocasa365":
        env["ALPHA_GYM_ROBOCASA_PYTHONPATH"] = os.pathsep.join(record["sources"])
    if name in ("libero_pro", "robocasa365"):
        env.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def command(name, record):
    python = ROOT / record["python"]
    if not python.is_file():
        raise ValueError(f"Missing interpreter for {name} at {python}")
    return [str(python), "-P", "-m", MODULE]


def select(args):
    if args and args[0] in ("run", "prepare", "pilot") and len(args) > 1:
        # Parse option values before choosing an ABI. A relative --root
        # can itself begin with a benchmark name.
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("task", nargs="?", default="")
        for name in (
            "root",
            "profile",
            "bundle",
            "workers",
            "branches",
            "teacher-attempts",
            "ordinal",
            "managed",
            "start",
            "count",
            "shard",
            "retries",
            "reserve-gib",
        ):
            parser.add_argument("--" + name)
        parser.add_argument("--raw-only", action="store_true")
        parsed, _ = parser.parse_known_args(args[1:])
        prefix = parsed.task.partition("/")[0]
        if prefix in {"libero_classic", "libero_pro", "robocasa365"}:
            return prefix
    return "host"


def doctor(config, managed=None):
    for key, file_hash in config["files"].items():
        path = ROOT / key
        if not path.is_file() or path.is_symlink() or checksum(path) != file_hash:
            raise ValueError(f"Changed installation file {path}")
    results = {}
    for name, record in config["runtimes"].items():
        env = environment(name, record)
        lock = ROOT / "venvs" / name / "packages.txt"
        args = [name, str(lock)]
        if name == "host" and managed:
            args.append(str(managed.resolve()))
        result = subprocess.run(
            [*command(name, record)[:-1], "alpha_gym.data_engine.rua.doctor", *args],
            env=env,
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        details = json.loads(result.stdout.splitlines()[-1])
        if Path(details["package"]).resolve() != ROOT / "site/alpha_gym":
            raise ValueError("A source checkout shadowed the installed wheel")
        results[name] = details
    ready = not managed or results.get("host", {}).get("behavior_admission", {}).get("ready") is True
    print(json.dumps({"wheel": config["wheel"], "ready": ready, "runtimes": results}, ensure_ascii=False))
    if not ready:
        raise SystemExit(1)


def main():
    config = json.loads((ROOT / "deployment.json").read_text(encoding="utf8"))
    if config["schema"] != "alpha_gym.rua.deploy/v1" or Path(config["prefix"]) != ROOT:
        raise ValueError("Rebuild this installation at its current path")
    args = sys.argv[1:]
    if args[:1] == ["doctor"]:
        parser = argparse.ArgumentParser(prog="rua doctor", allow_abbrev=False)
        parser.add_argument(
            "--managed", type=Path, help="Also probe BEHAVIOR host admission without launching Isaac"
        )
        return doctor(config, parser.parse_args(args[1:]).managed)
    name = select(args)
    if name not in config["runtimes"]:
        raise ValueError(f"Runtime {name} is absent from this installation")
    record = config["runtimes"][name]
    env = environment(name, record)
    if args[:1] in (["campaign"], ["collect"]):
        env["ALPHA_GYM_RUA_LAUNCHER"] = str(ROOT / "rua")
    if args[:1] == ["rigo"]:
        agent = os.environ.get("ALPHA_AGENT_ROOT", config["agent"])
        if not (Path(agent) / "alpha_agent/rigo").is_dir():
            raise ValueError("Set ALPHA_AGENT_ROOT to the alpha_agent checkout for Rigo export")
        env["PYTHONPATH"] += os.pathsep + agent
    argv = command(name, record) + args
    os.execve(argv[0], argv, env)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit((exc.stderr or str(exc))[-2500:])
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(str(exc))
