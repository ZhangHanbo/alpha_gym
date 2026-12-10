"""Discover a local PyBullet interpreter without importing it into the dashboard server."""

import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from threading import Lock

from tools.replay_runtime import SimulatorProcess, SimulatorRuntime

_WORKER_COMMAND = ("-m", "tools.replay_benchmarks")
_RUNTIME_PROBE = """
import sys

if sys.version_info < (3, 10):
    raise SystemExit('Python 3.10 or newer is required.')

import numpy, pybullet, yaml, PIL
"""
_SETUP_HELP = (
    "Install benchmark dependencies in the repository's .venv with 'uv sync --frozen --extra pybullet', "
    "or set --benchmark-python or ALPHA_GYM_BENCHMARK_PYTHON."
)


class BenchmarkRuntime:
    """Resolve an interpreter and read its benchmark catalog in a subprocess."""

    def __init__(self, repository, executable=None):
        self.repository = Path(repository).absolute()
        configured = os.environ.get("ALPHA_GYM_BENCHMARK_PYTHON")
        self.requested = executable if executable is not None else configured
        self._python = None
        self._profiles = []
        self._lock = Lock()

    def describe(self):
        with self._lock:
            if self._python is not None:
                return {"python": self._python, "error": None}

            candidates = [self.requested] if self.requested is not None else self._default_candidates()
            reason = None
            seen = set()
            for candidate in candidates:
                found = shutil.which(os.path.expanduser(candidate))
                if found is None:
                    if self.requested is not None:
                        reason = f"Benchmark Python is not executable at {candidate!r}."
                    continue

                # Keep the venv's symlink path so Python can locate pyvenv.cfg.
                python = os.path.abspath(found)
                if python in seen:
                    continue
                seen.add(python)
                try:
                    self._profiles = self._load_profiles(python)
                except subprocess.CalledProcessError as error:
                    details = (error.stderr or error.stdout or "").strip().splitlines()
                    message = details[-1] if details else f"exited with status {error.returncode}"
                except subprocess.TimeoutExpired:
                    message = "The benchmark runtime check timed out."
                except (OSError, ValueError) as error:
                    message = str(error)
                else:
                    self._python = python
                    return {"python": python, "error": None}

                if reason is None:
                    reason = f"Benchmark Python at {python!r} is unavailable. {message}"

            return {"python": None, "error": f"{reason or 'No benchmark Python was found.'} {_SETUP_HELP}"}

    def _default_candidates(self):
        active_environments = (os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX"))
        return [
            str(self.repository / ".venv" / "bin" / "python"),
            *(str(Path(prefix) / "bin" / "python") for prefix in active_environments if prefix),
            sys.executable,
        ]

    def _load_profiles(self, python):
        for command in (("-c", _RUNTIME_PROBE), (*_WORKER_COMMAND, "--profiles")):
            result = subprocess.run(
                [python, *command],
                cwd=self.repository,
                env=SimulatorRuntime.worker_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=10,
                check=True,
            )
        try:
            profiles = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise ValueError("The benchmark worker returned invalid profile JSON.") from error
        if not isinstance(profiles, list) or not profiles or any(not isinstance(p, dict) for p in profiles):
            raise ValueError("The benchmark worker did not return a benchmark profile list.")
        return profiles

    def profiles(self):
        if self.describe()["error"] is not None:
            return []
        return deepcopy(self._profiles)

    def launch(self, _worker, arguments):
        from tools.replay_sim import LiveError

        runtime = self.describe()
        if runtime["error"] is not None:
            raise LiveError(503, runtime["error"])
        connection, profile, seed, control_mode, task_id = arguments
        descriptor = connection.fileno()
        command = [
            runtime["python"],
            *_WORKER_COMMAND,
            str(descriptor),
            profile,
            str(seed),
            control_mode,
            task_id,
        ]
        return SimulatorProcess(command, descriptor, self.repository, SimulatorRuntime.worker_env())
