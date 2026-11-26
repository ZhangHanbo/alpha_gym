"""Find a simulator Python and start live workers in that environment."""

import argparse
from multiprocessing.connection import Connection
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock


_RUNTIME_PROBE = """
import importlib.util
import sys

if sys.version_info < (3, 10):
    raise SystemExit('Python 3.10 or newer is required.')
missing = [name for name in ('mani_skill', 'PIL') if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Missing simulator packages: ' + ', '.join(missing) + '.')
"""
_SETUP_HELP = "Set --sim-python or RISEGYM_SIM_PYTHON to a Python environment with ManiSkill and Pillow."


class SimulatorRuntime:
    """Resolve the worker interpreter without importing simulator packages here."""

    def __init__(self, repository, executable=None):
        self.repository = repository
        self.requested = executable if executable is not None else os.environ.get("RISEGYM_SIM_PYTHON")
        self.python = None
        self._lock = Lock()

    def describe(self):
        with self._lock:
            if self.python is not None:
                return {"python": self.python, "error": None}

            candidates = [self.requested] if self.requested is not None else self._default_candidates()
            error = "No simulator Python was found."
            seen = set()
            for candidate in candidates:
                found = shutil.which(os.path.expanduser(candidate))
                if found is None:
                    if self.requested is not None:
                        error = f"Simulator Python is not executable at {candidate!r}."
                    continue
                # Resolving venv symlinks would select the base Python instead.
                absolute = os.path.abspath(found)
                if absolute in seen:
                    continue
                seen.add(absolute)
                try:
                    probe = subprocess.run(
                        [absolute, "-c", _RUNTIME_PROBE],
                        cwd=self.repository,
                        env=self.worker_env(),
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    if self.requested is not None:
                        error = f"Couldn’t check simulator Python at {absolute!r}."
                    continue
                if probe.returncode == 0:
                    self.python = absolute
                    return {"python": self.python, "error": None}
                if self.requested is not None:
                    reason = probe.stderr.strip().splitlines()
                    error = f"Simulator Python at {absolute!r} is unavailable."
                    if reason:
                        error += f" {reason[-1]}"
            return {"python": None, "error": f"{error} {_SETUP_HELP}"}

    def _default_candidates(self):
        active_environments = (os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX"))
        return [
            str(self.repository / ".risegym" / "sim-python"),
            *(str(Path(prefix) / "bin" / "python") for prefix in active_environments if prefix),
            sys.executable,
            str(self.repository / ".venv" / "bin" / "python"),
        ]

    @staticmethod
    def worker_env():
        environment = os.environ.copy()
        # A PYTHONPATH from another environment can shadow the worker's packages.
        environment.pop("PYTHONPATH", None)
        return environment

    def launch(self, _worker, arguments):
        from tools.replay_sim import LiveError

        runtime = self.describe()
        if runtime["error"]:
            raise LiveError(503, runtime["error"])
        connection, profile, seed, control_mode = arguments
        descriptor = connection.fileno()
        command = [runtime["python"], "-m", "tools.replay_runtime", str(descriptor), profile, str(seed), control_mode]
        return SimulatorProcess(command, descriptor, self.repository, self.worker_env())


class SimulatorProcess:
    """Expose the LiveManager process operations for a different Python binary."""

    def __init__(self, command, descriptor, directory, environment):
        self.command = command
        self.descriptor = descriptor
        self.directory = directory
        self.environment = environment
        self.process = None

    def start(self):
        self.process = subprocess.Popen(
            self.command,
            cwd=self.directory,
            env=self.environment,
            stdin=subprocess.DEVNULL,
            pass_fds=(self.descriptor,),
            start_new_session=True,
        )

    def is_alive(self):
        return self.exitcode is None

    @property
    def exitcode(self):
        return self.process.poll()

    def join(self, timeout=None):
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self):
        self.process.terminate()

    def kill(self):
        self.process.kill()

    def close(self):
        self.process = None


def main():
    from tools.replay_sim import _run_worker

    parser = argparse.ArgumentParser(description="Internal RiseGym live simulation worker.")
    parser.add_argument("descriptor", type=int)
    parser.add_argument("profile")
    parser.add_argument("seed", type=int)
    parser.add_argument("control_mode")
    args = parser.parse_args()
    _run_worker(Connection(args.descriptor), args.profile, args.seed, args.control_mode)


if __name__ == "__main__":
    main()
