"""Find a simulator Python and launch the packaged ManiSkill replay worker."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Lock

_RUNTIME_PROBE = """
import importlib.util
import sys

if sys.version_info < (3, 10):
    raise SystemExit('Python 3.10 or newer is required.')
packages = ('alpha_gym', 'gymnasium', 'mani_skill', 'numpy', 'PIL', 'sapien', 'torch', 'pytorch_kinematics')
missing = [name for name in packages if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Missing simulator packages: ' + ', '.join(missing) + '.')
try:
    worker = importlib.util.find_spec(sys.argv[1])
except ModuleNotFoundError:
    worker = None
if worker is None:
    raise SystemExit('The installed alpha_gym does not contain the live replay worker.')
"""
_NATIVE_WORKER = "alpha_gym.simulations.maniskill_replay.worker"
_SETUP_HELP = (
    "Install this checkout with python -m pip install -e '.[maniskill-replay]' "
    "or install its wheel with the maniskill-replay extra. "
    "Set --sim-python or ALPHA_GYM_SIM_PYTHON to that Python environment."
)


class SimulatorRuntime:
    """Resolve the worker interpreter without importing simulator packages here."""

    def __init__(self, repository, executable=None):
        self.repository = Path(repository).absolute()
        self.requested = executable if executable is not None else os.environ.get("ALPHA_GYM_SIM_PYTHON")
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
                        [absolute, "-c", _RUNTIME_PROBE, _NATIVE_WORKER],
                        cwd=self.repository,
                        env=self.worker_env(),
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    error = f"Couldn’t check simulator Python at {absolute!r}."
                    continue
                if probe.returncode == 0:
                    self.python = absolute
                    return {"python": self.python, "error": None}
                reason = probe.stderr.strip().splitlines()
                error = f"Simulator Python at {absolute!r} is unavailable."
                if reason:
                    error += f" {reason[-1]}"
            return {"python": None, "error": f"{error} {_SETUP_HELP}"}

    def _default_candidates(self):
        active_environments = (os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX"))
        return [
            str(self.repository / ".alpha_gym" / "sim-python"),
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
        from .dispatcher import LiveError

        runtime = self.describe()
        if runtime["error"]:
            raise LiveError(503, runtime["error"])
        connection, profile, seed, control_mode = arguments
        descriptor = connection.fileno()
        command = [runtime["python"], "-m", _NATIVE_WORKER, str(descriptor), profile, str(seed), control_mode]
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

    def _started(self) -> subprocess.Popen:
        if self.process is None:
            raise RuntimeError("The simulator process has not started or is already closed.")
        return self.process

    def is_alive(self):
        return self.exitcode is None

    @property
    def exitcode(self):
        return self._started().poll()

    def join(self, timeout=None):
        try:
            self._started().wait(timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self):
        self._started().terminate()

    def kill(self):
        self._started().kill()

    def close(self):
        self.process = None
