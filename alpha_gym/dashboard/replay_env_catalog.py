"""Discover shared Alpha Gym environments without importing their runtimes into the dashboard."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from threading import Lock

from .runtime import SimulatorProcess, SimulatorRuntime

FRANKA = "playground.franka"
FLEXIV = "playground.flexiv"
AUTOLIFE = "playground.autolife"
CLASSIC_LIBERO = "benchmark.libero"
LIBERO = "benchmark.libero_pro"
BEHAVIOR = "benchmark.behavior_1k"
ROBOCASA = "benchmark.robocasa365"

_PROFILE_IDS = (FRANKA, FLEXIV, AUTOLIFE, CLASSIC_LIBERO, LIBERO, BEHAVIOR, ROBOCASA)
_PROBE_PREFIX = "alpha_gym.dashboard.catalog "
_SETUP = {
    "catalog": "Install Alpha Gym in the repository .venv or in a configured runtime.",
    "pybullet": "Install alpha_gym[pybullet] or set --benchmark-python.",
    "classic": "Run tools/libero_classic/install.sh or set --libero-classic-python.",
    "libero": "Run tools/libero_pro/install.sh or set --libero-python to its printed launcher.",
    "remote": "Install alpha_gym[remote] or set --remote-python.",
    "robocasa": "Set --robocasa-python to the pinned RoboCasa365 runtime in docs/ENVIRONMENTS.md.",
}


def _runtime_environment(kind):
    environment = SimulatorRuntime.worker_env()
    if kind == "robocasa" and (roots := os.environ.get("ALPHA_GYM_ROBOCASA_PYTHONPATH")):
        # The native pinned checkouts can be supplied by a launcher or by this scoped path.
        environment["PYTHONPATH"] = roots
    return environment


def _read_fields(fields, requested):
    from .dispatcher import LiveError

    if not isinstance(requested, dict):
        raise LiveError(400, "Environment options must be an object.")
    values: dict[str, str | int] = {}
    for field in fields:
        name, label = field["name"], field["label"]
        when = field.get("when")
        if when is not None and values[when["field"]] != when["value"]:
            continue
        value = requested.get(name, field.get("default"))
        if field["type"] == "integer":
            if type(value) is not int or not field["min"] <= value <= field["max"]:
                raise LiveError(400, f"{label} must be an integer from {field['min']} to {field['max']}.")
        elif field["type"] == "select":
            if not isinstance(value, str) or not any(choice["id"] == value for choice in field["choices"]):
                raise LiveError(400, f"Choose a listed value for {label.lower()}.")
        elif not isinstance(value, str) or not value.strip():
            raise LiveError(400, f"Enter {label.lower()}.")
        values[name] = value
    if unexpected := set(requested) - values.keys():
        raise LiveError(400, f"Unavailable environment options: {', '.join(sorted(unexpected))}.")
    return values


class EnvRuntime:
    """Route shared environments to separate local interpreters or remote clients."""

    def __init__(
        self,
        repository,
        *,
        benchmark_python=None,
        libero_python=None,
        classic_python=None,
        managed_profile=None,
        robocasa_python=None,
        remote_python=None,
        autolife_endpoint=None,
        autolife_tunnel=None,
        behavior_endpoint=None,
        archive_config=None,
    ):
        self.repository = Path(repository).absolute()
        self.pybullet_python = self._configured(benchmark_python, "ALPHA_GYM_BENCHMARK_PYTHON")
        self.libero_python = self._configured(libero_python, "ALPHA_GYM_LIBERO_PYTHON")
        self.robocasa_python = self._configured(robocasa_python, "ALPHA_GYM_ROBOCASA_PYTHON")
        self.classic_python = self._configured(classic_python, "RIGO_SIM_LIBERO_PYTHON")
        self.managed_profile = self._configured(managed_profile, "ALPHA_GYM_MANAGED_PROFILE")
        self._available = {}
        self.remote_python = self._configured(remote_python, "ALPHA_GYM_REMOTE_PYTHON")
        self.autolife_tunnel = autolife_tunnel
        self.endpoints = {
            AUTOLIFE: self._configured(autolife_endpoint, "ALPHA_GYM_AUTOLIFE_ENDPOINT"),
            BEHAVIOR: self._configured(behavior_endpoint, "ALPHA_GYM_BEHAVIOR_ENDPOINT"),
        }
        archive = self._configured(archive_config, "ALPHA_GYM_MOBILE_PUSH_CONFIG")
        self.archive_config = None if archive is None else str(Path(archive).expanduser().absolute())
        self._lock = Lock()
        self._profiles = None
        self._interpreters = {}
        self._archive = None

    @staticmethod
    def _configured(value, variable):
        return value if value is not None else os.environ.get(variable)

    def _default_candidates(self):
        prefixes = (os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX"))
        return [
            self.repository / ".venv" / "bin" / "python",
            *(Path(prefix) / "bin" / "python" for prefix in prefixes if prefix),
            sys.executable,
        ]

    def _probe(self, kind, candidates, *options):
        reason = None
        seen = set()
        for candidate in candidates:
            if candidate is None:
                continue
            found = shutil.which(os.path.expanduser(candidate))
            if found is None:
                reason = reason or f"Python is not executable at {os.fspath(candidate)!r}."
                continue
            python = os.path.abspath(found)
            if python in seen:
                continue
            seen.add(python)
            try:
                result = subprocess.run(
                    [python, "-m", f"{__package__}.replay_env_catalog", "--probe", kind, *options],
                    cwd=self.repository,
                    env=_runtime_environment(kind),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    check=True,
                    timeout=15,
                )
                line = next(line for line in result.stdout.splitlines() if line.startswith(_PROBE_PREFIX))
                return python, json.loads(line.removeprefix(_PROBE_PREFIX)), None
            except subprocess.CalledProcessError as exc:
                lines = (exc.stderr or exc.stdout or "").strip().splitlines()
                reason = lines[-1] if lines else f"Python exited with status {exc.returncode}."
            except (OSError, subprocess.TimeoutExpired, ValueError, StopIteration):
                reason = f"Could not read the {kind} catalog from {python!r}."
        return None, None, f"{reason or 'No Python runtime found.'} {_SETUP.get(kind, '')}".rstrip()

    def _build_profiles(self):
        default = self._default_candidates()
        libero_launcher = self.repository / "outputs" / "libero-pro-runtime" / "alpha-gym-libero-python"
        base_python, catalog, catalog_error = self._probe(
            "catalog",
            [
                *default,
                self.pybullet_python,
                self.remote_python,
                self.libero_python,
                libero_launcher,
                self.robocasa_python,
            ],
        )
        pybullet, _, pybullet_error = self._probe(
            "pybullet", default if self.pybullet_python is None else [self.pybullet_python]
        )
        classic, classic_tasks, classic_error = self._probe("classic", [os.getenv("RIGO_SIM_LIBERO_PYTHON")])
        libero, libero_tasks, libero_error = self._probe(
            "libero", [libero_launcher, *default] if self.libero_python is None else [self.libero_python]
        )
        remote, _, remote_error = self._probe(
            "remote", default if self.remote_python is None else [self.remote_python]
        )
        robocasa, robocasa_tasks, robocasa_error = self._probe(
            "robocasa", default if self.robocasa_python is None else [self.robocasa_python]
        )
        archive_error = None
        if self.archive_config is not None:
            _, self._archive, archive_error = self._probe("archive", [base_python], self.archive_config)

        if catalog is None:
            # Partial installations can still reach an upstream interpreter,
            # but cannot safely launch cases without their option descriptors.
            catalog = {"envs": dict.fromkeys(_PROFILE_IDS, ()), "tasks": {}, "display": {}}
            classic_tasks = libero_tasks = robocasa_tasks = None
        catalog["envs"][CLASSIC_LIBERO] = classic_tasks or []
        catalog["envs"][LIBERO] = libero_tasks or []
        catalog["envs"][ROBOCASA] = robocasa_tasks or []
        self._interpreters = {
            FRANKA: pybullet,
            FLEXIV: pybullet,
            AUTOLIFE: remote,
            CLASSIC_LIBERO: classic,
            LIBERO: libero,
            BEHAVIOR: remote,
            ROBOCASA: robocasa,
        }
        errors = {
            FRANKA: pybullet_error,
            FLEXIV: pybullet_error,
            CLASSIC_LIBERO: classic_error,
            LIBERO: libero_error,
            ROBOCASA: robocasa_error,
        }
        for env_id, endpoint in self.endpoints.items():
            flag = env_id.removeprefix("playground.").removeprefix("benchmark.").removesuffix("_1k")
            errors[env_id] = (
                f"Start a matching simulator host and set --{flag}-endpoint."
                if not endpoint
                else remote_error
            )

        profiles = []
        for env_id, task_ids in catalog["envs"].items():
            label, robot_id, robot_label = catalog["display"].get(env_id, (env_id, env_id, env_id))
            tasks = []
            for task_id in task_ids:
                if env_id in (CLASSIC_LIBERO, LIBERO, ROBOCASA):
                    task = deepcopy(catalog["tasks"][env_id]["*"])
                    task.update(id=task_id, label=task_ids[task_id])
                    if env_id in (CLASSIC_LIBERO, LIBERO):
                        suite = task_id.partition("/")[0].removeprefix("libero_")
                        task["group"] = suite.replace("10_", "long_").replace("_", " ").title()
                else:
                    task = catalog["tasks"][env_id][task_id]
                if env_id == AUTOLIFE and task_id == "mobile_push":
                    if self._archive is None:
                        # A dedicated host already owns exactly one layout. Keep
                        # the content hash and instance out of the operator form.
                        task["fields"] = []
                    if archive_error:
                        task["runtime"] = {"error": archive_error}
                    elif self._archive is not None:
                        task.update(
                            fields=[
                                {**task["fields"][0], "type": "select", "choices": self._archive["instances"]}
                            ],
                            archiveSha256=self._archive["sha256"],
                        )
                tasks.append(task)
            error = errors.get(env_id) or (catalog_error if not tasks else None)
            state = "unavailable" if error else "ready"
            detail = error or "Simulator runtime discovered."
            case = None
            if env_id in self.endpoints and not error:
                tunnel = self.autolife_tunnel if env_id == AUTOLIFE else None
                probe_error = tunnel.ensure() if tunnel is not None else None
                if not probe_error:
                    _, case, probe_error = self._probe("worker", [remote], self.endpoints[env_id], env_id)
                if probe_error:
                    state = "unavailable"
                    error = "Worker unavailable. Check the SSH tunnel and simulator, then recheck."
                    detail = probe_error
                else:
                    detail = "Connected to the simulator."
                    if env_id == AUTOLIFE:
                        self._bind_mobile_push(tasks, case)
            profile = {
                "id": env_id,
                "label": label,
                "category": env_id.partition(".")[0],
                "robot": {"id": robot_id, "label": robot_label},
                "shared": True,
                "tasks": tasks,
                "runtime": {"error": error, "state": state, "detail": detail, "workerCase": case},
            }
            if env_id in self.endpoints:
                profile["remote"] = True
            profiles.append(profile)
        return profiles

    @staticmethod
    def _bind_mobile_push(tasks, case):
        task = next((item for item in tasks if item["id"] == "mobile_push"), None)
        if task is None or task.get("runtime"):
            return
        instance, digest = case.get("instance"), case.get("archiveSha256")
        if not isinstance(instance, str) or not instance or not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
            task["runtime"] = {"error": "This worker did not report a MobilePush layout and archive hash."}
        elif task.get("archiveSha256") and task["archiveSha256"] != digest:
            task["runtime"] = {"error": "The worker and local MobilePush archives differ. Check the setup."}
        elif task["fields"]:
            task["fields"][0]["default"] = instance

    def _catalog(self, *, refresh=False):
        with self._lock:
            if self._profiles is None or refresh:
                self._profiles = self._build_profiles()
            return self._profiles

    def profiles(self, *, refresh=False) -> list[dict]:
        return deepcopy(self._catalog(refresh=refresh))

    @staticmethod
    def selection(profile):
        from alpha_gym.dashboard.catalog import selection

        return selection(profile)

    def _remote_setup_error(self, env):
        """Check only the local configuration. Connecting requires an explicit launch."""
        if self.endpoints[env]:
            return None
        key = "autolife" if env == AUTOLIFE else "behavior"
        if not self.managed_profile:
            return f"Configure --managed-profile or --{key}-endpoint to launch this simulator."
        try:
            settings = json.loads(Path(self.managed_profile).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "Could not read --managed-profile. Provide a readable JSON file and recheck."
        simulator = settings.get(key) if isinstance(settings, dict) else None
        if not isinstance(simulator, dict) or not simulator.get("python"):
            return f"Configure the {key} Python executable in --managed-profile or set --{key}-endpoint."
        return None

    def check_runtime(self, profile, *, refresh=False):
        from alpha_gym.catalog import ALIASES, canonical_id

        if self.selection(profile) is None:
            raise ValueError("Unknown environment")
        env = ALIASES[canonical_id(profile.removeprefix("explore/"))]
        default = self._default_candidates()
        roots = self.repository / "outputs"
        kind, candidates = {
            CLASSIC_LIBERO: (
                "classic",
                [self.classic_python]
                if self.classic_python
                else [roots / "libero-classic-runtime" / "alpha-gym-libero-classic-python", *default],
            ),
            LIBERO: (
                "libero",
                [self.libero_python]
                if self.libero_python
                else [roots / "libero-pro-runtime" / "alpha-gym-libero-python", *default],
            ),
            ROBOCASA: ("robocasa", [self.robocasa_python] if self.robocasa_python else default),
            FRANKA: ("pybullet", [self.pybullet_python] if self.pybullet_python else default),
            FLEXIV: ("pybullet", [self.pybullet_python] if self.pybullet_python else default),
        }.get(env, ("remote", [self.remote_python] if self.remote_python else default))
        if env in self.endpoints and (problem := self._remote_setup_error(env)):
            return dict(state="unavailable", error=problem, detail=problem, workerCase=None)
        if refresh or kind not in self._available:
            self._available[kind] = self._probe(kind, candidates)
        python, _, error = self._available[kind]
        if not python:
            problem = error or _SETUP[kind]
            return dict(state="unavailable", error=problem, detail=problem, workerCase=None)
        if env in self.endpoints:
            detail = "Connect on launch" if self.endpoints[env] else "Start on demand · 5090"
            return dict(state="configured", detail=detail, error=None, workerCase=None)
        return dict(state="ready", detail="Local runtime ready", error=None, workerCase=None)

    def replay_worker(self, env_id, connection):
        """Launch only local, independent simulators with the same per-runtime environment as Live."""
        kind = {
            "dual_franka": "pybullet",
            "libero_classic": "classic",
            "libero_pro": "libero",
            "robocasa365": "robocasa",
        }.get(env_id)
        if not kind:
            raise ValueError("Simulation replay requires a supported local environment.")
        if problem := self.check_runtime(env_id)["error"]:
            raise RuntimeError(problem)
        python = self._available[kind][0]
        descriptor = connection.fileno()
        command = [python, "-m", f"{__package__}.data_replay_worker", str(descriptor)]
        return SimulatorProcess(command, descriptor, self.repository, _runtime_environment(kind))

    def _case_launch(self, profile, task_id, options):
        from alpha_gym.dashboard.catalog import resolve

        from .dispatcher import LiveError

        try:
            case = resolve(profile, task_id, options)
        except ValueError as error:
            raise LiveError(400, str(error)) from error
        if problem := self.check_runtime(profile)["error"]:
            raise LiveError(503, problem)
        native, task, values = case.native()
        config = {
            "options": values,
            "seed": case.seed,
            "selection": options,
            "case": case.record(),
            "native_env": native,
            "native_task": task,
        }
        if native in self.endpoints:
            if endpoint := self.endpoints[native]:
                if native == AUTOLIFE and self.autolife_tunnel is not None:
                    if reason := self.autolife_tunnel.ensure():
                        raise LiveError(503, reason)
                _, worker, reason = self._probe("worker", [self._available["remote"][0]], endpoint, native)
                if reason:
                    raise LiveError(503, "Worker unavailable. Check the endpoint and SSH tunnel.")
                if native == BEHAVIOR and (task, case.split, case.instance) != (
                    worker["taskId"],
                    worker["split"],
                    worker["instance"],
                ):
                    raise LiveError(409, "This worker hosts a different activity, split or instance.")
                if task == "mobile_push" and (case.instance, values["archive_sha256"]) != (
                    worker["instance"],
                    worker["archiveSha256"],
                ):
                    raise LiveError(409, "This worker hosts a different MobilePush layout or archive.")
                values["endpoint"] = endpoint
            else:
                config["managed_profile"] = self.managed_profile
            if task == "mobile_push":
                config["archive_config"] = self.archive_config
        return config

    def validate(self, profile, task_id, options) -> dict:
        from .dispatcher import LiveError

        if profile not in _PROFILE_IDS and self.selection(profile):
            return self._case_launch(profile, task_id, options)
        selected = next((entry for entry in self._catalog() if entry["id"] == profile), None)
        if selected is None:
            raise LiveError(400, "Unknown interactive environment.")
        if error := selected["runtime"]["error"]:
            raise LiveError(503, error)
        task = next((entry for entry in selected["tasks"] if entry["id"] == task_id), None)
        if task is None:
            raise LiveError(400, "Choose a task ID available in this environment.")
        if error := task.get("runtime", {}).get("error"):
            raise LiveError(503, error)
        fields = task["fields"]
        worker = selected["runtime"]["workerCase"]
        mobile_push = profile == AUTOLIFE and task_id == "mobile_push"
        if mobile_push and not fields:
            # Explicit API clients can still pin an expected identity. Never
            # silently replace a stale client's requested scene with a new one.
            fields = [
                {"name": "instance_id", "label": "Instance", "type": "text", "default": worker["instance"]},
                {
                    "name": "archive_sha256",
                    "label": "Archive SHA-256",
                    "type": "text",
                    "default": worker["archiveSha256"],
                },
            ]
        values = _read_fields(fields, options)
        seed = values.pop("seed", None)
        archive_config = None
        if profile in self.endpoints:
            values["endpoint"] = self.endpoints[profile]
        if mobile_push:
            archive_config = self.archive_config
            if self._archive is not None:
                values["archive_sha256"] = self._archive["sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", values["archive_sha256"]):
                raise LiveError(400, "Archive SHA-256 must be a lowercase 64-character hexadecimal digest.")
            for key, expected in (
                ("instance_id", worker["instance"]),
                ("archive_sha256", worker["archiveSha256"]),
            ):
                if values[key] != expected:
                    raise LiveError(
                        409,
                        f"The worker's {key} differs from the selected MobilePush case. Recheck the worker.",
                    )
        if profile == BEHAVIOR and values["split"] == "public_test" and values["instance"] >= 20:
            raise LiveError(400, "BEHAVIOR-1K public-test instance indices are 0 through 19.")
        if profile == BEHAVIOR and worker and worker.get("taskId"):
            if (task_id, values["split"], values["instance"]) != (
                worker["taskId"],
                worker["split"],
                worker["instance"],
            ):
                raise LiveError(409, "The BEHAVIOR worker is configured for another task, split or instance.")
        if profile == AUTOLIFE and self.autolife_tunnel is not None:
            if reason := self.autolife_tunnel.ensure():
                raise LiveError(503, reason)
        return {"options": values, "seed": seed, "archive_config": archive_config}

    def launch(self, _worker, arguments):
        from .dispatcher import LiveError

        connection, profile, task_id, options = arguments
        if "case" in options:
            profile, task_id = options["native_env"], options["native_task"]
            kind = {
                LIBERO: "libero",
                CLASSIC_LIBERO: "classic",
                ROBOCASA: "robocasa",
                BEHAVIOR: "remote",
                AUTOLIFE: "remote",
            }.get(profile, "pybullet")
            python = self._available[kind][0]
        else:
            self._catalog()
            python = self._interpreters.get(profile)
        if python is None:
            raise LiveError(503, "The interactive environment runtime is unavailable.")
        descriptor = connection.fileno()
        command = [
            python,
            "-m",
            f"{__package__}.worker",
            str(descriptor),
            profile,
            task_id,
            json.dumps(options),
        ]
        environment = _runtime_environment("robocasa" if profile == ROBOCASA else profile)
        return SimulatorProcess(command, descriptor, self.repository, environment)


def _probe_runtime(kind, options):
    from alpha_gym import list_envs, list_tasks

    if kind == "catalog":
        from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions
        from alpha_gym.envs.catalog import dashboard_catalog

        return dashboard_catalog(list_envs(legacy=True), list_tasks, build_task_definitions())
    if kind == "classic":
        from alpha_gym.benchmarks.libero_classic.adapter import task_descriptions

        return task_descriptions()
    if kind == "libero":
        from alpha_gym.benchmarks.libero_pro.adapter import _task_descriptions

        return _task_descriptions()
    if kind == "robocasa":
        from alpha_gym.benchmarks.robocasa365 import list_tasks as kitchen_tasks
        from alpha_gym.benchmarks.robocasa365.adapter import runtime_identity

        runtime_identity()
        return {task: re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", task) for task in kitchen_tasks()}
    if kind == "worker":
        from alpha_gym.remote import Client
        from alpha_gym.simulations.isaac.autolife import ACTION_CONTRACT as autolife_contract
        from alpha_gym.simulations.isaac.behavior_challenge import ACTION_CONTRACT as behavior_contract

        endpoint, env_id = options
        client = Client(endpoint, timeout=5)
        try:
            descriptor = client.descriptor
            expected = autolife_contract if env_id == AUTOLIFE else behavior_contract
            if descriptor.get("action", {}).get("contract") != expected:
                raise ValueError(f"Worker at {endpoint} has a different robot action contract.")
            return {
                "scene": descriptor.get("scene"),
                "taskId": descriptor.get("task_id", descriptor.get("task")),
                "split": descriptor.get("split"),
                "instance": descriptor.get("instance", descriptor.get("instance_id")),
                "archiveSha256": descriptor.get("archive_sha256"),
                "cameras": list(descriptor.get("cameras", {}))
                or list(descriptor.get("observation_cameras", ())),
            }
        finally:
            # Health checks never own or release the running simulator episode.
            client.channel.close()
    if kind == "archive":
        from alpha_gym.envs.catalog import choice as _choice
        from alpha_gym.simulations.isaac.mobile_push.config import load_paths
        from alpha_gym.simulations.isaac.mobile_push.runtime_tasks import ArchivedTaskCatalog

        (filename,) = options
        catalog = ArchivedTaskCatalog(load_paths(filename), verify_all=False)
        return {
            "sha256": catalog.index_hashes[str(catalog.root / "manifest.json")],
            "instances": [
                _choice(
                    entry["task_group_id"],
                    entry["task_group_id"],
                    group=entry["task_type"].replace("_", " ").capitalize(),
                )
                for entry in catalog.entries
            ],
        }
    if kind == "pybullet":
        import pybullet  # noqa: F401
    elif kind == "remote":
        import alpha_gym.remote  # noqa: F401
    else:
        raise ValueError(f"Unknown interactive runtime probe {kind!r}")
    import PIL  # noqa: F401
    import yaml  # noqa: F401

    return True


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "--probe":
        raise SystemExit(f"usage: python -m {__package__}.replay_env_catalog --probe KIND [OPTIONS]")
    with redirect_stdout(sys.stderr):
        payload = _probe_runtime(sys.argv[2], sys.argv[3:])
    print(_PROBE_PREFIX + json.dumps(payload), flush=True)
