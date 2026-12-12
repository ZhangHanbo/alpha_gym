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

from tools.replay_runtime import SimulatorProcess, SimulatorRuntime

FRANKA = "playground.franka"
FLEXIV = "playground.flexiv"
AUTOLIFE = "playground.autolife"
LIBERO = "benchmark.libero_pro"
BEHAVIOR = "benchmark.behavior_1k"

_DISPLAY = {
    FRANKA: ("Franka playground", "dual-franka", "Dual Franka Panda"),
    FLEXIV: ("Flexiv playground", "dual-flexiv", "Dual Flexiv R1 + UMI3"),
    AUTOLIFE: ("Autolife playground", "autolife", "Autolife"),
    LIBERO: ("LIBERO-Pro", "libero-panda", "Franka Panda (LIBERO-Pro)"),
    BEHAVIOR: ("BEHAVIOR-1K", "r1pro", "R1Pro"),
}
_PRESET_LABELS = {
    "free_play": "Free play",
    "block_transfer": "Block transfer",
    "composition": "Pick-and-place composition",
    "t08": "T08 rearrangement",
    "mobile_push": "MobilePush",
}
_SPLIT_LABELS = {
    "train": "Training",
    "validation": "Validation",
    "test_id": "In-distribution",
    "test_composition": "Held-out compositions",
    "test_paraphrase": "Paraphrases",
    "test_semantic": "Semantic macros",
    "test_visual": "Visual shift",
}
_PROBE_PREFIX = "alpha_gym.dashboard.catalog "
_SETUP = {
    "catalog": "Install Alpha Gym in the repository .venv or in a configured runtime.",
    "pybullet": "Install alpha_gym[pybullet] or set --benchmark-python.",
    "libero": "Run tools/libero_pro/install.sh or set --libero-python to its printed launcher.",
    "remote": "Install alpha_gym[remote] or set --remote-python.",
}


def _choice(identifier, label, **metadata):
    return {"id": identifier, "label": label, **metadata}


def _select(name, label, choices, *, default=None):
    field = {"name": name, "label": label, "type": "select", "choices": choices, "required": True}
    if default is not None:
        field["default"] = default
    return field


def _integer(name, label, *, default=0, maximum=2**32 - 1, **metadata):
    return {
        "name": name,
        "label": label,
        "type": "integer",
        "min": 0,
        "max": maximum,
        "default": default,
        "required": True,
        **metadata,
    }


def _text(name, label):
    return {"name": name, "label": label, "type": "text", "required": True}


def _fields(env_id, task_id, programs, archive):
    if env_id == FRANKA and task_id in {"free_play", "block_transfer", "composition"}:
        modes = [_choice("position", "Joint position"), _choice("velocity", "Joint velocity")]
        if task_id == "composition":
            return [
                _select("task_id", "Composition program", programs, default="train_pair_00"),
                _integer("replica_index", "Replica", maximum=49),
                _select("control_mode", "Control mode", modes, default="position"),
            ]
        fields = [
            _integer("seed", "Scene seed"),
            _select(
                "control_mode",
                "Control mode",
                [_choice("cartesian", "Cartesian"), *modes],
                default="cartesian",
            ),
        ]
        if task_id == "block_transfer":
            fields.append(
                _select(
                    "direction",
                    "Direction",
                    [_choice("left_to_right", "Left to right"), _choice("right_to_left", "Right to left")],
                    default="left_to_right",
                )
            )
        return fields
    if env_id == AUTOLIFE and task_id == "mobile_push":
        if archive is not None:
            return [_select("instance_id", "Archived task instance", archive["instances"])]
        return [_text("instance_id", "Archived task instance"), _text("archive_sha256", "Archive SHA-256")]
    if env_id == LIBERO:
        return [
            _select(
                "init_mode",
                "Initialization",
                [_choice("saved", "Saved state"), _choice("seeded", "Seeded")],
                default="saved",
            ),
            _integer("instance", "Saved instance", when={"field": "init_mode", "value": "saved"}),
            _integer("seed", "Scene seed", when={"field": "init_mode", "value": "seeded"}),
        ]
    if env_id == BEHAVIOR:
        return [
            _select(
                "split",
                "Split",
                [_choice("public_test", "Public test"), _choice("train", "Training")],
                default="public_test",
            ),
            _integer("instance", "Instance"),
        ]
    return []


def _read_fields(fields, requested):
    from tools.replay_sim import LiveError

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


def _task(env_id, task_id, programs, archive, label=None):
    if env_id == LIBERO:
        suite, _, index = task_id.partition("/")
        suite_name = suite.removeprefix("libero_").replace("10_", "long_").replace("_", " ").title()
        task = _choice(task_id, label or f"{suite_name} {index}", group=suite_name)
    else:
        task = _choice(task_id, _PRESET_LABELS.get(task_id, task_id.replace("_", " ").capitalize()))
    return {**task, "fields": _fields(env_id, task_id, programs, archive)}


class EnvRuntime:
    """Route shared environments to separate local interpreters or remote clients."""

    def __init__(
        self,
        repository,
        *,
        benchmark_python=None,
        libero_python=None,
        remote_python=None,
        autolife_endpoint=None,
        behavior_endpoint=None,
        archive_config=None,
    ):
        self.repository = Path(repository).absolute()
        self.pybullet_python = self._configured(benchmark_python, "ALPHA_GYM_BENCHMARK_PYTHON")
        self.libero_python = self._configured(libero_python, "ALPHA_GYM_LIBERO_PYTHON")
        self.remote_python = self._configured(remote_python, "ALPHA_GYM_REMOTE_PYTHON")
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
                    [python, "-m", "tools.replay_env_catalog", "--probe", kind, *options],
                    cwd=self.repository,
                    env=SimulatorRuntime.worker_env(),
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
            [*default, self.pybullet_python, self.remote_python, self.libero_python, libero_launcher],
        )
        pybullet, _, pybullet_error = self._probe(
            "pybullet", default if self.pybullet_python is None else [self.pybullet_python]
        )
        libero, libero_tasks, libero_error = self._probe(
            "libero", [libero_launcher, *default] if self.libero_python is None else [self.libero_python]
        )
        remote, _, remote_error = self._probe(
            "remote", default if self.remote_python is None else [self.remote_python]
        )
        archive_error = None
        if self.archive_config is not None:
            _, self._archive, archive_error = self._probe("archive", [base_python], self.archive_config)

        catalog = catalog or {"envs": dict.fromkeys(_DISPLAY, ()), "programs": []}
        catalog["envs"][LIBERO] = libero_tasks or []
        self._interpreters = {
            FRANKA: pybullet,
            FLEXIV: pybullet,
            AUTOLIFE: remote,
            LIBERO: libero,
            BEHAVIOR: remote,
        }
        errors = {FRANKA: pybullet_error, FLEXIV: pybullet_error, LIBERO: libero_error}
        for env_id, endpoint in self.endpoints.items():
            flag = env_id.removeprefix("playground.").removeprefix("benchmark.").removesuffix("_1k")
            errors[env_id] = (
                f"Start a matching simulator host and set --{flag}-endpoint."
                if not endpoint
                else remote_error
            )

        profiles = []
        for env_id, task_ids in catalog["envs"].items():
            label, robot_id, robot_label = _DISPLAY.get(env_id, (env_id, env_id, env_id))
            tasks = [
                _task(
                    env_id,
                    task_id,
                    catalog["programs"],
                    self._archive,
                    label=libero_tasks[task_id] if env_id == LIBERO else None,
                )
                for task_id in task_ids
            ]
            for task in tasks:
                if env_id == AUTOLIFE and task["id"] == "mobile_push" and archive_error is not None:
                    task["runtime"] = {"error": archive_error}
            profile = {
                "id": env_id,
                "label": label,
                "category": env_id.partition(".")[0],
                "robot": {"id": robot_id, "label": robot_label},
                "shared": True,
                "tasks": tasks,
                "runtime": {"error": errors.get(env_id) or (catalog_error if not tasks else None)},
            }
            if env_id in self.endpoints:
                profile["remote"] = True
            profiles.append(profile)
        return profiles

    def _catalog(self):
        with self._lock:
            if self._profiles is None:
                self._profiles = self._build_profiles()
            return self._profiles

    def profiles(self) -> list[dict]:
        return deepcopy(self._catalog())

    def validate(self, profile, task_id, options) -> dict:
        from tools.replay_sim import LiveError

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
        values = _read_fields(task["fields"], options)
        seed = values.pop("seed", None)
        archive_config = None
        if profile in self.endpoints:
            values["endpoint"] = self.endpoints[profile]
        if profile == AUTOLIFE and task_id == "mobile_push":
            archive_config = self.archive_config
            if self._archive is not None:
                values["archive_sha256"] = self._archive["sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", values["archive_sha256"]):
                raise LiveError(400, "Archive SHA-256 must be a lowercase 64-character hexadecimal digest.")
        if profile == BEHAVIOR and values["split"] == "public_test" and values["instance"] >= 20:
            raise LiveError(400, "BEHAVIOR-1K public-test instance indices are 0 through 19.")
        return {"options": values, "seed": seed, "archive_config": archive_config}

    def launch(self, _worker, arguments):
        from tools.replay_sim import LiveError

        connection, profile, task_id, options = arguments
        self._catalog()
        python = self._interpreters.get(profile)
        if python is None:
            raise LiveError(503, "The interactive environment runtime is unavailable.")
        descriptor = connection.fileno()
        command = [
            python,
            "-m",
            "tools.replay_env_worker",
            str(descriptor),
            profile,
            task_id,
            json.dumps(options),
        ]
        return SimulatorProcess(command, descriptor, self.repository, SimulatorRuntime.worker_env())


def _probe_runtime(kind, options):
    from alpha_gym import list_envs, list_tasks

    if kind == "catalog":
        from alpha_gym.benchmarks.franka_dual_pnp_compose.plans import build_task_definitions

        return {
            "envs": {env_id: [] if env_id == LIBERO else list_tasks(env_id) for env_id in list_envs()},
            "programs": [
                _choice(task.task_id, task.task_name_en, group=_SPLIT_LABELS[task.split])
                for task in build_task_definitions()
            ],
        }
    if kind == "libero":
        from alpha_gym.envs._libero_pro import _task_descriptions

        return _task_descriptions()
    if kind == "archive":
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
        raise SystemExit("usage: python -m tools.replay_env_catalog --probe KIND [OPTIONS]")
    with redirect_stdout(sys.stderr):
        payload = _probe_runtime(sys.argv[2], sys.argv[3:])
    print(_PROBE_PREFIX + json.dumps(payload), flush=True)
