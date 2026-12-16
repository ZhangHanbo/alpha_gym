"""Portable v2 identity. Connections and paths are supplied only at open time."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from alpha_gym.catalog import (
    ALIASES,
    COMPOSE,
    EXTERNAL,
    PROTOCOLS,
    canonical_id,
    list_instances,
    list_tasks,
    manifest_digest,
    mobile_archive,
    task_entry,
)
from alpha_gym.core.options import RECORDING_OPTIONS, RUNTIME_OPTIONS

SCHEMA = "alpha_gym_case/v2"
LEGACY_SCHEMA = "alpha_gym_case/v1"


@dataclass(frozen=True)
class Case:
    env_id: str
    task_id: str
    instance: int | str | None
    split: str | None
    seed: int | None
    protocol_id: str | None
    manifest_sha256: str
    _options: str = "{}"
    _runtime: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def options(self) -> dict[str, Any]:
        return json.loads(self._options)

    def record(self) -> dict[str, Any]:
        return dict(
            schema=SCHEMA,
            env_id=self.env_id,
            task_id=self.task_id,
            instance=self.instance,
            split=self.split,
            seed=self.seed,
            protocol_id=self.protocol_id,
            manifest_sha256=self.manifest_sha256,
            options=self.options,
        )

    @classmethod
    def from_record(cls, record: Mapping[str, Any], *, runtime_options: dict | None = None) -> Case:
        if not isinstance(record, Mapping) or record.get("schema", LEGACY_SCHEMA) == LEGACY_SCHEMA:
            return migrate_case(record, runtime_options=runtime_options)
        if (
            record.get("schema") != SCHEMA
            or not isinstance(record.get("options"), dict)
            or record.keys()
            != {
                "schema",
                "env_id",
                "task_id",
                "instance",
                "seed",
                "split",
                "protocol_id",
                "manifest_sha256",
                "options",
            }
        ):
            raise ValueError(f"Expected {SCHEMA}")
        options = dict(record["options"])
        if options.keys() & (
            RUNTIME_OPTIONS
            | {"task", "name", "split", "seed", "instance", "task_id", "replica_index", "instance_id"}
        ):
            raise ValueError("Invalid portable case options")
        item = resolve_case(
            record["protocol_id"] or record["env_id"],
            task=record["task_id"],
            instance=record["instance"],
            split=record["split"],
            seed=record["seed"],
            **options,
        )
        if item.record() != record:
            raise ValueError("Case disagrees with its pinned catalog or resolved identity")
        return item.bind(**runtime_bindings(runtime_options))

    def bind(self, **runtime: Any) -> Case:
        if runtime.keys() - RUNTIME_OPTIONS:
            raise ValueError("Only runtime paths, endpoints and timeouts can be bound")
        return replace(self, _runtime={**self._runtime, **runtime})

    def native(self) -> tuple[str, str, dict[str, Any]]:
        """Translate an already resolved case to the original native adapter."""
        options = {**self.options, **self._runtime}
        task = self.task_id
        if self.env_id == "dual_franka" and task.startswith("composition/"):
            options.update(task_id=task.split("/", 1)[1], replica_index=self.instance)
            task = "composition"
        elif self.env_id == "autolife" and self.instance is not None:
            options["instance_id"] = self.instance
        elif self.instance is not None:
            options["instance"] = self.instance
        if self.env_id in ("behavior_1k", "robocasa365"):
            options["split"] = self.split
        return ALIASES[self.env_id], task, options

    def open(self):
        from alpha_gym.envs import make_env

        return make_env(self)


def _alias(options: dict, key: str, current: Any) -> Any:
    value = options.pop(key, current)
    if current is not None and value != current:
        raise ValueError(f"Conflicting {key} and instance")
    return value


def resolve_case(
    name: str,
    *,
    task: str | None = None,
    instance: int | str | None = None,
    split: str | None = None,
    seed: int | None = None,
    **options: Any,
) -> Case:
    """Normalize a selection without importing optional runtimes, opening files on a host or resetting."""
    env = canonical_id(name)
    explicit = name in PROTOCOLS
    if task is None:
        if explicit or env in EXTERNAL:
            raise ValueError(f"{name} requires an explicit task")
        task = "free_play"
    if not isinstance(task, str) or not task:
        raise ValueError("Provide a task ID")
    if env == "dual_franka" and task == "composition":
        task = "composition/" + options.pop("task_id", "train_pair_00")
    if env == "dual_franka" and task.startswith("composition/"):
        from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import is_protocol_task

        if is_protocol_task(task.split("/", 1)[1]):
            name = COMPOSE
    validate_seed(seed)
    if keys := options.keys() - RECORDING_OPTIONS:
        raise ValueError(f"Unknown or machine-local case option(s) {sorted(keys)}")
    protocol = COMPOSE if name == COMPOSE else EXTERNAL.get(env)
    source = COMPOSE if name == COMPOSE else env
    row = task_entry(source, task)
    if env == "dual_franka" and task.startswith("composition/"):
        instance = _alias(options, "replica_index", instance)
        if split is None:
            split = row["split"]
    if env == "autolife":
        instance = _alias(options, "instance_id", instance)
    if split is not None and (not isinstance(split, str) or not split):
        raise ValueError("Expected a nonempty split name")
    if env == "behavior_1k" and split is None:
        split = "public_test"
    if env == "robocasa365" and split is None:
        split = "target"
    choices = list_instances(name if explicit else source, task=task, split=split)
    allowed = {"cameras", "max_episode_steps"}
    if env in ("libero_classic", "libero_pro"):
        if env == "libero_pro":
            allowed = {"init_mode", "cameras", "camera_width", "camera_height", "camera_depths"}
            options.setdefault("init_mode", "saved")
        else:
            allowed = {"image_size", "init_mode"}
        mode = options.get("init_mode", "saved")
        if mode == "seeded":
            choices = []
            protocol = None
        elif mode != "saved":
            raise ValueError("Choose saved or seeded initialization")
        elif env == "libero_classic":
            options.pop("init_mode", None)
        if seed not in (None, 0) or options.keys() - {"init_mode"}:
            protocol = None
        seed = 0 if seed is None else seed
    elif env == "behavior_1k":
        allowed = set()
        if seed not in (None, 0):
            raise ValueError("BEHAVIOR-1K requires seed 0")
        seed = 0
        if instance is None and split == "public_test":
            instance = 0 if explicit else 10
        if split == "train" or (type(instance) is int and instance >= 10):
            protocol = None
    elif env == "robocasa365":
        from alpha_gym.benchmarks.robocasa365 import kitchen_pairs, scenario_seed

        assert split is not None
        if instance is not None and type(instance) is not int:
            raise ValueError("Use an integer scenario ID")
        allowed = {"layout_id", "style_id", "cameras", "camera_depths"}
        if {"layout_id", "style_id"} & options.keys():
            pair = options.get("layout_id"), options.get("style_id")
            if any(type(x) is not int for x in pair) or pair not in kitchen_pairs(task, split):
                raise ValueError("Choose a compatible layout and style for this task and split")
            choices = []
        if not choices or (seed is not None and instance is None):
            choices = []
            protocol = None
            seed = 0 if seed is None else seed
        else:
            frozen = scenario_seed(task, split, 0 if instance is None else instance)
            if seed not in (None, frozen):
                raise ValueError("Scenario seed conflicts with the frozen manifest")
            seed = frozen
    elif env == "dual_franka":
        allowed.add("control_mode")
        compose = task.startswith("composition/")
        if task == "block_transfer":
            allowed.add("direction")
            if options.setdefault("direction", "left_to_right") not in ("left_to_right", "right_to_left"):
                raise ValueError("Invalid transfer direction")
        if compose or task in ("free_play", "block_transfer"):
            mode = options.setdefault("control_mode", "position" if compose else "cartesian")
            if mode not in (("position", "velocity") if compose else ("position", "velocity", "cartesian")):
                raise ValueError("Unsupported control mode")
        if not compose:
            seed = 0 if seed is None else seed
    elif env == "autolife":
        seed = 0 if seed is None else seed
        if task == "mobile_push" or instance is not None:
            allowed.add("archive_sha256")
        if task == "mobile_push" and not choices:
            raise ValueError("The MobilePush archive has not been indexed")
        if task == "mobile_push":
            if options.setdefault("archive_sha256", mobile_archive()["sha256"]) != mobile_archive()["sha256"]:
                raise ValueError("MobilePush archive differs from the pinned manifest")
        elif instance is not None:
            # A recorded free-play episode can pin the exact worker reset it observed.
            choices = list_instances(env, task="mobile_push")
            if options.setdefault("archive_sha256", mobile_archive()["sha256"]) != mobile_archive()["sha256"]:
                raise ValueError("Free play archive differs from the selected worker")
        if split is not None:
            split = None
    if env == "dual_flexiv":
        seed = 0 if seed is None else seed
    if "max_episode_steps" in options and (
        type(options["max_episode_steps"]) is not int or options["max_episode_steps"] < 1
    ):
        raise ValueError("max_episode_steps must be a positive integer")
    if options.keys() - allowed:
        raise ValueError(f"Invalid options for {task}: {sorted(options.keys() - allowed)}")
    if instance is None and choices:
        instance = choices[0]
    if instance is not None and (type(instance) not in (str, int) or instance not in choices):
        raise ValueError(f"Invalid instance {instance!r} for {task} ({split or 'default'})")
    if env == "dual_franka" and task.startswith("composition/"):
        if type(instance) is not int:
            raise ValueError("Use an integer replica index")
        slug = task.split("/", 1)[1]
        if protocol == COMPOSE:
            from alpha_gym.benchmarks.franka_dual_pnp_compose.protocol import CAMERAS, HORIZON, resolve

            if (
                options["control_mode"] != "position"
                or options.get("max_episode_steps", HORIZON) != HORIZON
                or tuple(options.get("cameras", CAMERAS)) != CAMERAS
            ):
                raise ValueError("Composition v1 fixes the cameras, position control and 20,000 step budget")
            plan = resolve(slug, int(instance))
        else:
            from alpha_gym.benchmarks.franka_dual_pnp_compose.episode import get_composition_episode_plan

            plan = get_composition_episode_plan(slug, replica_index=int(instance))
        if seed not in (None, plan.scene_seed):
            raise ValueError("The selected composition replica has a frozen scene seed")
        seed = plan.scene_seed
    if env == "robocasa365" and {"cameras", "camera_depths"} & options.keys():
        protocol = None
    if explicit and not protocol:
        raise ValueError(f"Selection outside {name}. Use the environment ID to explore.")
    return Case(
        env,
        task,
        instance,
        split,
        seed,
        protocol,
        manifest_digest("autolife/free_play" if env == "autolife" and instance is None else source),
        json.dumps(options, sort_keys=True, allow_nan=False),
    )


def iter_cases(
    name: str,
    *,
    task: str | None = None,
    task_options: Mapping[str, Any] | None = None,
    scope: Literal["all", "selected"] = "all",
    **options: Any,
) -> Iterator[Case]:
    """Resolve portable cases in catalog order without opening a simulator.

    "selected" yields one explicit or default reset per task. "all" validates
    any selection then expands the entire finite instance list. Seeded and
    fixed resets without a finite population always yield a single case.
    """
    if scope not in ("selected", "all"):
        raise ValueError("Case scope must be selected or all")
    if task is not None and task_options:
        raise ValueError("Choose a task or filter a collection with task_options")
    filters = dict(task_options or {})
    if "split" in filters and options.setdefault("split", filters["split"]) != filters["split"]:
        raise ValueError("Conflicting split filters")
    if "split" in options:
        filters["split"] = options["split"]
    tasks = [task] if task is not None else list_tasks(name, **filters)
    if not tasks:
        raise ValueError("No tasks match the requested filters")
    for task_id in tasks:
        first = resolve_case(name, task=task_id, **options)
        if scope == "selected" or first.instance is None:
            yield first
            continue
        split = options.get("split", first.split)
        instances = list_instances(name, task=first.task_id, split=split)
        if not instances:  # A recorded free-play reset can pin a layout.
            yield first
            continue
        settings = {k: v for k, v in options.items() if k not in {"instance", "instance_id", "replica_index"}}
        for instance in instances:
            if instance == first.instance:
                yield first
            else:
                yield resolve_case(name, task=task_id, instance=instance, **settings)


def validate_seed(seed: int | None) -> None:
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Seed must be an unsigned 32-bit integer")


def runtime_bindings(options: dict | None) -> dict:
    if options is None:
        return {}
    if not isinstance(options, dict) or options.keys() - RUNTIME_OPTIONS:
        raise ValueError("Only runtime connection and source checkout options can be overridden.")
    return options


def decode_legacy(record: Mapping[str, Any]) -> tuple[str, str, dict, int | None]:
    """Validate the v1 envelope before either native replay or v2 migration."""
    if (
        not isinstance(record, Mapping)
        or record.get("schema", LEGACY_SCHEMA) != LEGACY_SCHEMA
        or not {"env_id", "task_id"} <= record.keys()
        or record.keys() - {"schema", "env_id", "task_id", "seed", "options"}
    ):
        raise ValueError("Invalid v1 case")
    env, task = record["env_id"], record["task_id"]
    if not all(isinstance(value, str) and value.strip() for value in (env, task)):
        raise ValueError("A case requires an environment and a task ID")
    seed = record.get("seed")
    validate_seed(seed)
    options = record.get("options", {})
    if not isinstance(options, dict) or options.keys() & (RUNTIME_OPTIONS | {"task", "seed", "name"}):
        raise ValueError("Invalid v1 portable options. Set runtime paths and connections separately.")
    return env, task, options, seed


def migrate_case(record: Mapping[str, Any], *, runtime_options: dict | None = None) -> Case:
    env, task, options, seed = decode_legacy(record)
    return resolve_case(env, task=task, seed=seed, **options).bind(**runtime_bindings(runtime_options))
