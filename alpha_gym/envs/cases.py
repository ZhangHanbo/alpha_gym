"""Portable environment requests and trusted runtime overrides."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from alpha_gym.core.cases import Case as PortableCase
from alpha_gym.core.options import RECORDING_OPTIONS as RECORDING_OPTIONS
from alpha_gym.core.options import RUNTIME_OPTIONS as RUNTIME_OPTIONS

from . import Env, make_env
from .catalog import AUTOLIFE, BEHAVIOR

CASE_SCHEMA = "alpha_gym_case/v1"


@dataclass(frozen=True)
class Case:
    """One native task and its launch and reset parameters."""

    env_id: str
    task_id: str
    options: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in (self.env_id, self.task_id)):
            raise ValueError("A case requires an environment and a task ID")
        if not isinstance(self.options, dict):
            raise ValueError("Case options must be a JSON object")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**63):
            raise ValueError("Case seed must be a nonnegative integer below 2**63 or null")

    def open(self) -> Env:
        return make_env(self.env_id, task=self.task_id, **self.options)

    def record(self) -> dict[str, Any]:
        """Export a portable request, omitting machine-local connection and source settings."""
        return {
            "schema": CASE_SCHEMA,
            "env_id": self.env_id,
            "task_id": self.task_id,
            "options": {k: deepcopy(v) for k, v in self.options.items() if k not in RUNTIME_OPTIONS},
            "seed": self.seed,
        }

    @classmethod
    def from_record(
        cls, record: Mapping[str, Any], *, runtime_options: dict | None = None
    ) -> Case | PortableCase:
        """Read a portable case in a batch, optionally binding the local simulator."""
        if isinstance(record, Mapping) and record.get("schema") == "alpha_gym_case/v2":
            return PortableCase.from_record(record, runtime_options=runtime_options)
        if not isinstance(record, Mapping) or record.get("schema", CASE_SCHEMA) != CASE_SCHEMA:
            raise ValueError(f"Expected a {CASE_SCHEMA} case")
        if record.keys() - {"schema", "env_id", "task_id", "options", "seed"}:
            raise ValueError("Unexpected case fields")
        options = record.get("options", {})
        if not isinstance(options, dict) or options.keys() & RUNTIME_OPTIONS:
            raise ValueError("Set runtime connection and source paths in runtime options, outside the case")
        overrides = {} if runtime_options is None else runtime_options
        if not isinstance(overrides, dict) or overrides.keys() - RUNTIME_OPTIONS:
            raise ValueError("Only runtime connection and source checkout options can be overridden.")
        env_id = record["env_id"]
        if env_id in (AUTOLIFE, BEHAVIOR) and not overrides.get("endpoint"):
            raise ValueError("Provide the matching prestarted worker with --runtime-options.")
        return cls(env_id, record["task_id"], {**deepcopy(options), **overrides}, record.get("seed"))

    @classmethod
    def from_recording(
        cls, identity: Mapping[str, Any], *, runtime_options: dict | None = None
    ) -> Case | PortableCase:
        """Recreate the recorded reset without trusting a take to choose paths or endpoints."""
        return cls.from_record(cls.recording_request(identity), runtime_options=runtime_options)

    @classmethod
    def recording_request(cls, identity: Mapping[str, Any]) -> dict[str, Any]:
        """Export the resolved request even if the original simulator is offline."""
        options = identity.get("options", {})
        if not isinstance(options, dict) or options.keys() - RECORDING_OPTIONS:
            raise ValueError("A take may supply only recorded case options")
        reset = identity["verifiedReset"]
        env_id, task_id = identity["envId"], identity["taskId"]
        if not isinstance(reset, Mapping) or (
            reset.get("env_id", env_id) != env_id or reset.get("task_id", task_id) != task_id
        ):
            raise ValueError("The verified reset identity disagrees with the recorded case")
        if identity.get("case", {}).get("schema") == "alpha_gym_case/v2":
            case = PortableCase.from_record(identity["case"])
            if (case.env_id, case.task_id, case.manifest_sha256) != (
                env_id,
                task_id,
                reset.get("manifest_sha256"),
            ):
                raise ValueError("Recorded case does not match the verified v2 reset")
            for key, value in {
                "protocol_id": case.protocol_id,
                "replica_index": case.instance,
                "instance": case.instance,
                "split": case.split,
                "seed": case.seed,
            }.items():
                if key in reset and (value is not None or key == "split") and reset[key] != value:
                    raise ValueError(f"Recorded case disagrees with reset {key}")
            return case.record()
        options = dict(options)
        launch_seed = options.pop("seed", identity.get("seed"))
        if env_id == AUTOLIFE:
            # Older free-play takes did not request a layout. Bind to the one actually observed.
            for key in ("instance_id", "archive_sha256"):
                if key in reset:
                    options.setdefault(key, reset[key])
        return cls(env_id, task_id, options, reset.get("seed", launch_seed)).record()
