"""Versioned pose-goal criteria, separate from immutable benchmark snapshots."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..config import data_path


@dataclass(frozen=True)
class StabilityConfig:
    window_s: float
    sample_interval_s: float
    max_linear_speed_m_s: float
    max_angular_speed_rad_s: float

    def __post_init__(self):
        for name in ("window_s", "sample_interval_s", "max_linear_speed_m_s", "max_angular_speed_rad_s"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.window_s <= 0 or not 0 < self.sample_interval_s <= self.window_s:
            raise ValueError("Stability requires 0 < sample_interval_s <= window_s")

    @property
    def max_joint_speed_rad_or_m_s(self):
        return min(self.max_linear_speed_m_s, self.max_angular_speed_rad_s)

    def summary(self):
        return {
            "window_s": self.window_s,
            "sample_interval_s": self.sample_interval_s,
            "max_linear_speed_m_s": self.max_linear_speed_m_s,
            "max_angular_speed_rad_s": self.max_angular_speed_rad_s,
            "max_joint_speed_rad_or_m_s": self.max_joint_speed_rad_or_m_s,
        }


@dataclass(frozen=True)
class GoalCheckConfig:
    profile_id: str
    status: str
    position_tolerance_m: float
    orientation_tolerance_deg: float
    source_file: Path
    source_sha256: str
    scope: str = "terminal_pose"
    stability: StabilityConfig | None = None

    def __post_init__(self):
        if not isinstance(self.profile_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_]*", self.profile_id):
            raise ValueError("Evaluation ID must contain lowercase letters, numbers and underscores")
        if not isinstance(self.status, str) or self.status not in {"draft", "frozen"}:
            raise ValueError("Evaluation status must be draft or frozen")
        for name in ("position_tolerance_m", "orientation_tolerance_deg"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.orientation_tolerance_deg > 180:
            raise ValueError("Quaternion angular tolerance must not exceed 180 degrees")
        if not isinstance(self.scope, str) or self.scope not in {"terminal_pose", "stable_terminal"}:
            raise ValueError("Unsupported evaluation scope")
        if (self.scope == "stable_terminal" and not isinstance(self.stability, StabilityConfig)) or (
            self.scope == "terminal_pose" and self.stability is not None
        ):
            raise ValueError("stable_terminal requires stability criteria; terminal_pose must omit them")

    @property
    def orientation_tolerance_rad(self):
        return math.radians(self.orientation_tolerance_deg)

    def assert_file_unchanged(self):
        if hashlib.sha256(self.source_file.read_bytes()).hexdigest() != self.source_sha256:
            raise ValueError("Evaluation config changed after loading; reload it for a new run")

    def summary(self):
        result = {
            "id": self.profile_id,
            "status": self.status,
            "scope": self.scope,
            "source_file": str(self.source_file),
            "source_sha256": self.source_sha256,
            "position_tolerance_m": self.position_tolerance_m,
            "orientation_tolerance_deg": self.orientation_tolerance_deg,
            "orientation_tolerance_rad": self.orientation_tolerance_rad,
        }
        if self.stability is not None:
            result["stability"] = self.stability.summary()
        return result


def load_goal_check_config(project_root: Path, config_file: str | Path) -> GoalCheckConfig:
    """Require explicit units and criteria; importing this module never starts Sim."""
    import yaml

    source = Path(config_file).expanduser()
    source = (source if source.is_absolute() else project_root / source).resolve()
    contents = source.read_bytes()
    try:
        data = yaml.safe_load(contents.decode("utf-8"))
    except (yaml.YAMLError, UnicodeError) as exc:
        raise ValueError(f"Invalid evaluation YAML: {source}") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "evaluation"}
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("Expected schema_version: 1 and an evaluation mapping")
    spec = data["evaluation"]
    fields = {"id", "status", "scope", "position_tolerance_m", "orientation_tolerance_deg"}
    if isinstance(spec, dict) and spec.get("scope") == "stable_terminal":
        fields.add("stability")
    if not isinstance(spec, dict) or set(spec) != fields:
        raise ValueError("Evaluation config requires exactly " + ", ".join(sorted(fields)))
    stability = None
    if spec["scope"] == "stable_terminal":
        raw = spec["stability"]
        expected = {"window_s", "sample_interval_s", "max_linear_speed_m_s", "max_angular_speed_rad_s"}
        if not isinstance(raw, dict) or set(raw) != expected:
            raise ValueError("Stability config requires exactly " + ", ".join(sorted(expected)))
        stability = StabilityConfig(**raw)
    return GoalCheckConfig(
        spec["id"],
        spec["status"],
        spec["position_tolerance_m"],
        spec["orientation_tolerance_deg"],
        source,
        hashlib.sha256(contents).hexdigest(),
        spec["scope"],
        stability,
    )


def load_pose_goal_config() -> GoalCheckConfig:
    source = data_path("pose_goal_v1.yaml")
    return load_goal_check_config(source.parent, source)


def load_stable_goal_config() -> GoalCheckConfig:
    source = data_path("stable_goal_v1.yaml")
    return load_goal_check_config(source.parent, source)
