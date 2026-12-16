"""Shared types. This module never imports a simulator or an evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PROFILES = ("benchmark_rgb", "robot_rgbd")
STATUSES = ("success", "failed", "uncertain", "refused", "unsupported")


class EpisodeEnd(Exception):
    """No more commands may be issued in this episode."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    category: str
    implementation: Literal["primitive", "composite", "learned"]
    inputs: tuple[str, ...]
    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    expected_effects: tuple[str, ...] = ()
    verification: tuple[str, ...] = ()
    recovery: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    max_steps: int = 0
    version: str = "1.0"


@dataclass(frozen=True)
class Program:
    """Portable instructions only. In particular, no scene coordinates or simulator IDs."""

    goal: str
    calls: tuple[str, ...]
    profile: str
    registry_digest: str
    retry_limit: int = 2
    use_segment: bool = False
