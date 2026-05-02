"""Data-generation pipeline.

Generators (per task) → Recorder → Validator → LeRobot v2 writer → Registry.

Public entry points:
    risegym.data_gen.collect(task_id, method, n_episodes, out, ...)
    risegym.data_gen.expand(...)         # MimicGen-style amplification (M8)
    risegym.data_gen.validate(root)      # CI-callable

CLIs live under ``tools/data_gen/`` and call into these functions.
"""

from risegym.data_gen.generators import (
    Generator,
    IngestGenerator,
    ScriptedGenerator,
    TeleopGenerator,
)
from risegym.data_gen.pipeline import collect
from risegym.data_gen.recorder import Recorder
from risegym.data_gen.validator import ValidationError, validate, validate_episode

__all__ = [
    "Generator",
    "ScriptedGenerator",
    "TeleopGenerator",
    "IngestGenerator",
    "Recorder",
    "validate",
    "validate_episode",
    "ValidationError",
    "collect",
]
