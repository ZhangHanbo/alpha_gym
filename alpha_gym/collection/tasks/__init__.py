"""Training-only Task Factory and replayable manifests."""

from .catalog import generate_tasks, registered
from .manifest import generate_cases, related_parents, split_conflicts, validate_manifest
from .pairs import generate_pairs, validate_pairs
from .protection import audit_reset
from .qualification import qualify
from .scenes import bind_task

__all__ = [
    "audit_reset",
    "qualify",
    "bind_task",
    "generate_tasks",
    "generate_pairs",
    "validate_pairs",
    "generate_cases",
    "registered",
    "related_parents",
    "split_conflicts",
    "validate_manifest",
]
