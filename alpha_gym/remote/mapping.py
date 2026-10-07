"""Explicit conversion between independent wire records and Runtime V2 types."""

from dataclasses import fields
from typing import Any

from alpha_gym_remote.codec import Record

from alpha_gym.simulations.runtime_v2 import (
    ActionCommand,
    CameraFrame,
    Contact,
    EntityState,
    RobotState,
    SafetyEvent,
    StepResult,
)

CLASSES = {
    c.__name__: c
    for c in (
        ActionCommand,
        CameraFrame,
        Contact,
        EntityState,
        RobotState,
        SafetyEvent,
        StepResult,
    )
}


def to_wire(value: Any) -> Any:
    if type(value) in CLASSES.values():
        return Record(
            type(value).__name__, {field.name: to_wire(getattr(value, field.name)) for field in fields(value)}
        )
    if isinstance(value, dict):
        return {k: to_wire(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(to_wire(v) for v in value)
    if isinstance(value, list):
        return [to_wire(v) for v in value]
    return value


def from_wire(value: Any) -> Any:
    if isinstance(value, Record):
        cls = CLASSES[value.kind]
        return cls(**{k: from_wire(v) for k, v in value.fields.items()})
    if isinstance(value, dict):
        return {k: from_wire(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(from_wire(v) for v in value)
    if isinstance(value, list):
        return [from_wire(v) for v in value]
    return value
