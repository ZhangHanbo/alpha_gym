"""Bounded protobuf values. No pickle, arbitrary imports, or lossy JSON tensors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from alpha_gym_remote import remote_sim_pb2 as pb

MAX_MESSAGE_BYTES = 32 * 1024 * 1024
MAX_DEPTH = 32
RECORD_KINDS = frozenset(
    {
        "ActionCommand",
        "RobotState",
        "EntityState",
        "Contact",
        "CameraFrame",
        "SafetyEvent",
        "StepResult",
    }
)
DTYPES = frozenset(
    np.dtype(s).str
    for s in (
        "?",
        "i1",
        "u1",
        "<i2",
        "<u2",
        "<i4",
        "<u4",
        "<i8",
        "<u8",
        "<f4",
        "<f8",
    )
)


@dataclass(frozen=True)
class Record:
    kind: str
    fields: dict[str, Any]


def encode_tensor(value: np.ndarray) -> pb.Tensor:
    value = np.asarray(value)
    dtype = value.dtype.newbyteorder("<")
    if dtype.str not in DTYPES or value.ndim > 8 or value.nbytes > MAX_MESSAGE_BYTES:
        raise ValueError("unsupported tensor dtype, dimensions, or size")
    # ascontiguousarray promotes scalars to rank 1, so retain the original shape.
    data = np.ascontiguousarray(value, dtype=dtype).tobytes()
    return pb.Tensor(dtype=dtype.str, shape=value.shape, data=data)


def decode_tensor(value: pb.Tensor) -> np.ndarray:
    if value.dtype not in DTYPES or len(value.shape) > 8:
        raise ValueError("unsupported tensor dtype or rank")
    shape = tuple(value.shape)
    if any(size > MAX_MESSAGE_BYTES for size in shape):
        raise ValueError("tensor dimension too large")
    size = math.prod(shape) * np.dtype(value.dtype).itemsize
    if size > MAX_MESSAGE_BYTES or size != len(value.data):
        raise ValueError("tensor shape/byte length mismatch")
    result = np.frombuffer(value.data, dtype=value.dtype).reshape(shape).copy()
    result.flags.writeable = False
    return result


def encode(value: Any, _depth: int = 0) -> pb.Value:
    if _depth > MAX_DEPTH:
        raise ValueError("value nesting exceeds limit")
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return pb.Value(null=True)
    if isinstance(value, bool):
        return pb.Value(boolean=value)
    if isinstance(value, int):
        if -(2**63) <= value < 2**63:
            return pb.Value(integer=value)
        if 0 <= value < 2**64:
            return pb.Value(unsigned=value)
        raise ValueError("integer outside int64/uint64")
    if isinstance(value, float):
        return pb.Value(real=value)
    if isinstance(value, str):
        return pb.Value(text=value)
    if isinstance(value, np.ndarray):
        return pb.Value(tensor=encode_tensor(value))
    if isinstance(value, Record):
        if value.kind not in RECORD_KINDS:
            raise ValueError(f"unsupported record: {value.kind}")
        return pb.Value(
            record=pb.Record(
                kind=value.kind,
                fields=encode(value.fields, _depth + 1).mapping,
            )
        )
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("mapping keys must be strings")
        return pb.Value(mapping=pb.Mapping(fields={k: encode(v, _depth + 1) for k, v in value.items()}))
    if isinstance(value, (tuple, list)):
        return pb.Value(
            sequence=pb.Sequence(
                items=[encode(v, _depth + 1) for v in value],
                tuple=isinstance(value, tuple),
            )
        )
    raise TypeError(f"unsupported wire value: {type(value).__name__}")


def decode(value: pb.Value, _depth: int = 0) -> Any:
    if _depth > MAX_DEPTH:
        raise ValueError("value nesting exceeds limit")
    kind = value.WhichOneof("value")
    if kind is None:
        raise ValueError("missing value discriminator")
    if kind == "null":
        return None
    if kind == "tensor":
        return decode_tensor(value.tensor)
    if kind == "sequence":
        items = [decode(v, _depth + 1) for v in value.sequence.items]
        return tuple(items) if value.sequence.tuple else items
    if kind == "mapping":
        return {k: decode(v, _depth + 1) for k, v in value.mapping.fields.items()}
    if kind == "record":
        if value.record.kind not in RECORD_KINDS:
            raise ValueError(f"unsupported record: {value.record.kind}")
        return Record(
            value.record.kind, {k: decode(v, _depth + 1) for k, v in value.record.fields.fields.items()}
        )
    return getattr(value, kind)


def check_size(message: Any) -> None:
    if message.ByteSize() > MAX_MESSAGE_BYTES:
        raise ValueError("protobuf message exceeds 32 MiB limit")
