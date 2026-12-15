from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Tensor(_message.Message):
    __slots__ = ("dtype", "shape", "data")
    DTYPE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    dtype: str
    shape: _containers.RepeatedScalarFieldContainer[int]
    data: bytes
    def __init__(self, dtype: _Optional[str] = ..., shape: _Optional[_Iterable[int]] = ..., data: _Optional[bytes] = ...) -> None: ...

class Sequence(_message.Message):
    __slots__ = ("items", "tuple")
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    TUPLE_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[Value]
    tuple: bool
    def __init__(self, items: _Optional[_Iterable[_Union[Value, _Mapping]]] = ..., tuple: bool = ...) -> None: ...

class Mapping(_message.Message):
    __slots__ = ("fields",)
    class FieldsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: Value
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[Value, _Mapping]] = ...) -> None: ...
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    fields: _containers.MessageMap[str, Value]
    def __init__(self, fields: _Optional[_Mapping[str, Value]] = ...) -> None: ...

class Record(_message.Message):
    __slots__ = ("kind", "fields")
    KIND_FIELD_NUMBER: _ClassVar[int]
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    kind: str
    fields: Mapping
    def __init__(self, kind: _Optional[str] = ..., fields: _Optional[_Union[Mapping, _Mapping]] = ...) -> None: ...

class Value(_message.Message):
    __slots__ = ("null", "boolean", "integer", "unsigned", "real", "text", "tensor", "sequence", "mapping", "record")
    NULL_FIELD_NUMBER: _ClassVar[int]
    BOOLEAN_FIELD_NUMBER: _ClassVar[int]
    INTEGER_FIELD_NUMBER: _ClassVar[int]
    UNSIGNED_FIELD_NUMBER: _ClassVar[int]
    REAL_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    TENSOR_FIELD_NUMBER: _ClassVar[int]
    SEQUENCE_FIELD_NUMBER: _ClassVar[int]
    MAPPING_FIELD_NUMBER: _ClassVar[int]
    RECORD_FIELD_NUMBER: _ClassVar[int]
    null: bool
    boolean: bool
    integer: int
    unsigned: int
    real: float
    text: str
    tensor: Tensor
    sequence: Sequence
    mapping: Mapping
    record: Record
    def __init__(self, null: bool = ..., boolean: bool = ..., integer: _Optional[int] = ..., unsigned: _Optional[int] = ..., real: _Optional[float] = ..., text: _Optional[str] = ..., tensor: _Optional[_Union[Tensor, _Mapping]] = ..., sequence: _Optional[_Union[Sequence, _Mapping]] = ..., mapping: _Optional[_Union[Mapping, _Mapping]] = ..., record: _Optional[_Union[Record, _Mapping]] = ...) -> None: ...

class Action(_message.Message):
    __slots__ = ("values", "contract", "frame")
    VALUES_FIELD_NUMBER: _ClassVar[int]
    CONTRACT_FIELD_NUMBER: _ClassVar[int]
    FRAME_FIELD_NUMBER: _ClassVar[int]
    values: Tensor
    contract: str
    frame: str
    def __init__(self, values: _Optional[_Union[Tensor, _Mapping]] = ..., contract: _Optional[str] = ..., frame: _Optional[str] = ...) -> None: ...

class DescribeRequest(_message.Message):
    __slots__ = ("protocol_major",)
    PROTOCOL_MAJOR_FIELD_NUMBER: _ClassVar[int]
    protocol_major: int
    def __init__(self, protocol_major: _Optional[int] = ...) -> None: ...

class DescribeReply(_message.Message):
    __slots__ = ("protocol_major", "boot_id", "descriptor")
    PROTOCOL_MAJOR_FIELD_NUMBER: _ClassVar[int]
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTOR_FIELD_NUMBER: _ClassVar[int]
    protocol_major: int
    boot_id: str
    descriptor: Value
    def __init__(self, protocol_major: _Optional[int] = ..., boot_id: _Optional[str] = ..., descriptor: _Optional[_Union[Value, _Mapping]] = ...) -> None: ...

class ResetRequest(_message.Message):
    __slots__ = ("boot_id", "expected_episode_id", "seed", "lease_enabled")
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    LEASE_ENABLED_FIELD_NUMBER: _ClassVar[int]
    boot_id: str
    expected_episode_id: str
    seed: int
    lease_enabled: bool
    def __init__(self, boot_id: _Optional[str] = ..., expected_episode_id: _Optional[str] = ..., seed: _Optional[int] = ..., lease_enabled: bool = ...) -> None: ...

class StepRequest(_message.Message):
    __slots__ = ("boot_id", "episode_id", "expected_step", "command")
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_STEP_FIELD_NUMBER: _ClassVar[int]
    COMMAND_FIELD_NUMBER: _ClassVar[int]
    boot_id: str
    episode_id: str
    expected_step: int
    command: Action
    def __init__(self, boot_id: _Optional[str] = ..., episode_id: _Optional[str] = ..., expected_step: _Optional[int] = ..., command: _Optional[_Union[Action, _Mapping]] = ...) -> None: ...

class RenderRequest(_message.Message):
    __slots__ = ("boot_id", "episode_id", "expected_step", "camera")
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    EXPECTED_STEP_FIELD_NUMBER: _ClassVar[int]
    CAMERA_FIELD_NUMBER: _ClassVar[int]
    boot_id: str
    episode_id: str
    expected_step: int
    camera: str
    def __init__(self, boot_id: _Optional[str] = ..., episode_id: _Optional[str] = ..., expected_step: _Optional[int] = ..., camera: _Optional[str] = ...) -> None: ...

class CloseRequest(_message.Message):
    __slots__ = ("boot_id", "episode_id")
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    boot_id: str
    episode_id: str
    def __init__(self, boot_id: _Optional[str] = ..., episode_id: _Optional[str] = ...) -> None: ...

class Reply(_message.Message):
    __slots__ = ("boot_id", "episode_id", "control_step", "physics_step", "sim_time", "payload")
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    CONTROL_STEP_FIELD_NUMBER: _ClassVar[int]
    PHYSICS_STEP_FIELD_NUMBER: _ClassVar[int]
    SIM_TIME_FIELD_NUMBER: _ClassVar[int]
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    boot_id: str
    episode_id: str
    control_step: int
    physics_step: int
    sim_time: float
    payload: Value
    def __init__(self, boot_id: _Optional[str] = ..., episode_id: _Optional[str] = ..., control_step: _Optional[int] = ..., physics_step: _Optional[int] = ..., sim_time: _Optional[float] = ..., payload: _Optional[_Union[Value, _Mapping]] = ...) -> None: ...

class CloseReply(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class RenewLeaseRequest(_message.Message):
    __slots__ = ("boot_id", "episode_id")
    BOOT_ID_FIELD_NUMBER: _ClassVar[int]
    EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    boot_id: str
    episode_id: str
    def __init__(self, boot_id: _Optional[str] = ..., episode_id: _Optional[str] = ...) -> None: ...

class RenewLeaseReply(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
