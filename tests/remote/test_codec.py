import numpy as np
import pytest

pytest.importorskip("alpha_gym_remote")

from alpha_gym_remote import remote_sim_pb2 as pb
from alpha_gym_remote.codec import Record, decode, decode_tensor, encode, encode_tensor


@pytest.mark.parametrize(
    "value",
    [
        np.asarray(2.5),
        np.arange(20, dtype=np.float32).reshape(4, 5)[:, ::2],
        np.array([0, 2**64 - 1], dtype=np.uint64),
        np.zeros((0, 3), dtype=np.int16),
        np.array([True, False]),
        np.array([1, 2], dtype=">i4"),
    ],
)
def test_numeric_tensor_roundtrip(value):
    decoded = decode_tensor(encode_tensor(value))
    np.testing.assert_array_equal(decoded, value)
    assert decoded.shape == value.shape
    assert decoded.dtype.kind == value.dtype.kind
    assert decoded.dtype.itemsize == value.dtype.itemsize
    assert not decoded.flags.writeable


def test_records_scalars_and_empty_containers():
    value = {
        "signed": -(2**63),
        "unsigned": 2**64 - 1,
        "list": [],
        "tuple": (),
        "none": None,
        "bool": True,
        "dict": {},
        "record": Record("RobotState", {"name": "left"}),
    }
    assert decode(encode(value)) == value


@pytest.mark.parametrize(
    "tensor",
    [
        pb.Tensor(dtype="O", shape=[1], data=b"x" * 8),
        pb.Tensor(dtype="<f8", shape=[2], data=b"x" * 8),
        pb.Tensor(dtype="<f8", shape=[2**63, 0]),
        pb.Tensor(dtype="<f8", shape=[1] * 9, data=b"x" * 8),
    ],
)
def test_reject_invalid_tensor_before_allocation(tensor):
    with pytest.raises(ValueError):
        decode_tensor(tensor)


def test_reject_unbounded_or_executable_values():
    for value in (object(), np.array([object()]), 2**64, {1: "bad"}, Record("os.system", {})):
        with pytest.raises((ValueError, TypeError)):
            encode(value)
    deep = None
    for _ in range(40):
        deep = [deep]
    with pytest.raises(ValueError, match="nesting"):
        encode(deep)
    with pytest.raises(ValueError, match="discriminator"):
        decode(pb.Value())
