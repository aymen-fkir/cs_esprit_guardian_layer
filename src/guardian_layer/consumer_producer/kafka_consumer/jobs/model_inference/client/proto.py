"""Pure-Python protobuf wire codec for KServe v2 / Triton gRPC inference.

Implements the exact wire format of Triton's ``inference/grpc_service.proto``
(``ModelInferRequest`` and ``ModelInferResponse``) using only Python's standard
library + NumPy — zero ``google.protobuf`` / ``upb`` runtime dependency, which
avoids ``protobuf 4.23.x`` ``upb`` C-extension segfaults inside PyFlink 1.20
TaskManagers while remaining 100% wire-compatible with Triton Server.

Supported wire schema (proto3):
  - ``ModelInferRequest``:
      1: model_name (string)
      2: model_version (string)
      3: id (string)
      5: inputs (repeated InferInputTensor)
      6: outputs (repeated InferRequestedOutputTensor)
      7: raw_input_contents (repeated bytes)
    (Field 4 ``parameters`` is not encoded and is skipped if present on decode.)
  - ``ModelInferResponse``:
      1: model_name (string)
      2: model_version (string)
      3: id (string)
      5: outputs (repeated InferOutputTensor)
      6: raw_output_contents (repeated bytes)
    (Field 4 ``parameters`` is skipped if present on decode; both
    ``raw_output_contents`` and typed ``outputs[].contents.fp32_contents``
    are decoded.)
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np

from ..constants import (
    INPUT_NAME,
    OUTPUT_NAME,
    Float32Array,
)
from ..exceptions import TritonInferenceError

_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LEN = 2
_WIRE_FIXED32 = 5

_T = TypeVar("_T")


class _RepeatedMessage(list[_T]):
    """Minimal list subclass providing protobuf-style ``.add()``."""

    def __init__(self, factory: Callable[[], _T]) -> None:
        super().__init__()
        self._factory = factory

    def add(self) -> _T:
        item = self._factory()
        self.append(item)
        return item


# ---------------------------------------------------------------------------
# Low-level protobuf wire primitives (proto3)
# ---------------------------------------------------------------------------


def _encode_varint(value: int) -> bytes:
    """Encode a signed/unsigned 64-bit integer as a protobuf varint."""
    if value < 0:
        value &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def _decode_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    """Decode an unsigned 64-bit varint starting at ``pos``."""
    result = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Malformed protobuf varint (>10 bytes)")
    raise ValueError("Truncated protobuf varint")


def _to_signed_int64(value: int) -> int:
    return value - (1 << 64) if value >= (1 << 63) else value


def _encode_tag(field_number: int, wire_type: int) -> bytes:
    return _encode_varint((field_number << 3) | wire_type)


def _encode_len_delimited(field_number: int, payload: bytes) -> bytes:
    return _encode_tag(field_number, _WIRE_LEN) + _encode_varint(len(payload)) + payload


def _encode_string(field_number: int, value: str) -> bytes:
    if not value:
        return b""
    return _encode_len_delimited(field_number, value.encode("utf-8"))


def _encode_packed_int64(field_number: int, values: list[int]) -> bytes:
    if not values:
        return b""
    packed = b"".join(_encode_varint(int(v)) for v in values)
    return _encode_len_delimited(field_number, packed)


def _encode_packed_fp32(field_number: int, values: list[float]) -> bytes:
    if not values:
        return b""
    packed = struct.pack(f"<{len(values)}f", *(float(v) for v in values))
    return _encode_len_delimited(field_number, packed)


def _decode_len_slice(buf: memoryview, pos: int, end: int) -> tuple[memoryview, int]:
    length, pos = _decode_varint(buf, pos, end)
    next_pos = pos + length
    if next_pos > end:
        raise ValueError("Truncated length-delimited protobuf field")
    return buf[pos:next_pos], next_pos


def _skip_field(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == _WIRE_VARINT:
        _, pos = _decode_varint(buf, pos, end)
        return pos
    if wire_type == _WIRE_FIXED64:
        next_pos = pos + 8
        if next_pos > end:
            raise ValueError("Truncated 64-bit protobuf field")
        return next_pos
    if wire_type == _WIRE_LEN:
        _, next_pos = _decode_len_slice(buf, pos, end)
        return next_pos
    if wire_type == _WIRE_FIXED32:
        next_pos = pos + 4
        if next_pos > end:
            raise ValueError("Truncated 32-bit protobuf field")
        return next_pos
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_int64_field(
    buf: memoryview, pos: int, end: int, wire_type: int, target: list[int]
) -> int:
    if wire_type == _WIRE_VARINT:
        val, pos = _decode_varint(buf, pos, end)
        target.append(_to_signed_int64(val))
        return pos
    if wire_type == _WIRE_LEN:
        chunk, next_pos = _decode_len_slice(buf, pos, end)
        cpos = 0
        cend = len(chunk)
        while cpos < cend:
            val, cpos = _decode_varint(chunk, cpos, cend)
            target.append(_to_signed_int64(val))
        return next_pos
    return _skip_field(buf, pos, end, wire_type)


# ---------------------------------------------------------------------------
# KServe v2 / Triton message models
# ---------------------------------------------------------------------------


@dataclass
class InferTensorContents:
    """``inference.InferTensorContents`` (only ``fp32_contents`` = field 6)."""

    fp32_contents: list[float] = field(default_factory=list)

    def SerializeToString(self) -> bytes:
        return _encode_packed_fp32(6, self.fp32_contents)

    @classmethod
    def _from_view(cls, buf: memoryview) -> InferTensorContents:
        msg = cls()
        pos = 0
        end = len(buf)
        while pos < end:
            tag, pos = _decode_varint(buf, pos, end)
            field_number = tag >> 3
            wire_type = tag & 0x7
            if field_number == 6 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                if len(chunk) % 4 != 0:
                    raise ValueError("Malformed packed fp32_contents length")
                count = len(chunk) // 4
                if count:
                    msg.fp32_contents.extend(struct.unpack(f"<{count}f", chunk))
            elif field_number == 6 and wire_type == _WIRE_FIXED32:
                next_pos = pos + 4
                if next_pos > end:
                    raise ValueError("Truncated fp32_contents element")
                msg.fp32_contents.append(struct.unpack("<f", buf[pos:next_pos])[0])
                pos = next_pos
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        return msg


@dataclass
class InferInputTensor:
    """``inference.ModelInferRequest.InferInputTensor``."""

    name: str = ""
    datatype: str = ""
    shape: list[int] = field(default_factory=list)

    def SerializeToString(self) -> bytes:
        return b"".join(
            (
                _encode_string(1, self.name),
                _encode_string(2, self.datatype),
                _encode_packed_int64(3, self.shape),
            )
        )

    @classmethod
    def _from_view(cls, buf: memoryview) -> InferInputTensor:
        msg = cls()
        pos = 0
        end = len(buf)
        while pos < end:
            tag, pos = _decode_varint(buf, pos, end)
            field_number = tag >> 3
            wire_type = tag & 0x7
            if field_number == 1 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.name = bytes(chunk).decode("utf-8")
            elif field_number == 2 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.datatype = bytes(chunk).decode("utf-8")
            elif field_number == 3:
                pos = _decode_int64_field(buf, pos, end, wire_type, msg.shape)
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        return msg


@dataclass
class InferRequestedOutputTensor:
    """``inference.ModelInferRequest.InferRequestedOutputTensor``."""

    name: str = ""

    def SerializeToString(self) -> bytes:
        return _encode_string(1, self.name)

    @classmethod
    def _from_view(cls, buf: memoryview) -> InferRequestedOutputTensor:
        msg = cls()
        pos = 0
        end = len(buf)
        while pos < end:
            tag, pos = _decode_varint(buf, pos, end)
            field_number = tag >> 3
            wire_type = tag & 0x7
            if field_number == 1 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.name = bytes(chunk).decode("utf-8")
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        return msg


@dataclass
class InferOutputTensor:
    """``inference.ModelInferResponse.InferOutputTensor``."""

    name: str = ""
    datatype: str = ""
    shape: list[int] = field(default_factory=list)
    contents: InferTensorContents = field(default_factory=InferTensorContents)

    def SerializeToString(self) -> bytes:
        parts = [
            _encode_string(1, self.name),
            _encode_string(2, self.datatype),
            _encode_packed_int64(3, self.shape),
        ]
        contents_bytes = self.contents.SerializeToString()
        if contents_bytes:
            parts.append(_encode_len_delimited(5, contents_bytes))
        return b"".join(parts)

    @classmethod
    def _from_view(cls, buf: memoryview) -> InferOutputTensor:
        msg = cls()
        pos = 0
        end = len(buf)
        while pos < end:
            tag, pos = _decode_varint(buf, pos, end)
            field_number = tag >> 3
            wire_type = tag & 0x7
            if field_number == 1 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.name = bytes(chunk).decode("utf-8")
            elif field_number == 2 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.datatype = bytes(chunk).decode("utf-8")
            elif field_number == 3:
                pos = _decode_int64_field(buf, pos, end, wire_type, msg.shape)
            elif field_number == 5 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                parsed_contents = InferTensorContents._from_view(chunk)
                msg.contents.fp32_contents.extend(parsed_contents.fp32_contents)
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        return msg


@dataclass
class ModelInferRequest:
    """``inference.ModelInferRequest``."""

    model_name: str = ""
    model_version: str = ""
    id: str = ""
    inputs: _RepeatedMessage[InferInputTensor] = field(
        default_factory=lambda: _RepeatedMessage(InferInputTensor)
    )
    outputs: _RepeatedMessage[InferRequestedOutputTensor] = field(
        default_factory=lambda: _RepeatedMessage(InferRequestedOutputTensor)
    )
    raw_input_contents: list[bytes] = field(default_factory=list)

    def SerializeToString(self) -> bytes:
        parts = [
            _encode_string(1, self.model_name),
            _encode_string(2, self.model_version),
            _encode_string(3, self.id),
        ]
        for inp in self.inputs:
            parts.append(_encode_len_delimited(5, inp.SerializeToString()))
        for out in self.outputs:
            parts.append(_encode_len_delimited(6, out.SerializeToString()))
        for raw in self.raw_input_contents:
            parts.append(_encode_len_delimited(7, raw))
        return b"".join(parts)

    @classmethod
    def FromString(cls, data: bytes) -> ModelInferRequest:
        buf = memoryview(data)
        msg = cls()
        pos = 0
        end = len(buf)
        while pos < end:
            tag, pos = _decode_varint(buf, pos, end)
            field_number = tag >> 3
            wire_type = tag & 0x7
            if field_number == 1 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.model_name = bytes(chunk).decode("utf-8")
            elif field_number == 2 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.model_version = bytes(chunk).decode("utf-8")
            elif field_number == 3 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.id = bytes(chunk).decode("utf-8")
            elif field_number == 5 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.inputs.append(InferInputTensor._from_view(chunk))
            elif field_number == 6 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.outputs.append(InferRequestedOutputTensor._from_view(chunk))
            elif field_number == 7 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.raw_input_contents.append(bytes(chunk))
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        return msg


@dataclass
class ModelInferResponse:
    """``inference.ModelInferResponse``."""

    model_name: str = ""
    model_version: str = ""
    id: str = ""
    outputs: _RepeatedMessage[InferOutputTensor] = field(
        default_factory=lambda: _RepeatedMessage(InferOutputTensor)
    )
    raw_output_contents: list[bytes] = field(default_factory=list)

    def SerializeToString(self) -> bytes:
        parts = [
            _encode_string(1, self.model_name),
            _encode_string(2, self.model_version),
            _encode_string(3, self.id),
        ]
        for out in self.outputs:
            parts.append(_encode_len_delimited(5, out.SerializeToString()))
        for raw in self.raw_output_contents:
            parts.append(_encode_len_delimited(6, raw))
        return b"".join(parts)

    @classmethod
    def FromString(cls, data: bytes) -> ModelInferResponse:
        buf = memoryview(data)
        msg = cls()
        pos = 0
        end = len(buf)
        while pos < end:
            tag, pos = _decode_varint(buf, pos, end)
            field_number = tag >> 3
            wire_type = tag & 0x7
            if field_number == 1 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.model_name = bytes(chunk).decode("utf-8")
            elif field_number == 2 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.model_version = bytes(chunk).decode("utf-8")
            elif field_number == 3 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.id = bytes(chunk).decode("utf-8")
            elif field_number == 5 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.outputs.append(InferOutputTensor._from_view(chunk))
            elif field_number == 6 and wire_type == _WIRE_LEN:
                chunk, pos = _decode_len_slice(buf, pos, end)
                msg.raw_output_contents.append(bytes(chunk))
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        return msg


# ---------------------------------------------------------------------------
# High-level Triton FP32 request/response helpers
# ---------------------------------------------------------------------------


def encode_infer_request(
    model_name: str,
    features: Float32Array,
    *,
    model_version: str = "",
) -> ModelInferRequest:
    """Build a Triton ``ModelInferRequest`` carrying ``raw_input_contents`` (FP32)."""
    contiguous = np.ascontiguousarray(features, dtype="<f4")
    request = ModelInferRequest(
        model_name=model_name,
        model_version=model_version,
    )
    inp = request.inputs.add()
    inp.name = INPUT_NAME
    inp.datatype = "FP32"
    inp.shape.extend(int(dim) for dim in contiguous.shape)

    out = request.outputs.add()
    out.name = OUTPUT_NAME

    request.raw_input_contents.append(contiguous.tobytes())
    return request


def decode_infer_response(model_name: str, response: Any) -> Float32Array:
    """Extract the FP32 output tensor from a Triton ``ModelInferResponse``.

    Supports both ``raw_output_contents`` (Triton's gRPC default) and typed
    ``outputs[].contents.fp32_contents`` (field 5 -> field 6).
    """
    try:
        if not response.outputs:
            raise ValueError("response contains no output tensors")
        index = 0
        for idx, tensor in enumerate(response.outputs):
            if tensor.name == OUTPUT_NAME:
                index = idx
                break
        output = response.outputs[index]
        shape = tuple(int(dim) for dim in output.shape)
        if (
            index < len(response.raw_output_contents)
            and response.raw_output_contents[index]
        ):
            raw = response.raw_output_contents[index]
            return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
        if output.contents.fp32_contents:
            return (
                np.asarray(output.contents.fp32_contents, dtype=np.float32)
                .reshape(shape)
                .astype(np.float32)
            )
        raise ValueError(
            "output tensor has neither raw_output_contents nor fp32_contents"
        )
    except (IndexError, ValueError) as exc:
        raise TritonInferenceError(
            f"unreadable gRPC infer response from {model_name}: {exc!r}"
        ) from exc
