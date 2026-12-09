"""KServe v2 / Triton gRPC protobuf definitions (``grpc_service.proto``).

Built dynamically on a private ``DescriptorPool`` so there is zero ``protoc``
codegen drift across protobuf 4.x / 5.x and no dependency conflict with
``apache-flink``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from ..constants import (
    INPUT_NAME,
    OUTPUT_NAME,
    Float32Array,
)
from ..exceptions import TritonInferenceError


def _add_field(
    msg: descriptor_pb2.DescriptorProto,
    name: str,
    number: int,
    field_type: int,
    *,
    repeated: bool = False,
    type_name: str | None = None,
) -> None:
    field = msg.field.add()
    field.name = name
    field.number = number
    field.type = field_type  # type: ignore[assignment]
    field.label = (
        descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
        if repeated
        else descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    )
    if type_name is not None:
        field.type_name = type_name


def _build_triton_proto_classes() -> tuple[type[Any], type[Any]]:
    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "guardian_triton_grpc_service.proto"
    fdp.package = "inference"
    fdp.syntax = "proto3"

    f_str = descriptor_pb2.FieldDescriptorProto.TYPE_STRING
    f_int64 = descriptor_pb2.FieldDescriptorProto.TYPE_INT64
    f_bytes = descriptor_pb2.FieldDescriptorProto.TYPE_BYTES
    f_float = descriptor_pb2.FieldDescriptorProto.TYPE_FLOAT
    f_msg = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE

    contents = fdp.message_type.add()
    contents.name = "InferTensorContents"
    _add_field(contents, "fp32_contents", 6, f_float, repeated=True)

    req = fdp.message_type.add()
    req.name = "ModelInferRequest"
    in_tensor = req.nested_type.add()
    in_tensor.name = "InferInputTensor"
    _add_field(in_tensor, "name", 1, f_str)
    _add_field(in_tensor, "datatype", 2, f_str)
    _add_field(in_tensor, "shape", 3, f_int64, repeated=True)

    req_out = req.nested_type.add()
    req_out.name = "InferRequestedOutputTensor"
    _add_field(req_out, "name", 1, f_str)

    _add_field(req, "model_name", 1, f_str)
    _add_field(req, "model_version", 2, f_str)
    _add_field(req, "id", 3, f_str)
    _add_field(
        req,
        "inputs",
        5,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferRequest.InferInputTensor",
    )
    _add_field(
        req,
        "outputs",
        6,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferRequest.InferRequestedOutputTensor",
    )
    _add_field(req, "raw_input_contents", 7, f_bytes, repeated=True)

    resp = fdp.message_type.add()
    resp.name = "ModelInferResponse"
    out_tensor = resp.nested_type.add()
    out_tensor.name = "InferOutputTensor"
    _add_field(out_tensor, "name", 1, f_str)
    _add_field(out_tensor, "datatype", 2, f_str)
    _add_field(out_tensor, "shape", 3, f_int64, repeated=True)
    _add_field(
        out_tensor,
        "contents",
        5,
        f_msg,
        type_name=".inference.InferTensorContents",
    )

    _add_field(resp, "model_name", 1, f_str)
    _add_field(resp, "model_version", 2, f_str)
    _add_field(resp, "id", 3, f_str)
    _add_field(
        resp,
        "outputs",
        5,
        f_msg,
        repeated=True,
        type_name=".inference.ModelInferResponse.InferOutputTensor",
    )
    _add_field(resp, "raw_output_contents", 6, f_bytes, repeated=True)

    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    req_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("inference.ModelInferRequest")
    )
    resp_cls = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("inference.ModelInferResponse")
    )
    return req_cls, resp_cls


ModelInferRequest, ModelInferResponse = _build_triton_proto_classes()


def encode_infer_request(
    model_name: str,
    features: Float32Array,
    *,
    model_version: str = "",
) -> Any:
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
    """Extract the FP32 output tensor from a Triton ``ModelInferResponse``."""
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
