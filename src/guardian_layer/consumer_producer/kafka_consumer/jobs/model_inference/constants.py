"""Constants, PyFlink Row schemas, signal codes, and NumPy array type aliases."""

from __future__ import annotations

import grpc
import numpy as np
import numpy.typing as npt
from pyflink.common import Types

INPUT_NAME = "input__0"
OUTPUT_NAME = "output__0"
MODEL_INFER_METHOD = "/inference.GRPCInferenceService/ModelInfer"
DEFAULT_TRITON_GRPC_TARGET = "triton:8001"

RETRYABLE_GRPC_CODES = frozenset(
    {
        grpc.StatusCode.UNAVAILABLE,
        grpc.StatusCode.DEADLINE_EXCEEDED,
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        grpc.StatusCode.ABORTED,
    }
)

# Serialized 20 s cluster batch passed from FeatureBatchWindow -> TritonAsyncInference.
# Plain strings keep serialization identical across PyFlink 1.20 and 2.x.
BATCH_RECORD_TYPE = Types.ROW_NAMED(
    [
        "cluster_id",
        "window_start",
        "window_end",
        "sensor_ids",
        "sample_counts",
        "sensor_metadata",
        "features_b64",
    ],
    [
        Types.STRING(),
        Types.STRING(),
        Types.STRING(),
        Types.STRING(),
        Types.STRING(),
        Types.STRING(),
        Types.STRING(),
    ],
)

OUTCOME_ANOMALY = "anomaly"
OUTCOME_CONFIRMATION = "confirmation"
OUTCOME_DLQ = "dlq"
INFERENCE_OUTCOME_TYPE = Types.ROW_NAMED(
    ["route", "kafka_key", "payload"],
    [Types.STRING(), Types.STRING(), Types.STRING()],
)

SIGNAL_TRITON_UNREACHABLE = "TRITON_UNREACHABLE"
SIGNAL_TRITON_TIMEOUT = "TRITON_TIMEOUT"
SIGNAL_TRITON_INFERENCE_ERROR = "TRITON_INFERENCE_ERROR"

ERROR_CODE_TRITON_UNREACHABLE = "E500_TRITON_UNREACHABLE"
ERROR_CODE_TRITON_TIMEOUT = "E504_TRITON_TIMEOUT"
ERROR_CODE_TRITON_INFERENCE = "E502_TRITON_INFERENCE"

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]
Int64Array = npt.NDArray[np.int64]
