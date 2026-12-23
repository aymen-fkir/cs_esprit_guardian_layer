"""Operators and helpers of the model-inference job (Async I/O + gRPC to Triton).

Pipeline stages:
1. ``FeatureBatchWindow`` (``KeyedProcessFunction``, keyed by ``cluster_id``):
   buffers clean ``Sensor`` readings from ``model-verification`` in 20 s
   processing-time windows, extracts the 20 ``short_window`` features per fast
   sensor, and emits one ``BATCH_RECORD_TYPE`` row per cluster window.
2. ``TritonAsyncInference`` (PyFlink ``AsyncFunction`` via ``AsyncDataStream``):
   sends each 20 s batch over ``grpc.aio`` (KServe v2 / Triton
   ``/inference.GRPCInferenceService/ModelInfer`` with raw FP32 tensors),
   applies per-rate thresholds from ``meta.json``, and emits anomalous verdicts
   (keyed by ``device_id``) to ``telemetry-anomaly``.
"""

from ...shared.async_compat import HAS_ASYNC_FUNCTION
from .client import (
    AsyncTritonGrpcClient,
    ModelInferRequest,
    ModelInferResponse,
    decode_infer_response,
    encode_infer_request,
    normalize_grpc_target,
)
from .constants import (
    BATCH_RECORD_TYPE,
    DEFAULT_TRITON_GRPC_TARGET,
    ERROR_CODE_TRITON_INFERENCE,
    ERROR_CODE_TRITON_TIMEOUT,
    ERROR_CODE_TRITON_UNREACHABLE,
    INFERENCE_OUTCOME_TYPE,
    INPUT_NAME,
    MODEL_INFER_METHOD,
    OUTCOME_ANOMALY,
    OUTCOME_CONFIRMATION,
    OUTCOME_DLQ,
    OUTPUT_NAME,
    RETRYABLE_GRPC_CODES,
    SIGNAL_TRITON_INFERENCE_ERROR,
    SIGNAL_TRITON_TIMEOUT,
    SIGNAL_TRITON_UNREACHABLE,
    Float32Array,
    Float64Array,
    Int64Array,
)
from .exceptions import TritonInferenceError
from .helpers import (
    ServedMeta,
    anomaly_scores,
    build_short_window_batch,
    decode_batch_row,
    default_meta_path,
    encode_batch_row,
    extract_sensor_metadata,
    load_model_meta,
    served_meta_path,
    threshold_for,
    triton_dlq_record,
)
from .operators import (
    PREWINDOWED_BATCH,
    DirectFeatureBatch,
    FeatureBatchWindow,
    ParseVerificationInput,
    RouteInferenceOutcome,
    TritonAsyncInference,
    TritonAsyncProcessAdapter,
)
from .schema import FeatureBatch

__all__ = [
    "AsyncTritonGrpcClient",
    "BATCH_RECORD_TYPE",
    "DEFAULT_TRITON_GRPC_TARGET",
    "DirectFeatureBatch",
    "ERROR_CODE_TRITON_INFERENCE",
    "ERROR_CODE_TRITON_TIMEOUT",
    "ERROR_CODE_TRITON_UNREACHABLE",
    "FeatureBatch",
    "FeatureBatchWindow",
    "Float32Array",
    "Float64Array",
    "HAS_ASYNC_FUNCTION",
    "INFERENCE_OUTCOME_TYPE",
    "INPUT_NAME",
    "Int64Array",
    "MODEL_INFER_METHOD",
    "ModelInferRequest",
    "ModelInferResponse",
    "OUTCOME_ANOMALY",
    "OUTCOME_CONFIRMATION",
    "OUTCOME_DLQ",
    "OUTPUT_NAME",
    "PREWINDOWED_BATCH",
    "ParseVerificationInput",
    "RETRYABLE_GRPC_CODES",
    "RouteInferenceOutcome",
    "SIGNAL_TRITON_INFERENCE_ERROR",
    "SIGNAL_TRITON_TIMEOUT",
    "SIGNAL_TRITON_UNREACHABLE",
    "TritonAsyncInference",
    "TritonAsyncProcessAdapter",
    "TritonInferenceError",
    "anomaly_scores",
    "build_short_window_batch",
    "decode_batch_row",
    "decode_infer_response",
    "default_meta_path",
    "encode_batch_row",
    "encode_infer_request",
    "extract_sensor_metadata",
    "load_model_meta",
    "ServedMeta",
    "served_meta_path",
    "normalize_grpc_target",
    "threshold_for",
    "triton_dlq_record",
]
