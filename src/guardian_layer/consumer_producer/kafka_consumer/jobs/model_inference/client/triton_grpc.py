"""Async gRPC client for Triton's ``GRPCInferenceService/ModelInfer`` RPC."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import grpc
import grpc.aio
import numpy as np

from guardian_layer.utils.logger import get_logger

from ..constants import (
    DEFAULT_TRITON_GRPC_TARGET,
    ERROR_CODE_TRITON_TIMEOUT,
    ERROR_CODE_TRITON_UNREACHABLE,
    MODEL_INFER_METHOD,
    RETRYABLE_GRPC_CODES,
    SIGNAL_TRITON_TIMEOUT,
    SIGNAL_TRITON_UNREACHABLE,
    Float32Array,
)
from ..exceptions import TritonInferenceError
from .proto import (
    ModelInferRequest,
    ModelInferResponse,
    decode_infer_response,
    encode_infer_request,
)

logger = get_logger(__name__)


def normalize_grpc_target(target: str) -> str:
    """Strip optional URL schemes and trailing slashes for a gRPC target."""
    cleaned = target.strip()
    for prefix in ("grpc://", "grpcs://", "http://", "https://"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned.rstrip("/")


class AsyncTritonGrpcClient:
    """Async gRPC client for Triton's ``GRPCInferenceService/ModelInfer`` RPC."""

    def __init__(
        self,
        target: str = DEFAULT_TRITON_GRPC_TARGET,
        *,
        timeout_s: float = 30.0,
        retries: int = 3,
        backoff_s: float = 1.0,
        channel: grpc.aio.Channel | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._target = normalize_grpc_target(target)
        self._timeout_s = timeout_s
        self._retries = retries
        self._backoff_s = backoff_s
        self._owns_channel = channel is None
        self._channel: grpc.aio.Channel | None = channel
        self._model_infer: Any = None
        self._sleep = sleep

    def _ensure_stub(self) -> Any:
        if self._model_infer is None:
            if self._channel is None:
                self._channel = grpc.aio.insecure_channel(self._target)
            self._model_infer = self._channel.unary_unary(
                MODEL_INFER_METHOD,
                request_serializer=ModelInferRequest.SerializeToString,
                response_deserializer=ModelInferResponse.FromString,
            )
        return self._model_infer

    async def aclose(self) -> None:
        if self._owns_channel and self._channel is not None:
            await self._channel.close()
            self._channel = None
            self._model_infer = None

    def close(self) -> None:
        if not self._owns_channel or self._channel is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.aclose())
        else:
            loop.create_task(self.aclose())

    async def infer(
        self,
        model_name: str,
        features: Float32Array,
        max_batch_size: int,
    ) -> Float32Array:
        """Predict class probabilities for ``features`` asynchronously over gRPC.

        Batches exceeding ``max_batch_size`` are chunked and sent concurrently.
        """
        probabilities, _ = await self.infer_with_version(
            model_name, features, max_batch_size
        )
        return probabilities

    async def infer_with_version(
        self,
        model_name: str,
        features: Float32Array,
        max_batch_size: int,
    ) -> tuple[Float32Array, str]:
        """Predict probabilities and return Triton's served ``model_version``."""
        if len(features) == 0:
            return np.empty((0, 0), dtype=np.float32), ""
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        chunks = [
            features[start : start + max_batch_size]
            for start in range(0, len(features), max_batch_size)
        ]
        if len(chunks) == 1:
            return await self._infer_batch(model_name, chunks[0])
        results = await asyncio.gather(
            *(self._infer_batch(model_name, chunk) for chunk in chunks)
        )
        arrays = [probs for probs, _ in results]
        version = next((ver for _, ver in results if ver), "")
        return np.concatenate(arrays, axis=0), version

    async def _infer_batch(
        self, model_name: str, features: Float32Array
    ) -> tuple[Float32Array, str]:
        stub = self._ensure_stub()
        request = encode_infer_request(model_name, features)
        attempts = self._retries + 1
        last_error: grpc.aio.AioRpcError | None = None

        for attempt in range(attempts):
            try:
                response = await stub(request, timeout=self._timeout_s)
                return (
                    decode_infer_response(model_name, response),
                    str(response.model_version or ""),
                )
            except grpc.aio.AioRpcError as exc:
                code = exc.code()
                detail = exc.details() or str(exc)
                if code not in RETRYABLE_GRPC_CODES:
                    raise TritonInferenceError(
                        f"gRPC {MODEL_INFER_METHOD} ({model_name}): "
                        f"{code.name}: {detail}"
                    ) from exc
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                delay = self._backoff_s * (2**attempt)
                logger.warning(
                    "Triton gRPC inference failed; retrying",
                    target=self._target,
                    model=model_name,
                    code=code.name,
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    delay_s=delay,
                    error=detail,
                )
                await self._sleep(delay)

        code_name = last_error.code().name if last_error is not None else "UNKNOWN"
        detail = (last_error.details() or str(last_error)) if last_error else "unknown"
        is_timeout = (
            last_error is not None
            and last_error.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        )
        raise TritonInferenceError(
            f"gRPC {MODEL_INFER_METHOD} ({model_name}) failed after "
            f"{attempts} attempts: {code_name}: {detail}",
            signal=(SIGNAL_TRITON_TIMEOUT if is_timeout else SIGNAL_TRITON_UNREACHABLE),
            error_code=(
                ERROR_CODE_TRITON_TIMEOUT
                if is_timeout
                else ERROR_CODE_TRITON_UNREACHABLE
            ),
        ) from last_error
