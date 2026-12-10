"""Exceptions raised during Triton model inference."""

from __future__ import annotations

from .constants import (
    ERROR_CODE_TRITON_INFERENCE,
    SIGNAL_TRITON_INFERENCE_ERROR,
)


class TritonInferenceError(RuntimeError):
    """Raised when Triton rejects a batch or remains unavailable after retries."""

    def __init__(
        self,
        reason: str,
        *,
        signal: str = SIGNAL_TRITON_INFERENCE_ERROR,
        error_code: str = ERROR_CODE_TRITON_INFERENCE,
    ) -> None:
        super().__init__(reason)
        self.signal = signal
        self.reason = reason
        self.error_code = error_code
