"""Talk to the validation Triton over its HTTP/REST API (#144).

The model files travel inside the load request, so the exporter needs no folder
shared with Triton. Inference uses the binary tensor extension: JSON cannot
carry NaN, and NaN is how XGBoost marks a missing feature.
"""

import base64
import json
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt

from guardian_layer.mlops.triton.exceptions import (
    TritonExportError,
    TritonLoadError,
    TritonUnavailableError,
)
from guardian_layer.mlops.triton.pipeline.model_config import INPUT_NAME, OUTPUT_NAME
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

HEADER_LENGTH = "Inference-Header-Content-Length"
READY_POLL_S = 0.5


class TritonClient:
    """Load, check, query and unload one model on a Triton server."""

    def __init__(
        self,
        http: httpx.Client,
        retries: int,
        backoff_s: float,
        load_timeout_s: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.http = http
        self.retries = retries
        self.backoff_s = backoff_s
        self.load_timeout_s = load_timeout_s
        self.sleep = sleep

    def load(
        self, model_name: str, config_json: str, files: Mapping[str, bytes]
    ) -> None:
        parameters = {"config": config_json} | {
            f"file:{key}": base64.b64encode(data).decode()
            for key, data in files.items()
        }
        self.request(
            "POST",
            f"/v2/repository/models/{model_name}/load",
            json={"parameters": parameters},
            timeout=self.load_timeout_s,
        )
        logger.info("Triton loaded %s", model_name)

    def wait_ready(self, model_name: str) -> None:
        deadline = time.monotonic() + self.load_timeout_s
        while time.monotonic() < deadline:
            try:
                if self.http.get(f"/v2/models/{model_name}/ready").status_code == 200:
                    return
            except httpx.TransportError:
                pass  # still starting: keep polling until the deadline
            self.sleep(READY_POLL_S)
        raise TritonLoadError(f"{model_name} not ready after {self.load_timeout_s:g} s")

    def infer(
        self,
        model_name: str,
        features: npt.NDArray[np.float32],
        max_batch_size: int,
    ) -> npt.NDArray[np.float32]:
        batches = [
            self.infer_batch(model_name, features[start : start + max_batch_size])
            for start in range(0, len(features), max_batch_size)
        ]
        return np.concatenate(batches)

    def infer_batch(
        self, model_name: str, features: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        raw = np.ascontiguousarray(features, dtype="<f4").tobytes()
        header = json.dumps(
            {
                "inputs": [
                    {
                        "name": INPUT_NAME,
                        "datatype": "FP32",
                        "shape": list(features.shape),
                        "parameters": {"binary_data_size": len(raw)},
                    }
                ],
                "outputs": [{"name": OUTPUT_NAME, "parameters": {"binary_data": True}}],
            }
        ).encode()
        response = self.request(
            "POST",
            f"/v2/models/{model_name}/infer",
            content=header + raw,
            headers={
                HEADER_LENGTH: str(len(header)),
                "Content-Type": "application/octet-stream",
            },
        )
        try:
            size = int(response.headers[HEADER_LENGTH])
            output = json.loads(response.content[:size])["outputs"][0]
            end = size + int(output["parameters"]["binary_data_size"])
            data = np.frombuffer(response.content[size:end], dtype="<f4")
            return data.reshape(output["shape"]).astype(np.float32)
        except (KeyError, IndexError, ValueError) as error:
            raise TritonLoadError(
                f"unreadable infer answer from {model_name}: {error!r}"
            ) from error

    def unload(self, model_name: str) -> None:
        """Never raises: it runs after a possibly failed load, in a `finally`."""
        try:
            self.request("POST", f"/v2/repository/models/{model_name}/unload")
        except TritonExportError as error:
            logger.warning("Could not unload %s: %s", model_name, error)

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Retry transport errors, 429 and 5xx; any other 4xx fails at once."""
        reason = ""
        for attempt in range(self.retries + 1):
            try:
                response = self.http.request(method, path, **kwargs)
            except httpx.TransportError as error:
                reason = f"{type(error).__name__}: {error}"
            else:
                if response.status_code == 429 or response.is_server_error:
                    reason = f"HTTP {response.status_code}"
                elif response.is_error:
                    raise TritonLoadError(
                        f"{method} {path}: HTTP {response.status_code}: "
                        f"{error_text(response)}"
                    )
                else:
                    return response
            if attempt < self.retries:
                self.sleep(self.backoff_s * 2**attempt)
        raise TritonUnavailableError(
            f"{method} {path} failed after {self.retries + 1} attempts: {reason}"
        )


def error_text(response: httpx.Response) -> str:
    """Triton's `error` field, or the raw body when it is not JSON."""
    try:
        return str(response.json().get("error", response.text))
    except ValueError:
        return response.text
